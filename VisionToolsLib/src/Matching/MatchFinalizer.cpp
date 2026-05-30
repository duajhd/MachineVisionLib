#include "VisionTools/Matching/MatchFinalizer.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QElapsedTimer>

#include <algorithm>
#include <cmath>
#include <limits>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr double kTiny = 1e-9;

bool isFinite(double value)
{
    return std::isfinite(value);
}

double clamp01(double value)
{
    if (!isFinite(value)) {
        return 0.0;
    }
    return std::clamp(value, 0.0, 1.0);
}

QString toQString(const std::string& text)
{
    return QString::fromStdString(text);
}

void addError(FinalSelectionResult& result, const QString& message)
{
    result.ok = false;
    result.message = message.toStdString();
    result.matchResult.ok = false;
    result.matchResult.message = message;
    result.validation.addError(message);
}

double weightSum(const FinalScoreWeights& weights)
{
    return weights.coarse
        + weights.response
        + weights.refine
        + weights.inlier
        + weights.rms
        + weights.orientation
        + weights.polarity
        + weights.contourCoverage;
}

bool weightsAreNonNegative(const FinalScoreWeights& weights)
{
    return weights.coarse >= 0.0
        && weights.response >= 0.0
        && weights.refine >= 0.0
        && weights.inlier >= 0.0
        && weights.rms >= 0.0
        && weights.orientation >= 0.0
        && weights.polarity >= 0.0
        && weights.contourCoverage >= 0.0;
}

bool optionsAreValid(const FinalSelectionOptions& options)
{
    return options.maxResults > 0
        && options.minFinalScore >= 0.0
        && options.minCoarseScore >= 0.0
        && options.minResponseScore >= 0.0
        && options.minRefineScore >= 0.0
        && options.maxRmsError >= 0.0
        && options.minInlierRatio <= 1.0
        && options.minOrientationConsistency >= 0.0
        && options.minPolarityConsistency >= 0.0
        && options.minContourCoverage >= 0.0
        && options.nmsCenterDistancePx >= 0.0
        && options.nmsAngleThresholdDeg >= 0.0
        && options.rotationalSymmetryOrder >= 1
        && options.rmsScoreScale >= 0.0
        && options.scoreEpsilon > 0.0
        && weightsAreNonNegative(options.weights)
        && weightSum(options.weights) > 0.0;
}

bool selectFinalPose(
    const Candidate& candidate,
    const FinalSelectionOptions& options,
    Pose2D* pose,
    std::string* reason)
{
    if (candidate.refinedPose0.valid) {
        *pose = candidate.refinedPose0;
    } else if (!options.requireRefinedPose && options.allowInitPoseFallback && candidate.initPose0.valid) {
        *pose = candidate.initPose0;
    } else {
        *reason = "missing valid refined pose";
        return false;
    }

    if (!pose->isFinite()) {
        *reason = "invalid final pose";
        return false;
    }

    pose->angleDeg = Geometry::normalizeAngleDeg(pose->angleDeg);
    pose->valid = true;
    return true;
}

void markRejected(Candidate* candidate, const std::string& reason)
{
    candidate->rejected = true;
    candidate->rejectReason = toQString(reason);
    candidate->finalScore = 0.0;
    candidate->refinedPose0.valid = candidate->refinedPose0.valid && reason != "missing valid refined pose";
}

void markSuppressed(Candidate* candidate, const std::string& reason)
{
    candidate->rejected = true;
    candidate->rejectReason = toQString(reason);
}

double effectiveMaxRms(const ShapeMatchParams& params, const FinalSelectionOptions& options)
{
    return options.maxRmsError > 0.0 ? options.maxRmsError : params.lm.maxRmsError;
}

double effectiveMinInlier(const ShapeMatchParams& params, const FinalSelectionOptions& options)
{
    return options.minInlierRatio >= 0.0 ? options.minInlierRatio : params.lm.minInlierRatio;
}

double computeRmsScore(double rmsError, double maxRmsError, const FinalSelectionOptions& options)
{
    const double scale = options.rmsScoreScale > 0.0
        ? options.rmsScoreScale
        : (maxRmsError > 0.0 ? maxRmsError : 3.0);
    return clamp01(std::exp(-rmsError / std::max(1e-6, scale)));
}

void addWeightedScore(double score, double weight, double epsilon, double* sumLog, double* sumWeight)
{
    if (weight <= 0.0) {
        return;
    }
    const double s = std::clamp(score, epsilon, 1.0);
    *sumLog += weight * std::log(s);
    *sumWeight += weight;
}

double computeFinalScore(const CandidateDecisionMetrics& metrics, const FinalSelectionOptions& options)
{
    double sumLog = 0.0;
    double sumWeight = 0.0;

    addWeightedScore(metrics.coarseScore, options.weights.coarse, options.scoreEpsilon, &sumLog, &sumWeight);
    addWeightedScore(metrics.responseScore, options.weights.response, options.scoreEpsilon, &sumLog, &sumWeight);
    addWeightedScore(metrics.refineScore, options.weights.refine, options.scoreEpsilon, &sumLog, &sumWeight);
    addWeightedScore(metrics.inlierRatio, options.weights.inlier, options.scoreEpsilon, &sumLog, &sumWeight);
    addWeightedScore(metrics.rmsScore, options.weights.rms, options.scoreEpsilon, &sumLog, &sumWeight);
    addWeightedScore(metrics.orientationConsistency, options.weights.orientation, options.scoreEpsilon, &sumLog, &sumWeight);
    addWeightedScore(metrics.polarityConsistency, options.weights.polarity, options.scoreEpsilon, &sumLog, &sumWeight);
    addWeightedScore(metrics.contourCoverage, options.weights.contourCoverage, options.scoreEpsilon, &sumLog, &sumWeight);

    if (sumWeight <= 0.0) {
        return 0.0;
    }
    return clamp01(std::exp(sumLog / sumWeight));
}

bool metricsAreFinite(const Candidate& candidate)
{
    return isFinite(candidate.coarseScore)
        && isFinite(candidate.responseScore)
        && isFinite(candidate.refineScore)
        && isFinite(candidate.rmsError)
        && isFinite(candidate.inlierRatio)
        && isFinite(candidate.orientationConsistency)
        && isFinite(candidate.polarityConsistency)
        && isFinite(candidate.contourCoverage)
        && candidate.rmsError >= 0.0;
}

std::string firstGateFailure(
    const CandidateDecisionMetrics& metrics,
    double maxRmsError,
    double minInlierRatio,
    const FinalSelectionOptions& options)
{
    if (options.minCoarseScore > 0.0 && metrics.coarseScore < options.minCoarseScore) {
        return "coarse score below threshold";
    }
    if (options.minResponseScore > 0.0 && metrics.responseScore < options.minResponseScore) {
        return "response score below threshold";
    }
    if (options.minRefineScore > 0.0 && metrics.refineScore < options.minRefineScore) {
        return "refine score below threshold";
    }
    if (maxRmsError > 0.0 && metrics.rmsError > maxRmsError) {
        return "rms error too high";
    }
    if (minInlierRatio >= 0.0 && metrics.inlierRatio < minInlierRatio) {
        return "inlier ratio too low";
    }
    if (options.minOrientationConsistency > 0.0 && metrics.orientationConsistency < options.minOrientationConsistency) {
        return "orientation consistency too low";
    }
    if (options.minPolarityConsistency > 0.0 && metrics.polarityConsistency < options.minPolarityConsistency) {
        return "polarity consistency too low";
    }
    if (options.minContourCoverage > 0.0 && metrics.contourCoverage < options.minContourCoverage) {
        return "contour coverage too low";
    }
    return {};
}

struct RankedCandidate
{
    Candidate candidate;
    CandidateDecisionMetrics metrics;
};

bool betterRank(const RankedCandidate& a, const RankedCandidate& b)
{
    const double eps = 1e-12;
    if (std::abs(a.metrics.finalScore - b.metrics.finalScore) > eps) {
        return a.metrics.finalScore > b.metrics.finalScore;
    }
    if (std::abs(a.metrics.responseScore - b.metrics.responseScore) > eps) {
        return a.metrics.responseScore > b.metrics.responseScore;
    }
    if (std::abs(a.metrics.refineScore - b.metrics.refineScore) > eps) {
        return a.metrics.refineScore > b.metrics.refineScore;
    }
    if (std::abs(a.metrics.inlierRatio - b.metrics.inlierRatio) > eps) {
        return a.metrics.inlierRatio > b.metrics.inlierRatio;
    }
    if (std::abs(a.metrics.rmsError - b.metrics.rmsError) > eps) {
        return a.metrics.rmsError < b.metrics.rmsError;
    }
    if (std::abs(a.metrics.coarseScore - b.metrics.coarseScore) > eps) {
        return a.metrics.coarseScore > b.metrics.coarseScore;
    }
    return a.candidate.id < b.candidate.id;
}

double symmetryAwareAngleDiffDeg(double a, double b, int symmetryOrder)
{
    const double diff = std::abs(Geometry::angleDiffDeg(a, b));
    if (symmetryOrder <= 1) {
        return diff;
    }

    const double period = 360.0 / static_cast<double>(symmetryOrder);
    if (period <= kTiny) {
        return diff;
    }
    const double wrapped = std::fmod(diff, period);
    return std::min(wrapped, period - wrapped);
}

bool areDuplicates(
    const CandidateDecisionMetrics& a,
    const CandidateDecisionMetrics& b,
    const FinalSelectionOptions& options)
{
    const double dx = a.selectedPose0.x - b.selectedPose0.x;
    const double dy = a.selectedPose0.y - b.selectedPose0.y;
    const double distance = std::sqrt(dx * dx + dy * dy);
    if (distance > options.nmsCenterDistancePx) {
        return false;
    }
    if (options.nmsIgnoreAngle) {
        return true;
    }

    const double angleDiff = symmetryAwareAngleDiffDeg(
        a.selectedPose0.angleDeg,
        b.selectedPose0.angleDeg,
        options.rotationalSymmetryOrder);
    return angleDiff <= options.nmsAngleThresholdDeg;
}

void appendCandidates(std::vector<Candidate>* destination, const std::vector<RankedCandidate>& source)
{
    destination->clear();
    destination->reserve(source.size());
    for (const RankedCandidate& item : source) {
        destination->push_back(item.candidate);
    }
}

void appendMetrics(std::vector<CandidateDecisionMetrics>* destination, const std::vector<RankedCandidate>& source)
{
    destination->reserve(destination->size() + source.size());
    for (const RankedCandidate& item : source) {
        destination->push_back(item.metrics);
    }
}

} // namespace

void FinalSelectionDebugData::clear()
{
    *this = FinalSelectionDebugData();
}

MatchFinalizer::MatchFinalizer() = default;

MatchFinalizer::MatchFinalizer(const ShapeMatchParams& params)
    : params_(params)
{
}

void MatchFinalizer::setParams(const ShapeMatchParams& params)
{
    params_ = params;
}

const ShapeMatchParams& MatchFinalizer::params() const
{
    return params_;
}

FinalSelectionResult MatchFinalizer::finalize(
    const std::vector<Candidate>& refinedCandidates,
    const FinalSelectionOptions& options) const
{
    QElapsedTimer timer;
    timer.start();

    FinalSelectionResult result;
    result.matchResult.ok = false;

    if (!params_.lm.isValid()) {
        addError(result, QStringLiteral("invalid lm parameters"));
        result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
        result.matchResult.elapsedMs = result.elapsedMs;
        return result;
    }
    if (!optionsAreValid(options)) {
        addError(result, QStringLiteral("invalid final selection options"));
        result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
        result.matchResult.elapsedMs = result.elapsedMs;
        return result;
    }

    const bool keepDebug = options.enableDebug || params_.enableDebug;
    if (keepDebug) {
        result.debug.inputCandidates = refinedCandidates;
    }

    if (refinedCandidates.empty()) {
        result.ok = true;
        result.message = "no candidates";
        result.matchResult.ok = false;
        result.matchResult.message = QStringLiteral("no candidates");
        result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
        result.matchResult.elapsedMs = result.elapsedMs;
        return result;
    }

    const double maxRmsError = effectiveMaxRms(params_, options);
    const double minInlierRatio = effectiveMinInlier(params_, options);

    std::vector<RankedCandidate> qualityPassed;
    std::vector<RankedCandidate> rejected;

    for (const Candidate& input : refinedCandidates) {
        CandidateDecisionMetrics metrics;
        metrics.candidateId = input.id;

        Candidate candidate = input;
        std::string reason;
        Pose2D selectedPose;
        if (!selectFinalPose(candidate, options, &selectedPose, &reason)) {
            metrics.rejectReason = reason;
            markRejected(&candidate, reason);
            if (options.keepRejectedCandidates) {
                rejected.push_back({candidate, metrics});
            }
            continue;
        }

        metrics.hasPose = true;
        metrics.selectedPose0 = selectedPose;

        if (!metricsAreFinite(candidate)) {
            metrics.rejectReason = "invalid metric";
            markRejected(&candidate, metrics.rejectReason);
            if (options.keepRejectedCandidates) {
                rejected.push_back({candidate, metrics});
            }
            continue;
        }

        metrics.coarseScore = clamp01(candidate.coarseScore);
        metrics.responseScore = clamp01(candidate.responseScore);
        metrics.refineScore = clamp01(candidate.refineScore);
        metrics.rmsError = candidate.rmsError;
        metrics.inlierRatio = clamp01(candidate.inlierRatio);
        metrics.orientationConsistency = clamp01(candidate.orientationConsistency);
        metrics.polarityConsistency = clamp01(candidate.polarityConsistency);
        metrics.contourCoverage = clamp01(candidate.contourCoverage);
        metrics.rmsScore = computeRmsScore(metrics.rmsError, maxRmsError, options);

        reason = firstGateFailure(metrics, maxRmsError, minInlierRatio, options);
        if (!reason.empty()) {
            metrics.rejectReason = reason;
            markRejected(&candidate, reason);
            if (options.keepRejectedCandidates) {
                rejected.push_back({candidate, metrics});
            }
            continue;
        }

        metrics.finalScore = computeFinalScore(metrics, options);
        if (!isFinite(metrics.finalScore)) {
            metrics.rejectReason = "invalid metric";
            markRejected(&candidate, metrics.rejectReason);
            if (options.keepRejectedCandidates) {
                rejected.push_back({candidate, metrics});
            }
            continue;
        }
        if (metrics.finalScore < options.minFinalScore) {
            metrics.rejectReason = "final score below threshold";
            markRejected(&candidate, metrics.rejectReason);
            if (options.keepRejectedCandidates) {
                rejected.push_back({candidate, metrics});
            }
            continue;
        }

        metrics.passedQualityGate = true;
        candidate.rejected = false;
        candidate.rejectReason.clear();
        candidate.finalScore = metrics.finalScore;
        if (candidate.refinedPose0.valid) {
            candidate.refinedPose0.angleDeg = Geometry::normalizeAngleDeg(candidate.refinedPose0.angleDeg);
            candidate.refinedPose0.score = metrics.finalScore;
        } else {
            candidate.initPose0.angleDeg = Geometry::normalizeAngleDeg(candidate.initPose0.angleDeg);
            candidate.initPose0.score = metrics.finalScore;
        }
        qualityPassed.push_back({candidate, metrics});
    }

    std::stable_sort(qualityPassed.begin(), qualityPassed.end(), betterRank);

    std::vector<RankedCandidate> accepted;
    std::vector<RankedCandidate> suppressed;

    if (options.enableNms) {
        for (RankedCandidate item : qualityPassed) {
            bool duplicate = false;
            int duplicateOf = -1;
            for (const RankedCandidate& kept : accepted) {
                if (areDuplicates(item.metrics, kept.metrics, options)) {
                    duplicate = true;
                    duplicateOf = kept.candidate.id;
                    break;
                }
            }
            if (duplicate) {
                item.metrics.suppressedByNms = true;
                item.metrics.duplicateOfCandidateId = duplicateOf;
                item.metrics.suppressReason = "duplicate of candidate " + std::to_string(duplicateOf);
                markSuppressed(&item.candidate, item.metrics.suppressReason);
                if (options.keepSuppressedCandidates) {
                    suppressed.push_back(std::move(item));
                }
                continue;
            }
            accepted.push_back(std::move(item));
        }
    } else {
        accepted = qualityPassed;
    }

    if (static_cast<int>(accepted.size()) > options.maxResults) {
        std::vector<RankedCandidate> limited;
        limited.reserve(static_cast<size_t>(options.maxResults));
        for (int i = 0; i < static_cast<int>(accepted.size()); ++i) {
            if (i < options.maxResults) {
                limited.push_back(std::move(accepted[static_cast<size_t>(i)]));
            } else {
                RankedCandidate item = std::move(accepted[static_cast<size_t>(i)]);
                item.metrics.suppressedByNms = true;
                item.metrics.suppressReason = "exceed maxResults";
                markSuppressed(&item.candidate, item.metrics.suppressReason);
                if (options.keepSuppressedCandidates) {
                    suppressed.push_back(std::move(item));
                }
            }
        }
        accepted = std::move(limited);
    }

    appendCandidates(&result.acceptedCandidates, accepted);
    appendCandidates(&result.rejectedCandidates, rejected);
    appendCandidates(&result.suppressedCandidates, suppressed);
    appendMetrics(&result.metrics, rejected);
    appendMetrics(&result.metrics, accepted);
    appendMetrics(&result.metrics, suppressed);

    result.ok = true;
    if (!accepted.empty()) {
        const Candidate& best = accepted.front().candidate;
        result.message = "ok";
        result.matchResult.ok = true;
        result.matchResult.message = QStringLiteral("ok");
        result.matchResult.candidates = result.acceptedCandidates;
        result.matchResult.bestPose0 = best.refinedPose0.valid ? best.refinedPose0 : best.initPose0;
        result.matchResult.bestPose0.score = best.finalScore;
    } else {
        result.message = "no candidates passed final quality gates";
        result.matchResult.ok = false;
        result.matchResult.message = QStringLiteral("no candidates passed final quality gates");
    }

    result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
    result.matchResult.elapsedMs = result.elapsedMs;

    if (keepDebug) {
        result.debug.qualityPassedCandidates.clear();
        for (const RankedCandidate& item : qualityPassed) {
            result.debug.qualityPassedCandidates.push_back(item.candidate);
        }
        result.debug.acceptedCandidates = result.acceptedCandidates;
        result.debug.rejectedCandidates = result.rejectedCandidates;
        result.debug.suppressedCandidates = result.suppressedCandidates;
        result.debug.metrics = result.metrics;
    }

    return result;
}

FinalSelectionResult MatchFinalizer::finalizeFromPoseRefineResult(
    const PoseRefineResult& refineResult,
    const FinalSelectionOptions& options) const
{
    if (!refineResult.ok) {
        FinalSelectionResult result;
        addError(result, QStringLiteral("pose refine result is not ok"));
        result.rejectedCandidates = refineResult.rejectedCandidates;
        return result;
    }
    return finalize(refineResult.refinedCandidates, options);
}

} // namespace VisionTools::Matching::ShapeMatch

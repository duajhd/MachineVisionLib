#include "VisionTools/Matching/NormalizedContourSequenceMatcher.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr double kEps = 1.0e-9;

bool fail(QString* errorMessage, const QString& message)
{
    if (errorMessage) {
        *errorMessage = message;
    }
    return false;
}

double vectorAngleDeg(const cv::Point2f& v)
{
    return Geometry::normalizeAngleDeg(Geometry::radToDeg(std::atan2(-v.y, v.x)));
}

double angleSimilarity(double diffDeg, double maxDiffDeg)
{
    if (maxDiffDeg <= 0.0 || diffDeg > maxDiffDeg) {
        return 0.0;
    }
    return std::clamp(1.0 - diffDeg / maxDiffDeg, 0.0, 1.0);
}

int curvatureSign(double curvature)
{
    if (curvature > 1.0e-4) return 1;
    if (curvature < -1.0e-4) return -1;
    return 0;
}

cv::Point2f axis1Of(const Rectangle2f& rect)
{
    return Geometry::normalized(Geometry::rotateImagePointCCW({1.0f, 0.0f}, rect.angleDeg), {1.0f, 0.0f});
}

cv::Point2f axis2Of(const Rectangle2f& rect)
{
    return Geometry::normalized(Geometry::rotateImagePointCCW({0.0f, 1.0f}, rect.angleDeg), {0.0f, 1.0f});
}

int nearestSide(double u, double v)
{
    const double d[4] = {
        std::abs(v + 1.0),
        std::abs(u - 1.0),
        std::abs(v - 1.0),
        std::abs(u + 1.0)
    };
    return static_cast<int>(std::min_element(std::begin(d), std::end(d)) - std::begin(d));
}

double perimeterS(double u, double v, int side)
{
    u = std::clamp(u, -1.0, 1.0);
    v = std::clamp(v, -1.0, 1.0);
    double s = 0.0;
    switch (side) {
    case 0: s = 0.00 + 0.25 * ((u + 1.0) * 0.5); break;
    case 1: s = 0.25 + 0.25 * ((v + 1.0) * 0.5); break;
    case 2: s = 0.50 + 0.25 * ((1.0 - u) * 0.5); break;
    case 3: s = 0.75 + 0.25 * ((1.0 - v) * 0.5); break;
    default: break;
    }
    return s - std::floor(s);
}

ContourSequenceSample normalizeShapePoint(const ShapePoint& point,
                                          int sampleId,
                                          const Rectangle2f& rect,
                                          SequenceUnwrapMode unwrapMode)
{
    ContourSequenceSample sample;
    if (!rect.isValid() || rect.length1 <= 0.0f || rect.length2 <= 0.0f || !point.isValid()) {
        return sample;
    }
    const cv::Point2f a1 = axis1Of(rect);
    const cv::Point2f a2 = axis2Of(rect);
    const cv::Point2f r{point.p.x - rect.center.x, point.p.y - rect.center.y};
    sample.sampleId = sampleId;
    sample.contourId = point.contourId;
    sample.u = Geometry::dot(r, a1) / rect.length1;
    sample.v = Geometry::dot(r, a2) / rect.length2;
    sample.sideId = nearestSide(sample.u, sample.v);
    sample.s = unwrapMode == SequenceUnwrapMode::RectanglePerimeter
        ? perimeterS(sample.u, sample.v, sample.sideId)
        : std::max(0.0f, point.arcLength);
    sample.normalRelDeg = normalizeAngle180Deg(vectorAngleDeg(point.n) - rect.angleDeg);
    sample.tangentRelDeg = normalizeAngle180Deg(vectorAngleDeg(point.t) - rect.angleDeg);
    sample.curvature = point.curvature;
    sample.cornerness = point.cornerness;
    sample.curvatureSign = curvatureSign(sample.curvature);
    sample.gradMag = point.gradMag;
    sample.weight = std::max(0.0f, point.weight);
    sample.valid = std::isfinite(sample.u) && std::isfinite(sample.v) && sample.weight > 0.0;
    return sample;
}

void finalizeSequence(ContourSequence& sequence, int maxSamples, bool sortByS)
{
    sequence.samples.erase(std::remove_if(sequence.samples.begin(), sequence.samples.end(), [](const auto& sample) {
                               return !sample.valid;
                           }),
                           sequence.samples.end());
    if (sortByS) {
        std::stable_sort(sequence.samples.begin(), sequence.samples.end(), [](const auto& a, const auto& b) {
            if (a.s != b.s) return a.s < b.s;
            return a.sampleId < b.sampleId;
        });
    }
    if (maxSamples > 0 && static_cast<int>(sequence.samples.size()) > maxSamples) {
        std::vector<ContourSequenceSample> sampled;
        sampled.reserve(static_cast<size_t>(maxSamples));
        for (int i = 0; i < maxSamples; ++i) {
            const size_t index = static_cast<size_t>(
                std::floor(static_cast<double>(i) * sequence.samples.size() / maxSamples));
            sampled.push_back(sequence.samples[std::min(index, sequence.samples.size() - 1)]);
        }
        sequence.samples.swap(sampled);
    }
    sequence.totalWeight = 0.0;
    for (int i = 0; i < static_cast<int>(sequence.samples.size()); ++i) {
        sequence.samples[static_cast<size_t>(i)].sampleId = i;
        sequence.totalWeight += std::max(0.0, sequence.samples[static_cast<size_t>(i)].weight);
    }
    sequence.valid = !sequence.samples.empty() && sequence.totalWeight > 0.0;
}

bool sideCompatible(int a, int b)
{
    if (a < 0 || b < 0) return true;
    const int d = std::abs(a - b);
    return d == 0 || d == 1 || d == 3;
}

double positionSimilarity(const ContourSequenceSample& t, const ContourSequenceSample& o)
{
    const double du = std::abs(t.u - o.u);
    const double dv = std::abs(t.v - o.v);
    return std::clamp(1.0 - 0.5 * (du + dv), 0.0, 1.0);
}

std::vector<SequenceMatchPair> compatiblePairs(const ContourSequence& templateSequence,
                                               const ContourSequence& observedSequence,
                                               const NormalizedContourSequenceOptions& options)
{
    std::vector<SequenceMatchPair> pairs;
    for (int ti = 0; ti < static_cast<int>(templateSequence.samples.size()); ++ti) {
        const auto& t = templateSequence.samples[static_cast<size_t>(ti)];
        for (int oi = 0; oi < static_cast<int>(observedSequence.samples.size()); ++oi) {
            const auto& o = observedSequence.samples[static_cast<size_t>(oi)];
            if (!sideCompatible(t.sideId, o.sideId)) {
                continue;
            }
            const double normalDiff = Geometry::angleDiffDeg(t.normalRelDeg, o.normalRelDeg);
            const double tangentDiff = Geometry::angleDiffDeg(t.tangentRelDeg, o.tangentRelDeg);
            if (normalDiff > options.maxNormalAngleDiffDeg || tangentDiff > options.maxTangentAngleDiffDeg) {
                continue;
            }
            if (options.useCurvature && t.curvatureSign != 0 && o.curvatureSign != 0 && t.curvatureSign != o.curvatureSign) {
                continue;
            }
            const double normalSim = angleSimilarity(normalDiff, options.maxNormalAngleDiffDeg);
            const double tangentSim = angleSimilarity(tangentDiff, options.maxTangentAngleDiffDeg);
            const double curvatureSim = options.useCurvature
                ? std::clamp(1.0 - std::abs(t.curvature - o.curvature), 0.0, 1.0)
                : 1.0;
            const double cornerSim = options.useCornerness
                ? std::clamp(1.0 - std::abs(t.cornerness - o.cornerness), 0.0, 1.0)
                : 1.0;
            SequenceMatchPair pair;
            pair.templateIndex = ti;
            pair.observedIndex = oi;
            pair.score = 0.45 * normalSim
                       + 0.20 * tangentSim
                       + 0.15 * curvatureSim
                       + 0.10 * cornerSim
                       + 0.10 * positionSimilarity(t, o);
            if (pair.score > 0.0) {
                pairs.push_back(pair);
            }
        }
    }
    return pairs;
}

ContourSequenceMatchResult weightedLis(const ContourSequence& templateSequence,
                                       const ContourSequence& observedSequence,
                                       const std::vector<SequenceMatchPair>& pairs)
{
    ContourSequenceMatchResult result;
    if (pairs.empty() || !templateSequence.valid || !observedSequence.valid) {
        result.message = "no compatible sequence pairs";
        return result;
    }

    std::vector<SequenceMatchPair> sorted = pairs;
    std::stable_sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        if (a.templateIndex != b.templateIndex) return a.templateIndex < b.templateIndex;
        if (a.observedIndex != b.observedIndex) return a.observedIndex < b.observedIndex;
        return a.score > b.score;
    });

    const int n = static_cast<int>(sorted.size());
    std::vector<double> dp(static_cast<size_t>(n), 0.0);
    std::vector<int> prev(static_cast<size_t>(n), -1);
    double best = 0.0;
    int bestIndex = -1;
    for (int i = 0; i < n; ++i) {
        const auto& pair = sorted[static_cast<size_t>(i)];
        const double weight = templateSequence.samples[static_cast<size_t>(pair.templateIndex)].weight;
        dp[static_cast<size_t>(i)] = pair.score * weight;
        for (int j = 0; j < i; ++j) {
            const auto& pj = sorted[static_cast<size_t>(j)];
            if (pj.templateIndex < pair.templateIndex && pj.observedIndex < pair.observedIndex) {
                const double candidate = dp[static_cast<size_t>(j)] + pair.score * weight;
                if (candidate > dp[static_cast<size_t>(i)]) {
                    dp[static_cast<size_t>(i)] = candidate;
                    prev[static_cast<size_t>(i)] = j;
                }
            }
        }
        if (dp[static_cast<size_t>(i)] > best) {
            best = dp[static_cast<size_t>(i)];
            bestIndex = i;
        }
    }

    std::vector<SequenceMatchPair> matched;
    for (int i = bestIndex; i >= 0; i = prev[static_cast<size_t>(i)]) {
        matched.push_back(sorted[static_cast<size_t>(i)]);
        if (prev[static_cast<size_t>(i)] < 0) {
            break;
        }
    }
    std::reverse(matched.begin(), matched.end());

    double matchedTemplateWeight = 0.0;
    double normalSum = 0.0;
    double curvatureSum = 0.0;
    double cornerSum = 0.0;
    std::vector<bool> observedUsed(observedSequence.samples.size(), false);
    int usedObserved = 0;
    for (const auto& pair : matched) {
        const auto& t = templateSequence.samples[static_cast<size_t>(pair.templateIndex)];
        const auto& o = observedSequence.samples[static_cast<size_t>(pair.observedIndex)];
        matchedTemplateWeight += t.weight;
        normalSum += angleSimilarity(Geometry::angleDiffDeg(t.normalRelDeg, o.normalRelDeg), 180.0) * t.weight;
        curvatureSum += (t.curvatureSign == o.curvatureSign ? 1.0 : 0.0) * t.weight;
        cornerSum += (1.0 - std::min(1.0, std::abs(t.cornerness - o.cornerness))) * t.weight;
        if (!observedUsed[static_cast<size_t>(pair.observedIndex)]) {
            observedUsed[static_cast<size_t>(pair.observedIndex)] = true;
            ++usedObserved;
        }
    }

    result.matchedPairs = std::move(matched);
    result.normalScore = best / std::max(kEps, templateSequence.totalWeight);
    result.templateCoverage = matchedTemplateWeight / std::max(kEps, templateSequence.totalWeight);
    result.observedCoverage = static_cast<double>(usedObserved) / std::max<size_t>(1, observedSequence.samples.size());
    result.normalConsistency = normalSum / std::max(kEps, matchedTemplateWeight);
    result.curvatureConsistency = curvatureSum / std::max(kEps, matchedTemplateWeight);
    result.cornernessConsistency = cornerSum / std::max(kEps, matchedTemplateWeight);
    result.ok = true;
    result.message = "ok";
    return result;
}

ContourSequence shiftedSequence(ContourSequence sequence, double shift)
{
    for (auto& sample : sequence.samples) {
        sample.s = sample.s + shift;
        sample.s -= std::floor(sample.s);
    }
    std::stable_sort(sequence.samples.begin(), sequence.samples.end(), [](const auto& a, const auto& b) {
        if (a.s != b.s) return a.s < b.s;
        return a.sampleId < b.sampleId;
    });
    for (int i = 0; i < static_cast<int>(sequence.samples.size()); ++i) {
        sequence.samples[static_cast<size_t>(i)].sampleId = i;
    }
    return sequence;
}

ContourSequence mirroredSequence(ContourSequence sequence, bool mirrorX)
{
    for (auto& sample : sequence.samples) {
        if (mirrorX) {
            sample.u = -sample.u;
            if (sample.sideId == 1) sample.sideId = 3;
            else if (sample.sideId == 3) sample.sideId = 1;
            sample.normalRelDeg = normalizeAngle180Deg(180.0 - sample.normalRelDeg);
            sample.tangentRelDeg = normalizeAngle180Deg(180.0 - sample.tangentRelDeg);
        } else {
            sample.v = -sample.v;
            if (sample.sideId == 0) sample.sideId = 2;
            else if (sample.sideId == 2) sample.sideId = 0;
            sample.normalRelDeg = normalizeAngle180Deg(-sample.normalRelDeg);
            sample.tangentRelDeg = normalizeAngle180Deg(-sample.tangentRelDeg);
        }
        sample.s = perimeterS(sample.u, sample.v, sample.sideId);
    }
    std::stable_sort(sequence.samples.begin(), sequence.samples.end(), [](const auto& a, const auto& b) {
        if (a.s != b.s) return a.s < b.s;
        return a.sampleId < b.sampleId;
    });
    return sequence;
}

ContourSequenceMatchResult bestSequenceMatch(const ContourSequence& templateSequence,
                                             const ContourSequence& observedSequence,
                                             const NormalizedContourSequenceOptions& options)
{
    const double shifts[] = {0.0, 0.5};
    ContourSequenceMatchResult best;
    const int shiftCount = options.enableCircularShift ? 2 : 1;
    for (int i = 0; i < shiftCount; ++i) {
        const ContourSequence shifted = shiftedSequence(observedSequence, shifts[i]);
        ContourSequenceMatchResult current = weightedLis(templateSequence, shifted, compatiblePairs(templateSequence, shifted, options));
        if (!best.ok || current.normalScore > best.normalScore) {
            best = std::move(current);
        }
    }
    return best;
}

} // namespace

NormalizedContourSequenceMatcher::NormalizedContourSequenceMatcher(NormalizedContourSequenceOptions options)
    : options_(options)
{
}

const NormalizedContourSequenceOptions& NormalizedContourSequenceMatcher::options() const { return options_; }
void NormalizedContourSequenceMatcher::setOptions(const NormalizedContourSequenceOptions& options) { options_ = options; }

ContourSequence NormalizedContourSequenceMatcher::buildTemplateSequence(const TemplateModel& model) const
{
    const Rectangle2f rect = model.contourModel.rectangle2.isValid() ? model.contourModel.rectangle2 : model.rectangle2;
    ContourSequence sequence;
    sequence.closed = options_.unwrapMode == SequenceUnwrapMode::RectanglePerimeter;
    sequence.samples.reserve(model.points.size());
    for (int i = 0; i < static_cast<int>(model.points.size()); ++i) {
        sequence.samples.push_back(normalizeShapePoint(model.points[static_cast<size_t>(i)], i, rect, options_.unwrapMode));
    }
    finalizeSequence(sequence, options_.maxTemplateSamples, options_.unwrapMode == SequenceUnwrapMode::RectanglePerimeter);
    if (options_.unwrapMode == SequenceUnwrapMode::ContourArcLength && sequence.valid) {
        const double maxS = std::max(kEps, sequence.samples.back().s);
        for (auto& sample : sequence.samples) {
            sample.s = std::clamp(sample.s / maxS, 0.0, 1.0);
        }
    }
    return sequence;
}

ContourSequence NormalizedContourSequenceMatcher::buildObservedSequence(const std::vector<ShapePoint>& points,
                                                                        const Rectangle2f& rect,
                                                                        bool closed) const
{
    ContourSequence sequence;
    sequence.closed = closed || options_.unwrapMode == SequenceUnwrapMode::RectanglePerimeter;
    sequence.samples.reserve(points.size());
    for (int i = 0; i < static_cast<int>(points.size()); ++i) {
        sequence.samples.push_back(normalizeShapePoint(points[static_cast<size_t>(i)], i, rect, options_.unwrapMode));
    }
    finalizeSequence(sequence, options_.maxObservedSamples, options_.unwrapMode == SequenceUnwrapMode::RectanglePerimeter);
    return sequence;
}

ContourSequence NormalizedContourSequenceMatcher::buildObservedSequenceFromContours(const std::vector<std::vector<cv::Point>>& contours,
                                                                                    const cv::Mat& gray,
                                                                                    const Rectangle2f& rect) const
{
    cv::Mat gx;
    cv::Mat gy;
    if (!gray.empty() && gray.channels() == 1) {
        cv::Mat gray8;
        if (gray.type() == CV_8UC1) {
            gray8 = gray;
        } else {
            gray.convertTo(gray8, CV_8U);
        }
        cv::Sobel(gray8, gx, CV_32F, 1, 0, 3);
        cv::Sobel(gray8, gy, CV_32F, 0, 1, 3);
    }

    std::vector<ShapePoint> points;
    int contourId = 0;
    for (const auto& contour : contours) {
        for (int i = 0; i < static_cast<int>(contour.size()); ++i) {
            const cv::Point& p = contour[static_cast<size_t>(i)];
            ShapePoint sp;
            sp.p = {static_cast<float>(p.x), static_cast<float>(p.y)};
            sp.contourId = contourId;
            sp.contourIndex = i;
            if (!gx.empty() && p.x >= 0 && p.y >= 0 && p.x < gx.cols && p.y < gx.rows) {
                sp.n = Geometry::normalized({gx.at<float>(p.y, p.x), gy.at<float>(p.y, p.x)});
            }
            if (Geometry::norm(sp.n) <= kEps && contour.size() > 1) {
                const cv::Point& prev = contour[static_cast<size_t>((i + static_cast<int>(contour.size()) - 1) % static_cast<int>(contour.size()))];
                const cv::Point& next = contour[static_cast<size_t>((i + 1) % static_cast<int>(contour.size()))];
                sp.t = Geometry::normalized({static_cast<float>(next.x - prev.x), static_cast<float>(next.y - prev.y)}, {1.0f, 0.0f});
                sp.n = Geometry::perpendicularCW(sp.t);
            } else {
                sp.t = ShapePoint::normalToTangent(sp.n);
            }
            sp.weight = 1.0f;
            sp.reliability = 1.0f;
            sp.normalizeDirections();
            points.push_back(sp);
        }
        ++contourId;
    }
    return buildObservedSequence(points, rect, true);
}

ContourSequenceMatchResult NormalizedContourSequenceMatcher::match(const ContourSequence& templateSequence,
                                                                   const ContourSequence& observedSequence) const
{
    if (!options_.enabled) {
        return {true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {}, false, "disabled"};
    }
    if (!templateSequence.valid || !observedSequence.valid) {
        ContourSequenceMatchResult result;
        result.message = "invalid sequence";
        return result;
    }

    ContourSequenceMatchResult normal = bestSequenceMatch(templateSequence, observedSequence, options_);
    ContourSequenceMatchResult mirrorX = options_.enableMirrorCheck
        ? bestSequenceMatch(templateSequence, mirroredSequence(observedSequence, true), options_)
        : ContourSequenceMatchResult{};
    ContourSequenceMatchResult mirrorY = options_.enableMirrorCheck
        ? bestSequenceMatch(templateSequence, mirroredSequence(observedSequence, false), options_)
        : ContourSequenceMatchResult{};

    normal.mirrorScore = std::max(mirrorX.normalScore, mirrorY.normalScore);
    normal.mirrorSeparation = normal.normalScore - normal.mirrorScore;
    if (options_.enableMirrorCheck) {
        const bool mirrorBetter = normal.mirrorScore >= normal.normalScore;
        const bool separationFail = normal.mirrorSeparation < options_.minMirrorSeparation;
        const bool ratioFail = normal.normalScore / std::max(kEps, normal.mirrorScore) < options_.minNormalToMirrorRatio;
        normal.mirrorRejected = mirrorBetter || separationFail || ratioFail;
    }
    normal.ok = normal.ok
        && normal.templateCoverage >= options_.minTemplateCoverage
        && normal.normalScore >= options_.minNormalScore
        && !normal.mirrorRejected;
    if (!normal.ok && normal.message == "ok") {
        normal.message = normal.mirrorRejected ? "mirror rejected" : "sequence score below threshold";
    }
    return normal;
}

bool normalizedContourSequenceMatcherSelfTest(QString* errorMessage)
{
    NormalizedContourSequenceOptions options;
    options.enableMirrorCheck = true;
    options.minTemplateCoverage = 0.30;
    options.minNormalScore = 0.30;
    options.minMirrorSeparation = 0.02;
    options.minNormalToMirrorRatio = 1.01;
    NormalizedContourSequenceMatcher matcher(options);

    TemplateModel model;
    model.rectangle2.center = {0.0f, 0.0f};
    model.rectangle2.length1 = 20.0f;
    model.rectangle2.length2 = 10.0f;
    model.rectangle2.angleDeg = 0.0f;
    model.rectangle2.valid = true;
    for (int i = 0; i < 30; ++i) {
        ShapePoint p;
        const float x = -20.0f + static_cast<float>(i) * 40.0f / 29.0f;
        p.p = {x, -10.0f};
        p.n = {0.0f, -1.0f};
        p.t = {1.0f, 0.0f};
        p.cornerness = (i == 0 || i == 29) ? 1.0f : 0.0f;
        p.weight = 1.0f;
        p.contourId = 0;
        p.contourIndex = i;
        p.normalizeDirections();
        model.points.push_back(p);
    }
    for (int i = 1; i < 18; ++i) {
        ShapePoint p;
        p.p = {20.0f, -10.0f + static_cast<float>(i) * 20.0f / 17.0f};
        p.n = {1.0f, 0.0f};
        p.t = {0.0f, 1.0f};
        p.weight = 1.0f;
        p.contourId = 0;
        p.contourIndex = 30 + i;
        p.normalizeDirections();
        model.points.push_back(p);
    }
    model.valid = true;

    const ContourSequence templateSeq = matcher.buildTemplateSequence(model);
    if (!templateSeq.valid || templateSeq.samples.empty()) {
        return fail(errorMessage, QStringLiteral("template sequence invalid"));
    }
    for (size_t i = 1; i < templateSeq.samples.size(); ++i) {
        if (templateSeq.samples[i].s < templateSeq.samples[i - 1].s) {
            return fail(errorMessage, QStringLiteral("template sequence s is not monotonic"));
        }
    }

    std::vector<ShapePoint> observed = model.points;
    Rectangle2f observedRect = model.rectangle2;
    observedRect.center = {80.0f, 40.0f};
    observedRect.angleDeg = 35.0f;
    for (ShapePoint& p : observed) {
        p.p = Geometry::transformPoint(p.p, {observedRect.center.x, observedRect.center.y, observedRect.angleDeg, 1.0, true});
        p.n = Geometry::rotateImagePointCCW(p.n, observedRect.angleDeg);
        p.t = Geometry::rotateImagePointCCW(p.t, observedRect.angleDeg);
        p.normalizeDirections();
    }
    const ContourSequence observedSeq = matcher.buildObservedSequence(observed, observedRect, true);
    const ContourSequenceMatchResult normal = matcher.match(templateSeq, observedSeq);
    if (!normal.ok || normal.normalScore < options.minNormalScore || normal.templateCoverage < options.minTemplateCoverage) {
        return fail(errorMessage, QStringLiteral("normal sequence match failed"));
    }

    std::vector<ShapePoint> occluded = observed;
    occluded.erase(occluded.begin() + static_cast<std::ptrdiff_t>(occluded.size() * 3 / 10),
                   occluded.begin() + static_cast<std::ptrdiff_t>(occluded.size() * 7 / 10));
    const ContourSequence occludedSeq = matcher.buildObservedSequence(occluded, observedRect, false);
    const ContourSequenceMatchResult occludedResult = matcher.match(templateSeq, occludedSeq);
    if (occludedResult.normalScore <= 0.0 || occludedResult.templateCoverage <= 0.20) {
        return fail(errorMessage, QStringLiteral("occluded sequence match failed"));
    }

    std::vector<ShapePoint> mirrored = observed;
    for (ShapePoint& p : mirrored) {
        const cv::Point2f local = Geometry::inverseTransformPoint(p.p, {observedRect.center.x, observedRect.center.y, observedRect.angleDeg, 1.0, true});
        cv::Point2f ml{-local.x, local.y};
        p.p = Geometry::transformPoint(ml, {observedRect.center.x, observedRect.center.y, observedRect.angleDeg, 1.0, true});
        p.n.x = -p.n.x;
        p.t.x = -p.t.x;
        p.normalizeDirections();
    }
    const ContourSequence mirroredSeq = matcher.buildObservedSequence(mirrored, observedRect, true);
    const ContourSequenceMatchResult mirroredResult = matcher.match(templateSeq, mirroredSeq);
    if (!mirroredResult.mirrorRejected && mirroredResult.mirrorScore < mirroredResult.normalScore) {
        return fail(errorMessage, QStringLiteral("mirror sequence was not rejected"));
    }
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

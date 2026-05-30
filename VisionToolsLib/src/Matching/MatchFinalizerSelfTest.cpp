#include "VisionTools/Matching/MatchFinalizer.h"

#include <QString>

#include <cmath>
#include <limits>

namespace VisionTools::Matching::ShapeMatch {
namespace {

bool fail(QString* errorMessage, const QString& message)
{
    if (errorMessage) {
        *errorMessage = message;
    }
    return false;
}

bool near(double a, double b, double eps)
{
    return std::abs(a - b) <= eps;
}

ShapeMatchParams makeParams()
{
    ShapeMatchParams params;
    params.lm.maxRmsError = 5.0;
    params.lm.minInlierRatio = 0.5;
    params.lm.minLmPoints = 5;
    params.normalize();
    return params;
}

Candidate makeCandidate(int id, double x, double y, double angleDeg)
{
    Candidate candidate;
    candidate.id = id;
    candidate.roi0 = {0, 0, 200, 160};
    candidate.rect0 = {static_cast<int>(std::round(x - 10.0)), static_cast<int>(std::round(y - 10.0)), 20, 20};
    candidate.coarseScore = 0.90;
    candidate.responseScore = 0.85;
    candidate.refineScore = 0.90;
    candidate.rmsError = 0.50;
    candidate.inlierRatio = 0.95;
    candidate.orientationConsistency = 0.90;
    candidate.polarityConsistency = 0.80;
    candidate.contourCoverage = 0.75;
    candidate.initPose0 = {x, y, angleDeg, 0.80, true};
    candidate.refinedPose0 = {x, y, angleDeg, 0.90, true};
    candidate.rejected = false;
    return candidate;
}

bool testSingleCandidate(QString* errorMessage)
{
    MatchFinalizer finalizer(makeParams());
    const Candidate candidate = makeCandidate(1, 100.0, 80.0, 15.0);
    const FinalSelectionResult result = finalizer.finalize({candidate});

    if (!result.ok || !result.matchResult.ok) {
        return fail(errorMessage, QStringLiteral("single high quality candidate should produce a match"));
    }
    if (result.acceptedCandidates.size() != 1 || !result.rejectedCandidates.empty()) {
        return fail(errorMessage, QStringLiteral("single candidate accepted/rejected counts are wrong"));
    }
    if (!near(result.matchResult.bestPose0.x, 100.0, 1e-6)
        || !near(result.matchResult.bestPose0.y, 80.0, 1e-6)
        || !near(result.matchResult.bestPose0.angleDeg, 15.0, 1e-6)) {
        return fail(errorMessage, QStringLiteral("best pose does not come from refinedPose0"));
    }
    if (result.acceptedCandidates.front().finalScore <= 0.0
        || !near(result.matchResult.bestPose0.score, result.acceptedCandidates.front().finalScore, 1e-9)) {
        return fail(errorMessage, QStringLiteral("final score was not written to bestPose0"));
    }
    return true;
}

bool testPoseSelection(QString* errorMessage)
{
    MatchFinalizer finalizer(makeParams());
    Candidate candidate = makeCandidate(2, 40.0, 30.0, 5.0);
    candidate.refinedPose0.valid = false;
    {
        const FinalSelectionResult result = finalizer.finalize({candidate});
        if (!result.ok || result.matchResult.ok || result.rejectedCandidates.size() != 1) {
            return fail(errorMessage, QStringLiteral("missing refined pose should be rejected by default"));
        }
        if (!result.rejectedCandidates.front().rejectReason.contains(QStringLiteral("missing valid refined pose"))) {
            return fail(errorMessage, QStringLiteral("missing refined pose reject reason is wrong"));
        }
    }

    FinalSelectionOptions options;
    options.requireRefinedPose = false;
    options.allowInitPoseFallback = true;
    const FinalSelectionResult result = finalizer.finalize({candidate}, options);
    if (!result.ok || !result.matchResult.ok || result.acceptedCandidates.size() != 1) {
        return fail(errorMessage, QStringLiteral("init pose fallback should accept candidate when enabled"));
    }
    if (!near(result.matchResult.bestPose0.x, candidate.initPose0.x, 1e-6)) {
        return fail(errorMessage, QStringLiteral("fallback best pose should come from initPose0"));
    }
    return true;
}

bool testQualityGates(QString* errorMessage)
{
    MatchFinalizer finalizer(makeParams());

    {
        FinalSelectionOptions options;
        options.maxRmsError = 1.0;
        Candidate candidate = makeCandidate(3, 10.0, 10.0, 0.0);
        candidate.rmsError = 3.0;
        const FinalSelectionResult result = finalizer.finalize({candidate}, options);
        if (result.matchResult.ok || result.rejectedCandidates.empty()
            || !result.rejectedCandidates.front().rejectReason.contains(QStringLiteral("rms error too high"))) {
            return fail(errorMessage, QStringLiteral("rms gate did not reject candidate"));
        }
    }
    {
        FinalSelectionOptions options;
        options.minInlierRatio = 0.8;
        Candidate candidate = makeCandidate(4, 10.0, 10.0, 0.0);
        candidate.inlierRatio = 0.4;
        const FinalSelectionResult result = finalizer.finalize({candidate}, options);
        if (result.matchResult.ok || result.rejectedCandidates.empty()
            || !result.rejectedCandidates.front().rejectReason.contains(QStringLiteral("inlier ratio too low"))) {
            return fail(errorMessage, QStringLiteral("inlier gate did not reject candidate"));
        }
    }
    {
        FinalSelectionOptions options;
        options.minResponseScore = 0.5;
        Candidate candidate = makeCandidate(5, 10.0, 10.0, 0.0);
        candidate.responseScore = 0.2;
        const FinalSelectionResult result = finalizer.finalize({candidate}, options);
        if (result.matchResult.ok || result.rejectedCandidates.empty()
            || !result.rejectedCandidates.front().rejectReason.contains(QStringLiteral("response score below threshold"))) {
            return fail(errorMessage, QStringLiteral("response score gate did not reject candidate"));
        }
    }
    {
        FinalSelectionOptions options;
        options.minFinalScore = 0.95;
        Candidate candidate = makeCandidate(6, 10.0, 10.0, 0.0);
        candidate.coarseScore = 0.55;
        candidate.responseScore = 0.55;
        candidate.refineScore = 0.55;
        candidate.inlierRatio = 0.55;
        const FinalSelectionResult result = finalizer.finalize({candidate}, options);
        if (result.matchResult.ok || result.rejectedCandidates.empty()
            || !result.rejectedCandidates.front().rejectReason.contains(QStringLiteral("final score below threshold"))) {
            return fail(errorMessage, QStringLiteral("final score gate did not reject candidate"));
        }
    }

    return true;
}

bool testSorting(QString* errorMessage)
{
    MatchFinalizer finalizer(makeParams());
    FinalSelectionOptions options;
    options.enableNms = false;
    options.maxResults = 3;

    Candidate a = makeCandidate(10, 10.0, 10.0, 0.0);
    Candidate b = makeCandidate(11, 40.0, 10.0, 0.0);
    Candidate c = makeCandidate(12, 70.0, 10.0, 0.0);
    a.responseScore = 0.70;
    a.refineScore = 0.70;
    b.responseScore = 0.95;
    b.refineScore = 0.95;
    c.responseScore = 0.95;
    c.refineScore = 0.95;
    c.rmsError = 2.0;

    const FinalSelectionResult result = finalizer.finalize({a, c, b}, options);
    if (!result.matchResult.ok || result.acceptedCandidates.size() != 3) {
        return fail(errorMessage, QStringLiteral("sorting test candidates were not all accepted"));
    }
    if (result.acceptedCandidates[0].id != 11 || result.acceptedCandidates[1].id != 12 || result.acceptedCandidates[2].id != 10) {
        return fail(errorMessage, QStringLiteral("candidate sorting is not deterministic or not score ordered"));
    }
    return true;
}

bool testNms(QString* errorMessage)
{
    MatchFinalizer finalizer(makeParams());

    {
        FinalSelectionOptions options;
        options.maxResults = 2;
        options.nmsCenterDistancePx = 5.0;
        options.nmsAngleThresholdDeg = 5.0;

        Candidate high = makeCandidate(20, 50.0, 50.0, 10.0);
        Candidate low = makeCandidate(21, 52.0, 51.0, 12.0);
        low.responseScore = 0.70;
        low.refineScore = 0.70;

        const FinalSelectionResult result = finalizer.finalize({low, high}, options);
        if (result.acceptedCandidates.size() != 1 || result.acceptedCandidates.front().id != 20) {
            return fail(errorMessage, QStringLiteral("NMS did not keep the highest ranked duplicate"));
        }
        if (result.suppressedCandidates.empty()
            || !result.suppressedCandidates.front().rejectReason.contains(QStringLiteral("duplicate of candidate 20"))) {
            return fail(errorMessage, QStringLiteral("NMS duplicate suppress reason is wrong"));
        }
    }
    {
        FinalSelectionOptions options;
        options.maxResults = 2;
        options.nmsCenterDistancePx = 5.0;
        options.nmsAngleThresholdDeg = 5.0;

        Candidate a = makeCandidate(22, 50.0, 50.0, 10.0);
        Candidate b = makeCandidate(23, 51.0, 50.0, 40.0);
        const FinalSelectionResult result = finalizer.finalize({a, b}, options);
        if (result.acceptedCandidates.size() != 2) {
            return fail(errorMessage, QStringLiteral("near center but different angle should not be duplicate"));
        }
    }
    {
        FinalSelectionOptions options;
        options.maxResults = 2;
        options.nmsCenterDistancePx = 5.0;
        options.nmsAngleThresholdDeg = 5.0;

        Candidate a = makeCandidate(24, 50.0, 50.0, 359.0);
        Candidate b = makeCandidate(25, 51.0, 50.0, 1.0);
        const FinalSelectionResult result = finalizer.finalize({a, b}, options);
        if (result.acceptedCandidates.size() != 1 || result.suppressedCandidates.empty()) {
            return fail(errorMessage, QStringLiteral("angle wrap-around NMS failed"));
        }
    }
    {
        FinalSelectionOptions options;
        options.maxResults = 2;
        options.nmsCenterDistancePx = 5.0;
        options.nmsAngleThresholdDeg = 5.0;
        options.rotationalSymmetryOrder = 2;

        Candidate a = makeCandidate(26, 50.0, 50.0, 10.0);
        Candidate b = makeCandidate(27, 51.0, 50.0, 190.0);
        const FinalSelectionResult result = finalizer.finalize({a, b}, options);
        if (result.acceptedCandidates.size() != 1 || result.suppressedCandidates.empty()) {
            return fail(errorMessage, QStringLiteral("rotational symmetry NMS failed"));
        }
    }

    return true;
}

bool testMaxResults(QString* errorMessage)
{
    MatchFinalizer finalizer(makeParams());
    FinalSelectionOptions options;
    options.enableNms = false;
    options.maxResults = 2;

    std::vector<Candidate> candidates;
    for (int i = 0; i < 5; ++i) {
        Candidate c = makeCandidate(30 + i, 20.0 + 20.0 * i, 30.0, 0.0);
        c.responseScore = 0.90 - 0.02 * i;
        candidates.push_back(c);
    }

    const FinalSelectionResult result = finalizer.finalize(candidates, options);
    if (result.acceptedCandidates.size() != 2 || result.suppressedCandidates.size() != 3) {
        return fail(errorMessage, QStringLiteral("maxResults did not split accepted/suppressed candidates"));
    }
    if (!result.suppressedCandidates.front().rejectReason.contains(QStringLiteral("exceed maxResults"))) {
        return fail(errorMessage, QStringLiteral("maxResults suppress reason is wrong"));
    }
    return true;
}

bool testEmptyInvalidAndNaN(QString* errorMessage)
{
    MatchFinalizer finalizer(makeParams());

    {
        const FinalSelectionResult result = finalizer.finalize({});
        if (!result.ok || result.matchResult.ok || result.message != "no candidates") {
            return fail(errorMessage, QStringLiteral("empty input handling is wrong"));
        }
    }
    {
        FinalSelectionOptions options;
        options.maxResults = 0;
        const FinalSelectionResult result = finalizer.finalize({makeCandidate(40, 10.0, 10.0, 0.0)}, options);
        if (result.ok || result.matchResult.ok || result.validation.ok) {
            return fail(errorMessage, QStringLiteral("invalid options should fail finalizer"));
        }
    }
    {
        Candidate candidate = makeCandidate(41, 10.0, 10.0, 0.0);
        candidate.responseScore = std::numeric_limits<double>::quiet_NaN();
        const FinalSelectionResult result = finalizer.finalize({candidate});
        if (!result.ok || result.matchResult.ok || result.rejectedCandidates.empty()
            || !result.rejectedCandidates.front().rejectReason.contains(QStringLiteral("invalid metric"))) {
            return fail(errorMessage, QStringLiteral("NaN metric should reject candidate without crashing"));
        }
    }
    {
        PoseRefineResult refineResult;
        refineResult.ok = true;
        refineResult.refinedCandidates.push_back(makeCandidate(42, 10.0, 10.0, 0.0));
        refineResult.rejectedCandidates.push_back(makeCandidate(43, 30.0, 10.0, 0.0));
        refineResult.rejectedCandidates.front().rejected = true;
        const FinalSelectionResult result = finalizer.finalizeFromPoseRefineResult(refineResult);
        if (!result.matchResult.ok || result.acceptedCandidates.size() != 1 || result.acceptedCandidates.front().id != 42) {
            return fail(errorMessage, QStringLiteral("finalizeFromPoseRefineResult did not use refined candidates only"));
        }
    }

    return true;
}

} // namespace

bool matchFinalizerPhase8SelfTest(QString* errorMessage)
{
    if (!testSingleCandidate(errorMessage)) {
        return false;
    }
    if (!testPoseSelection(errorMessage)) {
        return false;
    }
    if (!testQualityGates(errorMessage)) {
        return false;
    }
    if (!testSorting(errorMessage)) {
        return false;
    }
    if (!testNms(errorMessage)) {
        return false;
    }
    if (!testMaxResults(errorMessage)) {
        return false;
    }
    if (!testEmptyInvalidAndNaN(errorMessage)) {
        return false;
    }
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

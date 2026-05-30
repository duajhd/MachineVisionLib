#pragma once

#include "VisionTools/Matching/PoseRefiner.h"
#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/VisionTools_global.h"

#include <string>
#include <vector>

#include <QString>

namespace VisionTools::Matching::ShapeMatch {

struct VISIONTOOLS_API FinalScoreWeights
{
    double coarse = 0.15;
    double response = 0.30;
    double refine = 0.25;
    double inlier = 0.15;
    double rms = 0.10;
    double orientation = 0.05;
    double polarity = 0.0;
    double contourCoverage = 0.0;
};

struct VISIONTOOLS_API FinalSelectionOptions
{
    bool requireRefinedPose = true;
    bool allowInitPoseFallback = false;
    int maxResults = 1;

    bool keepRejectedCandidates = true;
    bool keepSuppressedCandidates = true;

    double minFinalScore = 0.05;
    double minCoarseScore = 0.0;
    double minResponseScore = 0.0;
    double minRefineScore = 0.0;

    double maxRmsError = 0.0;
    double minInlierRatio = -1.0;
    double minOrientationConsistency = 0.0;
    double minPolarityConsistency = 0.0;
    double minContourCoverage = 0.0;

    bool enableNms = true;
    double nmsCenterDistancePx = 5.0;
    double nmsAngleThresholdDeg = 5.0;
    int rotationalSymmetryOrder = 1;
    bool nmsIgnoreAngle = false;

    double rmsScoreScale = 0.0;
    double scoreEpsilon = 1e-6;

    FinalScoreWeights weights;
    bool enableDebug = true;
};

struct VISIONTOOLS_API CandidateDecisionMetrics
{
    int candidateId = -1;

    bool hasPose = false;
    Pose2D selectedPose0;

    double coarseScore = 0.0;
    double responseScore = 0.0;
    double refineScore = 0.0;

    double rmsError = 0.0;
    double rmsScore = 0.0;

    double inlierRatio = 0.0;
    double orientationConsistency = 0.0;
    double polarityConsistency = 0.0;
    double contourCoverage = 0.0;

    double finalScore = 0.0;

    bool passedQualityGate = false;
    bool suppressedByNms = false;

    int duplicateOfCandidateId = -1;

    std::string rejectReason;
    std::string suppressReason;
};

struct VISIONTOOLS_API FinalSelectionDebugData
{
    std::vector<Candidate> inputCandidates;
    std::vector<Candidate> qualityPassedCandidates;
    std::vector<Candidate> acceptedCandidates;
    std::vector<Candidate> rejectedCandidates;
    std::vector<Candidate> suppressedCandidates;

    std::vector<CandidateDecisionMetrics> metrics;

    void clear();
};

struct VISIONTOOLS_API FinalSelectionResult
{
    bool ok = false;
    std::string message;

    MatchResult matchResult;

    std::vector<Candidate> acceptedCandidates;
    std::vector<Candidate> rejectedCandidates;
    std::vector<Candidate> suppressedCandidates;

    std::vector<CandidateDecisionMetrics> metrics;

    ValidationResult validation;
    FinalSelectionDebugData debug;

    double elapsedMs = 0.0;
};

class VISIONTOOLS_API MatchFinalizer
{
public:
    MatchFinalizer();
    explicit MatchFinalizer(const ShapeMatchParams& params);

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    FinalSelectionResult finalize(
        const std::vector<Candidate>& refinedCandidates,
        const FinalSelectionOptions& options = FinalSelectionOptions{}) const;

    FinalSelectionResult finalizeFromPoseRefineResult(
        const PoseRefineResult& refineResult,
        const FinalSelectionOptions& options = FinalSelectionOptions{}) const;

private:
    ShapeMatchParams params_;
};

VISIONTOOLS_API bool matchFinalizerPhase8SelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

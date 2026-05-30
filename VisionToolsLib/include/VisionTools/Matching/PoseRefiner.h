#pragma once

#include "VisionTools/Matching/ResponseMatcher.h"
#include "VisionTools/Matching/RoiEdgeExtractor.h"
#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

enum class PoseRefineBackend
{
    Auto,
    Ceres,
    ManualLm
};

enum class PoseResidualType
{
    DistanceField,
    PointToLine,
    Hybrid
};

struct VISIONTOOLS_API PoseRefineOptions
{
    PoseRefineBackend backend = PoseRefineBackend::Auto;
    PoseResidualType residualType = PoseResidualType::PointToLine;
    bool useOrientationWeight = true;
    bool useOrientationResidual = false;
    bool usePolarityWeight = false;
    bool useHuberLoss = true;
    bool keepRejectedCandidates = true;
    int maxTemplatePoints = 0;
    int roiBorderMargin = 1;
    double inlierDistanceThreshold = 3.0;
    double maxPoseShiftFromInit = 20.0;
    double maxAngleShiftFromInitDeg = 10.0;
    bool ceresVerbose = false;
    double maxSolverTimeInSeconds = 0.0;
    bool fallbackToManualLmOnCeresFailure = true;
    bool enableDebug = true;
};

struct VISIONTOOLS_API PoseRefineMetrics
{
    double initialCost = 0.0;
    double finalCost = 0.0;
    double initialRms = 0.0;
    double finalRms = 0.0;
    int initialInlierCount = 0;
    int finalInlierCount = 0;
    double initialInlierRatio = 0.0;
    double finalInlierRatio = 0.0;
    double orientationConsistency = 0.0;
    double polarityConsistency = 0.0;
    int usedTemplatePointCount = 0;
    int validProjectionCount = 0;
    int iterationCount = 0;
    bool converged = false;
    std::string solverType;
    std::string solverBriefReport;
};

struct VISIONTOOLS_API PoseRefineCandidateData
{
    int candidateId = -1;
    cv::Rect roi0;
    bool ok = false;
    std::string message;
    Pose2D initPose0;
    Pose2D initPoseLocal;
    Pose2D refinedPose0;
    Pose2D refinedPoseLocal;
    PoseRefineMetrics metrics;
    std::vector<cv::Point2f> projectedTemplatePointsLocal;
    std::vector<unsigned char> projectedInliers;

    void clear();
};

struct VISIONTOOLS_API PoseRefineDebugData
{
    std::vector<Candidate> inputCandidates;
    std::vector<Candidate> refinedCandidates;
    std::vector<Candidate> rejectedCandidates;
    std::vector<PoseRefineCandidateData> refineData;

    void clear();
};

struct VISIONTOOLS_API PoseRefineResult
{
    bool ok = false;
    std::string message;
    std::vector<Candidate> refinedCandidates;
    std::vector<Candidate> rejectedCandidates;
    std::vector<PoseRefineCandidateData> refineData;
    ValidationResult validation;
    PoseRefineDebugData debug;
    double elapsedMs = 0.0;
};

class VISIONTOOLS_API PoseRefiner
{
public:
    PoseRefiner();
    explicit PoseRefiner(const ShapeMatchParams& params);

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    PoseRefineResult refine(
        const TemplateModel& templateModel,
        const std::vector<Candidate>& candidatesWithInitPose,
        const std::vector<RoiEdgeData>& roiEdges,
        const PoseRefineOptions& options = PoseRefineOptions()) const;

    PoseRefineResult refineFromResponseResult(
        const TemplateModel& templateModel,
        const ResponseSearchResult& responseResult,
        const std::vector<RoiEdgeData>& roiEdges,
        const PoseRefineOptions& options = PoseRefineOptions()) const;

    PoseRefineResult refineFromRoiEdgeAndResponseResult(
        const TemplateModel& templateModel,
        const RoiEdgeExtractionResult& roiEdgeResult,
        const ResponseSearchResult& responseResult,
        const PoseRefineOptions& options = PoseRefineOptions()) const;

private:
    ShapeMatchParams params_;
};

VISIONTOOLS_API bool poseRefinerPhase7SelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

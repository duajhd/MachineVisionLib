#pragma once

#include "VisionTools/Matching/CandidateGenerationTypes.h"
#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/Matching/TemplateBuilder.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

struct VISIONTOOLS_API EdgeIntersectionPoseOptions
{
    bool enabled = true;
    double minIntersectionRatio = 0.50;
    double angleStartDeg = 0.0;
    double angleEndDeg = 360.0;
    double angleStepDeg = 1.0;
    int positionStep = 1;
    bool useTemplatePointWeights = false;
    int maxTemplatePoints = 1500;
    int edgeToleranceRadius = 1;
    int searchPaddingL2 = 2;
    int minOverlapPointCount = 10;
    bool allowMultipleTargetsPerComponent = true;
    int maxPosesPerComponent = 4;
    int topPeaksPerAngle = 20;
    int maxPeakCandidatesPerComponent = 500;
    int localMaxWindowSize = 3;
    double nmsCenterDistanceL2 = 0.0;
    double nmsAngleThresholdDeg = 8.0;
    int rotationalSymmetryOrder = 1;
    bool nmsIgnoreAngle = false;
    bool useSupportOverlapNms = true;
    double nmsSupportOverlapThreshold = 0.60;
    bool useObbIoUNms = false;
    double nmsObbIoUThreshold = 0.50;
    bool rejectIfBelowThreshold = true;
    bool writeToInitPose0 = true;
    bool requestRebuildRoiFromPose = true;
    bool keepBestIntersectionMap = false;
    bool keepAcceptedSupportPixels = false;
    bool enableDebug = true;

    void normalize();
    bool isValid() const;
};

struct VISIONTOOLS_API EdgeIntersectionPeak
{
    int sourceCandidateId = -1;
    int labelId = -1;
    cv::Point2f centerL2;
    cv::Point2f centerInSearchCrop;
    double angleDeg = 0.0;
    double intersectionRatio = 0.0;
    double overlapWeight = 0.0;
    double totalTemplateWeight = 0.0;
    int overlapPointCount = 0;
    cv::Rect searchRectL2;
    std::vector<cv::Point> supportPixelsL2;
    Rectangle2f projectedTemplateRect2L2;
    QString suppressReason;
    bool valid = false;
};

struct VISIONTOOLS_API EdgeIntersectionPose
{
    bool valid = false;
    int sourceCandidateId = -1;
    int labelId = -1;
    cv::Point2f centerL2;
    Pose2D pose0;
    double angleDeg = 0.0;
    double intersectionRatio = 0.0;
    double overlapWeight = 0.0;
    double totalTemplateWeight = 0.0;
    int overlapPointCount = 0;
    cv::Rect searchRectL2;
    std::vector<cv::Point> supportPixelsL2;
};

struct VISIONTOOLS_API EdgeIntersectionCandidateData
{
    int candidateId = -1;
    int labelId = -1;
    bool ok = false;
    std::string message;
    std::vector<EdgeIntersectionPeak> peakCandidates;
    std::vector<EdgeIntersectionPeak> acceptedPeaks;
    std::vector<EdgeIntersectionPeak> suppressedPeaks;
    std::vector<EdgeIntersectionPose> poses;
    cv::Mat bestIntersectionMap;
};

struct VISIONTOOLS_API EdgeIntersectionPoseResult
{
    bool ok = false;
    std::string message;
    std::vector<Candidate> candidatesWithIntersectionPose;
    std::vector<Candidate> rejectedCandidates;
    std::vector<EdgeIntersectionCandidateData> data;
    ValidationResult validation;
    double elapsedMs = 0.0;
};

VISIONTOOLS_API double symmetryAwareAngleDiffDeg(double a, double b, int symmetryOrder);

class VISIONTOOLS_API EdgeIntersectionPoseEstimator
{
public:
    EdgeIntersectionPoseEstimator();
    explicit EdgeIntersectionPoseEstimator(const ShapeMatchParams& params);

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    EdgeIntersectionPoseResult estimate(
        const TemplateModel& templateModel,
        const CandidateGenerationResult& generationResult,
        const std::vector<Candidate>& candidates,
        const PyramidInfo& geometry,
        const EdgeIntersectionPoseOptions& options = EdgeIntersectionPoseOptions()) const;

private:
    ShapeMatchParams params_;
};

VISIONTOOLS_API bool edgeIntersectionPoseEstimatorSelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

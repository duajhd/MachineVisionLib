#pragma once

#include "VisionTools/Matching/ContourCoarseMatcher.h"
#include "VisionTools/Matching/TemplateBuilder.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

struct VISIONTOOLS_API FullResContourVoteOptions
{
    enum class MirrorMode
    {
        MirrorX,
        MirrorY,
        Both
    };

    bool enabled = true;
    double gaussianSigma = 0.8;
    double cannyLow = 10.0;
    double cannyHigh = 30.0;
    bool useSobelGradient = true;
    double gradientMagnitudeThreshold = 15.0;

    int retrievalMode = cv::RETR_LIST;
    int approximationMode = cv::CHAIN_APPROX_NONE;
    int minContourPointCount = 8;
    double minContourArcLength = 10.0;

    double minAreaRatio = 0.80;
    bool enableSideLengthFilter = true;
    double minLongSideRatio = 0.60;
    double minShortSideRatio = 0.60;
    double oversizedAreaRatio = 4.0;
    double oversizedLongSideRatio = 2.5;
    int maxContoursAfterRectFilter = 256;

    int maxSampledPointsPerContour = 160;
    int minSampledPointsPerContour = 8;
    double minSpacingPx = 2.0;
    double maxSpacingPxForLowInfo = 10.0;
    double midSpacingPx = 5.0;
    double gradientWeight = 0.25;
    double curvatureWeight = 0.30;
    double cornernessWeight = 0.25;
    double contrastWeight = 0.10;
    double reliabilityWeight = 0.10;
    double highInformationThreshold = 0.70;
    double midInformationThreshold = 0.40;
    bool useArcLengthBuckets = true;
    int arcLengthBucketCount = 32;
    bool sparsifyStraightSegments = true;
    double straightCurvatureThreshold = 0.10;
    double straightSegmentSpacingMultiplier = 2.0;

    int maxTemplateFeatures = 384;
    int orientationBinCount = 36;
    double orientationBinSizeDeg = 10.0;
    bool useDirectedOrientation = true;
    bool useAbsDot = false;
    double normalConsistencyMin = 0.35;
    bool useTangentConsistency = false;
    double tangentConsistencyMin = 0.35;
    double xyBinSizePx = 4.0;
    double angleBinSizeDeg = 5.0;
    int maxAccumulatorPeaksPerContour = 100;
    int maxPoseHypothesesPerContour = 10;
    bool restrictVoteAnglesByContourRect = true;
    double voteAngleAreaRatioMin = 0.90;
    double voteAngleAreaRatioMax = 1.10;
    double voteAngleSearchWindowDeg = 15.0;
    bool includePerpendicularVoteAngles = false;
    int maxOutputPoses = 64;
    double supportDistanceTolerancePx = 4.0;
    double supportNormalConsistencyMin = 0.35;
    int minVoteCount = 6;
    int minSupportedTemplateFeatureCount = 8;
    double minTemplateSupportRatio = 0.15;

    bool enableDirectionalDistanceScoring = true;
    int directionDistanceBinCount = 18;
    int directionBinTolerance = 1;
    double directionScoreMaxDistancePx = 5.0;
    double directionScoreSigma = 2.5;
    int maxHypothesesForDistanceScoring = 50;
    int scoringCropPaddingPx = 16;
    double minDirectionDistanceScore = 0.35;
    int directDistanceSearchStepPx = 4;
    int directDistanceTopKPerContour = 10;
    double minDirectDistanceSearchScore = 0.35;
    double directDistanceSearchWindowLongSideFactor = 0.25;
    int directDistanceSearchWindowMinRadiusPx = 24;
    int directDistanceSearchWindowPaddingPx = 8;
    double directDistanceSupportScoreWeight = 0.35;
    double directDistanceContourNmsCenterPx = 8.0;
    double directDistanceContourNmsAngleDeg = 10.0;

    bool enableMirrorRejection = true;
    MirrorMode mirrorMode = MirrorMode::Both;
    bool rejectIfMirrorBetter = true;
    double minMirrorSeparation = 0.10;
    double minNormalToMirrorRatio = 1.15;

    double nmsCenterDistancePx = 0.0;
    double nmsCenterShortSideFactor = 0.35;
    double nmsAngleThresholdDeg = 8.0;
    bool useSupportOverlapNms = true;
    double supportOverlapThreshold = 0.60;

    bool keepEdgeDebug = true;
    bool keepContourDebug = true;
    bool keepSampledPointDebug = true;
    bool keepVoteDebug = true;
    bool keepDistanceScoreDebug = true;
    bool enableDebug = true;

    ValidationResult validate(const std::string& prefix = "fullResContourVote") const;
};

struct VISIONTOOLS_API ObservedContourPoint
{
    int contourId = -1;
    int index = -1;
    cv::Point2f p0;
    cv::Point2f normal;
    cv::Point2f tangent;
    float gradMag = 0.0f;
    float curvature = 0.0f;
    float cornerness = 0.0f;
    float contrast = 0.0f;
    float informationScore = 0.0f;
    float weight = 1.0f;
    double arcLength = 0.0;
    bool valid = false;
};

struct VISIONTOOLS_API FullResContourVotePose
{
    Pose2D pose0;
    double voteScore = 0.0;
    double distanceScore = 0.0;
    double finalScore = 0.0;
    int voteCount = 0;
    int supportedTemplateFeatureCount = 0;
    int supportingObservedPointCount = 0;
    double templateSupportRatio = 0.0;
    double normalScore = 0.0;
    double mirrorScore = 0.0;
    bool mirrorRejected = false;
    int contourId = -1;
    std::vector<int> supportTemplateFeatureIds;
    bool valid = false;
    std::string rejectReason;
};

struct VISIONTOOLS_API FullResContourVoteDebugData
{
    cv::Mat gradMag0;
    std::vector<std::vector<ObservedContourPoint>> sampledPoints;
    std::vector<FullResContourVotePose> accumulatorPeakPoses;
    std::vector<FullResContourVotePose> supportPassedHypotheses;
    std::vector<FullResContourVotePose> distanceScoredHypotheses;
    std::vector<FullResContourVotePose> rawHypotheses;
    std::vector<FullResContourVotePose> nmsSuppressedPoses;
};

struct VISIONTOOLS_API FullResContourVoteProfile
{
    double preprocessMs = 0.0;
    double templateModelMs = 0.0;
    double findContoursAndRectFilterMs = 0.0;
    double samplingMs = 0.0;
    double votingMs = 0.0;
    double supportRefinementMs = 0.0;
    double distanceScoringMs = 0.0;
    double mirrorRejectionMs = 0.0;
    double nmsMs = 0.0;

    int rawContourCount = 0;
    int acceptedContourCount = 0;
    int sampledPointCount = 0;
    int templateFeatureCount = 0;
    int rawHypothesisCount = 0;
    int distanceScoredHypothesisCount = 0;
    int acceptedPoseCount = 0;
    int rejectedPoseCount = 0;
    double elapsedMs = 0.0;
};

struct VISIONTOOLS_API FullResContourVoteResult
{
    bool ok = false;
    std::string message;
    cv::Mat gray0;
    cv::Mat edgeBinary0;
    std::vector<ContourRectangle> contourRectangles;
    std::vector<FullResContourVotePose> poses;
    std::vector<FullResContourVotePose> rejectedPoses;
    FullResContourVoteDebugData debug;
    FullResContourVoteProfile profile;
    double elapsedMs = 0.0;
};

VISIONTOOLS_API TemplateVoteModel buildTemplateVoteModel(
    const TemplateModel& model,
    const FullResContourVoteOptions& options = FullResContourVoteOptions{});

class VISIONTOOLS_API FullResContourRTableVoter
{
public:
    FullResContourRTableVoter();
    explicit FullResContourRTableVoter(const ShapeMatchParams& params);

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    FullResContourVoteResult match(const TemplateModel& templateModel,
                                   const cv::Mat& image0,
                                   const FullResContourVoteOptions& options = FullResContourVoteOptions{}) const;

private:
    ShapeMatchParams params_;
};

VISIONTOOLS_API bool fullResContourRTableVoterSelfTest(QString* errorMessage = nullptr);
VISIONTOOLS_API bool fullResContourRTableVoterBenchmark(QString* report = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

#pragma once

#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/Matching/TemplateBuilder.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

struct VISIONTOOLS_API LayeredRTableVoteOptions
{
    bool enabled = true;

    double angleStepDeg = 5.0;
    int angleLayerCount = 72;

    int orientationBinCount = 36;
    double orientationBinSizeDeg = 10.0;

    enum class OrientationMode
    {
        Directed,
        Undirected
    };

    OrientationMode orientationMode = OrientationMode::Directed;
    bool useAbsDot = false;

    int orientationBinTolerance = 1;
    bool useSoftBinResponse = true;
    double sameBinResponse = 1.0;
    double neighborBinResponse = 0.5;
    double secondNeighborBinResponse = 0.2;
    std::vector<int> enabledAngleLayerIndices;

    double gaussianSigma = 0.8;
    double cannyLow = 10.0;
    double cannyHigh = 30.0;
    double gradientMagnitudeThreshold = 15.0;
    bool useSampledContourPointsForObservedMaps = true;

    int maxTemplateFeatures = 384;
    int maxObservedPointsPerContour = 160;

    bool useInformationScore = true;
    double highInformationThreshold = 0.70;
    double midInformationThreshold = 0.40;

    double minObservedPointSpacingPx = 2.0;
    double lowInfoSpacingPx = 10.0;
    double midInfoSpacingPx = 5.0;
    double highInfoSpacingPx = 2.0;

    int minPointsPerContour = 8;
    int arcBucketsPerContour = 32;

    double xyBinSizePx = 1.0;
    int accumulatorType = 0;

    int searchPaddingPx = 4;
    int maxSearchRoiAreaWarning = 500000;

    enum class VoteBackend
    {
        ScatterScalarDebug,
        ForwardScatterSparse
    };

    VoteBackend voteBackend = VoteBackend::ForwardScatterSparse;
    double minVoteScore = 0.20;
    int maxPeaksPerAngle = 20;
    int maxPeaksPerContour = 10;
    int maxOutputPoses = 64;
    int localMaxWindowSize = 3;

    bool enableSupportRefinement = true;
    double supportCenterTolerancePx = 4.0;
    double supportAngleToleranceDeg = 5.0;
    double minTemplateSupportRatio = 0.15;
    int minVoteCount = 6;

    bool enableMirrorRejection = true;

    enum class MirrorMode
    {
        MirrorX,
        MirrorY,
        Both
    };

    MirrorMode mirrorMode = MirrorMode::Both;
    bool rejectIfMirrorBetter = true;
    double minMirrorSeparation = 0.10;
    double minNormalToMirrorRatio = 1.15;

    double nmsCenterDistancePx = 0.0;
    double nmsCenterShortSideFactor = 0.35;
    double nmsAngleThresholdDeg = 8.0;
    bool useSupportOverlapNms = true;
    double supportOverlapThreshold = 0.60;

    bool keepObservedBinMapsDebug = true;
    bool keepAccumulatorDebug = true;
    bool keepRTableDebug = true;
    bool enableDebug = true;

    ValidationResult validate(const std::string& prefix = "layeredRTableVote") const;
};

struct VISIONTOOLS_API RTableObservedPoint
{
    cv::Point2f p0;
    cv::Point2f normal;
    cv::Point2f tangent;
    int orientationBin = -1;
    float response = 1.0f;
    float informationScore = 0.0f;
    int id = -1;
    int contourId = -1;
    bool valid = false;
};

struct VISIONTOOLS_API ObservedBinMaps
{
    cv::Rect searchRoi;
    std::vector<cv::Mat> maps;
    std::vector<RTableObservedPoint> sampledPoints;
    bool valid = false;

    void clear();
};

struct VISIONTOOLS_API VoteAccumulatorResult
{
    int angleLayerIndex = -1;
    double angleDeg = 0.0;
    cv::Mat accumulator;
    std::vector<cv::Point> touchedCells;
    double maxScore = 0.0;
    bool valid = false;
};

struct VISIONTOOLS_API LayeredRTableVotePeak
{
    cv::Point2f center0;
    cv::Point2f centerLocal;
    double angleDeg = 0.0;
    double score = 0.0;
    int angleLayerIndex = -1;
    int voteCount = 0;
    double supportRatio = 0.0;
    double normalScore = 0.0;
    double mirrorScore = 0.0;
    bool mirrorRejected = false;
    std::string rejectReason;
    bool valid = false;
};

struct VISIONTOOLS_API LayeredRTableVoteDebugData
{
    std::vector<int> rtableBinOccupancy;
    std::vector<RTableObservedPoint> observedSampledPoints;
    std::vector<cv::Mat> observedBinMaps;
    std::vector<VoteAccumulatorResult> accumulatorPeaks;
    std::vector<LayeredRTableVotePeak> rawPeaks;
    std::vector<LayeredRTableVotePeak> supportPassedPeaks;
    std::vector<LayeredRTableVotePeak> acceptedPeaks;
};

struct VISIONTOOLS_API LayeredRTableVoteResult
{
    bool ok = false;
    std::string message;
    std::vector<LayeredRTableVotePeak> peaks;
    std::vector<Candidate> candidates;
    ValidationResult validation;
    LayeredRTableVoteDebugData debug;
};

VISIONTOOLS_API int quantizeRTableOrientationBin(const cv::Point2f& normal,
                                                 const LayeredRTableVoteOptions& options);

VISIONTOOLS_API LayeredRTableTemplateCache buildLayeredRTableTemplateCache(
    const TemplateModel& model,
    const LayeredRTableVoteOptions& options = LayeredRTableVoteOptions());

VISIONTOOLS_API ObservedBinMaps buildObservedBinMapsFromPoints(
    const cv::Rect& searchRoi,
    const std::vector<RTableObservedPoint>& points,
    const LayeredRTableVoteOptions& options);

VISIONTOOLS_API VoteAccumulatorResult accumulateOneAngleLayerForwardScatterSparse(
    const ObservedBinMaps& observed,
    const RTableAngleLayer& layer,
    const LayeredRTableVoteOptions& options);

VISIONTOOLS_API VoteAccumulatorResult accumulateOneAngleLayerScatterDebug(
    const ObservedBinMaps& observed,
    const RTableAngleLayer& layer,
    const LayeredRTableVoteOptions& options);

class VISIONTOOLS_API LayeredRTableVoteMatcher
{
public:
    LayeredRTableVoteResult vote(const TemplateModel& model,
                                 const ObservedBinMaps& observed,
                                 const LayeredRTableVoteOptions& options = LayeredRTableVoteOptions()) const;
};

VISIONTOOLS_API bool layeredRTableVoteMatcherSelfTest(QString* errorMessage = nullptr);
VISIONTOOLS_API bool layeredRTableVoteMatcherBenchmark(QString* report = nullptr);

} // namespace VisionTools::Matching::ShapeMatch


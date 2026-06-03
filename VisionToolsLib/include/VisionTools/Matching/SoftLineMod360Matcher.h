#pragma once

#include "VisionTools/Matching/ImagePreprocessor.h"
#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/Matching/TemplateBuilder.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

struct VISIONTOOLS_API SoftLineMod360Options
{
    enum class OrientationMode
    {
        Directed,
        Undirected
    };

    enum class MirrorMode
    {
        MirrorX,
        MirrorY,
        Both
    };

    bool enabled = true;
    int templateAngleCount = 360;
    double templateAngleStepDeg = 1.0;
    int orientationBinCount = 18;
    double orientationBinSizeDeg = 20.0;
    OrientationMode orientationMode = OrientationMode::Directed;
    bool useAbsDot = false;
    bool enableSoftBinResponse = true;
    int orientationBinTolerance = 1;
    double sameBinResponse = 1.0;
    double neighborBinResponse = 0.50;
    double secondNeighborBinResponse = 0.20;
    bool useCosineBinSimilarity = true;
    double orientationSigmaDeg = 20.0;
    bool requireEdgeBinary = true;
    double gradientMagnitudeThreshold = 20.0;
    double cannyLow = 10.0;
    double cannyHigh = 30.0;
    double gaussianSigma = 0.8;
    int spatialSpreadRadius = 2;
    int maxTemplateFeatures = 256;
    bool useInformationScore = true;
    double highInformationThreshold = 0.70;
    double midInformationThreshold = 0.40;
    int minFeaturesPerContour = 3;
    int arcBucketsPerContour = 8;
    bool enforceContourCoverage = true;
    bool useFeatureWeights = true;
    double minFeatureWeight = 0.20;
    double maxFeatureWeight = 1.00;
    int searchPaddingL2 = 4;
    bool ensureTemplateFitsSearchRoi = true;
    bool denseEveryPixelSearch = true;
    int maxSearchRoiAreaWarning = 250000;
    double minAcceptScore = 0.55;
    double strongScoreThreshold = 0.80;
    bool allowMultiplePeaks = true;
    int maxPeaksPerRoi = 5;
    int localMaxWindowSize = 3;
    double nmsCenterDistanceL2 = 0.0;
    double nmsCenterShortSideFactor = 0.35;
    double nmsAngleThresholdDeg = 5.0;
    bool enableMirrorRejection = true;
    MirrorMode mirrorMode = MirrorMode::Both;
    bool rejectIfMirrorBetter = true;
    double minMirrorSeparation = 0.10;
    double minNormalToMirrorRatio = 1.15;
    bool mirrorCheckOnlyForPeaks = true;
    bool keepBestResponseMap = true;
    bool keepAllAngleResponseMaps = false;
    int maxDebugAngleMaps = 8;
    bool keepOrientationMapsDebug = true;
    bool enableDebug = true;

    ValidationResult validate(const std::string& prefix = "softLineMod360") const;
};

struct VISIONTOOLS_API SoftLineModFeatureL2
{
    int dx = 0;
    int dy = 0;
    int orientationBin = -1;
    double preciseOrientationDeg = 0.0;
    cv::Point2f normal;
    cv::Point2f tangent;
    float weight = 1.0f;
    float informationScore = 0.0f;
    int polarity = 0;
    bool hasPolarity = false;
    int sourcePointIndex = -1;
    int contourId = -1;
    bool valid = false;
};

struct VISIONTOOLS_API SoftLineModAngleTemplateL2
{
    double angleDeg = 0.0;
    std::vector<SoftLineModFeatureL2> features;
    cv::Rect bboxL2;
    double totalWeight = 0.0;
    bool valid = false;
};

struct VISIONTOOLS_API SoftOrientationDataL2
{
    cv::Mat gradX2;
    cv::Mat gradY2;
    cv::Mat gradMag2;
    cv::Mat edgeBinary2;
    cv::Mat orientationBin2;
    cv::Mat orientationDeg2;
    std::vector<cv::Mat> responseMaps;
    bool valid = false;
};

struct VISIONTOOLS_API SoftLineMod360Peak
{
    cv::Point2f centerL2;
    cv::Point2f center0;
    double angleDeg = 0.0;
    double score = 0.0;
    double normalScore = 0.0;
    double mirrorScore = 0.0;
    double mirrorSeparation = 0.0;
    double normalToMirrorRatio = 0.0;
    int angleIndex = -1;
    bool mirrorRejected = false;
    bool valid = false;
    std::string rejectReason;
};

struct VISIONTOOLS_API SoftLineMod360CandidateData
{
    int candidateId = -1;
    cv::Rect searchRoiL2;
    Rectangle2f rectangle2L2;
    std::vector<SoftLineMod360Peak> peaks;
    std::vector<SoftLineMod360Peak> acceptedPeaks;
    std::vector<SoftLineMod360Peak> rejectedPeaks;
    cv::Mat bestResponseMap;
    bool ok = false;
    std::string message;
};

struct VISIONTOOLS_API SoftLineMod360Profile
{
    int rectangleCandidateCount = 0;
    int acceptedCandidateCount = 0;
    int rejectedCandidateCount = 0;
    int orientationBinCount = 0;
    int templateFeatureMin = 0;
    int templateFeatureMax = 0;
    double templateFeatureAvg = 0.0;
    qint64 pointEvaluations = 0;
    double orientationBuildMs = 0.0;
    double templateL2BuildMs = 0.0;
    double denseSearchMs = 0.0;
    double peakNmsMs = 0.0;
};

struct VISIONTOOLS_API SoftLineMod360Result
{
    bool ok = false;
    std::string message;
    std::vector<Candidate> candidatesWithSoftLineModPose;
    std::vector<Candidate> rejectedCandidates;
    std::vector<SoftLineMod360CandidateData> candidateData;
    SoftOrientationDataL2 orientationData;
    ValidationResult validation;
    SoftLineMod360Profile profile;
    double elapsedMs = 0.0;
};

VISIONTOOLS_API SoftLineMod360TemplateCache buildSoftLineMod360TemplateCache(
    const TemplateModel& model,
    const SoftLineMod360Options& options = SoftLineMod360Options{});

VISIONTOOLS_API SoftOrientationDataL2 buildSoftOrientationDataL2(
    const cv::Mat& gray2,
    const cv::Mat& edgeBinary2,
    const SoftLineMod360Options& options = SoftLineMod360Options{});

class VISIONTOOLS_API SoftLineMod360Matcher
{
public:
    SoftLineMod360Matcher();
    explicit SoftLineMod360Matcher(const ShapeMatchParams& params);

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    SoftLineMod360Result match(const TemplateModel& templateModel,
                               const ImagePreprocessResult& preprocessResult,
                               const std::vector<Candidate>& rectangleCandidates,
                               const SoftLineMod360Options& options = SoftLineMod360Options{}) const;

private:
    ShapeMatchParams params_;
};

VISIONTOOLS_API bool softLineMod360MatcherSelfTest(QString* errorMessage = nullptr);
VISIONTOOLS_API bool softLineMod360Benchmark(QString* report = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

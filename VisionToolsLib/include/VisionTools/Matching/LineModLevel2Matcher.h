#pragma once

#include "VisionTools/Matching/ImagePreprocessor.h"
#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/Matching/TemplateBuilder.h"
#include "VisionTools/VisionTools_global.h"

#include <QString>

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

struct VISIONTOOLS_API LineModLevel2Options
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
    double angleStepDeg = 1.0;
    int orientationBinCount = 16;
    OrientationMode orientationMode = OrientationMode::Directed;
    bool useAbsDot = false;
    double gradientMagnitudeThreshold = 20.0;
    bool requireEdgeBinary = true;
    int orientationBinTolerance = 1;
    int spatialSpreadRadius = 2;
    int maxTemplateFeatures = 256;
    bool useInformationScore = true;
    double highInformationThreshold = 0.70;
    double midInformationThreshold = 0.40;
    int minFeaturesPerContour = 3;
    int arcBucketsPerContour = 8;
    bool useFeatureWeights = true;
    double minFeatureWeight = 0.20;
    double maxFeatureWeight = 1.00;
    int searchPaddingL2 = 4;
    bool ensureTemplateFitsSearchRoi = true;
    bool enableAdaptiveStep = true;
    int lowScoreStepPx = 8;
    int midScoreStepPx = 4;
    int highScoreStepPx = 2;
    int strongScoreStepPx = 1;
    double lowScoreThreshold = 0.35;
    double midScoreThreshold = 0.50;
    double highScoreThreshold = 0.70;
    double strongScoreThreshold = 0.82;
    int refineWindowRadiusPx = 8;
    int strongRefineWindowRadiusPx = 5;
    int maxCoarsePeaksPerAngle = 20;
    int maxPeaksPerRoi = 5;
    int localMaxWindowSize = 3;
    double minAcceptScore = 0.55;
    bool enableDirectedVerification = true;
    double minDirectedConsistency = 0.65;
    bool enablePolarityConsistency = true;
    double minPolarityConsistency = 0.60;
    bool enableMirrorRejection = true;
    MirrorMode mirrorMode = MirrorMode::Both;
    bool rejectIfMirrorBetter = true;
    double minMirrorSeparation = 0.10;
    double minNormalToMirrorRatio = 1.15;
    bool keepBestResponseMap = true;
    bool keepOrientationMapsDebug = true;
    bool enableDebug = true;

    ValidationResult validate(const std::string& prefix = "linemodL2") const;
};

struct VISIONTOOLS_API Level2OrientationData
{
    cv::Mat gradX2;
    cv::Mat gradY2;
    cv::Mat gradMag2;
    cv::Mat quantized2;
    cv::Mat edgeMask2;
    std::vector<cv::Mat> responseMaps;
    bool valid = false;
};

struct VISIONTOOLS_API LineModTemplateL2
{
    struct Feature
    {
        int dx = 0;
        int dy = 0;
        int orientationBin = -1;
        cv::Point2f normal;
        cv::Point2f tangent;
        float weight = 1.0f;
        float informationScore = 0.0f;
        int polarity = 0;
        bool hasPolarity = false;
        int contourId = -1;
        int sourcePointIndex = -1;
        bool valid = false;
    };

    double angleDeg = 0.0;
    std::vector<Feature> features;
    cv::Rect bboxL2;
    double totalWeight = 0.0;
    bool valid = false;
};

struct VISIONTOOLS_API LineModL2Peak
{
    cv::Point2f centerL2;
    cv::Point2f center0;
    double angleDeg = 0.0;
    double score = 0.0;
    double normalScore = 0.0;
    double mirrorScore = 0.0;
    double mirrorSeparation = 0.0;
    int angleIndex = -1;
    bool mirrorRejected = false;
    bool valid = false;
    std::string rejectReason;
};

struct VISIONTOOLS_API LineModL2CandidateData
{
    int candidateId = -1;
    cv::Rect searchRoiL2;
    Rectangle2f rectangle2L2;
    Rectangle2f rectangle2_0;
    std::vector<LineModL2Peak> coarsePeaks;
    std::vector<LineModL2Peak> refinedPeaks;
    std::vector<LineModL2Peak> acceptedPeaks;
    std::vector<LineModL2Peak> rejectedPeaks;
    cv::Mat bestResponseMap;
    bool ok = false;
    std::string message;
};

struct VISIONTOOLS_API LineModL2CandidateProfile
{
    int candidateId = -1;
    int contourId = -1;
    cv::Rect searchRoiL2;
    int angleCount = 0;
    int featureCountMin = 0;
    int featureCountMax = 0;
    double featureCountAvg = 0.0;
    qint64 pointEvaluations = 0;
    double searchMs = 0.0;
    int acceptedPeakCount = 0;
    double bestPeakScore = 0.0;
    std::string message;
};

struct VISIONTOOLS_API LineModLevel2Profile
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
    double searchMs = 0.0;
    std::vector<LineModL2CandidateProfile> candidates;
};

struct VISIONTOOLS_API LineModLevel2Result
{
    bool ok = false;
    std::string message;
    std::vector<Candidate> candidatesWithLineModPose;
    std::vector<Candidate> rejectedCandidates;
    std::vector<LineModL2CandidateData> candidateData;
    Level2OrientationData orientationData;
    double elapsedMs = 0.0;
    ValidationResult validation;
    LineModLevel2Profile profile;
};

VISIONTOOLS_API LineModTemplateCache buildLineModTemplateCache(const TemplateModel& model,
                                                               const LineModLevel2Options& options = LineModLevel2Options{});

class VISIONTOOLS_API LineModLevel2Matcher
{
public:
    LineModLevel2Matcher();
    explicit LineModLevel2Matcher(const ShapeMatchParams& params);

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    LineModLevel2Result match(const TemplateModel& templateModel,
                              const ImagePreprocessResult& preprocessResult,
                              const std::vector<Candidate>& rectangleCandidates,
                              const LineModLevel2Options& options = LineModLevel2Options{}) const;

private:
    ShapeMatchParams params_;
};

VISIONTOOLS_API bool lineModLevel2MatcherSelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

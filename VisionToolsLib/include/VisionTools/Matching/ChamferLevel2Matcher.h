#pragma once

#include "VisionTools/Matching/ImagePreprocessor.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/Matching/TemplateBuilder.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

enum class ChamferComputeBackend
{
    ScalarPoint,
    ScalarRow,
    SimdRow
};

struct ChamferLevel2Options
{
    bool enabled = true;
    bool usePrecomputedTemplateRotations = true;
    double angleStepDeg = 10.0;
    double gaussianSigma = 0.8;
    double cannyLow = 10.0;
    double cannyHigh = 30.0;
    double maxDistanceL2 = 6.0;
    double responseSigma = 3.0;
    bool useSquaredDistance = false;
    bool useTemplatePointWeights = true;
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
    bool refineTopCoarsePeaks = true;
    int topCoarsePeaksToRefine = 4;
    int topCoarseRefineMinSearchRoiArea = 20000;
    int maxCoarsePeaksPerAngle = 20;
    int maxPeaksPerRoi = 5;
    int localMaxWindowSize = 3;
    double nmsCenterDistanceL2 = 0.0;
    double nmsCenterShortSideFactor = 0.35;
    double nmsAngleThresholdDeg = 10.0;
    double minAcceptScore = 0.50;
    bool keepBestResponseMap = true;
    bool restrictAnglesToCandidateRectangle = true;
    double candidateAngleHalfRangeDeg = 20.0;
    bool includeOppositeCandidateAngle = true;
    bool enableFullAngleFallbackForRejectedCandidates = true;
    double fullAngleFallbackMinBestScore = 0.40;
    ChamferComputeBackend computeBackend = ChamferComputeBackend::SimdRow;
    bool allowSimdFallbackToScalar = true;
    bool enableDebug = true;

    ValidationResult validate(const std::string& prefix = "chamferL2") const;
};

struct ChamferL2Peak
{
    cv::Point2f centerL2;
    cv::Point2f center0;
    double angleDeg = 0.0;
    double score = 0.0;
    double meanDistance = 0.0;
    double cost = 0.0;
    int angleIndex = -1;
    bool valid = false;
    std::string rejectReason;
};

struct ChamferTemplateL2
{
    struct Offset
    {
        int dx = 0;
        int dy = 0;
        float weight = 1.0f;
        int pointCount = 1;
    };

    double angleDeg = 0.0;
    std::vector<Offset> offsets;
    cv::Rect bboxL2;
    double totalWeight = 0.0;
    bool valid = false;
};

struct ChamferRowResponse
{
    int xStart = 0;
    int xEnd = 0;
    int centerY = 0;
    std::vector<float> score;
    std::vector<float> meanDistance;
    std::vector<float> cost;
};

struct ChamferL2CandidateData
{
    int candidateId = -1;
    cv::Rect searchRoiL2;
    Rectangle2f rectangle2L2;
    Rectangle2f rectangle2_0;
    std::vector<ChamferL2Peak> coarsePeaks;
    std::vector<ChamferL2Peak> refinedPeaks;
    std::vector<ChamferL2Peak> acceptedPeaks;
    std::vector<ChamferL2Peak> rejectedPeaks;
    cv::Mat bestResponseMap;
    bool ok = false;
    std::string message;
};

struct ChamferL2CandidateProfile
{
    int candidateId = -1;
    int contourId = -1;
    cv::Rect searchRoiL2;
    int searchRoiArea = 0;
    int edgePointCountInSearchRoi = 0;
    int edgePointCountInRectangle2 = 0;
    int angleCount = 0;
    bool usedFullAngleFallback = false;
    int templateOffsetMin = 0;
    int templateOffsetMax = 0;
    double templateOffsetAvg = 0.0;
    qint64 pointEvaluations = 0;
    qint64 rowEvaluations = 0;
    qint64 rowEvaluatedCenters = 0;
    qint64 refineCalls = 0;
    double searchMs = 0.0;
    double nmsMs = 0.0;
    int coarsePeakCount = 0;
    int refinedPeakCount = 0;
    int acceptedPeakCount = 0;
    int rejectedPeakCount = 0;
    double bestPeakScore = 0.0;
    double bestPeakMeanDistance = 0.0;
    double bestAcceptedScore = 0.0;
    bool ok = false;
    std::string message;
};

struct ChamferLevel2Profile
{
    std::string computeBackend;
    bool simdAvailable = false;
    bool simdFallbackToScalarAllowed = true;
    bool restrictAnglesToCandidateRectangle = false;
    double candidateAngleHalfRangeDeg = 0.0;
    bool includeOppositeCandidateAngle = false;
    bool usedPrecomputedTemplateCache = false;
    int templatePointCount = 0;
    int templateCacheRotationCount = 0;
    int templateL2RotationCount = 0;
    int templateOffsetMin = 0;
    int templateOffsetMax = 0;
    double templateOffsetAvg = 0.0;
    int rectangleCandidateCount = 0;
    int candidateDataCount = 0;
    int acceptedPoseCount = 0;
    int rejectedCandidateCount = 0;
    int totalSearchRoiArea = 0;
    int totalEdgePointCountInSearchRoi = 0;
    int totalEdgePointCountInRectangle2 = 0;
    qint64 pointEvaluations = 0;
    qint64 rowEvaluations = 0;
    qint64 rowEvaluatedCenters = 0;
    qint64 refineCalls = 0;
    double edgeBinaryBuildMs = 0.0;
    double distanceTransformMs = 0.0;
    double templateCacheBuildMs = 0.0;
    double templateL2BuildMs = 0.0;
    double searchMs = 0.0;
    double nmsMs = 0.0;
    double outputMs = 0.0;
    double elapsedMs = 0.0;
    std::vector<ChamferL2CandidateProfile> candidates;
};

struct ChamferLevel2Result
{
    bool ok = false;
    std::string message;
    std::vector<Candidate> candidatesWithChamferPose;
    std::vector<Candidate> rejectedCandidates;
    std::vector<ChamferL2CandidateData> candidateData;
    cv::Mat edgeBinary2;
    cv::Mat distanceMap2;
    double elapsedMs = 0.0;
    ValidationResult validation;
    ChamferLevel2Profile profile;
};

class VISIONTOOLS_API ChamferLevel2Matcher
{
public:
    ChamferLevel2Matcher();
    explicit ChamferLevel2Matcher(const ShapeMatchParams& params);

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    ChamferLevel2Result match(const TemplateModel& templateModel,
                              const ImagePreprocessResult& preprocessResult,
                              const std::vector<Candidate>& rectangleCandidates,
                              const ChamferLevel2Options& options = {}) const;

private:
    ShapeMatchParams params_;
};

VISIONTOOLS_API ChamferTemplateCache buildChamferTemplateCache(const TemplateModel& model,
                                                               int maxTemplatePoints,
                                                               double angleStepDeg = 10.0);
VISIONTOOLS_API ChamferRowResponse evaluateChamferRowScalar(const cv::Mat& distanceMap32f,
                                                            const ChamferTemplateL2& tmpl,
                                                            int centerY,
                                                            int xStart,
                                                            int xEnd,
                                                            const ChamferLevel2Options& options);
VISIONTOOLS_API ChamferRowResponse evaluateChamferRowSimd(const cv::Mat& distanceMap32f,
                                                          const ChamferTemplateL2& tmpl,
                                                          int centerY,
                                                          int xStart,
                                                          int xEnd,
                                                          const ChamferLevel2Options& options);

VISIONTOOLS_API bool chamferLevel2MatcherSelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

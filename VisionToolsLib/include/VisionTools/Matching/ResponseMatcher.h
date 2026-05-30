#pragma once

#include "VisionTools/Matching/RoiEdgeExtractor.h"
#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/Matching/TemplateBuilder.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

enum class ResponseOrientationMethod
{
    None,
    NearestNormalRerank,
    OrientationBinnedDistance
};

struct VISIONTOOLS_API ResponseSearchOptions
{
    bool useCoarseToFine = true;
    bool useOrientation = true;
    ResponseOrientationMethod orientationMethod = ResponseOrientationMethod::OrientationBinnedDistance;
    NormalMatchMode orientationMode = NormalMatchMode::Undirected;
    PolarityMode polarityMode = PolarityMode::Ignore;
    int orientationBinCount = 18;
    int orientationBinNeighborSpread = 1;
    int positionStep = 1;
    bool keepBestResponseMap = true;
    bool keepAngleScoreCurve = true;
    bool keepRejectedCandidates = true;
    int maxTemplatePoints = 0;
    int topKPeaksPerAngle = 5;
    double minResponseScore = 0.0;
    bool allowPartialTemplateOutsideRoi = false;
    double minValidTemplatePointRatio = 0.8;
    bool zeroInvalidResponseRegion = true;
    bool enableDebug = true;
};

struct VISIONTOOLS_API RotatedTemplatePoint
{
    cv::Point2f p;
    cv::Point2f n;
    cv::Point2f t;
    float weight = 1.0f;
    float gradMag = 0.0f;
    int polarity = 0;
    int sourceIndex = -1;
};

struct VISIONTOOLS_API RotatedTemplateView
{
    double angleDeg = 0.0;
    std::vector<RotatedTemplatePoint> points;
    cv::Rect2f bboxLocal;
    double totalWeight = 0.0;
    bool valid = false;
};

struct VISIONTOOLS_API OrientedDistanceMapSet
{
    int binCount = 0;
    NormalMatchMode orientationMode = NormalMatchMode::Undirected;
    std::vector<cv::Mat> distanceMaps;
    std::vector<cv::Mat> edgeBins;
    bool valid = false;

    void clear();
};

struct VISIONTOOLS_API AngleScoreInfo
{
    double angleDeg = 0.0;
    double maxScore = 0.0;
    cv::Point2f bestCenterLocal;
};

struct VISIONTOOLS_API ResponseCandidateData
{
    int candidateId = -1;
    cv::Rect roi0;
    bool ok = false;
    std::string message;
    double bestAngleDeg = 0.0;
    cv::Point2f bestCenterLocal;
    cv::Point2f bestCenter0;
    double bestScore = 0.0;
    cv::Mat bestResponseMap;
    std::vector<AngleScoreInfo> coarseAngleScores;
    std::vector<AngleScoreInfo> fineAngleScores;
    double meanChamferDistance = 0.0;
    double orientationConsistency = 0.0;
    double validTemplatePointRatio = 1.0;

    void clear();
};

struct VISIONTOOLS_API ResponseSearchDebugData
{
    std::vector<Candidate> inputCandidates;
    std::vector<Candidate> candidatesWithInitPose;
    std::vector<Candidate> rejectedCandidates;
    std::vector<ResponseCandidateData> responseData;

    void clear();
};

struct VISIONTOOLS_API ResponseSearchResult
{
    bool ok = false;
    std::string message;
    std::vector<Candidate> candidatesWithInitPose;
    std::vector<Candidate> rejectedCandidates;
    std::vector<ResponseCandidateData> responseData;
    ValidationResult validation;
    ResponseSearchDebugData debug;
    double elapsedMs = 0.0;
};

class VISIONTOOLS_API ResponseMatcher
{
public:
    ResponseMatcher();
    explicit ResponseMatcher(const ShapeMatchParams& params);

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    ResponseSearchResult search(
        const TemplateModel& templateModel,
        const std::vector<Candidate>& candidates,
        const std::vector<RoiEdgeData>& roiEdges,
        const ResponseSearchOptions& options = ResponseSearchOptions()) const;

    ResponseSearchResult searchFromRoiEdgeResult(
        const TemplateModel& templateModel,
        const RoiEdgeExtractionResult& roiEdgeResult,
        const ResponseSearchOptions& options = ResponseSearchOptions()) const;

private:
    ShapeMatchParams params_;
};

VISIONTOOLS_API bool responseMatcherPhase6SelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

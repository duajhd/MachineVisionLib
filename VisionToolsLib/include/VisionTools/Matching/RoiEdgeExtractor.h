#pragma once

#include "VisionTools/Matching/CandidateFilter.h"
#include "VisionTools/Matching/ImagePreprocessor.h"
#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/Matching/TemplateBuilder.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

struct VISIONTOOLS_API RoiEdgeExtractionOptions
{
    bool keepRoiGray = true;
    bool keepEdgeBinary = true;
    bool buildDistanceMap = true;
    bool buildDistanceGradient = true;
    bool buildEdgeNormalMap = true;
    bool buildNearestPointMap = true;
    bool buildNearestNormalMap = true;
    bool useSubpixelRasterForDistance = false;
    int ignoreRoiBorderPixels = 1;
    int minContourLength = 4;
    int minEdgePointCount = 0;
    int maxEdgePointsPerRoi = 0;
    float contrastSampleDistance = 1.5f;
    float polarityThreshold = 5.0f;
    int curvatureWindow = 5;
    float cornerScale = 30.0f;
    int distanceMaskSize = cv::DIST_MASK_3;
    bool allowMissingNearestMaps = true;
    bool continueOnCandidateFailure = true;
    bool enableDebug = true;
};

struct VISIONTOOLS_API RoiEdgeQuality
{
    int edgePointCount = 0;
    int contourCount = 0;
    double edgeDensity = 0.0;
    double meanGradMag = 0.0;
    double meanReliability = 0.0;
    double meanWeight = 0.0;
    bool enoughEdges = false;
};

struct VISIONTOOLS_API RoiEdgeMaps
{
    cv::Mat edgeBinary;
    cv::Mat distanceMap;
    cv::Mat distanceGradX;
    cv::Mat distanceGradY;
    cv::Mat edgeNormalX;
    cv::Mat edgeNormalY;
    cv::Mat nearestEdgeX;
    cv::Mat nearestEdgeY;
    cv::Mat nearestNormalX;
    cv::Mat nearestNormalY;

    void clear();
};

struct VISIONTOOLS_API RoiEdgeData
{
    int candidateId = -1;
    cv::Rect roi0;
    cv::Size roiSize;
    bool ok = false;
    std::string message;
    std::vector<ShapePoint> points;
    std::vector<std::vector<int>> contours;
    RoiEdgeMaps maps;
    cv::Mat roiGray;
    RoiEdgeQuality quality;

    void clear();
};

struct VISIONTOOLS_API RoiEdgeExtractionDebugData
{
    std::vector<Candidate> inputCandidates;
    std::vector<Candidate> acceptedCandidates;
    std::vector<Candidate> rejectedCandidates;
    std::vector<RoiEdgeData> roiEdges;

    void clear();
};

struct VISIONTOOLS_API RoiEdgeExtractionResult
{
    bool ok = false;
    std::string message;
    std::vector<RoiEdgeData> roiEdges;
    std::vector<Candidate> candidatesWithEdges;
    std::vector<Candidate> rejectedCandidates;
    ValidationResult validation;
    RoiEdgeExtractionDebugData debug;
    double elapsedMs = 0.0;
};

class VISIONTOOLS_API RoiEdgeExtractor
{
public:
    RoiEdgeExtractor();
    explicit RoiEdgeExtractor(const ShapeMatchParams& params);

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    RoiEdgeExtractionResult extract(
        const cv::Mat& gray0,
        const std::vector<Candidate>& candidates,
        const RoiEdgeExtractionOptions& options = RoiEdgeExtractionOptions()) const;

    RoiEdgeExtractionResult extractFromFilterResult(
        const cv::Mat& gray0,
        const CandidateFilterResult& filterResult,
        const RoiEdgeExtractionOptions& options = RoiEdgeExtractionOptions()) const;

    RoiEdgeExtractionResult extractFromPreprocessAndFilterResult(
        const ImagePreprocessResult& preprocessResult,
        const CandidateFilterResult& filterResult,
        const RoiEdgeExtractionOptions& options = RoiEdgeExtractionOptions()) const;

private:
    ShapeMatchParams params_;
};

VISIONTOOLS_API bool roiEdgeExtractorPhase5SelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

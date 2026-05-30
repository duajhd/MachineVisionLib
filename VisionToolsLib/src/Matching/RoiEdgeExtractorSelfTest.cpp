#include "VisionTools/Matching/RoiEdgeExtractor.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <cmath>
#include <iostream>

namespace VisionTools::Matching::ShapeMatch {
namespace {

bool near(double a, double b, double eps)
{
    return std::abs(a - b) <= eps;
}

bool fail(QString* errorMessage, const QString& message)
{
    if (errorMessage) {
        *errorMessage = message;
    }
    return false;
}

ShapeMatchParams testParams()
{
    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    params.roiEdge.gaussianSigma = 0.8;
    params.roiEdge.cannyLow = 10.0;
    params.roiEdge.cannyHigh = 40.0;
    params.roiEdge.sobelAperture = 3;
    params.roiEdge.useL2Gradient = true;
    params.roiEdge.minEdgePointCount = 8;
    params.enableDebug = true;
    return params;
}

Candidate candidateWithRoi(int id, const cv::Rect& roi)
{
    Candidate candidate;
    candidate.id = id;
    candidate.roi0 = roi;
    candidate.rect0 = roi;
    candidate.center0 = {static_cast<float>(roi.x + roi.width * 0.5), static_cast<float>(roi.y + roi.height * 0.5)};
    candidate.area0 = static_cast<double>(roi.area());
    candidate.bboxArea0 = static_cast<double>(roi.area());
    candidate.aspectRatio = roi.height > 0 ? static_cast<double>(roi.width) / roi.height : 1.0;
    candidate.fillRatio = 1.0;
    return candidate;
}

RoiEdgeExtractionOptions testOptions()
{
    RoiEdgeExtractionOptions options;
    options.minEdgePointCount = 8;
    options.minContourLength = 4;
    options.ignoreRoiBorderPixels = 1;
    options.keepRoiGray = true;
    options.keepEdgeBinary = true;
    options.buildDistanceMap = true;
    options.buildDistanceGradient = true;
    options.buildEdgeNormalMap = true;
    options.buildNearestPointMap = true;
    options.buildNearestNormalMap = true;
    options.enableDebug = true;
    return options;
}

cv::Mat rectangleImage()
{
    cv::Mat image(160, 200, CV_8UC1, cv::Scalar(0));
    image(cv::Rect(60, 50, 80, 40)).setTo(200);
    return image;
}

bool checkLocalPoints(const RoiEdgeData& data, cv::Size imageSize)
{
    for (const ShapePoint& point : data.points) {
        if (point.p.x < 0.0f || point.p.y < 0.0f
            || point.p.x >= data.roiSize.width || point.p.y >= data.roiSize.height) {
            return false;
        }
        const cv::Point2f global = Geometry::roiLocalToImage(point.p, data.roi0);
        if (!Geometry::containsPoint(cv::Rect(0, 0, imageSize.width, imageSize.height), global)) {
            return false;
        }
    }
    return true;
}

bool testRectangleRoi(QString* errorMessage)
{
    const cv::Mat image = rectangleImage();
    const Candidate candidate = candidateWithRoi(1, cv::Rect(40, 30, 120, 80));
    const RoiEdgeExtractionResult result = RoiEdgeExtractor(testParams()).extract(image, {candidate}, testOptions());
    if (!result.ok || result.candidatesWithEdges.size() != 1 || result.roiEdges.size() != 1) {
        return fail(errorMessage, QStringLiteral("Rectangle ROI extraction failed"));
    }
    const RoiEdgeData& data = result.roiEdges.front();
    if (!data.ok || static_cast<int>(data.points.size()) < testOptions().minEdgePointCount) {
        return fail(errorMessage, QStringLiteral("Rectangle ROI edge points are insufficient"));
    }
    if (data.maps.edgeBinary.empty() || data.maps.edgeBinary.type() != CV_8UC1
        || data.maps.distanceMap.empty() || data.maps.distanceMap.type() != CV_32FC1
        || data.roi0 != candidate.roi0
        || !checkLocalPoints(data, image.size())) {
        return fail(errorMessage, QStringLiteral("Rectangle ROI output maps or local coordinates are invalid"));
    }
    return true;
}

bool testDirections(QString* errorMessage)
{
    const RoiEdgeExtractionResult result = RoiEdgeExtractor(testParams()).extract(rectangleImage(), {candidateWithRoi(1, cv::Rect(40, 30, 120, 80))}, testOptions());
    if (!result.ok || result.roiEdges.empty()) {
        return fail(errorMessage, QStringLiteral("Direction source extraction failed"));
    }
    for (const ShapePoint& point : result.roiEdges.front().points) {
        if (!near(Geometry::norm(point.n), 1.0, 1.0e-3)
            || !near(Geometry::norm(point.t), 1.0, 1.0e-3)
            || std::abs(Geometry::dot(point.n, point.t)) > 1.0e-3
            || point.gradMag < 0.0f
            || point.weight <= 0.0f) {
            return fail(errorMessage, QStringLiteral("ShapePoint direction or weight is invalid"));
        }
    }
    return true;
}

bool testVerticalPolarity(QString* errorMessage)
{
    cv::Mat image(100, 120, CV_8UC1, cv::Scalar(0));
    image(cv::Rect(60, 0, 60, 100)).setTo(200);
    RoiEdgeExtractionOptions options = testOptions();
    options.minEdgePointCount = 5;
    options.ignoreRoiBorderPixels = 2;
    const RoiEdgeExtractionResult result = RoiEdgeExtractor(testParams()).extract(image, {candidateWithRoi(3, cv::Rect(20, 10, 80, 80))}, options);
    if (!result.ok || result.roiEdges.empty()) {
        return fail(errorMessage, QStringLiteral("Vertical polarity extraction failed"));
    }
    int checked = 0;
    int positiveNormals = 0;
    int darkToBright = 0;
    for (const ShapePoint& point : result.roiEdges.front().points) {
        const cv::Point2f global = Geometry::roiLocalToImage(point.p, result.roiEdges.front().roi0);
        if (std::abs(global.x - 59.5f) > 3.0f) {
            continue;
        }
        ++checked;
        if (point.n.x > 0.7f) {
            ++positiveNormals;
        }
        if (point.polarity > 0) {
            ++darkToBright;
        }
    }
    if (checked == 0 || positiveNormals * 2 < checked || darkToBright * 2 < checked) {
        return fail(errorMessage, QStringLiteral("Vertical edge normal or polarity is incorrect"));
    }
    return true;
}

bool testIgnoredBorder(QString* errorMessage)
{
    cv::Mat image(80, 80, CV_8UC1, cv::Scalar(0));
    image(cv::Rect(2, 0, 78, 80)).setTo(220);
    RoiEdgeExtractionOptions options = testOptions();
    options.ignoreRoiBorderPixels = 3;
    options.minEdgePointCount = 1;
    const RoiEdgeExtractionResult result = RoiEdgeExtractor(testParams()).extract(image, {candidateWithRoi(4, cv::Rect(0, 0, 80, 80))}, options);
    if (!result.ok) {
        return fail(errorMessage, QStringLiteral("Ignored border extraction should be stable"));
    }
    if (!result.roiEdges.empty()) {
        const cv::Mat& edge = result.roiEdges.front().maps.edgeBinary;
        if (cv::countNonZero(edge(cv::Rect(0, 0, edge.cols, 3))) != 0
            || cv::countNonZero(edge(cv::Rect(0, 0, 3, edge.rows))) != 0) {
            return fail(errorMessage, QStringLiteral("Ignored ROI border still contains edges"));
        }
        for (const ShapePoint& point : result.roiEdges.front().points) {
            if (point.p.x < 3.0f || point.p.y < 3.0f
                || point.p.x >= edge.cols - 3 || point.p.y >= edge.rows - 3) {
                return fail(errorMessage, QStringLiteral("ShapePoint lies inside ignored border"));
            }
        }
    }
    return true;
}

bool testDistanceAndNearestMaps(QString* errorMessage)
{
    const RoiEdgeExtractionResult result = RoiEdgeExtractor(testParams()).extract(rectangleImage(), {candidateWithRoi(5, cv::Rect(40, 30, 120, 80))}, testOptions());
    if (!result.ok || result.roiEdges.empty()) {
        return fail(errorMessage, QStringLiteral("Distance map source extraction failed"));
    }
    const RoiEdgeData& data = result.roiEdges.front();
    if (data.maps.distanceGradX.empty() || data.maps.distanceGradX.type() != CV_32FC1
        || data.maps.distanceGradY.empty() || data.maps.distanceGradY.type() != CV_32FC1) {
        return fail(errorMessage, QStringLiteral("Distance gradient maps are invalid"));
    }
    bool sawEdgeZero = false;
    for (int y = 0; y < data.maps.edgeBinary.rows && !sawEdgeZero; ++y) {
        const uchar* edgeRow = data.maps.edgeBinary.ptr<uchar>(y);
        const float* distRow = data.maps.distanceMap.ptr<float>(y);
        for (int x = 0; x < data.maps.edgeBinary.cols; ++x) {
            if (edgeRow[x] > 0 && distRow[x] <= 0.1f) {
                sawEdgeZero = true;
                break;
            }
        }
    }
    if (!sawEdgeZero || data.maps.distanceMap.at<float>(5, 5) <= 0.0f) {
        return fail(errorMessage, QStringLiteral("Distance map values are incorrect"));
    }
    if (data.maps.nearestEdgeX.empty() || data.maps.nearestEdgeX.type() != CV_32FC1
        || data.maps.nearestNormalX.empty() || data.maps.nearestNormalX.type() != CV_32FC1) {
        return fail(errorMessage, QStringLiteral("Nearest maps are missing"));
    }
    const float nx = data.maps.nearestNormalX.at<float>(data.roiSize.height / 2, data.roiSize.width / 2);
    const float ny = data.maps.nearestNormalY.at<float>(data.roiSize.height / 2, data.roiSize.width / 2);
    const double norm = std::sqrt(nx * nx + ny * ny);
    if (!(near(norm, 1.0, 1.0e-3) || near(norm, 0.0, 1.0e-6))) {
        return fail(errorMessage, QStringLiteral("Nearest normal length is invalid"));
    }
    return true;
}

bool testInsufficientEdgesAndMultiple(QString* errorMessage)
{
    cv::Mat image = rectangleImage();
    const Candidate good = candidateWithRoi(10, cv::Rect(40, 30, 120, 80));
    const Candidate bad = candidateWithRoi(11, cv::Rect(0, 0, 30, 30));
    const RoiEdgeExtractionResult result = RoiEdgeExtractor(testParams()).extract(image, {good, bad}, testOptions());
    if (!result.ok || result.candidatesWithEdges.size() != 1 || result.rejectedCandidates.size() != 1
        || result.candidatesWithEdges.front().id != 10 || result.rejectedCandidates.front().id != 11) {
        return fail(errorMessage, QStringLiteral("Multiple candidate success/failure handling is incorrect"));
    }
    if (!result.rejectedCandidates.front().rejectReason.contains(QStringLiteral("no roi edges"))
        && !result.rejectedCandidates.front().rejectReason.contains(QStringLiteral("not enough roi edge points"))
        && !result.rejectedCandidates.front().rejectReason.contains(QStringLiteral("no valid roi edge contours"))) {
        return fail(errorMessage, QStringLiteral("Rejected candidate reason is incorrect"));
    }
    return true;
}

bool testRoiClippingAndAdapters(QString* errorMessage)
{
    cv::Mat image = rectangleImage();
    Candidate candidate = candidateWithRoi(20, cv::Rect(50, 40, 200, 200));
    CandidateFilterResult filterResult;
    filterResult.ok = true;
    filterResult.candidates.push_back(candidate);
    const RoiEdgeExtractionResult fromFilter = RoiEdgeExtractor(testParams()).extractFromFilterResult(image, filterResult, testOptions());
    if (!fromFilter.ok || fromFilter.candidatesWithEdges.empty()
        || fromFilter.roiEdges.front().roi0 != (candidate.roi0 & cv::Rect(0, 0, image.cols, image.rows))) {
        return fail(errorMessage, QStringLiteral("ROI clipping or filter adapter failed"));
    }
    ImagePreprocessResult preprocess;
    preprocess.ok = true;
    preprocess.pyramid.gray0 = image;
    const RoiEdgeExtractionResult fromPreprocess = RoiEdgeExtractor(testParams()).extractFromPreprocessAndFilterResult(preprocess, filterResult, testOptions());
    if (!fromPreprocess.ok || fromPreprocess.candidatesWithEdges.empty()) {
        return fail(errorMessage, QStringLiteral("preprocess/filter adapter failed"));
    }
    Candidate outside = candidateWithRoi(21, cv::Rect(300, 300, 20, 20));
    const RoiEdgeExtractionResult outsideResult = RoiEdgeExtractor(testParams()).extract(image, {outside}, testOptions());
    if (!outsideResult.ok || outsideResult.rejectedCandidates.empty()
        || !outsideResult.rejectedCandidates.front().rejectReason.contains(QStringLiteral("roi is empty"))) {
        return fail(errorMessage, QStringLiteral("Outside ROI rejection is incorrect"));
    }
    return true;
}

bool testInvalidParameters(QString* errorMessage)
{
    cv::Mat image = rectangleImage();
    const Candidate candidate = candidateWithRoi(30, cv::Rect(40, 30, 120, 80));
    ShapeMatchParams badParams = testParams();
    badParams.roiEdge.cannyLow = 50.0;
    badParams.roiEdge.cannyHigh = 10.0;
    if (RoiEdgeExtractor(badParams).extract(image, {candidate}, testOptions()).ok) {
        return fail(errorMessage, QStringLiteral("Invalid Canny thresholds should fail"));
    }
    badParams = testParams();
    badParams.roiEdge.sobelAperture = 9;
    if (RoiEdgeExtractor(badParams).extract(image, {candidate}, testOptions()).ok) {
        return fail(errorMessage, QStringLiteral("Invalid Sobel aperture should fail"));
    }
    RoiEdgeExtractionOptions badOptions = testOptions();
    badOptions.contrastSampleDistance = 0.0f;
    if (RoiEdgeExtractor(testParams()).extract(image, {candidate}, badOptions).ok) {
        return fail(errorMessage, QStringLiteral("Invalid contrastSampleDistance should fail"));
    }
    badOptions = testOptions();
    badOptions.distanceMaskSize = 7;
    if (RoiEdgeExtractor(testParams()).extract(image, {candidate}, badOptions).ok) {
        return fail(errorMessage, QStringLiteral("Invalid distanceMaskSize should fail"));
    }
    return true;
}

} // namespace

bool roiEdgeExtractorPhase5SelfTest(QString* errorMessage)
{
    std::cout << "  rectangle roi" << std::endl;
    if (!testRectangleRoi(errorMessage)) {
        return false;
    }
    std::cout << "  directions" << std::endl;
    if (!testDirections(errorMessage)) {
        return false;
    }
    std::cout << "  vertical polarity" << std::endl;
    if (!testVerticalPolarity(errorMessage)) {
        return false;
    }
    std::cout << "  ignored border" << std::endl;
    if (!testIgnoredBorder(errorMessage)) {
        return false;
    }
    std::cout << "  distance and nearest maps" << std::endl;
    if (!testDistanceAndNearestMaps(errorMessage)) {
        return false;
    }
    std::cout << "  insufficient edges and multiple candidates" << std::endl;
    if (!testInsufficientEdgesAndMultiple(errorMessage)) {
        return false;
    }
    std::cout << "  roi clipping and adapters" << std::endl;
    if (!testRoiClippingAndAdapters(errorMessage)) {
        return false;
    }
    std::cout << "  invalid parameters" << std::endl;
    if (!testInvalidParameters(errorMessage)) {
        return false;
    }
    if (errorMessage) {
        errorMessage->clear();
    }
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

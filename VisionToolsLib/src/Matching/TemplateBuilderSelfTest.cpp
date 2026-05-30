#include "VisionTools/Matching/TemplateBuilder.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <opencv2/imgproc.hpp>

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
    params.templateEdge.cannyLow = 20.0;
    params.templateEdge.cannyHigh = 80.0;
    params.templateEdge.minEdgePointCount = 8;
    params.templateEdge.gaussianSigma = 0.8;
    params.segmentation.thresholdLow = 100;
    params.segmentation.thresholdHigh = 255;
    params.segmentation.morphOpenSize = 0;
    params.segmentation.morphCloseSize = 0;
    params.enableDebug = true;
    return params;
}

cv::Mat rectangleImage()
{
    cv::Mat image(100, 100, CV_8UC1, cv::Scalar(0));
    image(cv::Rect(30, 40, 40, 20)).setTo(200);
    return image;
}

cv::Mat rectangleMask()
{
    cv::Mat mask(100, 100, CV_8UC1, cv::Scalar(0));
    mask(cv::Rect(30, 40, 40, 20)).setTo(255);
    return mask;
}

bool checkDirections(const TemplateModel& model)
{
    for (const ShapePoint& point : model.points) {
        if (!near(Geometry::norm(point.n), 1.0, 1.0e-3)
            || !near(Geometry::norm(point.t), 1.0, 1.0e-3)
            || std::abs(Geometry::dot(point.n, point.t)) > 1.0e-3) {
            return false;
        }
    }
    return true;
}

bool testMaskTemplate(QString* errorMessage)
{
    TemplateBuildOptions options;
    options.name = "rect-mask";
    options.mask0 = rectangleMask();
    TemplateBuilder builder(testParams());
    const TemplateBuildResult result = builder.build(rectangleImage(), options);
    if (!result.ok || !result.model.valid) {
        return fail(errorMessage, QStringLiteral("Mask template build failed: %1").arg(QString::fromStdString(result.message)));
    }
    if (result.model.bbox0 != cv::Rect(30, 40, 40, 20)) {
        return fail(errorMessage, QStringLiteral("Mask template bbox is incorrect"));
    }
    if (!result.model.rectangle2.isValid()
        || std::abs(rectangle2LongSide(result.model.rectangle2) - 39.0) > 2.0
        || std::abs(rectangle2ShortSide(result.model.rectangle2) - 19.0) > 2.0) {
        return fail(errorMessage, QStringLiteral("Mask template rectangle2 is incorrect"));
    }
    if (!near(result.model.foregroundArea0, 800.0, 0.0) || !near(result.model.fillRatio, 1.0, 1.0e-6)) {
        return fail(errorMessage, QStringLiteral("Mask template area/fill ratio is incorrect"));
    }
    if (result.model.pointCount() < testParams().templateEdge.minEdgePointCount || !checkDirections(result.model)) {
        return fail(errorMessage, QStringLiteral("Mask template points are invalid"));
    }
    for (const ShapePoint& point : result.model.points) {
        const cv::Point2f imagePoint = point.p + result.model.center0;
        if (!Geometry::containsPoint(cv::Rect(0, 0, 100, 100), imagePoint)) {
            return fail(errorMessage, QStringLiteral("ShapePoint is not centered correctly"));
        }
    }
    return true;
}

bool testWholeImageNoMask(QString* errorMessage)
{
    TemplateBuildOptions options;
    options.name = "whole-image";
    options.useSegmentationWhenMaskEmpty = false;
    TemplateBuilder builder(testParams());
    const TemplateBuildResult result = builder.build(rectangleImage(), options);
    if (!result.ok || result.model.bbox0 != cv::Rect(0, 0, 100, 100) || result.model.pointCount() < testParams().templateEdge.minEdgePointCount) {
        return fail(errorMessage, QStringLiteral("Whole-image no-mask build failed"));
    }
    return true;
}

bool testRoiMask(QString* errorMessage)
{
    cv::Mat image(100, 100, CV_8UC1, cv::Scalar(0));
    image(cv::Rect(30, 30, 20, 20)).setTo(180);
    cv::Mat mask(50, 50, CV_8UC1, cv::Scalar(0));
    mask(cv::Rect(10, 10, 20, 20)).setTo(255);

    TemplateBuildOptions options;
    options.name = "roi-mask";
    options.roi0 = cv::Rect(20, 20, 50, 50);
    options.mask0 = mask;
    TemplateBuilder builder(testParams());
    const TemplateBuildResult result = builder.build(image, options);
    if (!result.ok) {
        return fail(errorMessage, QStringLiteral("ROI mask build failed"));
    }
    if (result.model.bbox0 != cv::Rect(30, 30, 20, 20)) {
        return fail(errorMessage, QStringLiteral("ROI mask bbox is not in template image coordinates"));
    }
    for (const ShapePoint& point : result.model.points) {
        const cv::Point2f imagePoint = point.p + result.model.center0;
        if (!Geometry::containsPoint(cv::Rect(20, 20, 50, 50), imagePoint)) {
            return fail(errorMessage, QStringLiteral("ROI mask point is not in image-coordinate ROI"));
        }
    }
    return true;
}

bool testLargestForegroundRegion(QString* errorMessage)
{
    cv::Mat image(120, 120, CV_8UC1, cv::Scalar(0));
    image(cv::Rect(10, 10, 12, 12)).setTo(220);
    image(cv::Rect(50, 40, 42, 30)).setTo(220);

    ShapeMatchParams params = testParams();
    params.templateEdge.minEdgePointCount = 8;
    TemplateBuildOptions options;
    options.name = "largest-region";
    options.useSegmentationWhenMaskEmpty = true;
    options.keepLargestForegroundRegion = true;

    TemplateBuilder builder(params);
    const TemplateBuildResult result = builder.build(image, options);
    if (!result.ok) {
        return fail(errorMessage, QStringLiteral("Largest foreground region build failed: %1").arg(QString::fromStdString(result.message)));
    }
    if (result.model.bbox0 != cv::Rect(50, 40, 42, 30)) {
        return fail(errorMessage, QStringLiteral("Largest foreground region bbox is incorrect"));
    }
    if (!near(result.model.foregroundArea0, 1260.0, 0.0)) {
        return fail(errorMessage, QStringLiteral("Largest foreground region area is incorrect"));
    }
    return true;
}

bool testVerticalEdgeDirection(QString* errorMessage)
{
    cv::Mat image(80, 100, CV_8UC1, cv::Scalar(20));
    image(cv::Rect(50, 10, 30, 60)).setTo(220);

    ShapeMatchParams params = testParams();
    params.templateEdge.minEdgePointCount = 5;
    TemplateBuildOptions options;
    options.name = "vertical-edge";
    options.useSegmentationWhenMaskEmpty = true;
    TemplateBuilder builder(params);
    const TemplateBuildResult result = builder.build(image, options);
    if (!result.ok) {
        return fail(errorMessage, QStringLiteral("Vertical edge build failed"));
    }

    int positiveXNormals = 0;
    int darkToBright = 0;
    int checked = 0;
    for (const ShapePoint& point : result.model.points) {
        const cv::Point2f imagePoint = point.p + result.model.center0;
        if (std::abs(imagePoint.x - 49.5f) > 3.0f) {
            continue;
        }
        ++checked;
        if (point.n.x > 0.7f) {
            ++positiveXNormals;
        }
        if (point.polarity > 0) {
            ++darkToBright;
        }
    }
    if (checked == 0 || positiveXNormals * 2 < checked || darkToBright * 2 < checked) {
        return fail(errorMessage, QStringLiteral("Vertical edge normal or polarity is incorrect"));
    }
    return true;
}

bool testInvalidInputs(QString* errorMessage)
{
    TemplateBuilder builder(testParams());
    if (builder.build(cv::Mat()).ok) {
        return fail(errorMessage, QStringLiteral("Empty image should fail"));
    }
    TemplateBuildOptions badRoi;
    badRoi.roi0 = cv::Rect(200, 200, 10, 10);
    if (builder.build(rectangleImage(), badRoi).ok) {
        return fail(errorMessage, QStringLiteral("Empty ROI intersection should fail"));
    }
    TemplateBuildOptions badMask;
    badMask.mask0 = cv::Mat(7, 9, CV_8UC1, cv::Scalar(255));
    if (builder.build(rectangleImage(), badMask).ok) {
        return fail(errorMessage, QStringLiteral("Mismatched mask size should fail"));
    }
    ShapeMatchParams badParams = testParams();
    badParams.templateEdge.cannyLow = 90.0;
    badParams.templateEdge.cannyHigh = 20.0;
    TemplateBuilder badBuilder(badParams);
    const TemplateBuildResult badResult = badBuilder.build(rectangleImage());
    if (badResult.ok || badResult.validation.ok) {
        return fail(errorMessage, QStringLiteral("Invalid canny thresholds should fail validation"));
    }
    return true;
}

bool testJsonRoundTrip(QString* errorMessage)
{
    TemplateBuildOptions options;
    options.name = "json";
    options.mask0 = rectangleMask();
    TemplateBuilder builder(testParams());
    const TemplateBuildResult result = builder.build(rectangleImage(), options);
    if (!result.ok) {
        return fail(errorMessage, QStringLiteral("JSON source model build failed"));
    }
    const TemplateModel copy = TemplateModel::fromJson(result.model.toJson());
    if (copy.pointCount() != result.model.pointCount()
        || copy.bbox0 != result.model.bbox0
        || !near(copy.center0.x, result.model.center0.x, 1.0e-6)
        || copy.orientationHist.size() != result.model.orientationHist.size()
        || copy.curvatureHist.size() != result.model.curvatureHist.size()) {
        return fail(errorMessage, QStringLiteral("TemplateModel JSON round-trip failed"));
    }
    return true;
}

} // namespace

bool templateBuilderPhase1SelfTest(QString* errorMessage)
{
    std::cout << "  mask template" << std::endl;
    if (!testMaskTemplate(errorMessage)) {
        return false;
    }
    std::cout << "  whole image no mask" << std::endl;
    if (!testWholeImageNoMask(errorMessage)) {
        return false;
    }
    std::cout << "  roi mask" << std::endl;
    if (!testRoiMask(errorMessage)) {
        return false;
    }
    std::cout << "  largest foreground region" << std::endl;
    if (!testLargestForegroundRegion(errorMessage)) {
        return false;
    }
    std::cout << "  vertical edge" << std::endl;
    if (!testVerticalEdgeDirection(errorMessage)) {
        return false;
    }
    std::cout << "  invalid inputs" << std::endl;
    if (!testInvalidInputs(errorMessage)) {
        return false;
    }
    std::cout << "  json round trip" << std::endl;
    if (!testJsonRoundTrip(errorMessage)) {
        return false;
    }
    if (errorMessage) {
        errorMessage->clear();
    }
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

#include "VisionTools/Matching/ImagePreprocessor.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"
#include "VisionTools/Matching/ShapeMatchImageUtils.h"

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
    params.level2Edge.gaussianSigma = 0.8;
    params.level2Edge.cannyLow = 10.0;
    params.level2Edge.cannyHigh = 40.0;
    params.level2Edge.sobelAperture = 3;
    params.segmentation.candidateMaskSource = CandidateMaskSource::EdgeStrength;
    params.segmentation.thresholdLow = 10;
    params.segmentation.thresholdHigh = 255;
    params.segmentation.morphOpenSize = 0;
    params.segmentation.morphCloseSize = 0;
    params.enableDebug = true;
    return params;
}

cv::Mat rectangleImage(int width = 64, int height = 64)
{
    cv::Mat image(height, width, CV_8UC1, cv::Scalar(0));
    image(cv::Rect(width / 4, height / 4, width / 2, height / 2)).setTo(220);
    return image;
}

bool testRejectsNonGray8Input(QString* errorMessage)
{
    const ImagePreprocessor preprocessor(testParams());
    if (preprocessor.preprocess(cv::Mat(12, 13, CV_8UC1, cv::Scalar(17))).ok == false) {
        return fail(errorMessage, QStringLiteral("CV_8UC1 grayscale input should be accepted"));
    }
    if (preprocessor.preprocess(cv::Mat(12, 13, CV_8UC3, cv::Scalar(10, 20, 30))).ok) {
        return fail(errorMessage, QStringLiteral("CV_8UC3 input should be rejected"));
    }
    if (preprocessor.preprocess(cv::Mat(12, 13, CV_16UC1, cv::Scalar(1200))).ok) {
        return fail(errorMessage, QStringLiteral("CV_16UC1 input should be rejected"));
    }
    return true;
}

bool testPyramidSize(QString* errorMessage)
{
    ImagePreprocessor preprocessor(testParams());
    PreprocessOptions options;
    options.enableDebug = true;
    const ImagePreprocessResult result = preprocessor.preprocess(cv::Mat(80, 100, CV_8UC1, cv::Scalar(50)), options);
    if (!result.ok) {
        return fail(errorMessage, QStringLiteral("100x80 pyramid preprocess failed: %1").arg(QString::fromStdString(result.message)));
    }
    if (result.pyramid.gray0.size() != cv::Size(100, 80)
        || result.pyramid.gray1.size() != cv::Size(50, 40)
        || result.pyramid.gray2.size() != cv::Size(25, 20)
        || !result.pyramid.geometry.isValid()) {
        return fail(errorMessage, QStringLiteral("100x80 pyramid sizes are incorrect"));
    }
    const cv::Point2f mapped = Geometry::mapPoint({5.0f, 5.0f}, result.pyramid.geometry.level2ToLevel0);
    if (!near(mapped.x, 20.0, 1.0e-6) || !near(mapped.y, 20.0, 1.0e-6)) {
        return fail(errorMessage, QStringLiteral("Level2 to Level0 scale mapping is incorrect"));
    }
    return true;
}

bool testOddPyramidSize(QString* errorMessage)
{
    ImagePreprocessor preprocessor(testParams());
    const ImagePreprocessResult result = preprocessor.preprocess(cv::Mat(79, 101, CV_8UC1, cv::Scalar(50)));
    if (!result.ok || !result.pyramid.geometry.isValid()) {
        return fail(errorMessage, QStringLiteral("Odd-size pyramid preprocess failed"));
    }
    const double expectedScaleX = 101.0 / static_cast<double>(result.pyramid.gray2.cols);
    const double expectedScaleY = 79.0 / static_cast<double>(result.pyramid.gray2.rows);
    if (!near(result.pyramid.geometry.level2ToLevel0.sx, expectedScaleX, 1.0e-9)
        || !near(result.pyramid.geometry.level2ToLevel0.sy, expectedScaleY, 1.0e-9)) {
        return fail(errorMessage, QStringLiteral("Odd-size pyramid scale does not use actual dimensions"));
    }
    if (near(result.pyramid.geometry.level2ToLevel0.sx, 4.0, 1.0e-12)
        && near(result.pyramid.geometry.level2ToLevel0.sy, 4.0, 1.0e-12)) {
        return fail(errorMessage, QStringLiteral("Odd-size pyramid scale appears hardcoded to 4"));
    }
    return true;
}

bool testCandidateMask(QString* errorMessage)
{
    ImagePreprocessor preprocessor(testParams());
    ImagePreprocessResult result = preprocessor.preprocess(rectangleImage());
    if (!result.ok
        || result.level2.edgeStrength2.empty()
        || result.level2.edgeStrength2.type() != CV_8UC1
        || result.level2.candidateMask2.empty()
        || result.level2.candidateMask2.type() != CV_8UC1
        || result.level2.thresholdMask2.empty()
        || result.level2.thresholdMask2.type() != CV_8UC1
        || cv::countNonZero(result.level2.candidateMask2) <= 0
        || cv::countNonZero(result.level2.thresholdMask2 != result.level2.candidateMask2) != 0) {
        return fail(errorMessage, QStringLiteral("Level2 edge strength candidate mask is invalid"));
    }
    return true;
}

bool testLevel2Edge(QString* errorMessage)
{
    ImagePreprocessor preprocessor(testParams());
    const ImagePreprocessResult result = preprocessor.preprocess(rectangleImage(96, 96));
    if (!result.ok || result.level2.edgeBinary2.empty()
        || result.level2.edgeStrength2.empty()
        || result.level2.edge2.empty()
        || result.level2.edgeBinary2.type() != CV_8UC1
        || result.level2.edgeStrength2.type() != CV_8UC1
        || result.level2.edge2.type() != CV_8UC1
        || result.level2.edgeBinary2.size() != result.pyramid.gray2.size()
        || result.level2.edgeStrength2.size() != result.pyramid.gray2.size()
        || cv::countNonZero(result.level2.edgeBinary2) <= 0
        || cv::countNonZero(result.level2.edgeStrength2) <= 0) {
        return fail(errorMessage, QStringLiteral("Level2 edge image is invalid"));
    }
    return true;
}

bool testInvalidParameters(QString* errorMessage)
{
    cv::Mat image = rectangleImage();

    ShapeMatchParams badEdge = testParams();
    badEdge.level2Edge.cannyLow = 50.0;
    badEdge.level2Edge.cannyHigh = 10.0;
    ImagePreprocessResult result = ImagePreprocessor(badEdge).preprocess(image);
    if (result.ok || result.validation.ok) {
        return fail(errorMessage, QStringLiteral("Invalid Canny thresholds should fail"));
    }

    ShapeMatchParams badSegmentation = testParams();
    badSegmentation.segmentation.thresholdLow = 200;
    badSegmentation.segmentation.thresholdHigh = 100;
    result = ImagePreprocessor(badSegmentation).preprocess(image);
    if (result.ok || result.validation.ok) {
        return fail(errorMessage, QStringLiteral("Invalid segmentation threshold range should fail"));
    }

    PreprocessOptions badOptions;
    badOptions.claheClipLimit = 0.0;
    result = ImagePreprocessor(testParams()).preprocess(image, badOptions);
    if (result.ok || result.validation.ok) {
        return fail(errorMessage, QStringLiteral("Invalid CLAHE clip limit should fail"));
    }
    return true;
}

bool testDebugData(QString* errorMessage)
{
    ShapeMatchParams params = testParams();
    params.enableDebug = true;
    PreprocessOptions options;
    options.enableDebug = true;
    const ImagePreprocessResult debugResult = ImagePreprocessor(params).preprocess(rectangleImage(), options);
    if (!debugResult.ok
        || debugResult.debug.inputGray0.empty()
        || debugResult.debug.gray1.empty()
        || debugResult.debug.gray2.empty()
        || debugResult.debug.level2EdgeStrength.empty()
        || debugResult.debug.level2EdgeBinary.empty()
        || debugResult.debug.level2CandidateMask.empty()
        || debugResult.debug.level2Edge.empty()
        || debugResult.debug.level2ThresholdMask.empty()) {
        return fail(errorMessage, QStringLiteral("Debug data was not populated"));
    }

    params.enableDebug = false;
    options.enableDebug = false;
    const ImagePreprocessResult noDebugResult = ImagePreprocessor(params).preprocess(rectangleImage(), options);
    if (!noDebugResult.ok
        || noDebugResult.pyramid.empty()
        || noDebugResult.level2.edge2.empty()
        || noDebugResult.level2.edgeStrength2.empty()
        || noDebugResult.level2.candidateMask2.empty()
        || noDebugResult.level2.thresholdMask2.empty()
        || !noDebugResult.debug.inputGray0.empty()
        || !noDebugResult.debug.gray1.empty()
        || !noDebugResult.debug.level2Edge.empty()
        || !noDebugResult.debug.level2CandidateMask.empty()) {
        return fail(errorMessage, QStringLiteral("Debug disable behavior is incorrect"));
    }
    return true;
}

bool testDebugDataSettersAndClear(QString* errorMessage)
{
    for (int i = 0; i < 100; ++i) {
        ImagePreprocessDebugData debug;
        const cv::Mat inputGray0(8, 8, CV_8UC1, cv::Scalar(10 + i % 10));
        const cv::Mat gray1(8, 8, CV_8UC1, cv::Scalar(20 + i % 10));
        const cv::Mat gray2(8, 8, CV_8UC1, cv::Scalar(30 + i % 10));
        const cv::Mat edgeStrength(8, 8, CV_8UC1, cv::Scalar(40 + i % 10));
        const cv::Mat edgeBinary(8, 8, CV_8UC1, cv::Scalar(50 + i % 10));
        const cv::Mat candidateMask(8, 8, CV_8UC1, cv::Scalar(60 + i % 10));
        const cv::Mat thresholdMask(8, 8, CV_8UC1, cv::Scalar(70 + i % 10));

        debug.setInputGray0(inputGray0);
        debug.setGray1(gray1);
        debug.setGray2(gray2);
        debug.setLevel2EdgeStrength(edgeStrength);
        debug.setLevel2EdgeBinary(edgeBinary);
        debug.setLevel2CandidateMask(candidateMask);
        debug.setLevel2ThresholdMask(thresholdMask);

        if (debug.inputGray0.empty()
            || debug.gray1.empty()
            || debug.gray2.empty()
            || debug.level2EdgeStrength.empty()
            || debug.level2EdgeBinary.empty()
            || debug.level2CandidateMask.empty()
            || debug.level2ThresholdMask.empty()) {
            return fail(errorMessage, QStringLiteral("ImagePreprocessDebugData setter left a debug Mat empty"));
        }
        if (debug.inputGray0.data == inputGray0.data
            || debug.level2EdgeStrength.data == edgeStrength.data
            || debug.level2EdgeBinary.data == edgeBinary.data
            || debug.level2CandidateMask.data == candidateMask.data
            || debug.level2ThresholdMask.data == thresholdMask.data) {
            return fail(errorMessage, QStringLiteral("ImagePreprocessDebugData setter did not clone input Mat"));
        }

        const ImagePreprocessDebugData copied = debug;
        if (copied.level2EdgeStrength.empty()
            || copied.level2EdgeBinary.empty()
            || copied.level2CandidateMask.empty()
            || copied.level2ThresholdMask.empty()
            || copied.level2EdgeStrength.data == debug.level2EdgeStrength.data
            || copied.level2EdgeBinary.data == debug.level2EdgeBinary.data
            || copied.level2CandidateMask.data == debug.level2CandidateMask.data
            || copied.level2ThresholdMask.data == debug.level2ThresholdMask.data) {
            return fail(errorMessage, QStringLiteral("ImagePreprocessDebugData copy did not deep-copy debug Mats"));
        }

        debug.clear();
        if (!debug.inputGray0.empty()
            || !debug.gray1.empty()
            || !debug.gray2.empty()
            || !debug.level2EdgeStrength.empty()
            || !debug.level2EdgeBinary.empty()
            || !debug.level2CandidateMask.empty()
            || !debug.level2ThresholdMask.empty()) {
            return fail(errorMessage, QStringLiteral("ImagePreprocessDebugData clear left a debug Mat populated"));
        }
    }
    return true;
}

bool testPreprocessDebugOffOn(QString* errorMessage)
{
    ShapeMatchParams params = testParams();
    cv::Mat image = rectangleImage(96, 96);

    params.enableDebug = false;
    PreprocessOptions options;
    options.enableDebug = false;
    ImagePreprocessResult result = ImagePreprocessor(params).preprocess(image, options);
    if (!result.ok
        || result.level2.edgeStrength2.empty()
        || result.level2.edgeBinary2.empty()
        || result.level2.candidateMask2.empty()
        || result.level2.thresholdMask2.empty()
        || !result.debug.level2EdgeStrength.empty()
        || !result.debug.level2EdgeBinary.empty()
        || !result.debug.level2CandidateMask.empty()
        || !result.debug.level2ThresholdMask.empty()) {
        return fail(errorMessage, QStringLiteral("Preprocess debug-off behavior is incorrect"));
    }

    params.enableDebug = true;
    options.enableDebug = true;
    result = ImagePreprocessor(params).preprocess(image, options);
    if (!result.ok
        || result.debug.level2EdgeStrength.empty()
        || result.debug.level2EdgeBinary.empty()
        || result.debug.level2CandidateMask.empty()
        || result.debug.level2ThresholdMask.empty()) {
        return fail(errorMessage, QStringLiteral("Preprocess debug-on Level2 debug Mats are not populated"));
    }
    return true;
}

} // namespace

bool imagePreprocessorPhase2SelfTest(QString* errorMessage)
{
    std::cout << "  reject non-gray8 input" << std::endl;
    if (!testRejectsNonGray8Input(errorMessage)) {
        return false;
    }
    std::cout << "  pyramid size" << std::endl;
    if (!testPyramidSize(errorMessage)) {
        return false;
    }
    std::cout << "  odd pyramid size" << std::endl;
    if (!testOddPyramidSize(errorMessage)) {
        return false;
    }
    std::cout << "  edge strength candidate mask" << std::endl;
    if (!testCandidateMask(errorMessage)) {
        return false;
    }
    std::cout << "  level2 edge" << std::endl;
    if (!testLevel2Edge(errorMessage)) {
        return false;
    }
    std::cout << "  invalid parameters" << std::endl;
    if (!testInvalidParameters(errorMessage)) {
        return false;
    }
    std::cout << "  debug data" << std::endl;
    if (!testDebugData(errorMessage)) {
        return false;
    }
    std::cout << "  debug data setters and clear" << std::endl;
    if (!testDebugDataSettersAndClear(errorMessage)) {
        return false;
    }
    std::cout << "  preprocess debug off/on" << std::endl;
    if (!testPreprocessDebugOffOn(errorMessage)) {
        return false;
    }
    if (errorMessage) {
        errorMessage->clear();
    }
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

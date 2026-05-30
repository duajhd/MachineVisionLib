#include "VisionTools/Matching/ImagePreprocessor.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"
#include "VisionTools/Matching/ShapeMatchImageUtils.h"

#include <QElapsedTimer>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace VisionTools::Matching::ShapeMatch {
namespace {

void setFailure(ImagePreprocessResult& result, const QString& message, const QElapsedTimer& timer)
{
    result.ok = false;
    result.message = message.toStdString();
    result.validation.addError(message);
    result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
}

bool validateInputs(const cv::Mat& image,
                    const PreprocessOptions& options,
                    const ShapeMatchParams& params,
                    ValidationResult& validation)
{
    if (image.empty()) {
        validation.addError(QStringLiteral("Input image is empty"));
    } else {
        if (image.cols <= 0 || image.rows <= 0) {
            validation.addError(QStringLiteral("Input image size is invalid"));
        }
        if (image.type() != CV_8UC1) {
            validation.addError(QStringLiteral("Input image must already be CV_8UC1 grayscale"));
        }
    }

    if (params.level2Edge.cannyLow >= params.level2Edge.cannyHigh) {
        validation.addError(QStringLiteral("level2Edge.cannyLow must be smaller than cannyHigh"));
    }
    EdgeExtractParam edge = params.level2Edge;
    edge.normalize();
    if (!edge.isValid()) {
        validation.addError(QStringLiteral("level2Edge parameters are invalid"));
    }
    if (params.segmentation.thresholdLow > params.segmentation.thresholdHigh) {
        validation.addError(QStringLiteral("segmentation.thresholdLow must be <= thresholdHigh"));
    }
    SegmentationParam segmentation = params.segmentation;
    segmentation.normalize();
    if (!segmentation.isValid()) {
        validation.addError(QStringLiteral("segmentation parameters are invalid"));
    }

    if (!(std::isfinite(options.claheClipLimit) && options.claheClipLimit > 0.0)) {
        validation.addError(QStringLiteral("claheClipLimit must be > 0"));
    }
    if (options.claheTileGridSize.width <= 0 || options.claheTileGridSize.height <= 0) {
        validation.addError(QStringLiteral("claheTileGridSize must be positive"));
    }
    if (!(std::isfinite(options.pyramidBlurSigma) && options.pyramidBlurSigma >= 0.0)) {
        validation.addError(QStringLiteral("pyramidBlurSigma must be >= 0"));
    }
    return validation.ok;
}

cv::Mat thresholdSource(const cv::Mat& gray2,
                        const cv::Mat& edgeStrength2,
                        const cv::Mat& edgeBinary2,
                        CandidateMaskSource source)
{
    switch (source) {
    case CandidateMaskSource::GrayIntensity:
        return gray2;
    case CandidateMaskSource::EdgeStrength:
        return edgeStrength2;
    case CandidateMaskSource::CannyBinary:
        return edgeBinary2;
    }
    return {};
}

cv::Mat buildCandidateMask2(const cv::Mat& gray2,
                            const cv::Mat& edgeStrength2,
                            const cv::Mat& edgeBinary2,
                            const SegmentationParam& segmentation,
                            bool applyMorphology,
                            ValidationResult* validation)
{
    const cv::Mat source = thresholdSource(gray2, edgeStrength2, edgeBinary2, segmentation.candidateMaskSource);
    if (source.empty() || source.type() != CV_8UC1) {
        return {};
    }

    cv::Mat mask;
    cv::inRange(source, cv::Scalar(segmentation.thresholdLow), cv::Scalar(segmentation.thresholdHigh), mask);
    if (segmentation.invert) {
        cv::bitwise_not(mask, mask);
    }
    if (validation && segmentation.mode != ThresholdMode::Fixed
        && segmentation.candidateMaskSource != CandidateMaskSource::GrayIntensity) {
        validation->addWarning(QStringLiteral("candidate mask source is edge-based; threshold mode is treated as Fixed interval threshold"));
    }
    if (validation && segmentation.mode == ThresholdMode::Adaptive && segmentation.candidateMaskSource == CandidateMaskSource::GrayIntensity
        && (gray2.cols < 3 || gray2.rows < 3)) {
        validation->addWarning(QStringLiteral("Adaptive threshold fell back to Fixed because level2 is too small"));
    }

    if (applyMorphology) {
        const int openSize = ImageUtils::normalizeOddKernelSize(segmentation.morphOpenSize);
        const int closeSize = ImageUtils::normalizeOddKernelSize(segmentation.morphCloseSize);
        if (validation && segmentation.morphOpenSize > 0 && openSize != segmentation.morphOpenSize) {
            validation->addWarning(QStringLiteral("morphOpenSize was rounded up to an odd kernel size"));
        }
        if (validation && segmentation.morphCloseSize > 0 && closeSize != segmentation.morphCloseSize) {
            validation->addWarning(QStringLiteral("morphCloseSize was rounded up to an odd kernel size"));
        }
        mask = ImageUtils::applyMorphOpenClose(mask, openSize, closeSize);
    }
    return mask;
}

PyramidImageSet buildThreeLevelPyramid(const cv::Mat& gray0)
{
    PyramidImageSet pyramid;
    if (gray0.empty() || gray0.type() != CV_8UC1) {
        return pyramid;
    }
    pyramid.gray0 = gray0.clone();
    cv::pyrDown(pyramid.gray0, pyramid.gray1);
    cv::pyrDown(pyramid.gray1, pyramid.gray2);
    pyramid.geometry = PyramidInfo::fromSizes(pyramid.gray0.size(), pyramid.gray1.size(), pyramid.gray2.size());
    return pyramid;
}

QString candidateMaskSourceName(CandidateMaskSource source)
{
    switch (source) {
    case CandidateMaskSource::GrayIntensity:
        return QStringLiteral("GrayIntensity");
    case CandidateMaskSource::EdgeStrength:
        return QStringLiteral("EdgeStrength");
    case CandidateMaskSource::CannyBinary:
        return QStringLiteral("CannyBinary");
    }
    return QStringLiteral("EdgeStrength");
}

void setDebugMetadata(ImagePreprocessDebugData& debug, const PyramidInfo& geometry, CandidateMaskSource source)
{
    debug.metadata.insert(QStringLiteral("level0Width"), geometry.level0Size.width);
    debug.metadata.insert(QStringLiteral("level0Height"), geometry.level0Size.height);
    debug.metadata.insert(QStringLiteral("level1Width"), geometry.level1Size.width);
    debug.metadata.insert(QStringLiteral("level1Height"), geometry.level1Size.height);
    debug.metadata.insert(QStringLiteral("level2Width"), geometry.level2Size.width);
    debug.metadata.insert(QStringLiteral("level2Height"), geometry.level2Size.height);
    debug.metadata.insert(QStringLiteral("level2ToLevel0ScaleX"), geometry.level2ToLevel0.sx);
    debug.metadata.insert(QStringLiteral("level2ToLevel0ScaleY"), geometry.level2ToLevel0.sy);
    debug.metadata.insert(QStringLiteral("level0ToLevel2ScaleX"), geometry.level0ToLevel2.sx);
    debug.metadata.insert(QStringLiteral("level0ToLevel2ScaleY"), geometry.level0ToLevel2.sy);
    debug.metadata.insert(QStringLiteral("candidateMaskSource"), candidateMaskSourceName(source));
    debug.metadata.insert(QStringLiteral("level2CandidateMaskDisplayName"), QStringLiteral("Level2 Candidate Mask"));
}

} // namespace

PyramidImageSet::PyramidImageSet() = default;
PyramidImageSet::PyramidImageSet(const PyramidImageSet& other) = default;
PyramidImageSet::PyramidImageSet(PyramidImageSet&& other) noexcept = default;
PyramidImageSet& PyramidImageSet::operator=(const PyramidImageSet& other) = default;
PyramidImageSet& PyramidImageSet::operator=(PyramidImageSet&& other) noexcept = default;
PyramidImageSet::~PyramidImageSet() = default;

bool PyramidImageSet::empty() const
{
    return gray0.empty() || gray1.empty() || gray2.empty();
}

void PyramidImageSet::clear()
{
    gray0.release();
    gray1.release();
    gray2.release();
    geometry = {};
}

Level2PreprocessImages::Level2PreprocessImages() = default;
Level2PreprocessImages::Level2PreprocessImages(const Level2PreprocessImages& other) = default;
Level2PreprocessImages::Level2PreprocessImages(Level2PreprocessImages&& other) noexcept = default;
Level2PreprocessImages& Level2PreprocessImages::operator=(const Level2PreprocessImages& other) = default;
Level2PreprocessImages& Level2PreprocessImages::operator=(Level2PreprocessImages&& other) noexcept = default;
Level2PreprocessImages::~Level2PreprocessImages() = default;

void Level2PreprocessImages::clear()
{
    edge2.release();
    edgeStrength2.release();
    edgeBinary2.release();
    candidateMask2.release();
    thresholdMask2.release();
}

ImagePreprocessDebugData::ImagePreprocessDebugData() = default;
ImagePreprocessDebugData::ImagePreprocessDebugData(const ImagePreprocessDebugData& other)
    : inputGray0(other.inputGray0.clone())
    , normalizedGray0(other.normalizedGray0.clone())
    , gray1(other.gray1.clone())
    , gray2(other.gray2.clone())
    , level2EdgeStrength(other.level2EdgeStrength.clone())
    , level2EdgeBinary(other.level2EdgeBinary.clone())
    , level2CandidateMask(other.level2CandidateMask.clone())
    , level2Edge(other.level2Edge.clone())
    , level2ThresholdMask(other.level2ThresholdMask.clone())
    , metadata(other.metadata)
{
}
ImagePreprocessDebugData::ImagePreprocessDebugData(ImagePreprocessDebugData&& other) noexcept = default;
ImagePreprocessDebugData& ImagePreprocessDebugData::operator=(const ImagePreprocessDebugData& other)
{
    if (this == &other) {
        return *this;
    }
    inputGray0 = other.inputGray0.clone();
    normalizedGray0 = other.normalizedGray0.clone();
    gray1 = other.gray1.clone();
    gray2 = other.gray2.clone();
    level2EdgeStrength = other.level2EdgeStrength.clone();
    level2EdgeBinary = other.level2EdgeBinary.clone();
    level2CandidateMask = other.level2CandidateMask.clone();
    level2Edge = other.level2Edge.clone();
    level2ThresholdMask = other.level2ThresholdMask.clone();
    metadata = other.metadata;
    return *this;
}
ImagePreprocessDebugData& ImagePreprocessDebugData::operator=(ImagePreprocessDebugData&& other) noexcept = default;
ImagePreprocessDebugData::~ImagePreprocessDebugData() = default;

void ImagePreprocessDebugData::clear()
{
    inputGray0.release();
    normalizedGray0.release();
    gray1.release();
    gray2.release();
    level2EdgeStrength.release();
    level2EdgeBinary.release();
    level2CandidateMask.release();
    level2Edge.release();
    level2ThresholdMask.release();
    metadata = {};
}

void ImagePreprocessDebugData::setInputGray0(const cv::Mat& mat) { inputGray0 = mat.clone(); }
void ImagePreprocessDebugData::setNormalizedGray0(const cv::Mat& mat) { normalizedGray0 = mat.clone(); }
void ImagePreprocessDebugData::setGray1(const cv::Mat& mat) { gray1 = mat.clone(); }
void ImagePreprocessDebugData::setGray2(const cv::Mat& mat) { gray2 = mat.clone(); }
void ImagePreprocessDebugData::setLevel2EdgeStrength(const cv::Mat& mat) { level2EdgeStrength = mat.clone(); }
void ImagePreprocessDebugData::setLevel2EdgeBinary(const cv::Mat& mat) { level2EdgeBinary = mat.clone(); }
void ImagePreprocessDebugData::setLevel2CandidateMask(const cv::Mat& mat) { level2CandidateMask = mat.clone(); }
void ImagePreprocessDebugData::setLevel2Edge(const cv::Mat& mat) { level2Edge = mat.clone(); }
void ImagePreprocessDebugData::setLevel2ThresholdMask(const cv::Mat& mat) { level2ThresholdMask = mat.clone(); }

ImagePreprocessResult::ImagePreprocessResult() = default;
ImagePreprocessResult::ImagePreprocessResult(const ImagePreprocessResult& other) = default;
ImagePreprocessResult::ImagePreprocessResult(ImagePreprocessResult&& other) noexcept = default;
ImagePreprocessResult& ImagePreprocessResult::operator=(const ImagePreprocessResult& other) = default;
ImagePreprocessResult& ImagePreprocessResult::operator=(ImagePreprocessResult&& other) noexcept = default;
ImagePreprocessResult::~ImagePreprocessResult() = default;

ImagePreprocessor::ImagePreprocessor()
    : params_(ShapeMatchParams::defaultParams())
{
}

ImagePreprocessor::ImagePreprocessor(const ShapeMatchParams& params)
    : params_(params)
{
}

void ImagePreprocessor::setParams(const ShapeMatchParams& params)
{
    params_ = params;
}

const ShapeMatchParams& ImagePreprocessor::params() const
{
    return params_;
}

ImagePreprocessResult ImagePreprocessor::preprocess(const cv::Mat& inputImage, const PreprocessOptions& options) const
{
    QElapsedTimer timer;
    timer.start();

    ImagePreprocessResult result;
    if (!validateInputs(inputImage, options, params_, result.validation)) {
        result.message = result.validation.message().toStdString();
        result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
        return result;
    }

    ShapeMatchParams params = params_;
    params.normalize();
    const bool wantDebug = options.enableDebug || params.enableDebug;

    const cv::Mat rawGray0 = inputImage.clone();
    if (wantDebug) {
        result.debug.setInputGray0(rawGray0);
    }

    cv::Mat gray0 = rawGray0.clone();
    if (options.normalizeGray) {
        gray0 = ImageUtils::normalizeToGray8(gray0);
    }
    if (options.useClahe) {
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(options.claheClipLimit, options.claheTileGridSize);
        cv::Mat enhanced;
        clahe->apply(gray0, enhanced);
        gray0 = enhanced;
    }
    if (options.blurBeforePyramid && options.pyramidBlurSigma > 0.0) {
        gray0 = ImageUtils::gaussianBlurIfNeeded(gray0, options.pyramidBlurSigma);
    }
    if (gray0.empty() || gray0.type() != CV_8UC1) {
        setFailure(result, QStringLiteral("Level0 gray image preprocessing failed"), timer);
        return result;
    }
    if (wantDebug && (options.normalizeGray || options.useClahe || options.blurBeforePyramid)) {
        result.debug.setNormalizedGray0(gray0);
    }

    if (gray0.cols < 4 || gray0.rows < 4) {
        setFailure(result, QStringLiteral("Input image is too small for a three-level pyramid"), timer);
        return result;
    }

    result.pyramid = buildThreeLevelPyramid(gray0);
    if (result.pyramid.empty() || !result.pyramid.geometry.isValid()) {
        setFailure(result, QStringLiteral("Failed to build a valid three-level pyramid"), timer);
        return result;
    }
    if (result.pyramid.gray2.cols < 8 || result.pyramid.gray2.rows < 8) {
        result.validation.addWarning(QStringLiteral("Level2 image is smaller than 8x8; later coarse localization may be unstable"));
    }

    if (wantDebug) {
        result.debug.setGray1(result.pyramid.gray1);
        result.debug.setGray2(result.pyramid.gray2);
        setDebugMetadata(result.debug, result.pyramid.geometry, params.segmentation.candidateMaskSource);
    }

    if (options.buildLevel2Edge) {
        result.level2.edgeStrength2 = ImageUtils::buildEdgeStrength8(result.pyramid.gray2, params.level2Edge);
        result.level2.edgeBinary2 = ImageUtils::extractCannyEdgeBinary(result.pyramid.gray2, params.level2Edge);
        result.level2.edge2 = result.level2.edgeBinary2.clone();
        if (result.level2.edgeStrength2.empty() || result.level2.edgeBinary2.empty()) {
            setFailure(result, QStringLiteral("Failed to build Level2 edge image"), timer);
            return result;
        }
        if (wantDebug) {
            result.debug.setLevel2EdgeStrength(result.level2.edgeStrength2);
            result.debug.setLevel2EdgeBinary(result.level2.edgeBinary2);
            result.debug.setLevel2Edge(result.level2.edge2);
        }
    }

    if (options.buildLevel2ThresholdMask) {
        if (result.level2.edgeStrength2.empty()) {
            result.level2.edgeStrength2 = ImageUtils::buildEdgeStrength8(result.pyramid.gray2, params.level2Edge);
        }
        if (result.level2.edgeBinary2.empty()) {
            result.level2.edgeBinary2 = ImageUtils::extractCannyEdgeBinary(result.pyramid.gray2, params.level2Edge);
        }
        result.level2.candidateMask2 = buildCandidateMask2(result.pyramid.gray2,
                                                           result.level2.edgeStrength2,
                                                           result.level2.edgeBinary2,
                                                           params.segmentation,
                                                           options.applyThresholdMorphology,
                                                           &result.validation);
        result.level2.thresholdMask2 = result.level2.candidateMask2.clone();
        if (result.level2.candidateMask2.empty()) {
            setFailure(result, QStringLiteral("Failed to build Level2 candidate mask"), timer);
            return result;
        }
        if (wantDebug) {
            if (result.debug.level2EdgeStrength.empty()) {
                result.debug.setLevel2EdgeStrength(result.level2.edgeStrength2);
            }
            if (result.debug.level2EdgeBinary.empty()) {
                result.debug.setLevel2EdgeBinary(result.level2.edgeBinary2);
            }
            result.debug.setLevel2CandidateMask(result.level2.candidateMask2);
            result.debug.setLevel2ThresholdMask(result.level2.thresholdMask2);
        }
    }

    result.ok = true;
    result.message = "ok";
    result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
    return result;
}

} // namespace VisionTools::Matching::ShapeMatch

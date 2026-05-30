#pragma once

#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/Matching/TemplateBuilder.h"
#include "VisionTools/VisionTools_global.h"

#include <QJsonObject>

#include <opencv2/core.hpp>

#include <string>

namespace VisionTools::Matching::ShapeMatch {

struct VISIONTOOLS_API PreprocessOptions
{
    bool normalizeGray = false;
    bool useClahe = false;
    double claheClipLimit = 2.0;
    cv::Size claheTileGridSize = cv::Size(8, 8);
    bool blurBeforePyramid = false;
    double pyramidBlurSigma = 0.0;
    bool buildLevel2Edge = true;
    bool buildLevel2ThresholdMask = true;
    bool applyThresholdMorphology = true;
    bool enableDebug = true;
};

struct VISIONTOOLS_API PyramidImageSet
{
    PyramidImageSet();
    PyramidImageSet(const PyramidImageSet& other);
    PyramidImageSet(PyramidImageSet&& other) noexcept;
    PyramidImageSet& operator=(const PyramidImageSet& other);
    PyramidImageSet& operator=(PyramidImageSet&& other) noexcept;
    ~PyramidImageSet();

    cv::Mat gray0;
    cv::Mat gray1;
    cv::Mat gray2;
    PyramidInfo geometry;

    bool empty() const;
    void clear();
};

struct VISIONTOOLS_API Level2PreprocessImages
{
    Level2PreprocessImages();
    Level2PreprocessImages(const Level2PreprocessImages& other);
    Level2PreprocessImages(Level2PreprocessImages&& other) noexcept;
    Level2PreprocessImages& operator=(const Level2PreprocessImages& other);
    Level2PreprocessImages& operator=(Level2PreprocessImages&& other) noexcept;
    ~Level2PreprocessImages();

    cv::Mat edge2;
    cv::Mat edgeStrength2;
    cv::Mat edgeBinary2;
    cv::Mat candidateMask2;
    cv::Mat thresholdMask2;

    void clear();
};

struct VISIONTOOLS_API ImagePreprocessDebugData
{
    ImagePreprocessDebugData();
    ImagePreprocessDebugData(const ImagePreprocessDebugData& other);
    ImagePreprocessDebugData(ImagePreprocessDebugData&& other) noexcept;
    ImagePreprocessDebugData& operator=(const ImagePreprocessDebugData& other);
    ImagePreprocessDebugData& operator=(ImagePreprocessDebugData&& other) noexcept;
    ~ImagePreprocessDebugData();

    cv::Mat inputGray0;
    cv::Mat normalizedGray0;
    cv::Mat gray1;
    cv::Mat gray2;
    cv::Mat level2EdgeStrength;
    cv::Mat level2EdgeBinary;
    cv::Mat level2CandidateMask;
    cv::Mat level2Edge;
    cv::Mat level2ThresholdMask;
    QJsonObject metadata;

    void clear();
    void setInputGray0(const cv::Mat& mat);
    void setNormalizedGray0(const cv::Mat& mat);
    void setGray1(const cv::Mat& mat);
    void setGray2(const cv::Mat& mat);
    void setLevel2EdgeStrength(const cv::Mat& mat);
    void setLevel2EdgeBinary(const cv::Mat& mat);
    void setLevel2CandidateMask(const cv::Mat& mat);
    void setLevel2Edge(const cv::Mat& mat);
    void setLevel2ThresholdMask(const cv::Mat& mat);
};

struct VISIONTOOLS_API ImagePreprocessResult
{
    ImagePreprocessResult();
    ImagePreprocessResult(const ImagePreprocessResult& other);
    ImagePreprocessResult(ImagePreprocessResult&& other) noexcept;
    ImagePreprocessResult& operator=(const ImagePreprocessResult& other);
    ImagePreprocessResult& operator=(ImagePreprocessResult&& other) noexcept;
    ~ImagePreprocessResult();

    bool ok = false;
    std::string message;
    PyramidImageSet pyramid;
    Level2PreprocessImages level2;
    ValidationResult validation;
    ImagePreprocessDebugData debug;
    double elapsedMs = 0.0;
};

class VISIONTOOLS_API ImagePreprocessor
{
public:
    ImagePreprocessor();
    explicit ImagePreprocessor(const ShapeMatchParams& params);

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    ImagePreprocessResult preprocess(const cv::Mat& inputImage,
                                     const PreprocessOptions& options = PreprocessOptions()) const;

private:
    ShapeMatchParams params_;
};

VISIONTOOLS_API bool imagePreprocessorPhase2SelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

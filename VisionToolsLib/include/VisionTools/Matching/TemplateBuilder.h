#pragma once

#include "VisionTools/Matching/ShapeMatchDebug.h"
#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

#include <optional>
#include <string>
#include <vector>

#include <QStringList>

namespace VisionTools::Matching::ShapeMatch {

struct VISIONTOOLS_API ValidationResult
{
    bool ok = true;
    QStringList errors;
    QStringList warnings;

    void addError(const QString& message);
    void addWarning(const QString& message);
    QString message() const;
};

struct VISIONTOOLS_API TemplateBuildOptions
{
    std::string name;
    std::optional<cv::Rect> roi0;
    cv::Mat mask0;
    bool useSegmentationWhenMaskEmpty = false;
    bool keepLargestForegroundRegion = false;
    bool applyMorphology = true;
    int edgeSupportDilateRadius = 2;
    float contrastSampleDistance = 1.5f;
    float polarityThreshold = 5.0f;
    int curvatureWindow = 5;
    int minContourLength = 8;
    int maxModelPoints = 0;
    bool buildContourModel = false;
    bool enableDebug = true;
};

struct VISIONTOOLS_API TemplateBuildDebugData
{
    TemplateBuildDebugData();
    TemplateBuildDebugData(const TemplateBuildDebugData& other);
    TemplateBuildDebugData(TemplateBuildDebugData&& other) noexcept;
    TemplateBuildDebugData& operator=(const TemplateBuildDebugData& other);
    TemplateBuildDebugData& operator=(TemplateBuildDebugData&& other) noexcept;
    ~TemplateBuildDebugData();

    cv::Mat gray0;
    cv::Mat foregroundMask0;
    cv::Mat edgeBinary0;
    cv::Mat edgeSupportMask0;
    cv::Mat gradientMagnitude0;
    cv::Rect bbox0;
    cv::Point2f center0;
    std::vector<cv::Point2f> rawEdgePoints0;
    std::vector<cv::Point2f> subpixelEdgePoints0;

    void clear();
    void setGray0(const cv::Mat& mat);
    void setForegroundMask0(const cv::Mat& mat);
    void setEdgeBinary0(const cv::Mat& mat);
    void setEdgeSupportMask0(const cv::Mat& mat);
    void setGradientMagnitude0(const cv::Mat& mat);
};

struct VISIONTOOLS_API TemplateBuildResult
{
    TemplateBuildResult();
    TemplateBuildResult(const TemplateBuildResult& other);
    TemplateBuildResult(TemplateBuildResult&& other) noexcept;
    TemplateBuildResult& operator=(const TemplateBuildResult& other);
    TemplateBuildResult& operator=(TemplateBuildResult&& other) noexcept;
    ~TemplateBuildResult();

    bool ok = false;
    std::string message;
    TemplateModel model;
    ValidationResult validation;
    TemplateBuildDebugData debug;
};

class VISIONTOOLS_API TemplateBuilder
{
public:
    TemplateBuilder();
    explicit TemplateBuilder(const ShapeMatchParams& params);

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    TemplateBuildResult build(const cv::Mat& templateImage,
                              const TemplateBuildOptions& options = TemplateBuildOptions()) const;

private:
    ShapeMatchParams params_;
};

VISIONTOOLS_API bool templateBuilderPhase1SelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

#pragma once

#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

#include <optional>

namespace VisionTools::Matching::ShapeMatch {

class VISIONTOOLS_API ShapeMatcher
{
public:
    ShapeMatcher();

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    void clearTemplate();
    void setTemplateModel(const TemplateModel& model);
    const TemplateModel* templateModel() const;

    MatchResult match(const cv::Mat& image) const;

private:
    ShapeMatchParams params_;
    std::optional<TemplateModel> templateModel_;
};

} // namespace VisionTools::Matching::ShapeMatch

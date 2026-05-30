#include "VisionTools/Matching/ShapeMatcher.h"

namespace VisionTools::Matching::ShapeMatch {

ShapeMatcher::ShapeMatcher()
    : params_(ShapeMatchParams::defaultParams())
{
}

void ShapeMatcher::setParams(const ShapeMatchParams& params)
{
    params_ = params;
    params_.normalize();
}

const ShapeMatchParams& ShapeMatcher::params() const
{
    return params_;
}

void ShapeMatcher::clearTemplate()
{
    templateModel_.reset();
}

void ShapeMatcher::setTemplateModel(const TemplateModel& model)
{
    templateModel_ = model;
}

const TemplateModel* ShapeMatcher::templateModel() const
{
    return templateModel_ ? &*templateModel_ : nullptr;
}

MatchResult ShapeMatcher::match(const cv::Mat& image) const
{
    Q_UNUSED(image);
    MatchResult result;
    result.ok = false;
    result.message = QStringLiteral("ShapeMatcher::match is not implemented in Phase 0");
    return result;
}

} // namespace VisionTools::Matching::ShapeMatch

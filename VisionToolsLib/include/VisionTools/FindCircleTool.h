#pragma once

#include "VisionTools/CaliperTool.h"
#include "VisionTools/CircleFitter.h"
#include "VisionTools/CircleTypes.h"
#include "VisionTools/ImageView.h"
#include "VisionTools/VisionTools_global.h"

namespace VisionTools {

class VISIONTOOLS_API FindCircleTool
{
public:
    FindCircleTool();

    void setInputImage(const ImageView& image);
    const ImageView& inputImage() const;

    FindCircleRunParams& runParams();
    const FindCircleRunParams& runParams() const;

    const FindCircleResults& results() const;
    const ToolRunStatus& runStatus() const;

    void run();

    void setParams(const FindCircleParams& params);
    const FindCircleParams& params() const;

    FindCircleResult run(const ImageView& image, const CircleSearchRegion& region) const;

private:
    std::vector<CaliperRegion> generateCalipers(const CircleSearchRegion& region) const;

    ImageView m_inputImage;
    FindCircleRunParams m_runParams;
    FindCircleResults m_results;
    ToolRunStatus m_runStatus;
    FindCircleParams m_params;
};

} // namespace VisionTools

#pragma once

#include "VisionTools/CaliperTool.h"
#include "VisionTools/LineFitter.h"
#include "VisionTools/LineTypes.h"
#include "VisionTools/VisionTools_global.h"

namespace VisionTools {

class VISIONTOOLS_API FindLineTool
{
public:
    FindLineTool();

    void setInputImage(const ImageView& image);
    const ImageView& inputImage() const;

    FindLineRunParams& runParams();
    const FindLineRunParams& runParams() const;

    const FindLineResults& results() const;
    const ToolRunStatus& runStatus() const;

    void run();

    void setParams(const FindLineParams& params);
    const FindLineParams& params() const;

    FindLineResult run(const ImageView& image, const LineSearchRegion& region) const;

private:
    std::vector<CaliperRegion> generateCalipers(const LineSearchRegion& region) const;

    ImageView m_inputImage;
    FindLineRunParams m_runParams;
    FindLineResults m_results;
    ToolRunStatus m_runStatus;
    FindLineParams m_params;
};

} // namespace VisionTools

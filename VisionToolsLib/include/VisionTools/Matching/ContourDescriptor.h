#pragma once

#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

namespace VisionTools::Matching::ShapeMatch {

struct VISIONTOOLS_API ContourDescriptorMatch
{
    double templateCoverage = 0.0;
    double candidatePrecision = 0.0;
    double score = 0.0;
    double angleVariantDeg = 0.0;
    double variant0Score = 0.0;
    double variant180Score = 0.0;
    bool pass = false;
};

VISIONTOOLS_API ContourDescriptor buildContourDescriptor(
    const std::vector<std::vector<cv::Point2f>>& contours,
    const Rectangle2f& rect2,
    int width,
    int height,
    int dilateRadius,
    bool rasterizeLines);

VISIONTOOLS_API int popcountBits(const std::vector<uint64_t>& bits);
VISIONTOOLS_API int intersectionPopcount(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b);
VISIONTOOLS_API std::vector<uint64_t> rotateBits180(const std::vector<uint64_t>& bits, int width, int height);

VISIONTOOLS_API ContourDescriptorMatch matchContourDescriptor(
    const ContourDescriptor& templateDesc,
    const ContourDescriptor& candidateDesc,
    const ContourCoarseMatcherParam& params);

} // namespace VisionTools::Matching::ShapeMatch

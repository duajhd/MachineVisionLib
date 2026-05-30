#pragma once

#include "VisionTools/Matching/ChamferLevel2Matcher.h"

namespace VisionTools::Matching::ShapeMatch {

VISIONTOOLS_API bool chamferSimdAvailable();

VISIONTOOLS_API void chamferAccumulateRowSimd(float* dstCost,
                                              int count,
                                              const float* srcDistance,
                                              float weight,
                                              float maxDistance,
                                              bool useSquaredDistance);

VISIONTOOLS_API void chamferAccumulateConstantSimd(float* dstCost,
                                                   int count,
                                                   float weightedValue);

} // namespace VisionTools::Matching::ShapeMatch

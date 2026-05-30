#include "VisionTools/Matching/ChamferSimd.h"

#include <algorithm>

#if defined(SHAPE_MATCH_ENABLE_SIMD)
#include <opencv2/core/hal/intrin.hpp>
#endif

namespace VisionTools::Matching::ShapeMatch {

bool chamferSimdAvailable()
{
#if defined(SHAPE_MATCH_ENABLE_SIMD)
    return true;
#else
    return false;
#endif
}

void chamferAccumulateConstantSimd(float* dstCost, int count, float weightedValue)
{
    if (!dstCost || count <= 0) {
        return;
    }
#if defined(SHAPE_MATCH_ENABLE_SIMD)
    int i = 0;
    const cv::v_float32 value = cv::vx_setall_f32(weightedValue);
    for (; i <= count - cv::v_float32::nlanes; i += cv::v_float32::nlanes) {
        cv::v_float32 dst = cv::vx_load(dstCost + i);
        cv::v_store(dstCost + i, cv::v_add(dst, value));
    }
    for (; i < count; ++i) {
        dstCost[i] += weightedValue;
    }
#else
    for (int i = 0; i < count; ++i) {
        dstCost[i] += weightedValue;
    }
#endif
}

void chamferAccumulateRowSimd(float* dstCost,
                              int count,
                              const float* srcDistance,
                              float weight,
                              float maxDistance,
                              bool useSquaredDistance)
{
    if (!dstCost || !srcDistance || count <= 0) {
        return;
    }
#if defined(SHAPE_MATCH_ENABLE_SIMD)
    int i = 0;
    const cv::v_float32 vmaxDistance = cv::vx_setall_f32(maxDistance);
    const cv::v_float32 vweight = cv::vx_setall_f32(weight);
    for (; i <= count - cv::v_float32::nlanes; i += cv::v_float32::nlanes) {
        cv::v_float32 d = cv::v_min(cv::vx_load(srcDistance + i), vmaxDistance);
        cv::v_float32 add = useSquaredDistance
            ? cv::v_mul(cv::v_mul(d, d), vweight)
            : cv::v_mul(d, vweight);
        cv::v_float32 dst = cv::vx_load(dstCost + i);
        cv::v_store(dstCost + i, cv::v_add(dst, add));
    }
    for (; i < count; ++i) {
        const float d = std::min(srcDistance[i], maxDistance);
        dstCost[i] += weight * (useSquaredDistance ? d * d : d);
    }
#else
    for (int i = 0; i < count; ++i) {
        const float d = std::min(srcDistance[i], maxDistance);
        dstCost[i] += weight * (useSquaredDistance ? d * d : d);
    }
#endif
}

} // namespace VisionTools::Matching::ShapeMatch

#pragma once

#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

namespace VisionTools::Matching::ShapeMatch::ImageUtils {

VISIONTOOLS_API cv::Mat makeGray8(const cv::Mat& image, bool assumeBgrInput = true);
VISIONTOOLS_API cv::Mat normalizeToGray8(const cv::Mat& singleChannelImage);
VISIONTOOLS_API cv::Mat gaussianBlurIfNeeded(const cv::Mat& gray8, double sigma);
VISIONTOOLS_API cv::Mat extractCannyEdgeBinary(const cv::Mat& gray8, const EdgeExtractParam& params);
VISIONTOOLS_API cv::Mat buildEdgeStrength8(const cv::Mat& gray8, const EdgeExtractParam& params);
VISIONTOOLS_API cv::Mat buildThresholdMask(const cv::Mat& gray8, const SegmentationParam& segmentation);
VISIONTOOLS_API int normalizeOddKernelSize(int size);
VISIONTOOLS_API cv::Mat applyMorphOpenClose(const cv::Mat& mask, int openSize, int closeSize);

} // namespace VisionTools::Matching::ShapeMatch::ImageUtils

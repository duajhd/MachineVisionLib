#include "VisionTools/Matching/ShapeMatchImageUtils.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace VisionTools::Matching::ShapeMatch::ImageUtils {

namespace {

bool isSupportedDepth(int depth)
{
    return depth == CV_8U || depth == CV_16U || depth == CV_32F || depth == CV_64F;
}

} // namespace

cv::Mat normalizeToGray8(const cv::Mat& singleChannelImage)
{
    if (singleChannelImage.empty() || singleChannelImage.channels() != 1 || !isSupportedDepth(singleChannelImage.depth())) {
        return {};
    }
    double minValue = 0.0;
    double maxValue = 0.0;
    cv::minMaxLoc(singleChannelImage, &minValue, &maxValue);
    cv::Mat gray8;
    if (!std::isfinite(minValue) || !std::isfinite(maxValue)) {
        return cv::Mat(singleChannelImage.size(), CV_8UC1, cv::Scalar(0));
    }
    if (std::abs(maxValue - minValue) <= 1.0e-12) {
        const double clamped = std::clamp(minValue, 0.0, 255.0);
        return cv::Mat(singleChannelImage.size(), CV_8UC1, cv::Scalar(clamped));
    }
    singleChannelImage.convertTo(gray8, CV_8U, 255.0 / (maxValue - minValue), -minValue * 255.0 / (maxValue - minValue));
    return gray8;
}

cv::Mat makeGray8(const cv::Mat& image, bool assumeBgrInput)
{
    if (image.empty() || !isSupportedDepth(image.depth())) {
        return {};
    }

    cv::Mat gray;
    if (image.channels() == 1) {
        gray = image;
    } else if (image.channels() == 3) {
        cv::cvtColor(image, gray, assumeBgrInput ? cv::COLOR_BGR2GRAY : cv::COLOR_RGB2GRAY);
    } else if (image.channels() == 4) {
        cv::cvtColor(image, gray, assumeBgrInput ? cv::COLOR_BGRA2GRAY : cv::COLOR_RGBA2GRAY);
    } else {
        return {};
    }
    if (gray.depth() == CV_8U) {
        return gray.clone();
    }
    return normalizeToGray8(gray);
}

cv::Mat gaussianBlurIfNeeded(const cv::Mat& gray8, double sigma)
{
    if (gray8.empty() || gray8.type() != CV_8UC1) {
        return {};
    }
    if (!(std::isfinite(sigma) && sigma > 0.0)) {
        return gray8.clone();
    }
    cv::Mat blurred;
    cv::GaussianBlur(gray8, blurred, cv::Size(), sigma, sigma);
    return blurred;
}

cv::Mat extractCannyEdgeBinary(const cv::Mat& gray8, const EdgeExtractParam& params)
{
    if (gray8.empty() || gray8.type() != CV_8UC1) {
        return {};
    }
    EdgeExtractParam edge = params;
    edge.normalize();
    if (!edge.isValid()) {
        return {};
    }
    const cv::Mat work = gaussianBlurIfNeeded(gray8, edge.gaussianSigma);
    cv::Mat edges;
    cv::Canny(work, edges, edge.cannyLow, edge.cannyHigh, edge.sobelAperture, edge.useL2Gradient);
    return edges;
}

cv::Mat buildEdgeStrength8(const cv::Mat& gray8, const EdgeExtractParam& params)
{
    if (gray8.empty() || gray8.type() != CV_8UC1) {
        return {};
    }
    EdgeExtractParam edge = params;
    edge.normalize();
    if (!edge.isValid()) {
        return {};
    }

    const cv::Mat work = gaussianBlurIfNeeded(gray8, edge.gaussianSigma);
    cv::Mat gx;
    cv::Mat gy;
    cv::Sobel(work, gx, CV_32F, 1, 0, edge.sobelAperture, 1.0 / 8.0);
    cv::Sobel(work, gy, CV_32F, 0, 1, edge.sobelAperture, 1.0 / 8.0);
    cv::Mat magnitude;
    cv::magnitude(gx, gy, magnitude);
    cv::Mat strength;
    magnitude.convertTo(strength, CV_8U);
    return strength;
}

cv::Mat buildThresholdMask(const cv::Mat& gray8, const SegmentationParam& segmentation)
{
    if (gray8.empty() || gray8.type() != CV_8UC1) {
        return {};
    }

    SegmentationParam params = segmentation;
    params.normalize();
    cv::Mat mask;
    if (params.mode == ThresholdMode::Otsu) {
        cv::threshold(gray8, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    } else if (params.mode == ThresholdMode::Adaptive) {
        if (gray8.cols < 3 || gray8.rows < 3) {
            cv::inRange(gray8, cv::Scalar(params.thresholdLow), cv::Scalar(params.thresholdHigh), mask);
        } else {
            int blockSize = std::min(31, std::min(gray8.cols, gray8.rows));
            if (blockSize % 2 == 0) {
                --blockSize;
            }
            blockSize = std::max(3, blockSize);
            cv::adaptiveThreshold(gray8, mask, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY, blockSize, 5.0);
        }
    } else {
        cv::inRange(gray8, cv::Scalar(params.thresholdLow), cv::Scalar(params.thresholdHigh), mask);
    }

    if (params.invert) {
        cv::bitwise_not(mask, mask);
    }
    return mask;
}

int normalizeOddKernelSize(int size)
{
    if (size <= 0) {
        return 0;
    }
    return size % 2 == 0 ? size + 1 : size;
}

cv::Mat applyMorphOpenClose(const cv::Mat& mask, int openSize, int closeSize)
{
    if (mask.empty() || mask.type() != CV_8UC1) {
        return {};
    }
    cv::Mat result = mask.clone();
    const int normalizedOpen = normalizeOddKernelSize(openSize);
    const int normalizedClose = normalizeOddKernelSize(closeSize);
    if (normalizedOpen > 0) {
        const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(normalizedOpen, normalizedOpen));
        cv::morphologyEx(result, result, cv::MORPH_OPEN, kernel);
    }
    if (normalizedClose > 0) {
        const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(normalizedClose, normalizedClose));
        cv::morphologyEx(result, result, cv::MORPH_CLOSE, kernel);
    }
    return result;
}

} // namespace VisionTools::Matching::ShapeMatch::ImageUtils

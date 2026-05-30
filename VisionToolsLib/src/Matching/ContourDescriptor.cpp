#include "VisionTools/Matching/ContourDescriptor.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace VisionTools::Matching::ShapeMatch {
namespace {

int wordCountForBits(int bitCount)
{
    return bitCount > 0 ? (bitCount + 63) / 64 : 0;
}

void setBit(std::vector<uint64_t>& bits, int index)
{
    if (index < 0) {
        return;
    }
    const int word = index / 64;
    const int bit = index % 64;
    if (word >= 0 && word < static_cast<int>(bits.size())) {
        bits[static_cast<size_t>(word)] |= (uint64_t{1} << bit);
    }
}

std::vector<uint64_t> bitsFromImage(const cv::Mat& image)
{
    const int bitCount = image.cols * image.rows;
    std::vector<uint64_t> bits(static_cast<size_t>(wordCountForBits(bitCount)), 0);
    for (int y = 0; y < image.rows; ++y) {
        const uchar* row = image.ptr<uchar>(y);
        for (int x = 0; x < image.cols; ++x) {
            if (row[x] != 0) {
                setBit(bits, y * image.cols + x);
            }
        }
    }
    return bits;
}

int popcount64(uint64_t value)
{
#if defined(_MSC_VER)
    return static_cast<int>(__popcnt64(value));
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(value);
#else
    int count = 0;
    while (value != 0) {
        value &= value - 1;
        ++count;
    }
    return count;
#endif
}

cv::Point gridPointFor(const cv::Point2f& p, const Rectangle2f& rect, int width, int height)
{
    const double angleRad = Geometry::degToRad(rect.angleDeg);
    const cv::Point2f axis1(static_cast<float>(std::cos(angleRad)), static_cast<float>(-std::sin(angleRad)));
    const cv::Point2f axis2(-axis1.y, axis1.x);
    const cv::Point2f r = p - rect.center;
    const double u = Geometry::dot(r, axis1) / static_cast<double>(rect.length1);
    const double v = Geometry::dot(r, axis2) / static_cast<double>(rect.length2);
    const int gx = static_cast<int>(std::round((u * 0.5 + 0.5) * static_cast<double>(width - 1)));
    const int gy = static_cast<int>(std::round((v * 0.5 + 0.5) * static_cast<double>(height - 1)));
    return {gx, gy};
}

struct VariantScore
{
    double templateCoverage = 0.0;
    double candidatePrecision = 0.0;
    double score = 0.0;
};

VariantScore scoreVariant(const ContourDescriptor& templateDesc,
                          const std::vector<uint64_t>& candidateBits,
                          const std::vector<uint64_t>& candidateDilatedBits,
                          int candidateBitCount,
                          const ContourCoarseMatcherParam& params)
{
    VariantScore out;
    const int templateHit = intersectionPopcount(templateDesc.bits, candidateDilatedBits);
    const int candidateHit = intersectionPopcount(candidateBits, templateDesc.dilatedBits);
    out.templateCoverage = templateDesc.bitCount > 0 ? static_cast<double>(templateHit) / templateDesc.bitCount : 0.0;
    out.candidatePrecision = candidateBitCount > 0 ? static_cast<double>(candidateHit) / candidateBitCount : 0.0;
    (void)params;
    out.score = 0.70 * out.templateCoverage + 0.30 * out.candidatePrecision;
    out.score = std::clamp(out.score, 0.0, 1.0);
    return out;
}

} // namespace

ContourDescriptor buildContourDescriptor(const std::vector<std::vector<cv::Point2f>>& contours,
                                         const Rectangle2f& rect2,
                                         int width,
                                         int height,
                                         int dilateRadius,
                                         bool rasterizeLines)
{
    ContourDescriptor descriptor;
    descriptor.width = std::max(1, width);
    descriptor.height = std::max(1, height);
    if (!rect2.isValid() || rect2.length1 <= 1.0e-6f || rect2.length2 <= 1.0e-6f || contours.empty()) {
        return descriptor;
    }

    cv::Mat image(descriptor.height, descriptor.width, CV_8UC1, cv::Scalar(0));
    for (const auto& contour : contours) {
        if (contour.empty()) {
            continue;
        }
        cv::Point prev;
        bool havePrev = false;
        for (const cv::Point2f& p : contour) {
            const cv::Point g = gridPointFor(p, rect2, descriptor.width, descriptor.height);
            if (g.x >= 0 && g.y >= 0 && g.x < descriptor.width && g.y < descriptor.height) {
                if (rasterizeLines && havePrev) {
                    cv::line(image, prev, g, cv::Scalar(255), 1, cv::LINE_8);
                } else {
                    image.at<uchar>(g.y, g.x) = 255;
                }
                prev = g;
                havePrev = true;
            } else {
                havePrev = false;
            }
        }
    }

    cv::Mat dilated = image;
    if (dilateRadius > 0) {
        const int k = 2 * dilateRadius + 1;
        cv::dilate(image, dilated, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k)));
    }

    descriptor.bits = bitsFromImage(image);
    descriptor.dilatedBits = bitsFromImage(dilated);
    descriptor.bitCount = popcountBits(descriptor.bits);
    descriptor.dilatedBitCount = popcountBits(descriptor.dilatedBits);
    descriptor.valid = descriptor.bitCount > 0;
    return descriptor;
}

int popcountBits(const std::vector<uint64_t>& bits)
{
    int count = 0;
    for (uint64_t word : bits) {
        count += popcount64(word);
    }
    return count;
}

int intersectionPopcount(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b)
{
    const size_t n = std::min(a.size(), b.size());
    int count = 0;
    for (size_t i = 0; i < n; ++i) {
        count += popcount64(a[i] & b[i]);
    }
    return count;
}

std::vector<uint64_t> rotateBits180(const std::vector<uint64_t>& bits, int width, int height)
{
    const int totalBits = width * height;
    std::vector<uint64_t> rotated(static_cast<size_t>(wordCountForBits(totalBits)), 0);
    for (int index = 0; index < totalBits; ++index) {
        const int word = index / 64;
        const int bit = index % 64;
        if (word >= static_cast<int>(bits.size()) || ((bits[static_cast<size_t>(word)] >> bit) & 1U) == 0) {
            continue;
        }
        const int x = index % width;
        const int y = index / width;
        const int rx = width - 1 - x;
        const int ry = height - 1 - y;
        setBit(rotated, ry * width + rx);
    }
    return rotated;
}

ContourDescriptorMatch matchContourDescriptor(const ContourDescriptor& templateDesc,
                                              const ContourDescriptor& candidateDesc,
                                              const ContourCoarseMatcherParam& params)
{
    ContourDescriptorMatch match;
    if (!templateDesc.valid || !candidateDesc.valid
        || templateDesc.width != candidateDesc.width
        || templateDesc.height != candidateDesc.height) {
        return match;
    }

    const VariantScore v0 = scoreVariant(templateDesc, candidateDesc.bits, candidateDesc.dilatedBits, candidateDesc.bitCount, params);
    const std::vector<uint64_t> bits180 = rotateBits180(candidateDesc.bits, candidateDesc.width, candidateDesc.height);
    const std::vector<uint64_t> dilated180 = rotateBits180(candidateDesc.dilatedBits, candidateDesc.width, candidateDesc.height);
    const VariantScore v180 = scoreVariant(templateDesc, bits180, dilated180, candidateDesc.bitCount, params);
    const bool use180 = v180.score > v0.score;
    const VariantScore& best = use180 ? v180 : v0;
    match.templateCoverage = best.templateCoverage;
    match.candidatePrecision = best.candidatePrecision;
    match.score = best.score;
    match.angleVariantDeg = use180 ? 180.0 : 0.0;
    match.variant0Score = v0.score;
    match.variant180Score = v180.score;
    match.pass = match.templateCoverage >= 0.25
        && match.candidatePrecision >= 0.02
        && match.score >= 0.20;
    return match;
}

} // namespace VisionTools::Matching::ShapeMatch

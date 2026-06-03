#include "VisionTools/Matching/TemplateBuilder.h"

#include "VisionTools/Matching/ChamferLevel2Matcher.h"
#include "VisionTools/Matching/FullResContourRTableVoter.h"
#include "VisionTools/Matching/LayeredRTableVoteMatcher.h"
#include "VisionTools/Matching/LineModLevel2Matcher.h"
#include "VisionTools/Matching/ContourDescriptor.h"
#include "VisionTools/Matching/RTablePoseVoter.h"
#include "VisionTools/Matching/ShapeMatchGeometry.h"
#include "VisionTools/Matching/ShapeMatchImageUtils.h"

#include <opencv2/imgproc.hpp>

#include <QJsonArray>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr const char* templateVersion = "shape-match-template-v1";
constexpr float eps = 1.0e-6f;

bool finitePoint(const cv::Point2f& point)
{
    return std::isfinite(point.x) && std::isfinite(point.y);
}

void setFailure(TemplateBuildResult& result, const QString& message)
{
    result.ok = false;
    result.message = message.toStdString();
    result.validation.addError(message);
    result.model.valid = false;
}

bool isSupportedDepth(int depth)
{
    return depth == CV_8U || depth == CV_16U || depth == CV_32F || depth == CV_64F;
}

bool isSupportedChannels(int channels)
{
    return channels == 1 || channels == 3 || channels == 4;
}

float sampleBilinear32F(const cv::Mat& mat, float x, float y, float borderValue)
{
    if (mat.empty() || mat.type() != CV_32FC1
        || !std::isfinite(x) || !std::isfinite(y)
        || x < 0.0f || y < 0.0f
        || x > static_cast<float>(mat.cols - 1) || y > static_cast<float>(mat.rows - 1)) {
        return borderValue;
    }
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, mat.cols - 1);
    const int y1 = std::min(y0 + 1, mat.rows - 1);
    const float ax = x - static_cast<float>(x0);
    const float ay = y - static_cast<float>(y0);
    const float* row0 = mat.ptr<float>(y0);
    const float* row1 = mat.ptr<float>(y1);
    const float v00 = row0[x0];
    const float v01 = row0[x1];
    const float v10 = row1[x0];
    const float v11 = row1[x1];
    return (1.0f - ay) * ((1.0f - ax) * v00 + ax * v01)
        + ay * ((1.0f - ax) * v10 + ax * v11);
}

float sampleBilinear8U(const cv::Mat& mat, float x, float y, float borderValue)
{
    if (mat.empty() || mat.type() != CV_8UC1
        || !std::isfinite(x) || !std::isfinite(y)
        || x < 0.0f || y < 0.0f
        || x > static_cast<float>(mat.cols - 1) || y > static_cast<float>(mat.rows - 1)) {
        return borderValue;
    }
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, mat.cols - 1);
    const int y1 = std::min(y0 + 1, mat.rows - 1);
    const float ax = x - static_cast<float>(x0);
    const float ay = y - static_cast<float>(y0);
    const uchar* row0 = mat.ptr<uchar>(y0);
    const uchar* row1 = mat.ptr<uchar>(y1);
    const float v00 = static_cast<float>(row0[x0]);
    const float v01 = static_cast<float>(row0[x1]);
    const float v10 = static_cast<float>(row1[x0]);
    const float v11 = static_cast<float>(row1[x1]);
    return (1.0f - ay) * ((1.0f - ax) * v00 + ax * v01)
        + ay * ((1.0f - ax) * v10 + ax * v11);
}

void computeGradient(const cv::Mat& grayForGradient, cv::Mat& gx, cv::Mat& gy, cv::Mat& gradMag)
{
    cv::Sobel(grayForGradient, gx, CV_32F, 1, 0, 3);
    cv::Sobel(grayForGradient, gy, CV_32F, 0, 1, 3);
    cv::magnitude(gx, gy, gradMag);
}

cv::Mat maskToBinary(const cv::Mat& mask)
{
    cv::Mat grayMask;
    if (mask.channels() == 1) {
        grayMask = mask;
    } else if (mask.channels() == 3) {
        cv::cvtColor(mask, grayMask, cv::COLOR_BGR2GRAY);
    } else if (mask.channels() == 4) {
        cv::cvtColor(mask, grayMask, cv::COLOR_BGRA2GRAY);
    } else {
        return {};
    }
    cv::Mat mask8;
    if (grayMask.depth() == CV_8U) {
        mask8 = grayMask;
    } else {
        grayMask.convertTo(mask8, CV_8U);
    }
    cv::Mat binary;
    cv::threshold(mask8, binary, 0, 255, cv::THRESH_BINARY);
    return binary;
}

cv::Mat keepLargestConnectedRegion(const cv::Mat& mask)
{
    if (mask.empty() || mask.type() != CV_8UC1) {
        return {};
    }

    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int labelCount = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
    int bestLabel = 0;
    int bestArea = 0;
    for (int label = 1; label < labelCount; ++label) {
        const int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if (area > bestArea) {
            bestArea = area;
            bestLabel = label;
        }
    }

    cv::Mat largest(mask.size(), CV_8UC1, cv::Scalar(0));
    if (bestLabel > 0) {
        largest.setTo(255, labels == bestLabel);
    }
    return largest;
}

cv::Mat buildForegroundMask0(const cv::Mat& gray0,
                             const cv::Rect& workingRoi0,
                             const TemplateBuildOptions& options,
                             const ShapeMatchParams& params,
                             ValidationResult* validation)
{
    cv::Mat mask(gray0.size(), CV_8UC1, cv::Scalar(0));
    if (!options.mask0.empty()) {
        const cv::Mat binary = maskToBinary(options.mask0);
        if (binary.empty()) {
            if (validation) {
                validation->addError(QStringLiteral("Template mask must have 1, 3, or 4 channels"));
            }
            return {};
        }
        if (binary.size() == gray0.size()) {
            binary.copyTo(mask);
        } else if (binary.size() == workingRoi0.size()) {
            binary.copyTo(mask(workingRoi0));
        } else {
            if (validation) {
                validation->addError(QStringLiteral("Template mask size must match image size or ROI size"));
            }
            return {};
        }
    } else if (options.useSegmentationWhenMaskEmpty) {
        cv::Mat roiMask;
        const cv::Mat grayRoi = gray0(workingRoi0);
        if (params.segmentation.mode == ThresholdMode::Otsu) {
            cv::threshold(grayRoi, roiMask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        } else if (params.segmentation.mode == ThresholdMode::Adaptive) {
            cv::adaptiveThreshold(grayRoi, roiMask, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY, 31, 5);
        } else {
            cv::inRange(grayRoi, cv::Scalar(params.segmentation.thresholdLow), cv::Scalar(params.segmentation.thresholdHigh), roiMask);
        }
        if (params.segmentation.invert) {
            cv::bitwise_not(roiMask, roiMask);
        }
        roiMask.copyTo(mask(workingRoi0));
    } else {
        mask(workingRoi0).setTo(255);
    }

    if (options.applyMorphology) {
        const int openSize = ImageUtils::normalizeOddKernelSize(params.segmentation.morphOpenSize);
        const int closeSize = ImageUtils::normalizeOddKernelSize(params.segmentation.morphCloseSize);
        if (validation && params.segmentation.morphOpenSize > 0 && openSize != params.segmentation.morphOpenSize) {
            validation->addWarning(QStringLiteral("morphOpenSize was rounded up to an odd kernel size"));
        }
        if (validation && params.segmentation.morphCloseSize > 0 && closeSize != params.segmentation.morphCloseSize) {
            validation->addWarning(QStringLiteral("morphCloseSize was rounded up to an odd kernel size"));
        }
        if (openSize > 0) {
            const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(openSize, openSize));
            cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
        }
        if (closeSize > 0) {
            const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(closeSize, closeSize));
            cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
        }
    }
    if (options.keepLargestForegroundRegion) {
        mask = keepLargestConnectedRegion(mask);
    }
    return mask;
}

cv::Rect boundingRectFromMask(const cv::Mat& mask)
{
    std::vector<cv::Point> nonZero;
    cv::findNonZero(mask, nonZero);
    if (nonZero.empty()) {
        return {};
    }
    return cv::boundingRect(nonZero);
}

Rectangle2f rectangle2FromMaskOrBBox(const cv::Mat& mask, const cv::Rect& bbox)
{
    std::vector<cv::Point> nonZero;
    if (!mask.empty()) {
        cv::findNonZero(mask, nonZero);
    }
    if (!nonZero.empty()) {
        std::vector<cv::Point2f> points;
        points.reserve(nonZero.size());
        for (const cv::Point& p : nonZero) {
            points.push_back(cv::Point2f(static_cast<float>(p.x), static_cast<float>(p.y)));
        }
        Rectangle2f rect = makeRectangle2FromPoints(points);
        if (rect.isValid()) {
            return rect;
        }
    }
    return makeRectangle2FromAxisAlignedRect(bbox);
}

TemplateContourModel buildTemplateContourModel(const TemplateModel& model,
                                               const ContourCoarseMatcherParam& params)
{
    TemplateContourModel contourModel;
    contourModel.rectangle2 = model.rectangle2.isValid()
        ? model.rectangle2
        : makeRectangle2FromAxisAlignedRect(model.bbox0);
    for (const std::vector<int>& contour : model.contours) {
        std::vector<cv::Point2f> points;
        points.reserve(contour.size());
        for (int index : contour) {
            if (index < 0 || index >= static_cast<int>(model.points.size())) {
                continue;
            }
            const cv::Point2f p = model.points[static_cast<size_t>(index)].p + model.center0;
            points.push_back(p);
            contourModel.allPointsImage0.push_back(p);
        }
        if (points.size() >= 2) {
            contourModel.totalArcLength += cv::arcLength(points, false);
            contourModel.contoursImage0.push_back(std::move(points));
        }
    }
    if (contourModel.allPointsImage0.empty()) {
        std::vector<cv::Point2f> points;
        points.reserve(model.points.size());
        for (const ShapePoint& point : model.points) {
            const cv::Point2f p = point.p + model.center0;
            points.push_back(p);
            contourModel.allPointsImage0.push_back(p);
        }
        if (!points.empty()) {
            contourModel.contoursImage0.push_back(std::move(points));
        }
    }
    if (!contourModel.allPointsImage0.empty()) {
        Rectangle2f rect = makeRectangle2FromPoints(contourModel.allPointsImage0);
        if (rect.isValid()) {
            contourModel.rectangle2 = rect;
        }
    }
    contourModel.descriptor = buildContourDescriptor(contourModel.contoursImage0,
                                                     contourModel.rectangle2,
                                                     params.descriptorWidth,
                                                     params.descriptorHeight,
                                                     params.descriptorDilateRadius,
                                                     params.rasterizeContourLines);
    contourModel.valid = contourModel.rectangle2.isValid() && contourModel.descriptor.valid;
    return contourModel;
}

cv::Mat makeEdgeSupportMask(const cv::Mat& foregroundMask0, int radius)
{
    if (radius <= 0) {
        return foregroundMask0.clone();
    }
    cv::Mat support;
    const int size = 2 * radius + 1;
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(size, size));
    cv::dilate(foregroundMask0, support, kernel);
    return support;
}

bool inImage(const cv::Point2f& point, const cv::Size& size)
{
    return finitePoint(point)
        && point.x >= 0.0f && point.y >= 0.0f
        && point.x < static_cast<float>(size.width)
        && point.y < static_cast<float>(size.height);
}

cv::Point2f normalAt(const cv::Point2f& point, const cv::Mat& gx, const cv::Mat& gy)
{
    const float nx = sampleBilinear32F(gx, point.x, point.y, 0.0f);
    const float ny = sampleBilinear32F(gy, point.x, point.y, 0.0f);
    return Geometry::normalized({nx, ny});
}

cv::Point2f contourNormalFallback(const std::vector<cv::Point>& contour, int index)
{
    if (contour.size() < 2) {
        return {};
    }
    const bool closed = contour.size() > 2
        && cv::norm(contour.front() - contour.back()) <= std::sqrt(2.0);
    const int n = static_cast<int>(contour.size());
    const int prev = closed ? (index - 1 + n) % n : std::max(0, index - 1);
    const int next = closed ? (index + 1) % n : std::min(n - 1, index + 1);
    const cv::Point2f tangent = Geometry::normalized(cv::Point2f(contour[next] - contour[prev]));
    if (Geometry::norm(tangent) <= eps) {
        return {};
    }
    return Geometry::perpendicularCW(tangent);
}

cv::Point2f refineEdgePointSubpixel(const cv::Point& pixel, const cv::Mat& gx, const cv::Mat& gy, const cv::Mat& gradMag)
{
    const cv::Point2f p(static_cast<float>(pixel.x), static_cast<float>(pixel.y));
    const cv::Point2f normal = normalAt(p, gx, gy);
    if (Geometry::norm(normal) <= eps) {
        return p;
    }

    const float m0 = sampleBilinear32F(gradMag, p.x, p.y, 0.0f);
    const float mMinus = sampleBilinear32F(gradMag, p.x - normal.x, p.y - normal.y, m0);
    const float mPlus = sampleBilinear32F(gradMag, p.x + normal.x, p.y + normal.y, m0);
    const float denom = mMinus - 2.0f * m0 + mPlus;
    if (std::abs(denom) <= 1.0e-6f) {
        return p;
    }
    const float offset = std::clamp(0.5f * (mMinus - mPlus) / denom, -0.5f, 0.5f);
    return {p.x + offset * normal.x, p.y + offset * normal.y};
}

std::vector<double> contourArcLengths(const std::vector<cv::Point>& contour)
{
    std::vector<double> lengths(contour.size(), 0.0);
    for (size_t i = 1; i < contour.size(); ++i) {
        const cv::Point2f a(contour[i - 1]);
        const cv::Point2f b(contour[i]);
        lengths[i] = lengths[i - 1] + Geometry::norm(b - a);
    }
    return lengths;
}

void computeCurvature(std::vector<ShapePoint>& points, const std::vector<std::vector<int>>& contours, int window)
{
    const int k = std::max(1, window);
    constexpr float cornerScale = 35.0f;
    for (const std::vector<int>& contour : contours) {
        if (contour.size() < 3) {
            continue;
        }
        const bool closed = Geometry::norm(points[contour.front()].p - points[contour.back()].p) < 2.0;
        const int n = static_cast<int>(contour.size());
        for (int i = 0; i < n; ++i) {
            int i0 = i - k;
            int i1 = i + k;
            if (closed) {
                i0 = (i0 % n + n) % n;
                i1 = (i1 % n + n) % n;
            } else {
                i0 = std::clamp(i0, 0, n - 1);
                i1 = std::clamp(i1, 0, n - 1);
            }
            ShapePoint& point = points[contour[static_cast<size_t>(i)]];
            const cv::Point2f p0 = points[contour[static_cast<size_t>(i0)]].p;
            const cv::Point2f p = point.p;
            const cv::Point2f p1 = points[contour[static_cast<size_t>(i1)]].p;
            const cv::Point2f v0 = Geometry::normalized(p - p0);
            const cv::Point2f v1 = Geometry::normalized(p1 - p);
            const double length = std::max<double>(Geometry::norm(p1 - p0), 1.0e-6);
            if (Geometry::norm(v0) <= eps || Geometry::norm(v1) <= eps) {
                continue;
            }
            const double angle = std::atan2(Geometry::cross(v0, v1), Geometry::dot(v0, v1));
            point.curvature = static_cast<float>(angle / length);
            point.cornerness = std::clamp(std::abs(point.curvature) * cornerScale, 0.0f, 1.0f);
        }
    }
}

float percentile(std::vector<float> values, double q, float fallback)
{
    values.erase(std::remove_if(values.begin(), values.end(), [](float value) { return !std::isfinite(value) || value < 0.0f; }), values.end());
    if (values.empty()) {
        return fallback;
    }
    std::sort(values.begin(), values.end());
    const size_t index = static_cast<size_t>(std::clamp(q, 0.0, 1.0) * static_cast<double>(values.size() - 1));
    return std::max(values[index], fallback);
}

void computePointReliabilityAndWeight(std::vector<ShapePoint>& points, const std::vector<std::vector<int>>& contours)
{
    std::vector<float> gradValues;
    std::vector<float> contrastValues;
    gradValues.reserve(points.size());
    contrastValues.reserve(points.size());
    for (const ShapePoint& point : points) {
        gradValues.push_back(point.gradMag);
        contrastValues.push_back(std::abs(point.contrast));
    }
    const float gradP90 = percentile(gradValues, 0.9, 1.0f);
    const float contrastP90 = percentile(contrastValues, 0.9, 1.0f);

    std::map<int, float> contourLengthById;
    for (const std::vector<int>& contour : contours) {
        if (contour.empty()) {
            continue;
        }
        float length = 0.0f;
        for (size_t i = 1; i < contour.size(); ++i) {
            length += static_cast<float>(Geometry::norm(points[contour[i]].p - points[contour[i - 1]].p));
        }
        contourLengthById[points[contour.front()].contourId] = length;
    }

    for (ShapePoint& point : points) {
        const float gradWeight = std::clamp(point.gradMag / gradP90, 0.0f, 1.0f);
        const float contrastWeight = std::clamp(std::abs(point.contrast) / contrastP90, 0.0f, 1.0f);
        const float contourLength = contourLengthById.count(point.contourId) ? contourLengthById[point.contourId] : 0.0f;
        const float contourWeight = std::clamp(contourLength / 50.0f, 0.2f, 1.0f);
        point.reliability = std::clamp(0.6f * gradWeight + 0.4f * contrastWeight, 0.0f, 1.0f);
        point.weight = std::max(1.0e-4f, point.reliability * contourWeight);
    }
}

void computeInformationScore(std::vector<ShapePoint>& points)
{
    std::vector<float> gradValues;
    std::vector<float> contrastValues;
    std::vector<float> curvatureValues;
    std::vector<float> cornerValues;
    gradValues.reserve(points.size());
    contrastValues.reserve(points.size());
    curvatureValues.reserve(points.size());
    cornerValues.reserve(points.size());
    for (const ShapePoint& point : points) {
        gradValues.push_back(point.gradMag);
        contrastValues.push_back(std::abs(point.contrast));
        curvatureValues.push_back(std::abs(point.curvature));
        cornerValues.push_back(point.cornerness);
    }
    const float gradP90 = percentile(gradValues, 0.9, 1.0f);
    const float contrastP90 = percentile(contrastValues, 0.9, 1.0f);
    const float curvatureP90 = percentile(curvatureValues, 0.9, 1.0f);
    const float cornerP90 = percentile(cornerValues, 0.9, 1.0f);
    for (ShapePoint& point : points) {
        const float gradScore = std::clamp(point.gradMag / gradP90, 0.0f, 1.0f);
        const float contrastScore = std::clamp(std::abs(point.contrast) / contrastP90, 0.0f, 1.0f);
        const float curvatureScore = std::clamp(std::abs(point.curvature) / curvatureP90, 0.0f, 1.0f);
        const float cornernessScore = std::clamp(point.cornerness / cornerP90, 0.0f, 1.0f);
        const float reliabilityScore = std::clamp(point.reliability, 0.0f, 1.0f);
        point.curvatureSign = point.curvature > 1.0e-6f ? 1 : (point.curvature < -1.0e-6f ? -1 : 0);
        point.informationScore = std::clamp(0.20f * gradScore
                                                + 0.15f * contrastScore
                                                + 0.25f * curvatureScore
                                                + 0.25f * cornernessScore
                                                + 0.10f * reliabilityScore,
                                            0.0f,
                                            1.0f);
        point.weight = std::max(1.0e-4f, point.weight * (0.20f + 0.80f * point.informationScore));
    }
}

void deterministicSample(std::vector<ShapePoint>& points, std::vector<std::vector<int>>& contours, int maxPoints)
{
    if (maxPoints <= 0 || static_cast<int>(points.size()) <= maxPoints) {
        return;
    }

    std::vector<int> selectedOldIndices;
    selectedOldIndices.reserve(static_cast<size_t>(maxPoints));
    const int contourCount = static_cast<int>(contours.size());
    for (int contourIndex = 0; contourIndex < contourCount && static_cast<int>(selectedOldIndices.size()) < maxPoints; ++contourIndex) {
        const std::vector<int>& contour = contours[static_cast<size_t>(contourIndex)];
        if (contour.empty()) {
            continue;
        }
        const int quota = std::max(1, maxPoints / std::max(1, contourCount));
        const int take = std::min<int>(quota, static_cast<int>(contour.size()));
        for (int i = 0; i < take && static_cast<int>(selectedOldIndices.size()) < maxPoints; ++i) {
            const int pos = static_cast<int>(std::floor(static_cast<double>(i) * contour.size() / take));
            selectedOldIndices.push_back(contour[static_cast<size_t>(std::min<int>(pos, static_cast<int>(contour.size()) - 1))]);
        }
    }
    for (const std::vector<int>& contour : contours) {
        for (int oldIndex : contour) {
            if (static_cast<int>(selectedOldIndices.size()) >= maxPoints) {
                break;
            }
            if (std::find(selectedOldIndices.begin(), selectedOldIndices.end(), oldIndex) == selectedOldIndices.end()) {
                selectedOldIndices.push_back(oldIndex);
            }
        }
    }
    std::sort(selectedOldIndices.begin(), selectedOldIndices.end());
    selectedOldIndices.erase(std::unique(selectedOldIndices.begin(), selectedOldIndices.end()), selectedOldIndices.end());
    if (static_cast<int>(selectedOldIndices.size()) > maxPoints) {
        selectedOldIndices.resize(static_cast<size_t>(maxPoints));
    }

    std::vector<int> oldToNew(points.size(), -1);
    std::vector<ShapePoint> sampled;
    sampled.reserve(selectedOldIndices.size());
    for (int oldIndex : selectedOldIndices) {
        oldToNew[static_cast<size_t>(oldIndex)] = static_cast<int>(sampled.size());
        sampled.push_back(points[static_cast<size_t>(oldIndex)]);
    }

    std::vector<std::vector<int>> sampledContours;
    for (const std::vector<int>& contour : contours) {
        std::vector<int> remapped;
        for (int oldIndex : contour) {
            const int newIndex = oldToNew[static_cast<size_t>(oldIndex)];
            if (newIndex >= 0) {
                remapped.push_back(newIndex);
            }
        }
        if (!remapped.empty()) {
            sampledContours.push_back(std::move(remapped));
        }
    }
    points.swap(sampled);
    contours.swap(sampledContours);
}

std::vector<float> orientationHist(const std::vector<ShapePoint>& points)
{
    constexpr int bins = 18;
    std::vector<float> hist(bins, 0.0f);
    float sum = 0.0f;
    for (const ShapePoint& point : points) {
        if (Geometry::norm(point.n) <= eps) {
            continue;
        }
        double angle = std::atan2(point.n.y, point.n.x) * 180.0 / 3.14159265358979323846;
        if (angle < 0.0) {
            angle += 180.0;
        }
        if (angle >= 180.0) {
            angle -= 180.0;
        }
        const int bin = std::clamp(static_cast<int>(angle / 180.0 * bins), 0, bins - 1);
        hist[static_cast<size_t>(bin)] += point.weight;
        sum += point.weight;
    }
    if (sum > 0.0f) {
        for (float& value : hist) {
            value /= sum;
        }
    }
    return hist;
}

std::vector<float> curvatureHist(const std::vector<ShapePoint>& points)
{
    constexpr int bins = 16;
    constexpr float maxCurvature = 0.5f;
    std::vector<float> hist(bins, 0.0f);
    float sum = 0.0f;
    for (const ShapePoint& point : points) {
        const float value = std::clamp(std::abs(point.curvature), 0.0f, maxCurvature);
        const int bin = std::clamp(static_cast<int>(value / maxCurvature * bins), 0, bins - 1);
        hist[static_cast<size_t>(bin)] += point.weight;
        sum += point.weight;
    }
    if (sum > 0.0f) {
        for (float& value : hist) {
            value /= sum;
        }
    }
    return hist;
}

bool validateInputs(const cv::Mat& image, const TemplateBuildOptions& options, const ShapeMatchParams& params, ValidationResult& validation)
{
    if (image.empty()) {
        validation.addError(QStringLiteral("Template image is empty"));
    } else {
        if (image.cols <= 0 || image.rows <= 0) {
            validation.addError(QStringLiteral("Template image size is invalid"));
        }
        if (!isSupportedDepth(image.depth())) {
            validation.addError(QStringLiteral("Template image depth must be CV_8U, CV_16U, CV_32F, or CV_64F"));
        }
        if (!isSupportedChannels(image.channels())) {
            validation.addError(QStringLiteral("Template image must have 1, 3, or 4 channels"));
        }
    }
    if (options.edgeSupportDilateRadius < 0) {
        validation.addError(QStringLiteral("edgeSupportDilateRadius must be >= 0"));
    }
    if (!(options.contrastSampleDistance > 0.0f)) {
        validation.addError(QStringLiteral("contrastSampleDistance must be > 0"));
    }
    if (options.polarityThreshold < 0.0f) {
        validation.addError(QStringLiteral("polarityThreshold must be >= 0"));
    }
    if (options.curvatureWindow < 1) {
        validation.addError(QStringLiteral("curvatureWindow must be >= 1"));
    }
    if (options.minContourLength < 1) {
        validation.addError(QStringLiteral("minContourLength must be >= 1"));
    }
    if (params.templateEdge.cannyLow >= params.templateEdge.cannyHigh) {
        validation.addError(QStringLiteral("templateEdge.cannyLow must be smaller than cannyHigh"));
    }
    EdgeExtractParam edge = params.templateEdge;
    edge.normalize();
    if (!edge.isValid()) {
        validation.addError(QStringLiteral("templateEdge parameters are invalid"));
    }
    SegmentationParam segmentation = params.segmentation;
    segmentation.normalize();
    if (!segmentation.isValid()) {
        validation.addError(QStringLiteral("segmentation parameters are invalid"));
    }
    return validation.ok;
}

} // namespace

void ValidationResult::addError(const QString& message)
{
    ok = false;
    errors.push_back(message);
}

void ValidationResult::addWarning(const QString& message)
{
    warnings.push_back(message);
}

QString ValidationResult::message() const
{
    if (!errors.empty()) {
        return errors.join(QStringLiteral("; "));
    }
    if (!warnings.empty()) {
        return warnings.join(QStringLiteral("; "));
    }
    return QStringLiteral("OK");
}

TemplateBuildDebugData::TemplateBuildDebugData() = default;
TemplateBuildDebugData::TemplateBuildDebugData(const TemplateBuildDebugData& other) = default;
TemplateBuildDebugData::TemplateBuildDebugData(TemplateBuildDebugData&& other) noexcept = default;
TemplateBuildDebugData& TemplateBuildDebugData::operator=(const TemplateBuildDebugData& other) = default;
TemplateBuildDebugData& TemplateBuildDebugData::operator=(TemplateBuildDebugData&& other) noexcept = default;
TemplateBuildDebugData::~TemplateBuildDebugData() = default;

void TemplateBuildDebugData::clear()
{
    gray0.release();
    foregroundMask0.release();
    edgeBinary0.release();
    edgeSupportMask0.release();
    gradientMagnitude0.release();
    bbox0 = {};
    center0 = {};
    rawEdgePoints0.clear();
    subpixelEdgePoints0.clear();
}

void TemplateBuildDebugData::setGray0(const cv::Mat& mat) { gray0 = mat.clone(); }
void TemplateBuildDebugData::setForegroundMask0(const cv::Mat& mat) { foregroundMask0 = mat.clone(); }
void TemplateBuildDebugData::setEdgeBinary0(const cv::Mat& mat) { edgeBinary0 = mat.clone(); }
void TemplateBuildDebugData::setEdgeSupportMask0(const cv::Mat& mat) { edgeSupportMask0 = mat.clone(); }
void TemplateBuildDebugData::setGradientMagnitude0(const cv::Mat& mat) { gradientMagnitude0 = mat.clone(); }

TemplateBuildResult::TemplateBuildResult() = default;
TemplateBuildResult::TemplateBuildResult(const TemplateBuildResult& other) = default;
TemplateBuildResult::TemplateBuildResult(TemplateBuildResult&& other) noexcept = default;
TemplateBuildResult& TemplateBuildResult::operator=(const TemplateBuildResult& other) = default;
TemplateBuildResult& TemplateBuildResult::operator=(TemplateBuildResult&& other) noexcept = default;
TemplateBuildResult::~TemplateBuildResult() = default;

TemplateBuilder::TemplateBuilder()
    : params_(ShapeMatchParams::defaultParams())
{
}

TemplateBuilder::TemplateBuilder(const ShapeMatchParams& params)
    : params_(params)
{
}

void TemplateBuilder::setParams(const ShapeMatchParams& params)
{
    params_ = params;
}

const ShapeMatchParams& TemplateBuilder::params() const
{
    return params_;
}

TemplateBuildResult TemplateBuilder::build(const cv::Mat& templateImage, const TemplateBuildOptions& options) const
{
    TemplateBuildResult result{};
    if (!validateInputs(templateImage, options, params_, result.validation)) {
        result.message = result.validation.message().toStdString();
        return result;
    }

    ShapeMatchParams params = params_;
    params.normalize();
    const bool wantDebug = options.enableDebug || params.enableDebug;

    const cv::Mat gray0 = ImageUtils::makeGray8(templateImage);
    if (gray0.empty()) {
        setFailure(result, QStringLiteral("Failed to convert template image to CV_8UC1"));
        return result;
    }
    if (wantDebug) {
        result.debug.setGray0(gray0);
    }

    const cv::Rect imageBounds(0, 0, gray0.cols, gray0.rows);
    cv::Rect workingRoi0 = options.roi0 ? (*options.roi0 & imageBounds) : imageBounds;
    if (workingRoi0.empty()) {
        setFailure(result, QStringLiteral("Template ROI has no intersection with image"));
        return result;
    }

    cv::Mat foregroundMask0 = buildForegroundMask0(gray0, workingRoi0, options, params, &result.validation);
    if (foregroundMask0.empty()) {
        result.message = result.validation.message().toStdString();
        return result;
    }
    const int foregroundArea0 = cv::countNonZero(foregroundMask0);
    if (foregroundArea0 <= 0) {
        setFailure(result, QStringLiteral("Foreground mask contains no foreground pixels"));
        return result;
    }

    const cv::Rect bbox0 = boundingRectFromMask(foregroundMask0);
    if (bbox0.empty()) {
        setFailure(result, QStringLiteral("Template foreground bounding box is empty"));
        return result;
    }
    const cv::Point2f center0(static_cast<float>(bbox0.x + bbox0.width * 0.5),
                              static_cast<float>(bbox0.y + bbox0.height * 0.5));
    if (wantDebug) {
        result.debug.setForegroundMask0(foregroundMask0);
        result.debug.bbox0 = bbox0;
        result.debug.center0 = center0;
    }

    const cv::Mat grayForGradient = ImageUtils::gaussianBlurIfNeeded(gray0, params.templateEdge.gaussianSigma);
    cv::Mat gx;
    cv::Mat gy;
    cv::Mat gradMag;
    computeGradient(grayForGradient, gx, gy, gradMag);
    const cv::Mat edgeSupportMask0 = makeEdgeSupportMask(foregroundMask0, options.edgeSupportDilateRadius);
    cv::Mat regionContourMask(gray0.size(), CV_8UC1, cv::Scalar(0));
    cv::Mat bboxMask(gray0.size(), CV_8UC1, cv::Scalar(0));
    bboxMask(bbox0).setTo(255);
    cv::bitwise_and(foregroundMask0, bboxMask, regionContourMask);

    const cv::Mat edgeBinary0 = ImageUtils::extractCannyEdgeBinary(gray0, params.templateEdge);
    cv::Mat edgeCandidateMask;
    cv::bitwise_and(edgeBinary0, edgeSupportMask0, edgeCandidateMask);
    cv::bitwise_and(edgeCandidateMask, bboxMask, edgeCandidateMask);

    if (wantDebug) {
        result.debug.setEdgeBinary0(edgeBinary0);
        result.debug.setEdgeSupportMask0(edgeSupportMask0);
        result.debug.setGradientMagnitude0(gradMag);
    }

    std::vector<std::vector<cv::Point>> cvContours;
    cv::findContours(regionContourMask, cvContours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

    std::vector<ShapePoint> points;
    std::vector<std::vector<int>> contours;
    points.reserve(static_cast<size_t>(std::max(0, cv::countNonZero(regionContourMask))));
    contours.reserve(cvContours.size());

    int contourId = 0;
    for (const std::vector<cv::Point>& contour : cvContours) {
        if (static_cast<int>(contour.size()) < options.minContourLength) {
            continue;
        }
        const std::vector<double> arcLengths = contourArcLengths(contour);
        std::vector<int> modelContour;
        modelContour.reserve(contour.size());
        for (int i = 0; i < static_cast<int>(contour.size()); ++i) {
            const cv::Point pixel = contour[static_cast<size_t>(i)];
            const cv::Point2f rawPoint(static_cast<float>(pixel.x), static_cast<float>(pixel.y));
            const cv::Point2f subpixel = refineEdgePointSubpixel(pixel, gx, gy, gradMag);
            result.debug.rawEdgePoints0.push_back(rawPoint);
            result.debug.subpixelEdgePoints0.push_back(subpixel);
            if (!inImage(subpixel, gray0.size())) {
                continue;
            }
            const int sx = std::clamp(static_cast<int>(std::round(subpixel.x)), 0, gray0.cols - 1);
            const int sy = std::clamp(static_cast<int>(std::round(subpixel.y)), 0, gray0.rows - 1);
            if (edgeSupportMask0.ptr<uchar>(sy)[sx] == 0 || !Geometry::containsPoint(bbox0, subpixel)) {
                continue;
            }

            cv::Point2f normal = normalAt(subpixel, gx, gy);
            if (Geometry::norm(normal) <= eps) {
                normal = contourNormalFallback(contour, i);
            }
            normal = Geometry::normalized(normal);
            if (Geometry::norm(normal) <= eps) {
                continue;
            }

            const float grad = sampleBilinear32F(gradMag, subpixel.x, subpixel.y, 0.0f);
            const float d = options.contrastSampleDistance;
            const float iPlus = sampleBilinear8U(gray0, subpixel.x + d * normal.x, subpixel.y + d * normal.y, 0.0f);
            const float iMinus = sampleBilinear8U(gray0, subpixel.x - d * normal.x, subpixel.y - d * normal.y, 0.0f);
            const float contrast = iPlus - iMinus;

            ShapePoint point;
            point.p = subpixel - center0;
            point.n = normal;
            point.t = ShapePoint::normalToTangent(normal);
            point.gradMag = std::isfinite(grad) ? grad : 0.0f;
            point.contrast = std::isfinite(contrast) ? contrast : 0.0f;
            point.polarity = std::abs(point.contrast) < options.polarityThreshold ? 0 : (point.contrast > 0.0f ? 1 : -1);
            point.contourId = contourId;
            point.contourIndex = i;
            point.arcLength = static_cast<float>(arcLengths[static_cast<size_t>(i)]);
            point.normalizeDirections();
            if (!point.isValid()) {
                continue;
            }

            const int modelPointIndex = static_cast<int>(points.size());
            points.push_back(point);
            modelContour.push_back(modelPointIndex);
        }
        if (!modelContour.empty()) {
            contours.push_back(std::move(modelContour));
            ++contourId;
        }
    }

    computeCurvature(points, contours, options.curvatureWindow);
    computePointReliabilityAndWeight(points, contours);
    computeInformationScore(points);
    deterministicSample(points, contours, options.maxModelPoints);
    std::vector<float> modelOrientationHist = orientationHist(points);
    std::vector<float> modelCurvatureHist = curvatureHist(points);
    result.model.name = QString::fromStdString(options.name);
    result.model.version = QString::fromLatin1(templateVersion);
    result.model.imageSize = gray0.size();
    result.model.bbox0 = bbox0;
    result.model.center0 = center0;
    result.model.foregroundArea0 = foregroundArea0;
    result.model.updateGeometryFromBBoxAndForegroundArea();
    result.model.rectangle2 = rectangle2FromMaskOrBBox(foregroundMask0, bbox0);
    result.model.orientationHist.swap(modelOrientationHist);
    result.model.curvatureHist.swap(modelCurvatureHist);
    result.model.points.swap(points);
    result.model.contours.swap(contours);
    if (options.buildContourModel) {
        result.model.contourModel = buildTemplateContourModel(result.model, params.contourCoarse);
    } else {
        result.model.contourModel.clear();
    }
    result.model.rTable = buildRTableModel(result.model);
    result.model.voteModel = buildTemplateVoteModel(result.model, FullResContourVoteOptions{});
    result.model.layeredRTable = buildLayeredRTableTemplateCache(result.model, LayeredRTableVoteOptions{});
    result.model.chamferCache = buildChamferTemplateCache(result.model, params.response.maxTemplatePointsForResponse, 1.0);
    result.model.lineModCache = buildLineModTemplateCache(result.model);
    result.model.softLineMod360Cache.clear();

    result.model.valid = result.model.bboxArea0 > 0.0
        && result.model.foregroundArea0 > 0.0
        && static_cast<int>(result.model.points.size()) >= params.templateEdge.minEdgePointCount;
    result.ok = result.model.valid;
    result.message = result.ok
        ? std::string("OK")
        : std::string("not enough template edge points");
    if (!result.ok) {
        result.validation.addError(QString::fromStdString(result.message));
    }
    return result;
}

} // namespace VisionTools::Matching::ShapeMatch

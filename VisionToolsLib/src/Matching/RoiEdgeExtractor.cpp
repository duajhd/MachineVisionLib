#include "VisionTools/Matching/RoiEdgeExtractor.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"
#include "VisionTools/Matching/ShapeMatchImageUtils.h"

#include <QElapsedTimer>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr float eps = 1.0e-6f;

bool finitePoint(const cv::Point2f& point)
{
    return std::isfinite(point.x) && std::isfinite(point.y);
}

bool inImage(const cv::Point2f& point, const cv::Size& size)
{
    return finitePoint(point)
        && point.x >= 0.0f && point.y >= 0.0f
        && point.x < static_cast<float>(size.width)
        && point.y < static_cast<float>(size.height);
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
    return (1.0f - ay) * ((1.0f - ax) * row0[x0] + ax * row0[x1])
        + ay * ((1.0f - ax) * row1[x0] + ax * row1[x1]);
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

cv::Point2f normalAt(const cv::Point2f& point, const cv::Mat& gx, const cv::Mat& gy)
{
    const float nx = sampleBilinear32F(gx, point.x, point.y, 0.0f);
    const float ny = sampleBilinear32F(gy, point.x, point.y, 0.0f);
    return Geometry::normalized({nx, ny});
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

bool inIgnoredBorder(const cv::Point2f& point, const cv::Size& size, int border)
{
    return border > 0
        && (point.x < border || point.y < border
            || point.x >= static_cast<float>(size.width - border)
            || point.y >= static_cast<float>(size.height - border));
}

void clearEdgeBorder(cv::Mat& edgeBinary, int border)
{
    if (edgeBinary.empty() || border <= 0) {
        return;
    }
    const int b = std::min({border, edgeBinary.cols, edgeBinary.rows});
    edgeBinary(cv::Rect(0, 0, edgeBinary.cols, b)).setTo(0);
    edgeBinary(cv::Rect(0, edgeBinary.rows - b, edgeBinary.cols, b)).setTo(0);
    edgeBinary(cv::Rect(0, 0, b, edgeBinary.rows)).setTo(0);
    edgeBinary(cv::Rect(edgeBinary.cols - b, 0, b, edgeBinary.rows)).setTo(0);
}

void computeGradient(const cv::Mat& gray, cv::Mat& gx, cv::Mat& gy, cv::Mat& gradMag)
{
    cv::Sobel(gray, gx, CV_32F, 1, 0, 3);
    cv::Sobel(gray, gy, CV_32F, 0, 1, 3);
    cv::magnitude(gx, gy, gradMag);
}

std::vector<double> contourArcLengths(const std::vector<cv::Point>& contour)
{
    std::vector<double> lengths(contour.size(), 0.0);
    for (size_t i = 1; i < contour.size(); ++i) {
        lengths[i] = lengths[i - 1] + Geometry::norm(cv::Point2f(contour[i]) - cv::Point2f(contour[i - 1]));
    }
    return lengths;
}

void computeCurvature(std::vector<ShapePoint>& points,
                      const std::vector<std::vector<int>>& contours,
                      int window,
                      float cornerScale)
{
    const int k = std::max(1, window);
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
            if (Geometry::norm(v0) <= eps || Geometry::norm(v1) <= eps) {
                continue;
            }
            const double length = std::max<double>(Geometry::norm(p1 - p0), 1.0e-6);
            const double angle = std::atan2(Geometry::cross(v0, v1), Geometry::dot(v0, v1));
            point.curvature = static_cast<float>(angle / length);
            point.cornerness = std::clamp(std::abs(point.curvature) * cornerScale, 0.0f, 1.0f);
        }
    }
}

float percentile(std::vector<float> values, double q, float fallback)
{
    values.erase(std::remove_if(values.begin(), values.end(), [](float value) {
                     return !std::isfinite(value) || value < 0.0f;
                 }),
                 values.end());
    if (values.empty()) {
        return fallback;
    }
    std::sort(values.begin(), values.end());
    const size_t index = static_cast<size_t>(std::clamp(q, 0.0, 1.0) * static_cast<double>(values.size() - 1));
    return std::max(values[index], fallback);
}

void computeReliabilityAndWeight(std::vector<ShapePoint>& points, const std::vector<std::vector<int>>& contours)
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
        point.weight = std::max(1.0e-3f, point.reliability * contourWeight);
    }
}

void deterministicSample(std::vector<ShapePoint>& points, std::vector<std::vector<int>>& contours, int maxPoints)
{
    if (maxPoints <= 0 || static_cast<int>(points.size()) <= maxPoints) {
        return;
    }
    std::vector<int> selected;
    selected.reserve(static_cast<size_t>(maxPoints));
    const int contourCount = std::max(1, static_cast<int>(contours.size()));
    for (const std::vector<int>& contour : contours) {
        if (contour.empty() || static_cast<int>(selected.size()) >= maxPoints) {
            continue;
        }
        const int quota = std::max(1, maxPoints / contourCount);
        const int take = std::min<int>(quota, static_cast<int>(contour.size()));
        for (int i = 0; i < take && static_cast<int>(selected.size()) < maxPoints; ++i) {
            const int pos = std::min<int>(static_cast<int>(std::floor(static_cast<double>(i) * contour.size() / take)),
                                          static_cast<int>(contour.size()) - 1);
            selected.push_back(contour[static_cast<size_t>(pos)]);
        }
    }
    for (const std::vector<int>& contour : contours) {
        for (int index : contour) {
            if (static_cast<int>(selected.size()) >= maxPoints) {
                break;
            }
            if (std::find(selected.begin(), selected.end(), index) == selected.end()) {
                selected.push_back(index);
            }
        }
    }
    std::sort(selected.begin(), selected.end());
    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
    if (static_cast<int>(selected.size()) > maxPoints) {
        selected.resize(static_cast<size_t>(maxPoints));
    }

    std::vector<int> oldToNew(points.size(), -1);
    std::vector<ShapePoint> sampled;
    sampled.reserve(selected.size());
    for (int oldIndex : selected) {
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

RoiEdgeQuality computeQuality(const RoiEdgeData& data, int minEdgePointCount)
{
    RoiEdgeQuality quality;
    quality.edgePointCount = static_cast<int>(data.points.size());
    quality.contourCount = static_cast<int>(data.contours.size());
    quality.edgeDensity = data.roiSize.area() > 0
        ? static_cast<double>(quality.edgePointCount) / static_cast<double>(data.roiSize.area())
        : 0.0;
    double gradSum = 0.0;
    double reliabilitySum = 0.0;
    double weightSum = 0.0;
    for (const ShapePoint& point : data.points) {
        gradSum += point.gradMag;
        reliabilitySum += point.reliability;
        weightSum += point.weight;
    }
    if (!data.points.empty()) {
        quality.meanGradMag = gradSum / static_cast<double>(data.points.size());
        quality.meanReliability = reliabilitySum / static_cast<double>(data.points.size());
        quality.meanWeight = weightSum / static_cast<double>(data.points.size());
    }
    quality.enoughEdges = quality.edgePointCount >= minEdgePointCount;
    return quality;
}

std::string rejectReasonForCandidate(Candidate& candidate, const std::string& reason)
{
    candidate.rejected = true;
    candidate.rejectReason = QString::fromStdString(reason);
    return reason;
}

bool validateOptions(const RoiEdgeExtractionOptions& options, const ShapeMatchParams& params, ValidationResult& validation)
{
    if (options.ignoreRoiBorderPixels < 0) {
        validation.addError(QStringLiteral("ignoreRoiBorderPixels must be >= 0"));
    }
    if (options.minContourLength < 1) {
        validation.addError(QStringLiteral("minContourLength must be >= 1"));
    }
    if (options.minEdgePointCount < 0) {
        validation.addError(QStringLiteral("minEdgePointCount must be >= 0"));
    }
    if (options.maxEdgePointsPerRoi < 0) {
        validation.addError(QStringLiteral("maxEdgePointsPerRoi must be >= 0"));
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
    if (options.cornerScale < 0.0f) {
        validation.addError(QStringLiteral("cornerScale must be >= 0"));
    }
    if (options.distanceMaskSize != cv::DIST_MASK_3
        && options.distanceMaskSize != cv::DIST_MASK_5
        && options.distanceMaskSize != cv::DIST_MASK_PRECISE) {
        validation.addError(QStringLiteral("distanceMaskSize must be 3, 5, or DIST_MASK_PRECISE"));
    }
    if (params.roiEdge.cannyLow >= params.roiEdge.cannyHigh) {
        validation.addError(QStringLiteral("roiEdge.cannyLow must be smaller than cannyHigh"));
    }
    if (params.roiEdge.sobelAperture != 3 && params.roiEdge.sobelAperture != 5 && params.roiEdge.sobelAperture != 7) {
        validation.addError(QStringLiteral("roiEdge.sobelAperture must be 3, 5, or 7"));
    }
    EdgeExtractParam roiEdge = params.roiEdge;
    roiEdge.normalize();
    if (!roiEdge.isValid()) {
        validation.addError(QStringLiteral("roiEdge parameters are invalid"));
    }
    if ((options.buildNearestPointMap || options.buildNearestNormalMap)
        && options.distanceMaskSize == cv::DIST_MASK_PRECISE) {
        validation.addWarning(QStringLiteral("nearest maps use DIST_MASK_5 labels because precise distance labels are unavailable"));
    }
    return validation.ok;
}

void setFailure(RoiEdgeExtractionResult& result, const QString& message, const QElapsedTimer& timer)
{
    result.ok = false;
    result.message = message.toStdString();
    result.validation.addError(message);
    result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
}

void failCandidate(RoiEdgeData& data,
                   Candidate candidate,
                   const std::string& reason,
                   std::vector<Candidate>& rejectedCandidates,
                   std::vector<RoiEdgeData>& debugEdges)
{
    data.ok = false;
    data.message = reason;
    rejectReasonForCandidate(candidate, reason);
    rejectedCandidates.push_back(std::move(candidate));
    debugEdges.push_back(data);
}

cv::Mat edgeBinaryForDistance(const RoiEdgeData& data, bool useSubpixelRaster)
{
    if (!useSubpixelRaster) {
        return data.maps.edgeBinary.clone();
    }
    cv::Mat raster(data.roiSize, CV_8UC1, cv::Scalar(0));
    for (const ShapePoint& point : data.points) {
        const int x = static_cast<int>(std::round(point.p.x));
        const int y = static_cast<int>(std::round(point.p.y));
        if (x >= 0 && y >= 0 && x < raster.cols && y < raster.rows) {
            raster.ptr<uchar>(y)[x] = 255;
        }
    }
    return raster;
}

bool buildDistanceMaps(RoiEdgeData& data, const RoiEdgeExtractionOptions& options, ValidationResult& validation)
{
    const cv::Mat edge = edgeBinaryForDistance(data, options.useSubpixelRasterForDistance);
    if (edge.empty() || cv::countNonZero(edge) <= 0) {
        data.message = "empty edge binary for distance transform";
        return false;
    }
    if (options.keepEdgeBinary || data.maps.edgeBinary.empty()) {
        data.maps.edgeBinary = edge.clone();
    }

    if (options.buildDistanceMap || options.buildNearestPointMap || options.buildNearestNormalMap) {
        cv::Mat dtInput(edge.size(), CV_8UC1, cv::Scalar(255));
        dtInput.setTo(0, edge);
        try {
            if (options.buildDistanceMap) {
                cv::distanceTransform(dtInput, data.maps.distanceMap, cv::DIST_L2, options.distanceMaskSize);
            }
        } catch (const cv::Exception&) {
            data.message = "distance transform failed";
            return false;
        }
        if (options.buildDistanceGradient && !data.maps.distanceMap.empty()) {
            cv::Sobel(data.maps.distanceMap, data.maps.distanceGradX, CV_32F, 1, 0, 3, 1.0 / 8.0);
            cv::Sobel(data.maps.distanceMap, data.maps.distanceGradY, CV_32F, 0, 1, 3, 1.0 / 8.0);
        }
    }

    if (options.buildNearestPointMap || options.buildNearestNormalMap) {
        cv::Mat dtInput(edge.size(), CV_8UC1, cv::Scalar(255));
        dtInput.setTo(0, edge);
        cv::Mat labelDistance;
        cv::Mat labels;
        const int labelMaskSize = options.distanceMaskSize == cv::DIST_MASK_3 ? cv::DIST_MASK_3 : cv::DIST_MASK_5;
        try {
            cv::distanceTransform(dtInput, labelDistance, labels, cv::DIST_L2, labelMaskSize, cv::DIST_LABEL_PIXEL);
        } catch (const cv::Exception&) {
            if (options.allowMissingNearestMaps) {
                validation.addWarning(QStringLiteral("nearest map build failed"));
                return true;
            }
            data.message = "nearest map build failed";
            return false;
        }
        double maxLabelValue = 0.0;
        cv::minMaxLoc(labels, nullptr, &maxLabelValue);
        const int maxLabel = static_cast<int>(maxLabelValue);
        if (maxLabel <= 0) {
            if (options.allowMissingNearestMaps) {
                validation.addWarning(QStringLiteral("nearest map build failed"));
                return true;
            }
            data.message = "nearest map build failed";
            return false;
        }

        std::vector<cv::Point2f> labelPoint(static_cast<size_t>(maxLabel + 1), cv::Point2f(-1.0f, -1.0f));
        std::vector<cv::Point2f> labelNormal(static_cast<size_t>(maxLabel + 1), cv::Point2f());
        for (int y = 0; y < edge.rows; ++y) {
            const uchar* edgeRow = edge.ptr<uchar>(y);
            const int* labelRow = labels.ptr<int>(y);
            for (int x = 0; x < edge.cols; ++x) {
                if (edgeRow[x] == 0) {
                    continue;
                }
                const int label = labelRow[x];
                if (label <= 0 || label > maxLabel || labelPoint[static_cast<size_t>(label)].x >= 0.0f) {
                    continue;
                }
                labelPoint[static_cast<size_t>(label)] = {static_cast<float>(x), static_cast<float>(y)};
                cv::Point2f normal;
                if (!data.maps.edgeNormalX.empty() && !data.maps.edgeNormalY.empty()) {
                    normal = {data.maps.edgeNormalX.at<float>(y, x), data.maps.edgeNormalY.at<float>(y, x)};
                }
                if (Geometry::norm(normal) <= eps) {
                    for (const ShapePoint& point : data.points) {
                        if (static_cast<int>(std::round(point.p.x)) == x && static_cast<int>(std::round(point.p.y)) == y) {
                            normal = point.n;
                            break;
                        }
                    }
                }
                labelNormal[static_cast<size_t>(label)] = Geometry::normalized(normal);
            }
        }

        if (options.buildNearestPointMap) {
            data.maps.nearestEdgeX = cv::Mat(edge.size(), CV_32F, cv::Scalar(-1.0f));
            data.maps.nearestEdgeY = cv::Mat(edge.size(), CV_32F, cv::Scalar(-1.0f));
        }
        if (options.buildNearestNormalMap) {
            data.maps.nearestNormalX = cv::Mat(edge.size(), CV_32F, cv::Scalar(0.0f));
            data.maps.nearestNormalY = cv::Mat(edge.size(), CV_32F, cv::Scalar(0.0f));
        }
        for (int y = 0; y < labels.rows; ++y) {
            const int* labelRow = labels.ptr<int>(y);
            for (int x = 0; x < labels.cols; ++x) {
                const int label = labelRow[x];
                if (label <= 0 || label > maxLabel) {
                    continue;
                }
                const cv::Point2f p = labelPoint[static_cast<size_t>(label)];
                const cv::Point2f n = labelNormal[static_cast<size_t>(label)];
                if (options.buildNearestPointMap && p.x >= 0.0f) {
                    data.maps.nearestEdgeX.at<float>(y, x) = p.x;
                    data.maps.nearestEdgeY.at<float>(y, x) = p.y;
                }
                if (options.buildNearestNormalMap) {
                    data.maps.nearestNormalX.at<float>(y, x) = n.x;
                    data.maps.nearestNormalY.at<float>(y, x) = n.y;
                }
            }
        }
    }
    return true;
}

void buildEdgeNormalMap(RoiEdgeData& data)
{
    data.maps.edgeNormalX = cv::Mat(data.roiSize, CV_32F, cv::Scalar(0.0f));
    data.maps.edgeNormalY = cv::Mat(data.roiSize, CV_32F, cv::Scalar(0.0f));
    cv::Mat weightMap(data.roiSize, CV_32F, cv::Scalar(-1.0f));
    for (const ShapePoint& point : data.points) {
        const int x = static_cast<int>(std::round(point.p.x));
        const int y = static_cast<int>(std::round(point.p.y));
        if (x < 0 || y < 0 || x >= data.roiSize.width || y >= data.roiSize.height) {
            continue;
        }
        float& storedWeight = weightMap.at<float>(y, x);
        if (point.weight >= storedWeight) {
            storedWeight = point.weight;
            data.maps.edgeNormalX.at<float>(y, x) = point.n.x;
            data.maps.edgeNormalY.at<float>(y, x) = point.n.y;
        }
    }
}

} // namespace

void RoiEdgeMaps::clear()
{
    edgeBinary.release();
    distanceMap.release();
    distanceGradX.release();
    distanceGradY.release();
    edgeNormalX.release();
    edgeNormalY.release();
    nearestEdgeX.release();
    nearestEdgeY.release();
    nearestNormalX.release();
    nearestNormalY.release();
}

void RoiEdgeData::clear()
{
    candidateId = -1;
    roi0 = {};
    roiSize = {};
    ok = false;
    message.clear();
    points.clear();
    contours.clear();
    maps.clear();
    roiGray.release();
    quality = {};
}

void RoiEdgeExtractionDebugData::clear()
{
    inputCandidates.clear();
    acceptedCandidates.clear();
    rejectedCandidates.clear();
    roiEdges.clear();
}

RoiEdgeExtractor::RoiEdgeExtractor()
    : params_(ShapeMatchParams::defaultParams())
{
}

RoiEdgeExtractor::RoiEdgeExtractor(const ShapeMatchParams& params)
    : params_(params)
{
}

void RoiEdgeExtractor::setParams(const ShapeMatchParams& params)
{
    params_ = params;
}

const ShapeMatchParams& RoiEdgeExtractor::params() const
{
    return params_;
}

RoiEdgeExtractionResult RoiEdgeExtractor::extractFromFilterResult(
    const cv::Mat& gray0,
    const CandidateFilterResult& filterResult,
    const RoiEdgeExtractionOptions& options) const
{
    if (!filterResult.ok) {
        RoiEdgeExtractionResult result;
        result.ok = false;
        result.message = "candidate filter result is not ok";
        result.validation.addError(QStringLiteral("candidate filter result is not ok"));
        return result;
    }
    return extract(gray0, filterResult.candidates, options);
}

RoiEdgeExtractionResult RoiEdgeExtractor::extractFromPreprocessAndFilterResult(
    const ImagePreprocessResult& preprocessResult,
    const CandidateFilterResult& filterResult,
    const RoiEdgeExtractionOptions& options) const
{
    if (!preprocessResult.ok) {
        RoiEdgeExtractionResult result;
        result.ok = false;
        result.message = "preprocess result is not ok";
        result.validation.addError(QStringLiteral("preprocess result is not ok"));
        return result;
    }
    return extractFromFilterResult(preprocessResult.pyramid.gray0, filterResult, options);
}

RoiEdgeExtractionResult RoiEdgeExtractor::extract(
    const cv::Mat& gray0Input,
    const std::vector<Candidate>& candidates,
    const RoiEdgeExtractionOptions& options) const
{
    QElapsedTimer timer;
    timer.start();

    RoiEdgeExtractionResult result;
    if (gray0Input.empty()) {
        setFailure(result, QStringLiteral("gray0 is empty"), timer);
        return result;
    }
    if (!validateOptions(options, params_, result.validation)) {
        result.message = result.validation.message().toStdString();
        result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
        return result;
    }

    ShapeMatchParams params = params_;
    params.normalize();
    const bool wantDebug = options.enableDebug || params.enableDebug;
    if (wantDebug) {
        result.debug.inputCandidates = candidates;
    }

    const cv::Mat gray0 = ImageUtils::makeGray8(gray0Input);
    if (gray0.empty()) {
        setFailure(result, QStringLiteral("Failed to convert gray0 to CV_8UC1"), timer);
        return result;
    }
    if (candidates.empty()) {
        result.ok = true;
        result.message = "no candidates";
        result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
        return result;
    }

    const cv::Rect imageBounds(0, 0, gray0.cols, gray0.rows);
    const int minEdgePointCount = options.minEdgePointCount > 0 ? options.minEdgePointCount : std::max(20, params.roiEdge.minEdgePointCount);
    std::vector<RoiEdgeData> debugEdges;

    for (const Candidate& inputCandidate : candidates) {
        Candidate candidate = inputCandidate;
        candidate.rejected = false;
        candidate.rejectReason.clear();

        RoiEdgeData data;
        data.candidateId = candidate.id;
        cv::Rect roi0 = candidate.roi0 & imageBounds;
        data.roi0 = roi0;
        if (roi0.empty()) {
            failCandidate(data, candidate, "roi is empty", result.rejectedCandidates, debugEdges);
            if (!options.continueOnCandidateFailure) {
                break;
            }
            continue;
        }

        const cv::Mat roiGray = gray0(roi0).clone();
        data.roiSize = roiGray.size();
        if (options.keepRoiGray) {
            data.roiGray = roiGray.clone();
        }

        cv::Mat workGray = ImageUtils::gaussianBlurIfNeeded(roiGray, params.roiEdge.gaussianSigma);
        cv::Mat gx;
        cv::Mat gy;
        cv::Mat gradMag;
        computeGradient(workGray, gx, gy, gradMag);

        cv::Mat edgeBinary = ImageUtils::extractCannyEdgeBinary(roiGray, params.roiEdge);
        if (edgeBinary.empty()) {
            failCandidate(data, candidate, "no roi edges", result.rejectedCandidates, debugEdges);
            if (!options.continueOnCandidateFailure) {
                break;
            }
            continue;
        }
        clearEdgeBorder(edgeBinary, options.ignoreRoiBorderPixels);
        if (cv::countNonZero(edgeBinary) <= 0) {
            data.maps.edgeBinary = options.keepEdgeBinary ? edgeBinary.clone() : cv::Mat();
            failCandidate(data, candidate, "no roi edges", result.rejectedCandidates, debugEdges);
            if (!options.continueOnCandidateFailure) {
                break;
            }
            continue;
        }
        if (options.keepEdgeBinary) {
            data.maps.edgeBinary = edgeBinary.clone();
        } else {
            data.maps.edgeBinary = edgeBinary;
        }

        std::vector<std::vector<cv::Point>> cvContours;
        cv::findContours(edgeBinary, cvContours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
        std::vector<ShapePoint> points;
        std::vector<std::vector<int>> contours;
        int contourId = 0;
        for (const std::vector<cv::Point>& contour : cvContours) {
            if (static_cast<int>(contour.size()) < options.minContourLength) {
                continue;
            }
            const std::vector<double> arcLengths = contourArcLengths(contour);
            std::vector<int> pointIndices;
            pointIndices.reserve(contour.size());
            for (int i = 0; i < static_cast<int>(contour.size()); ++i) {
                const cv::Point pixel = contour[static_cast<size_t>(i)];
                const cv::Point2f subpixel = refineEdgePointSubpixel(pixel, gx, gy, gradMag);
                if (!inImage(subpixel, roiGray.size()) || inIgnoredBorder(subpixel, roiGray.size(), options.ignoreRoiBorderPixels)) {
                    continue;
                }
                cv::Point2f normal = normalAt(subpixel, gx, gy);
                normal = Geometry::normalized(normal);
                if (Geometry::norm(normal) <= eps) {
                    continue;
                }
                const float grad = sampleBilinear32F(gradMag, subpixel.x, subpixel.y, 0.0f);
                if (!std::isfinite(grad)) {
                    continue;
                }
                const float d = options.contrastSampleDistance;
                const float iPlus = sampleBilinear8U(roiGray, subpixel.x + d * normal.x, subpixel.y + d * normal.y, 0.0f);
                const float iMinus = sampleBilinear8U(roiGray, subpixel.x - d * normal.x, subpixel.y - d * normal.y, 0.0f);
                const float contrast = iPlus - iMinus;

                ShapePoint point;
                point.p = subpixel;
                point.n = normal;
                point.t = ShapePoint::normalToTangent(normal);
                point.gradMag = grad;
                point.contrast = std::isfinite(contrast) ? contrast : 0.0f;
                point.polarity = std::abs(point.contrast) < options.polarityThreshold ? 0 : (point.contrast > 0.0f ? 1 : -1);
                point.contourId = contourId;
                point.contourIndex = i;
                point.arcLength = static_cast<float>(arcLengths[static_cast<size_t>(i)]);
                point.normalizeDirections();
                if (!point.isValid()) {
                    continue;
                }
                pointIndices.push_back(static_cast<int>(points.size()));
                points.push_back(point);
            }
            if (!pointIndices.empty()) {
                contours.push_back(std::move(pointIndices));
                ++contourId;
            }
        }

        if (points.empty() || contours.empty()) {
            failCandidate(data, candidate, "no valid roi edge contours", result.rejectedCandidates, debugEdges);
            if (!options.continueOnCandidateFailure) {
                break;
            }
            continue;
        }

        computeCurvature(points, contours, options.curvatureWindow, options.cornerScale);
        computeReliabilityAndWeight(points, contours);
        deterministicSample(points, contours, options.maxEdgePointsPerRoi);
        data.points = std::move(points);
        data.contours = std::move(contours);

        if (options.buildEdgeNormalMap || options.buildNearestNormalMap) {
            buildEdgeNormalMap(data);
        }

        if (!buildDistanceMaps(data, options, result.validation)) {
            const std::string reason = data.message.empty() ? "distance transform failed" : data.message;
            failCandidate(data, candidate, reason, result.rejectedCandidates, debugEdges);
            if (!options.continueOnCandidateFailure) {
                break;
            }
            continue;
        }

        data.quality = computeQuality(data, minEdgePointCount);
        if (!data.quality.enoughEdges) {
            failCandidate(data, candidate, "not enough roi edge points", result.rejectedCandidates, debugEdges);
            if (!options.continueOnCandidateFailure) {
                break;
            }
            continue;
        }

        data.ok = true;
        data.message = "ok";
        candidate.roi0 = roi0;
        result.candidatesWithEdges.push_back(candidate);
        result.roiEdges.push_back(data);
        debugEdges.push_back(data);
    }

    if (wantDebug) {
        result.debug.acceptedCandidates = result.candidatesWithEdges;
        result.debug.rejectedCandidates = result.rejectedCandidates;
        result.debug.roiEdges = debugEdges;
    }

    result.ok = true;
    result.message = result.candidatesWithEdges.empty() ? "no candidates with enough roi edges" : "ok";
    result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
    return result;
}

} // namespace VisionTools::Matching::ShapeMatch

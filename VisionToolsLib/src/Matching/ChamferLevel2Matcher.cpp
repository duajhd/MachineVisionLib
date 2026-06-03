#include "VisionTools/Matching/ChamferLevel2Matcher.h"

#include "VisionTools/Matching/ChamferSimd.h"
#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QElapsedTimer>
#include <QDebug>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr double kEps = 1.0e-9;

bool fail(QString* errorMessage, const QString& message)
{
    if (errorMessage) {
        *errorMessage = message;
    }
    return false;
}

struct ChamferResponse
{
    double score = 0.0;
    double meanDistance = 0.0;
    double cost = 0.0;
};

struct ChamferSearchStats
{
    qint64 pointEvaluations = 0;
    qint64 rowEvaluations = 0;
    qint64 rowEvaluatedCenters = 0;
    qint64 refineCalls = 0;
};

std::string backendName(ChamferComputeBackend backend)
{
    switch (backend) {
    case ChamferComputeBackend::ScalarPoint:
        return "ScalarPoint";
    case ChamferComputeBackend::ScalarRow:
        return "ScalarRow";
    case ChamferComputeBackend::SimdRow:
        return "SimdRow";
    }
    return "Unknown";
}

void summarizeTemplateOffsets(const std::vector<ChamferTemplateL2>& templatesL2,
                              int* minOffsets,
                              int* maxOffsets,
                              double* avgOffsets)
{
    if (minOffsets) *minOffsets = 0;
    if (maxOffsets) *maxOffsets = 0;
    if (avgOffsets) *avgOffsets = 0.0;
    if (templatesL2.empty()) {
        return;
    }
    int minValue = std::numeric_limits<int>::max();
    int maxValue = 0;
    qint64 total = 0;
    for (const ChamferTemplateL2& tmpl : templatesL2) {
        const int count = static_cast<int>(tmpl.offsets.size());
        minValue = std::min(minValue, count);
        maxValue = std::max(maxValue, count);
        total += count;
    }
    if (minOffsets) *minOffsets = minValue == std::numeric_limits<int>::max() ? 0 : minValue;
    if (maxOffsets) *maxOffsets = maxValue;
    if (avgOffsets) *avgOffsets = static_cast<double>(total) / static_cast<double>(templatesL2.size());
}

int countEdgePointsInRectangle2(const cv::Mat& edgeBinary, const Rectangle2f& rect)
{
    if (edgeBinary.empty() || edgeBinary.type() != CV_8UC1 || !rect.isValid()) {
        return 0;
    }
    const std::vector<cv::Point2f> corners = rectangle2Corners(rect);
    if (corners.size() != 4) {
        return 0;
    }
    cv::Rect bbox = cv::boundingRect(corners);
    bbox = Geometry::clipRect(bbox, edgeBinary.size());
    if (bbox.empty()) {
        return 0;
    }
    int count = 0;
    for (int y = bbox.y; y < bbox.y + bbox.height; ++y) {
        const uchar* row = edgeBinary.ptr<uchar>(y);
        for (int x = bbox.x; x < bbox.x + bbox.width; ++x) {
            if (row[x] == 0) {
                continue;
            }
            if (cv::pointPolygonTest(corners, cv::Point2f(static_cast<float>(x), static_cast<float>(y)), false) >= 0.0) {
                ++count;
            }
        }
    }
    return count;
}

cv::Mat normalizeEdgeBinary(const cv::Mat& edge)
{
    if (edge.empty() || edge.channels() != 1) {
        return {};
    }
    cv::Mat edge8;
    if (edge.type() == CV_8UC1) {
        edge8 = edge;
    } else {
        edge.convertTo(edge8, CV_8U);
    }
    cv::Mat binary;
    cv::compare(edge8, 0, binary, cv::CMP_GT);
    return binary;
}

cv::Mat buildEdgeBinary2(const ImagePreprocessResult& preprocess, const ChamferLevel2Options& options)
{
    cv::Mat edge = normalizeEdgeBinary(preprocess.level2.edgeBinary2);
    if (!edge.empty()) {
        return edge;
    }
    edge = normalizeEdgeBinary(preprocess.level2.edge2);
    if (!edge.empty()) {
        return edge;
    }
    if (preprocess.pyramid.gray2.empty()) {
        return {};
    }
    cv::Mat gray8;
    if (preprocess.pyramid.gray2.type() == CV_8UC1) {
        gray8 = preprocess.pyramid.gray2;
    } else {
        preprocess.pyramid.gray2.convertTo(gray8, CV_8U);
    }
    cv::Mat blurred;
    if (options.gaussianSigma > 0.0) {
        cv::GaussianBlur(gray8, blurred, cv::Size(3, 3), options.gaussianSigma);
    } else {
        blurred = gray8;
    }
    cv::Mat canny;
    cv::Canny(blurred, canny, options.cannyLow, options.cannyHigh);
    return normalizeEdgeBinary(canny);
}

cv::Mat buildDistanceMap2(const cv::Mat& edgeBinary2)
{
    cv::Mat inverted;
    cv::compare(edgeBinary2, 0, inverted, cv::CMP_EQ);
    cv::Mat distance;
    cv::distanceTransform(inverted, distance, cv::DIST_L2, 3);
    return distance;
}

std::vector<ShapePoint> sampledTemplatePoints(const TemplateModel& model, int maxPoints)
{
    std::vector<ShapePoint> points;
    for (const ShapePoint& point : model.points) {
        if (point.isValid() && point.weight > 0.0f) {
            points.push_back(point);
        }
    }
    if (maxPoints > 0 && static_cast<int>(points.size()) > maxPoints) {
        std::vector<ShapePoint> sampled;
        sampled.reserve(static_cast<size_t>(maxPoints));
        for (int i = 0; i < maxPoints; ++i) {
            const size_t index = static_cast<size_t>(
                std::floor(static_cast<double>(i) * points.size() / maxPoints));
            sampled.push_back(points[std::min(index, points.size() - 1)]);
        }
        points.swap(sampled);
    }
    return points;
}

cv::Rect2f bboxOf(const std::vector<ChamferRotatedTemplatePoint>& points)
{
    if (points.empty()) {
        return {};
    }
    float minX = points.front().p0.x;
    float maxX = points.front().p0.x;
    float minY = points.front().p0.y;
    float maxY = points.front().p0.y;
    for (const ChamferRotatedTemplatePoint& point : points) {
        minX = std::min(minX, point.p0.x);
        maxX = std::max(maxX, point.p0.x);
        minY = std::min(minY, point.p0.y);
        maxY = std::max(maxY, point.p0.y);
    }
    return {minX, minY, std::max(0.0f, maxX - minX), std::max(0.0f, maxY - minY)};
}

std::vector<ChamferTemplateL2> buildTemplatesL2(const ChamferTemplateCache& cache,
                                                const Scale2D& level0ToLevel2,
                                                const ChamferLevel2Options& options)
{
    std::vector<ChamferTemplateL2> output;
    output.reserve(cache.rotations.size());
    for (const RotatedTemplateLut& rotation : cache.rotations) {
        ChamferTemplateL2 tmpl;
        tmpl.angleDeg = rotation.angleDeg;
        struct Key
        {
            int dx;
            int dy;
            bool operator==(const Key& other) const { return dx == other.dx && dy == other.dy; }
        };
        struct Hash
        {
            size_t operator()(const Key& key) const
            {
                return static_cast<size_t>(key.dx) * 73856093u ^ static_cast<size_t>(key.dy) * 19349663u;
            }
        };
        std::unordered_map<Key, ChamferTemplateL2::Offset, Hash> merged;
        for (const ChamferRotatedTemplatePoint& point : rotation.points) {
            const int dx = cvRound(point.p0.x * level0ToLevel2.sx);
            const int dy = cvRound(point.p0.y * level0ToLevel2.sy);
            Key key{dx, dy};
            ChamferTemplateL2::Offset& offset = merged[key];
            offset.dx = dx;
            offset.dy = dy;
            offset.weight += options.useTemplatePointWeights ? point.weight : 1.0f;
            offset.pointCount += 1;
        }
        tmpl.offsets.reserve(merged.size());
        for (const auto& item : merged) {
            tmpl.offsets.push_back(item.second);
        }
        std::sort(tmpl.offsets.begin(), tmpl.offsets.end(), [](const auto& a, const auto& b) {
            if (a.dy != b.dy) return a.dy < b.dy;
            return a.dx < b.dx;
        });
        if (!tmpl.offsets.empty()) {
            int minX = tmpl.offsets.front().dx;
            int maxX = tmpl.offsets.front().dx;
            int minY = tmpl.offsets.front().dy;
            int maxY = tmpl.offsets.front().dy;
            for (const auto& offset : tmpl.offsets) {
                tmpl.totalWeight += offset.weight;
                minX = std::min(minX, offset.dx);
                maxX = std::max(maxX, offset.dx);
                minY = std::min(minY, offset.dy);
                maxY = std::max(maxY, offset.dy);
            }
            tmpl.bboxL2 = {minX, minY, maxX - minX + 1, maxY - minY + 1};
            tmpl.valid = tmpl.totalWeight > 0.0;
        }
        output.push_back(std::move(tmpl));
    }
    return output;
}

ChamferResponse evaluateChamferAt(const cv::Mat& distanceMap2,
                                  const ChamferTemplateL2& tmpl,
                                  const cv::Point2f& centerL2,
                                  const ChamferLevel2Options& options)
{
    ChamferResponse response;
    if (!tmpl.valid || distanceMap2.empty() || tmpl.totalWeight <= 0.0) {
        return response;
    }
    const int cx = cvRound(centerL2.x);
    const int cy = cvRound(centerL2.y);
    for (const auto& offset : tmpl.offsets) {
        const int x = cx + offset.dx;
        const int y = cy + offset.dy;
        double d = options.maxDistanceL2;
        if (x >= 0 && y >= 0 && x < distanceMap2.cols && y < distanceMap2.rows) {
            d = std::min<double>(distanceMap2.at<float>(y, x), options.maxDistanceL2);
        }
        response.cost += offset.weight * (options.useSquaredDistance ? d * d : d);
    }
    const double meanCost = response.cost / std::max(kEps, tmpl.totalWeight);
    response.meanDistance = options.useSquaredDistance ? std::sqrt(std::max(0.0, meanCost)) : meanCost;
    response.score = std::exp(-response.meanDistance / std::max(kEps, options.responseSigma));
    response.score = std::clamp(response.score, 0.0, 1.0);
    return response;
}

ChamferResponse responseFromRow(const ChamferRowResponse& row, int x)
{
    ChamferResponse response;
    if (x < row.xStart || x >= row.xEnd) {
        return response;
    }
    const int index = x - row.xStart;
    response.score = row.score[static_cast<size_t>(index)];
    response.meanDistance = row.meanDistance[static_cast<size_t>(index)];
    response.cost = row.cost[static_cast<size_t>(index)];
    return response;
}

ChamferRowResponse evaluateRow(const cv::Mat& distanceMap,
                               const ChamferTemplateL2& tmpl,
                               int centerY,
                               int xStart,
                               int xEnd,
                               const ChamferLevel2Options& options)
{
    if (options.computeBackend == ChamferComputeBackend::SimdRow) {
        return evaluateChamferRowSimd(distanceMap, tmpl, centerY, xStart, xEnd, options);
    }
    return evaluateChamferRowScalar(distanceMap, tmpl, centerY, xStart, xEnd, options);
}

void addEvaluation(std::vector<ChamferL2Peak>& peaks,
                   cv::Mat* responseMap,
                   const cv::Rect& searchRoi,
                   const cv::Mat& distanceMap,
                   const ChamferTemplateL2& tmpl,
                   const cv::Point& center,
                   const ChamferLevel2Options& options,
                   int angleIndex,
                   ChamferSearchStats* stats = nullptr)
{
    if (stats) {
        ++stats->pointEvaluations;
    }
    const ChamferResponse response = evaluateChamferAt(distanceMap, tmpl, {static_cast<float>(center.x), static_cast<float>(center.y)}, options);
    if (responseMap && !responseMap->empty() && searchRoi.contains(center)) {
        responseMap->at<float>(center.y - searchRoi.y, center.x - searchRoi.x) =
            std::max(responseMap->at<float>(center.y - searchRoi.y, center.x - searchRoi.x), static_cast<float>(response.score));
    }
    ChamferL2Peak peak;
    peak.centerL2 = {static_cast<float>(center.x), static_cast<float>(center.y)};
    peak.angleDeg = tmpl.angleDeg;
    peak.score = response.score;
    peak.meanDistance = response.meanDistance;
    peak.cost = response.cost;
    peak.angleIndex = angleIndex;
    peak.valid = response.score > 0.0;
    peaks.push_back(peak);
}

void addEvaluationResponse(std::vector<ChamferL2Peak>& peaks,
                           cv::Mat* responseMap,
                           const cv::Rect& searchRoi,
                           const cv::Point& center,
                           const ChamferResponse& response,
                           const ChamferTemplateL2& tmpl,
                           int angleIndex,
                           ChamferSearchStats* stats = nullptr)
{
    if (stats) {
        ++stats->rowEvaluatedCenters;
    }
    if (responseMap && !responseMap->empty() && searchRoi.contains(center)) {
        responseMap->at<float>(center.y - searchRoi.y, center.x - searchRoi.x) =
            std::max(responseMap->at<float>(center.y - searchRoi.y, center.x - searchRoi.x), static_cast<float>(response.score));
    }
    ChamferL2Peak peak;
    peak.centerL2 = {static_cast<float>(center.x), static_cast<float>(center.y)};
    peak.angleDeg = tmpl.angleDeg;
    peak.score = response.score;
    peak.meanDistance = response.meanDistance;
    peak.cost = response.cost;
    peak.angleIndex = angleIndex;
    peak.valid = response.score > 0.0;
    peaks.push_back(peak);
}

void refineAround(std::vector<ChamferL2Peak>& peaks,
                  cv::Mat* responseMap,
                  const cv::Rect& searchRoi,
                  const cv::Mat& distanceMap,
                  const ChamferTemplateL2& tmpl,
                  const cv::Point& center,
                  int radius,
                  int step,
                  const ChamferLevel2Options& options,
                  int angleIndex,
                  ChamferSearchStats* stats = nullptr)
{
    if (stats) {
        ++stats->refineCalls;
    }
    step = std::max(1, step);
    const int x0 = std::max(searchRoi.x, center.x - radius);
    const int y0 = std::max(searchRoi.y, center.y - radius);
    const int x1 = std::min(searchRoi.x + searchRoi.width - 1, center.x + radius);
    const int y1 = std::min(searchRoi.y + searchRoi.height - 1, center.y + radius);
    for (int y = y0; y <= y1; y += step) {
        if (options.computeBackend != ChamferComputeBackend::ScalarPoint && step <= 2) {
            const ChamferRowResponse row = evaluateRow(distanceMap, tmpl, y, x0, x1 + 1, options);
            if (stats) {
                ++stats->rowEvaluations;
            }
            for (int x = x0; x <= x1; x += step) {
                addEvaluationResponse(peaks, responseMap, searchRoi, {x, y}, responseFromRow(row, x), tmpl, angleIndex, stats);
            }
            continue;
        }
        for (int x = x0; x <= x1; x += step) {
            addEvaluation(peaks, responseMap, searchRoi, distanceMap, tmpl, {x, y}, options, angleIndex, stats);
        }
    }
}

std::vector<ChamferL2Peak> searchOneAngleAdaptive(cv::Mat* responseMap,
                                                  const cv::Mat& distanceMap,
                                                  const ChamferTemplateL2& tmpl,
                                                  const cv::Rect& searchRoi,
                                                  const ChamferLevel2Options& options,
                                                  int angleIndex,
                                                  ChamferSearchStats* stats = nullptr)
{
    std::vector<ChamferL2Peak> peaks;
    if (!tmpl.valid || searchRoi.empty()) {
        return peaks;
    }
    for (int y = searchRoi.y; y < searchRoi.y + searchRoi.height; y += options.lowScoreStepPx) {
        ChamferRowResponse row;
        const bool useRowForCoarse = options.computeBackend != ChamferComputeBackend::ScalarPoint
            && options.lowScoreStepPx <= 2;
        if (useRowForCoarse) {
            row = evaluateRow(distanceMap, tmpl, y, searchRoi.x, searchRoi.x + searchRoi.width, options);
            if (stats) {
                ++stats->rowEvaluations;
            }
        }
        for (int x = searchRoi.x; x < searchRoi.x + searchRoi.width; x += options.lowScoreStepPx) {
            const cv::Point center{x, y};
            if (useRowForCoarse) {
                addEvaluationResponse(peaks, responseMap, searchRoi, center, responseFromRow(row, x), tmpl, angleIndex, stats);
            } else {
                addEvaluation(peaks, responseMap, searchRoi, distanceMap, tmpl, center, options, angleIndex, stats);
            }
            const double score = peaks.back().score;
            if (score >= options.lowScoreThreshold) {
                refineAround(peaks, responseMap, searchRoi, distanceMap, tmpl, center, options.refineWindowRadiusPx, options.midScoreStepPx, options, angleIndex, stats);
            }
            if (score >= options.midScoreThreshold) {
                refineAround(peaks, responseMap, searchRoi, distanceMap, tmpl, center, options.refineWindowRadiusPx, options.highScoreStepPx, options, angleIndex, stats);
            }
            if (score >= options.strongScoreThreshold) {
                refineAround(peaks, responseMap, searchRoi, distanceMap, tmpl, center, options.strongRefineWindowRadiusPx, options.strongScoreStepPx, options, angleIndex, stats);
            }
        }
    }
    std::sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.centerL2.y != b.centerL2.y) return a.centerL2.y < b.centerL2.y;
        return a.centerL2.x < b.centerL2.x;
    });
    if (options.refineTopCoarsePeaks
        && options.topCoarsePeaksToRefine > 0
        && searchRoi.area() >= options.topCoarseRefineMinSearchRoiArea
        && !peaks.empty()) {
        const int refineCount = std::min(options.topCoarsePeaksToRefine, static_cast<int>(peaks.size()));
        std::vector<cv::Point> centers;
        centers.reserve(static_cast<size_t>(refineCount));
        for (int i = 0; i < refineCount; ++i) {
            centers.push_back({cvRound(peaks[static_cast<size_t>(i)].centerL2.x),
                               cvRound(peaks[static_cast<size_t>(i)].centerL2.y)});
        }
        for (const cv::Point& center : centers) {
            refineAround(peaks,
                         responseMap,
                         searchRoi,
                         distanceMap,
                         tmpl,
                         center,
                         options.refineWindowRadiusPx,
                         options.strongScoreStepPx,
                         options,
                         angleIndex,
                         stats);
        }
        std::sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.centerL2.y != b.centerL2.y) return a.centerL2.y < b.centerL2.y;
            return a.centerL2.x < b.centerL2.x;
        });
    }
    if (static_cast<int>(peaks.size()) > options.maxCoarsePeaksPerAngle) {
        peaks.resize(static_cast<size_t>(options.maxCoarsePeaksPerAngle));
    }
    return peaks;
}

cv::Rect searchRoiForCandidate(const Candidate& candidate,
                               const cv::Size& imageSize,
                               int padding)
{
    cv::Rect roi = candidate.rectL2;
    if (roi.empty() && candidate.rectangle2L2.isValid()) {
        std::vector<cv::Point2f> corners = rectangle2Corners(candidate.rectangle2L2);
        std::vector<cv::Point> points;
        for (const cv::Point2f& p : corners) {
            points.push_back({cvRound(p.x), cvRound(p.y)});
        }
        roi = cv::boundingRect(points);
    }
    roi.x -= padding;
    roi.y -= padding;
    roi.width += 2 * padding;
    roi.height += 2 * padding;
    return Geometry::clipRect(roi, imageSize);
}

std::vector<ChamferL2Peak> nmsPeaks(std::vector<ChamferL2Peak> peaks,
                                    const ChamferLevel2Options& options,
                                    double templateShortSideL2)
{
    peaks.erase(std::remove_if(peaks.begin(), peaks.end(), [&](const ChamferL2Peak& peak) {
                    return peak.score < options.minAcceptScore;
                }),
                peaks.end());
    std::sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.angleIndex != b.angleIndex) return a.angleIndex < b.angleIndex;
        if (a.centerL2.y != b.centerL2.y) return a.centerL2.y < b.centerL2.y;
        return a.centerL2.x < b.centerL2.x;
    });
    const double centerThreshold = options.nmsCenterDistanceL2 > 0.0
        ? options.nmsCenterDistanceL2
        : std::max(3.0, options.nmsCenterShortSideFactor * templateShortSideL2);
    std::vector<ChamferL2Peak> kept;
    for (const ChamferL2Peak& peak : peaks) {
        bool duplicate = false;
        for (const ChamferL2Peak& existing : kept) {
            const double dx = peak.centerL2.x - existing.centerL2.x;
            const double dy = peak.centerL2.y - existing.centerL2.y;
            const double dist = std::sqrt(dx * dx + dy * dy);
            if (dist <= centerThreshold && std::abs(Geometry::angleDiffDeg(peak.angleDeg, existing.angleDeg)) <= options.nmsAngleThresholdDeg) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            kept.push_back(peak);
            if (static_cast<int>(kept.size()) >= options.maxPeaksPerRoi) {
                break;
            }
        }
    }
    return kept;
}

std::vector<int> angleIndicesForCandidate(const Candidate& candidate,
                                          const std::vector<ChamferTemplateL2>& templatesL2,
                                          const ChamferLevel2Options& options)
{
    std::vector<int> indices;
    if (templatesL2.empty()) {
        return indices;
    }
    if (!options.restrictAnglesToCandidateRectangle || !candidate.initPose0.valid) {
        indices.reserve(templatesL2.size());
        for (int i = 0; i < static_cast<int>(templatesL2.size()); ++i) {
            indices.push_back(i);
        }
        return indices;
    }

    auto appendNear = [&](double centerDeg) {
        for (int i = 0; i < static_cast<int>(templatesL2.size()); ++i) {
            const double angle = templatesL2[static_cast<size_t>(i)].angleDeg;
            if (std::abs(Geometry::angleDiffDeg(angle, centerDeg)) <= options.candidateAngleHalfRangeDeg + 1.0e-6) {
                if (std::find(indices.begin(), indices.end(), i) == indices.end()) {
                    indices.push_back(i);
                }
            }
        }
    };
    appendNear(Geometry::normalizeAngleDeg(candidate.initPose0.angleDeg));
    if (options.includeOppositeCandidateAngle) {
        appendNear(Geometry::normalizeAngleDeg(candidate.initPose0.angleDeg + 180.0));
    }
    std::sort(indices.begin(), indices.end());
    if (indices.empty()) {
        int bestIndex = 0;
        double bestDiff = std::numeric_limits<double>::max();
        for (int i = 0; i < static_cast<int>(templatesL2.size()); ++i) {
            const double diff = std::abs(Geometry::angleDiffDeg(templatesL2[static_cast<size_t>(i)].angleDeg,
                                                                candidate.initPose0.angleDeg));
            if (diff < bestDiff) {
                bestDiff = diff;
                bestIndex = i;
            }
        }
        indices.push_back(bestIndex);
    }
    return indices;
}

double templateShortSideL2(const TemplateModel& model, const Scale2D& level0ToLevel2)
{
    const Rectangle2f rect = model.contourModel.rectangle2.isValid() ? model.contourModel.rectangle2 : model.rectangle2;
    const double short0 = rect.isValid() ? rectangle2ShortSide(rect) : std::min(model.bbox0.width, model.bbox0.height);
    return short0 * 0.5 * (level0ToLevel2.sx + level0ToLevel2.sy);
}

} // namespace

ValidationResult ChamferLevel2Options::validate(const std::string& prefix) const
{
    ValidationResult result;
    const QString p = QString::fromStdString(prefix);
    auto error = [&](const char* name) {
        result.addError(QStringLiteral("%1.%2 is invalid").arg(p, QString::fromLatin1(name)));
    };
    if (angleStepDeg <= 0.0) error("angleStepDeg");
    if (std::abs(angleStepDeg - 1.0) > 1.0e-6) result.addWarning(QStringLiteral("%1.angleStepDeg should be 1").arg(p));
    if (lowScoreStepPx < 1 || midScoreStepPx < 1 || highScoreStepPx < 1 || strongScoreStepPx < 1) error("step");
    if (!(lowScoreStepPx >= midScoreStepPx && midScoreStepPx >= highScoreStepPx && highScoreStepPx >= strongScoreStepPx)) error("step order");
    if (topCoarsePeaksToRefine < 0) error("topCoarsePeaksToRefine");
    if (topCoarseRefineMinSearchRoiArea < 0) error("topCoarseRefineMinSearchRoiArea");
    if (!(lowScoreThreshold <= midScoreThreshold && midScoreThreshold <= highScoreThreshold && highScoreThreshold <= strongScoreThreshold)) error("threshold order");
    if (maxDistanceL2 <= 0.0) error("maxDistanceL2");
    if (responseSigma <= 0.0) error("responseSigma");
    if (localMaxWindowSize < 3 || localMaxWindowSize % 2 == 0) error("localMaxWindowSize");
    if (maxPeaksPerRoi <= 0) error("maxPeaksPerRoi");
    if (maxCoarsePeaksPerAngle <= 0) error("maxCoarsePeaksPerAngle");
    if (candidateAngleHalfRangeDeg < 0.0 || candidateAngleHalfRangeDeg > 180.0) error("candidateAngleHalfRangeDeg");
    if (fullAngleFallbackMinBestScore < 0.0 || fullAngleFallbackMinBestScore > 1.0) error("fullAngleFallbackMinBestScore");
    return result;
}

ChamferRowResponse evaluateChamferRowScalar(const cv::Mat& distanceMap32f,
                                            const ChamferTemplateL2& tmpl,
                                            int centerY,
                                            int xStart,
                                            int xEnd,
                                            const ChamferLevel2Options& options)
{
    ChamferRowResponse row;
    row.xStart = xStart;
    row.xEnd = xEnd;
    row.centerY = centerY;
    const int count = std::max(0, xEnd - xStart);
    row.cost.assign(static_cast<size_t>(count), 0.0f);
    row.meanDistance.assign(static_cast<size_t>(count), 0.0f);
    row.score.assign(static_cast<size_t>(count), 0.0f);
    if (count <= 0 || distanceMap32f.empty() || distanceMap32f.type() != CV_32F || !tmpl.valid || tmpl.totalWeight <= 0.0) {
        return row;
    }
    const float maxDistance = static_cast<float>(options.maxDistanceL2);
    for (const ChamferTemplateL2::Offset& offset : tmpl.offsets) {
        const float weight = std::isfinite(offset.weight) ? offset.weight : 0.0f;
        if (weight <= 0.0f) {
            continue;
        }
        const int yy = centerY + offset.dy;
        if (yy < 0 || yy >= distanceMap32f.rows) {
            const float add = weight * (options.useSquaredDistance ? maxDistance * maxDistance : maxDistance);
            for (float& cost : row.cost) {
                cost += add;
            }
            continue;
        }
        const float* src = distanceMap32f.ptr<float>(yy);
        for (int i = 0; i < count; ++i) {
            const int xx = xStart + i + offset.dx;
            float d = maxDistance;
            if (xx >= 0 && xx < distanceMap32f.cols) {
                d = std::min(src[xx], maxDistance);
            }
            row.cost[static_cast<size_t>(i)] += weight * (options.useSquaredDistance ? d * d : d);
        }
    }
    const float invWeight = static_cast<float>(1.0 / std::max(kEps, tmpl.totalWeight));
    const float invSigma = static_cast<float>(1.0 / std::max(kEps, options.responseSigma));
    for (int i = 0; i < count; ++i) {
        const float meanCost = std::max(0.0f, row.cost[static_cast<size_t>(i)] * invWeight);
        const float meanDistance = options.useSquaredDistance ? std::sqrt(meanCost) : meanCost;
        const float score = std::clamp(std::exp(-meanDistance * invSigma), 0.0f, 1.0f);
        row.meanDistance[static_cast<size_t>(i)] = std::isfinite(meanDistance) ? meanDistance : maxDistance;
        row.score[static_cast<size_t>(i)] = std::isfinite(score) ? score : 0.0f;
    }
    return row;
}

ChamferRowResponse evaluateChamferRowSimd(const cv::Mat& distanceMap32f,
                                          const ChamferTemplateL2& tmpl,
                                          int centerY,
                                          int xStart,
                                          int xEnd,
                                          const ChamferLevel2Options& options)
{
    if (!chamferSimdAvailable() && options.allowSimdFallbackToScalar) {
        return evaluateChamferRowScalar(distanceMap32f, tmpl, centerY, xStart, xEnd, options);
    }
    ChamferRowResponse row;
    row.xStart = xStart;
    row.xEnd = xEnd;
    row.centerY = centerY;
    const int count = std::max(0, xEnd - xStart);
    row.cost.assign(static_cast<size_t>(count), 0.0f);
    row.meanDistance.assign(static_cast<size_t>(count), 0.0f);
    row.score.assign(static_cast<size_t>(count), 0.0f);
    if (count <= 0 || distanceMap32f.empty() || distanceMap32f.type() != CV_32F || !tmpl.valid || tmpl.totalWeight <= 0.0) {
        return row;
    }
    const float maxDistance = static_cast<float>(options.maxDistanceL2);
    for (const ChamferTemplateL2::Offset& offset : tmpl.offsets) {
        const float weight = std::isfinite(offset.weight) ? offset.weight : 0.0f;
        if (weight <= 0.0f) {
            continue;
        }
        const int yy = centerY + offset.dy;
        if (yy < 0 || yy >= distanceMap32f.rows) {
            chamferAccumulateConstantSimd(row.cost.data(), count, weight * (options.useSquaredDistance ? maxDistance * maxDistance : maxDistance));
            continue;
        }
        const float* src = distanceMap32f.ptr<float>(yy);
        const int validStart = std::max(xStart, -offset.dx);
        const int validEnd = std::min(xEnd, distanceMap32f.cols - offset.dx);
        const int leftCount = std::max(0, validStart - xStart);
        chamferAccumulateConstantSimd(row.cost.data(), leftCount, weight * (options.useSquaredDistance ? maxDistance * maxDistance : maxDistance));
        if (validEnd > validStart) {
            chamferAccumulateRowSimd(row.cost.data() + (validStart - xStart),
                                    validEnd - validStart,
                                    src + validStart + offset.dx,
                                    weight,
                                    maxDistance,
                                    options.useSquaredDistance);
        }
        const int rightStart = std::max(validEnd, validStart);
        const int rightCount = std::max(0, xEnd - rightStart);
        chamferAccumulateConstantSimd(row.cost.data() + (rightStart - xStart),
                                      rightCount,
                                      weight * (options.useSquaredDistance ? maxDistance * maxDistance : maxDistance));
    }
    const float invWeight = static_cast<float>(1.0 / std::max(kEps, tmpl.totalWeight));
    const float invSigma = static_cast<float>(1.0 / std::max(kEps, options.responseSigma));
    for (int i = 0; i < count; ++i) {
        const float meanCost = std::max(0.0f, row.cost[static_cast<size_t>(i)] * invWeight);
        const float meanDistance = options.useSquaredDistance ? std::sqrt(meanCost) : meanCost;
        const float score = std::clamp(std::exp(-meanDistance * invSigma), 0.0f, 1.0f);
        row.meanDistance[static_cast<size_t>(i)] = std::isfinite(meanDistance) ? meanDistance : maxDistance;
        row.score[static_cast<size_t>(i)] = std::isfinite(score) ? score : 0.0f;
    }
    return row;
}

ChamferTemplateCache buildChamferTemplateCache(const TemplateModel& model,
                                               int maxTemplatePoints,
                                               double angleStepDeg)
{
    ChamferTemplateCache cache;
    cache.angleStepDeg = angleStepDeg;
    const std::vector<ShapePoint> points = sampledTemplatePoints(model, maxTemplatePoints);
    const int count = static_cast<int>(std::round(360.0 / angleStepDeg));
    cache.rotations.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        RotatedTemplateLut lut;
        lut.angleDeg = i * angleStepDeg;
        lut.points.reserve(points.size());
        for (const ShapePoint& point : points) {
            ChamferRotatedTemplatePoint rotated;
            rotated.p0 = Geometry::rotateImagePointCCW(point.p, lut.angleDeg);
            rotated.normal = Geometry::rotateImagePointCCW(point.n, lut.angleDeg);
            rotated.weight = std::max(0.0f, point.weight);
            if (rotated.weight > 0.0f && std::isfinite(rotated.p0.x) && std::isfinite(rotated.p0.y)) {
                lut.totalWeight += rotated.weight;
                lut.points.push_back(rotated);
            }
        }
        lut.bbox0 = bboxOf(lut.points);
        lut.valid = !lut.points.empty() && lut.totalWeight > 0.0;
        cache.rotations.push_back(std::move(lut));
    }
    cache.valid = static_cast<int>(cache.rotations.size()) == count
        && std::all_of(cache.rotations.begin(), cache.rotations.end(), [](const RotatedTemplateLut& lut) { return lut.valid; });
    return cache;
}

ChamferLevel2Matcher::ChamferLevel2Matcher()
    : params_(ShapeMatchParams::defaultParams())
{
}

ChamferLevel2Matcher::ChamferLevel2Matcher(const ShapeMatchParams& params)
    : params_(params)
{
}

void ChamferLevel2Matcher::setParams(const ShapeMatchParams& params) { params_ = params; }
const ShapeMatchParams& ChamferLevel2Matcher::params() const { return params_; }

ChamferLevel2Result ChamferLevel2Matcher::match(const TemplateModel& templateModel,
                                                const ImagePreprocessResult& preprocessResult,
                                                const std::vector<Candidate>& rectangleCandidates,
                                                const ChamferLevel2Options& options) const
{
    QElapsedTimer timer;
    timer.start();
    ChamferLevel2Result result;
    auto finish = [&]() {
        result.elapsedMs = static_cast<double>(timer.elapsed());
        result.profile.elapsedMs = result.elapsedMs;
        result.profile.acceptedPoseCount = static_cast<int>(result.candidatesWithChamferPose.size());
        result.profile.rejectedCandidateCount = static_cast<int>(result.rejectedCandidates.size());
        result.profile.candidateDataCount = static_cast<int>(result.candidateData.size());
        return result;
    };
    result.profile.computeBackend = backendName(options.computeBackend);
    result.profile.simdAvailable = chamferSimdAvailable();
    result.profile.simdFallbackToScalarAllowed = options.allowSimdFallbackToScalar;
    result.profile.restrictAnglesToCandidateRectangle = options.restrictAnglesToCandidateRectangle;
    result.profile.candidateAngleHalfRangeDeg = options.candidateAngleHalfRangeDeg;
    result.profile.includeOppositeCandidateAngle = options.includeOppositeCandidateAngle;
    result.profile.templatePointCount = templateModel.pointCount();
    result.profile.rectangleCandidateCount = static_cast<int>(rectangleCandidates.size());

    result.validation = options.validate();
    if (!result.validation.ok) {
        result.message = "invalid chamfer level2 options";
        return finish();
    }
    if (!options.enabled) {
        result.ok = true;
        result.message = "disabled";
        return finish();
    }
    if (!templateModel.isValid() || !preprocessResult.ok || preprocessResult.pyramid.gray2.empty() || !preprocessResult.pyramid.geometry.isValid()) {
        result.message = "invalid input";
        return finish();
    }

    QElapsedTimer phaseTimer;
    phaseTimer.start();
    result.edgeBinary2 = buildEdgeBinary2(preprocessResult, options);
    result.profile.edgeBinaryBuildMs = static_cast<double>(phaseTimer.elapsed());
    if (result.edgeBinary2.empty()) {
        result.message = "missing level2 edge binary";
        return finish();
    }
    phaseTimer.restart();
    result.distanceMap2 = buildDistanceMap2(result.edgeBinary2);
    result.profile.distanceTransformMs = static_cast<double>(phaseTimer.elapsed());
    if (result.distanceMap2.empty()) {
        result.message = "distance transform failed";
        return finish();
    }

    result.profile.usedPrecomputedTemplateCache = templateModel.chamferCache.valid
        && std::abs(templateModel.chamferCache.angleStepDeg - options.angleStepDeg) <= 1.0e-6;
    phaseTimer.restart();
    ChamferTemplateCache cache = result.profile.usedPrecomputedTemplateCache
        ? templateModel.chamferCache
        : buildChamferTemplateCache(templateModel, params_.response.maxTemplatePointsForResponse, options.angleStepDeg);
    result.profile.templateCacheBuildMs = static_cast<double>(phaseTimer.elapsed());
    result.profile.templateCacheRotationCount = static_cast<int>(cache.rotations.size());
    if (!cache.valid) {
        result.message = "template chamfer cache invalid";
        return finish();
    }
    phaseTimer.restart();
    const std::vector<ChamferTemplateL2> templatesL2 =
        buildTemplatesL2(cache, preprocessResult.pyramid.geometry.level0ToLevel2, options);
    result.profile.templateL2BuildMs = static_cast<double>(phaseTimer.elapsed());
    result.profile.templateL2RotationCount = static_cast<int>(templatesL2.size());
    summarizeTemplateOffsets(templatesL2,
                             &result.profile.templateOffsetMin,
                             &result.profile.templateOffsetMax,
                             &result.profile.templateOffsetAvg);
    const double shortSideL2 = templateShortSideL2(templateModel, preprocessResult.pyramid.geometry.level0ToLevel2);

    for (const Candidate& rectangleCandidate : rectangleCandidates) {
        ChamferL2CandidateProfile candidateProfile;
        candidateProfile.candidateId = rectangleCandidate.id;
        candidateProfile.contourId = rectangleCandidate.contourId;
        const std::vector<int> angleIndices = angleIndicesForCandidate(rectangleCandidate, templatesL2, options);
        candidateProfile.angleCount = static_cast<int>(angleIndices.size());
        candidateProfile.templateOffsetMin = result.profile.templateOffsetMin;
        candidateProfile.templateOffsetMax = result.profile.templateOffsetMax;
        candidateProfile.templateOffsetAvg = result.profile.templateOffsetAvg;
        ChamferL2CandidateData data;
        data.candidateId = rectangleCandidate.id;
        data.rectangle2L2 = rectangleCandidate.rectangle2L2;
        data.rectangle2_0 = rectangleCandidate.rectangle2_0;
        data.searchRoiL2 = searchRoiForCandidate(rectangleCandidate, result.edgeBinary2.size(), options.searchPaddingL2);
        candidateProfile.searchRoiL2 = data.searchRoiL2;
        candidateProfile.searchRoiArea = data.searchRoiL2.empty() ? 0 : data.searchRoiL2.area();
        if (data.searchRoiL2.empty()) {
            Candidate rejected = rectangleCandidate;
            rejected.rejected = true;
            rejected.rejectReason = QStringLiteral("search roi too small");
            result.rejectedCandidates.push_back(rejected);
            data.message = "search roi too small";
            candidateProfile.message = data.message;
            result.profile.candidates.push_back(candidateProfile);
            result.candidateData.push_back(std::move(data));
            continue;
        }
        candidateProfile.edgePointCountInSearchRoi = cv::countNonZero(result.edgeBinary2(data.searchRoiL2));
        candidateProfile.edgePointCountInRectangle2 =
            countEdgePointsInRectangle2(result.edgeBinary2, rectangleCandidate.rectangle2L2);
        result.profile.totalSearchRoiArea += candidateProfile.searchRoiArea;
        result.profile.totalEdgePointCountInSearchRoi += candidateProfile.edgePointCountInSearchRoi;
        result.profile.totalEdgePointCountInRectangle2 += candidateProfile.edgePointCountInRectangle2;

        cv::Mat bestMap = options.keepBestResponseMap
            ? cv::Mat(data.searchRoiL2.height, data.searchRoiL2.width, CV_32F, cv::Scalar(0.0f))
            : cv::Mat();

        ChamferSearchStats searchStats;
        QElapsedTimer searchTimer;
        searchTimer.start();
        auto searchAngles = [&](const std::vector<int>& indices) {
            for (int angleIndex : indices) {
                if (angleIndex < 0 || angleIndex >= static_cast<int>(templatesL2.size())) {
                    continue;
                }
            const ChamferTemplateL2& tmpl = templatesL2[static_cast<size_t>(angleIndex)];
            std::vector<ChamferL2Peak> anglePeaks =
                searchOneAngleAdaptive(options.keepBestResponseMap ? &bestMap : nullptr,
                                       result.distanceMap2,
                                       tmpl,
                                       data.searchRoiL2,
                                       options,
                                       angleIndex,
                                       &searchStats);
            data.coarsePeaks.insert(data.coarsePeaks.end(), anglePeaks.begin(), anglePeaks.end());
            data.refinedPeaks.insert(data.refinedPeaks.end(), anglePeaks.begin(), anglePeaks.end());
            }
        };
        searchAngles(angleIndices);

        auto bestRefinedPeak = [&]() -> const ChamferL2Peak* {
            if (data.refinedPeaks.empty()) {
                return nullptr;
            }
            const auto bestIt = std::max_element(data.refinedPeaks.begin(),
                                                 data.refinedPeaks.end(),
                                                 [](const ChamferL2Peak& a, const ChamferL2Peak& b) {
                                                     return a.score < b.score;
                                                 });
            return bestIt == data.refinedPeaks.end() ? nullptr : &(*bestIt);
        };

        std::vector<ChamferL2Peak> accepted = nmsPeaks(data.refinedPeaks, options, shortSideL2);
        const ChamferL2Peak* preliminaryBest = bestRefinedPeak();
        const bool shouldFallbackToFullAngles = options.enableFullAngleFallbackForRejectedCandidates
            && options.restrictAnglesToCandidateRectangle
            && static_cast<int>(angleIndices.size()) < static_cast<int>(templatesL2.size())
            && accepted.empty()
            && preliminaryBest
            && preliminaryBest->score >= options.fullAngleFallbackMinBestScore;
        if (shouldFallbackToFullAngles) {
            std::vector<int> fallbackIndices;
            fallbackIndices.reserve(templatesL2.size());
            for (int i = 0; i < static_cast<int>(templatesL2.size()); ++i) {
                if (std::find(angleIndices.begin(), angleIndices.end(), i) == angleIndices.end()) {
                    fallbackIndices.push_back(i);
                }
            }
            searchAngles(fallbackIndices);
            candidateProfile.usedFullAngleFallback = true;
            candidateProfile.angleCount = static_cast<int>(templatesL2.size());
            accepted = nmsPeaks(data.refinedPeaks, options, shortSideL2);
        }
        candidateProfile.searchMs = static_cast<double>(searchTimer.elapsed());
        candidateProfile.pointEvaluations = searchStats.pointEvaluations;
        candidateProfile.rowEvaluations = searchStats.rowEvaluations;
        candidateProfile.rowEvaluatedCenters = searchStats.rowEvaluatedCenters;
        candidateProfile.refineCalls = searchStats.refineCalls;
        result.profile.searchMs += candidateProfile.searchMs;
        result.profile.pointEvaluations += candidateProfile.pointEvaluations;
        result.profile.rowEvaluations += candidateProfile.rowEvaluations;
        result.profile.rowEvaluatedCenters += candidateProfile.rowEvaluatedCenters;
        result.profile.refineCalls += candidateProfile.refineCalls;

        candidateProfile.nmsMs = 0.0;
        data.acceptedPeaks = accepted;
        data.bestResponseMap = bestMap;
        data.ok = !accepted.empty();
        data.message = data.ok ? "ok" : "no chamfer peak above threshold";
        candidateProfile.coarsePeakCount = static_cast<int>(data.coarsePeaks.size());
        candidateProfile.refinedPeakCount = static_cast<int>(data.refinedPeaks.size());
        candidateProfile.acceptedPeakCount = static_cast<int>(data.acceptedPeaks.size());
        candidateProfile.rejectedPeakCount = std::max(0, candidateProfile.refinedPeakCount - candidateProfile.acceptedPeakCount);
        if (const ChamferL2Peak* best = bestRefinedPeak()) {
            candidateProfile.bestPeakScore = best->score;
            candidateProfile.bestPeakMeanDistance = best->meanDistance;
        }
        if (!data.acceptedPeaks.empty()) {
            candidateProfile.bestAcceptedScore = data.acceptedPeaks.front().score;
        }
        candidateProfile.ok = data.ok;
        candidateProfile.message = data.message;
        if (!data.ok) {
            Candidate rejected = rectangleCandidate;
            rejected.rejected = true;
            rejected.rejectReason = QString::fromStdString(data.message);
            result.rejectedCandidates.push_back(rejected);
            result.profile.candidates.push_back(candidateProfile);
            result.candidateData.push_back(std::move(data));
            continue;
        }

        QElapsedTimer outputTimer;
        outputTimer.start();
        int peakIndex = 0;
        for (ChamferL2Peak peak : accepted) {
            peak.center0 = Geometry::mapPoint(peak.centerL2, preprocessResult.pyramid.geometry.level2ToLevel0);
            Candidate candidate = rectangleCandidate;
            candidate.sourceCandidateId = rectangleCandidate.id;
            candidate.id = rectangleCandidate.id * 1000 + peakIndex;
            candidate.chamferL2PoseL2 = {peak.centerL2.x, peak.centerL2.y, Geometry::normalizeAngleDeg(peak.angleDeg), peak.score, true};
            candidate.chamferL2Pose0 = {peak.center0.x, peak.center0.y, Geometry::normalizeAngleDeg(peak.angleDeg), peak.score, true};
            candidate.initPose0 = candidate.chamferL2Pose0;
            candidate.chamferL2Score = peak.score;
            candidate.chamferL2MeanDistance = peak.meanDistance;
            candidate.chamferL2AngleIndex = peak.angleIndex;
            candidate.hasChamferL2Pose = true;
            candidate.responseScore = std::max(candidate.responseScore, peak.score);
            candidate.rejected = false;
            candidate.rejectReason.clear();
            result.candidatesWithChamferPose.push_back(candidate);
            ++peakIndex;
        }
        result.profile.outputMs += static_cast<double>(outputTimer.elapsed());
        result.profile.candidates.push_back(candidateProfile);
        result.candidateData.push_back(std::move(data));
    }

    result.ok = true;
    result.message = result.candidatesWithChamferPose.empty() ? "no accepted chamfer level2 pose" : "ok";
    return finish();
}

bool chamferLevel2MatcherSelfTest(QString* errorMessage)
{
    auto compareRows = [&](const cv::Mat& distanceMap,
                           const ChamferTemplateL2& tmpl,
                           const ChamferLevel2Options& options,
                           const ChamferRowResponse& row,
                           int centerY,
                           double eps,
                           const QString& name) {
        for (int x = row.xStart; x < row.xEnd; ++x) {
            const ChamferResponse point = evaluateChamferAt(distanceMap, tmpl, {static_cast<float>(x), static_cast<float>(centerY)}, options);
            const int i = x - row.xStart;
            if (std::abs(point.meanDistance - row.meanDistance[static_cast<size_t>(i)]) > eps ||
                std::abs(point.score - row.score[static_cast<size_t>(i)]) > eps) {
                return fail(errorMessage, QStringLiteral("%1 mismatch at x=%2").arg(name).arg(x));
            }
        }
        return true;
    };

    TemplateModel model;
    model.imageSize = {80, 80};
    model.bbox0 = {25, 25, 30, 20};
    model.center0 = {40.0f, 40.0f};
    model.updateGeometryFromBBoxAndForegroundArea();
    model.rectangle2 = {{0.0f, 0.0f}, 0.0f, 15.0f, 10.0f, true};
    for (int x = -15; x <= 15; ++x) {
        ShapePoint p;
        p.p = {static_cast<float>(x), -10.0f};
        p.n = {0.0f, -1.0f};
        p.t = {1.0f, 0.0f};
        p.weight = 1.0f;
        p.normalizeDirections();
        model.points.push_back(p);
    }
    for (int y = -10; y <= 10; ++y) {
        ShapePoint p;
        p.p = {15.0f, static_cast<float>(y)};
        p.n = {1.0f, 0.0f};
        p.t = {0.0f, 1.0f};
        p.weight = 1.0f;
        p.normalizeDirections();
        model.points.push_back(p);
    }
    model.valid = true;
    model.chamferCache = buildChamferTemplateCache(model, 512, 1.0);
    if (!model.chamferCache.valid || model.chamferCache.rotations.size() != 360) {
        return fail(errorMessage, QStringLiteral("chamfer cache 360 rotations failed"));
    }
    for (int i = 0; i < 360; ++i) {
        if (std::abs(model.chamferCache.rotations[static_cast<size_t>(i)].angleDeg - i * 1.0) > 1.0e-6) {
            return fail(errorMessage, QStringLiteral("chamfer cache angle mismatch"));
        }
    }

    ImagePreprocessResult preprocess;
    preprocess.ok = true;
    preprocess.pyramid.gray0 = cv::Mat(80, 80, CV_8UC1, cv::Scalar(0));
    preprocess.pyramid.gray1 = cv::Mat(60, 50, CV_8UC1, cv::Scalar(0));
    preprocess.pyramid.gray2 = cv::Mat(40, 30, CV_8UC1, cv::Scalar(0));
    preprocess.pyramid.geometry = PyramidInfo::fromSizes(preprocess.pyramid.gray0.size(),
                                                         preprocess.pyramid.gray1.size(),
                                                         preprocess.pyramid.gray2.size());
    preprocess.level2.edgeBinary2 = cv::Mat(preprocess.pyramid.gray2.size(), CV_8UC1, cv::Scalar(0));
    const cv::Point2f centerL2{20.0f, 15.0f};
    for (const ChamferRotatedTemplatePoint& p : model.chamferCache.rotations.front().points) {
        const int x = cvRound(centerL2.x + p.p0.x * preprocess.pyramid.geometry.level0ToLevel2.sx);
        const int y = cvRound(centerL2.y + p.p0.y * preprocess.pyramid.geometry.level0ToLevel2.sy);
        if (x >= 0 && y >= 0 && x < preprocess.level2.edgeBinary2.cols && y < preprocess.level2.edgeBinary2.rows) {
            preprocess.level2.edgeBinary2.at<uchar>(y, x) = 255;
        }
    }

    ChamferLevel2Options rowOptions;
    const std::vector<ChamferTemplateL2> l2Templates =
        buildTemplatesL2(model.chamferCache, preprocess.pyramid.geometry.level0ToLevel2, rowOptions);
    if (l2Templates.empty() || !l2Templates.front().valid) {
        return fail(errorMessage, QStringLiteral("level2 templates invalid"));
    }
    cv::Mat distanceMap = buildDistanceMap2(preprocess.level2.edgeBinary2);
    ChamferRowResponse scalarRow = evaluateChamferRowScalar(distanceMap, l2Templates.front(), 15, -3, 43, rowOptions);
    if (!compareRows(distanceMap, l2Templates.front(), rowOptions, scalarRow, 15, 1.0e-5, QStringLiteral("ScalarRow vs ScalarPoint"))) {
        return false;
    }
    ChamferRowResponse simdRow = evaluateChamferRowSimd(distanceMap, l2Templates.front(), 15, -3, 43, rowOptions);
    if (simdRow.score.size() != scalarRow.score.size()) {
        return fail(errorMessage, QStringLiteral("SimdRow size mismatch"));
    }
    for (size_t i = 0; i < scalarRow.score.size(); ++i) {
        if (std::abs(simdRow.meanDistance[i] - scalarRow.meanDistance[i]) > 1.0e-5 ||
            std::abs(simdRow.score[i] - scalarRow.score[i]) > 1.0e-5) {
            return fail(errorMessage, QStringLiteral("SimdRow vs ScalarRow mismatch"));
        }
    }
    rowOptions.useSquaredDistance = true;
    ChamferRowResponse squaredRow = evaluateChamferRowScalar(distanceMap, l2Templates.front(), -2, -4, 44, rowOptions);
    if (!compareRows(distanceMap, l2Templates.front(), rowOptions, squaredRow, -2, 1.0e-5, QStringLiteral("SquaredDistance row"))) {
        return false;
    }

    Candidate candidate;
    candidate.id = 1;
    candidate.rectL2 = {8, 5, 24, 20};
    candidate.rectangle2L2 = {{20.0f, 15.0f}, 0.0f, 8.0f, 5.0f, true};
    candidate.rectangle2_0 = mapRectangle2ByCorners(candidate.rectangle2L2, preprocess.pyramid.geometry.level2ToLevel0);
    ChamferLevel2Options options;
    options.minAcceptScore = 0.45;
    options.lowScoreThreshold = 0.2;
    options.midScoreThreshold = 0.35;
    options.highScoreThreshold = 0.5;
    options.strongScoreThreshold = 0.7;
    ChamferLevel2Result result = ChamferLevel2Matcher().match(model, preprocess, {candidate}, options);
    if (!result.ok || result.candidatesWithChamferPose.empty()) {
        return fail(errorMessage, QStringLiteral("chamfer l2 did not find pose"));
    }
    const Candidate& found = result.candidatesWithChamferPose.front();
    if (!found.hasChamferL2Pose || std::abs(found.chamferL2PoseL2.x - centerL2.x) > 3.0 ||
        std::abs(found.chamferL2PoseL2.y - centerL2.y) > 3.0) {
        return fail(errorMessage, QStringLiteral("chamfer l2 pose is not close to true center"));
    }
    if (std::fmod(found.chamferL2PoseL2.angleDeg, 1.0) != 0.0) {
        return fail(errorMessage, QStringLiteral("chamfer angle is not a 1 degree bucket"));
    }

    ChamferLevel2Options scalarPointOptions = options;
    scalarPointOptions.computeBackend = ChamferComputeBackend::ScalarPoint;
    ChamferLevel2Options scalarRowOptions = options;
    scalarRowOptions.computeBackend = ChamferComputeBackend::ScalarRow;
    ChamferLevel2Options simdOptions = options;
    simdOptions.computeBackend = ChamferComputeBackend::SimdRow;
    const ChamferLevel2Result pointResult = ChamferLevel2Matcher().match(model, preprocess, {candidate}, scalarPointOptions);
    const ChamferLevel2Result rowResult = ChamferLevel2Matcher().match(model, preprocess, {candidate}, scalarRowOptions);
    const ChamferLevel2Result simdResult = ChamferLevel2Matcher().match(model, preprocess, {candidate}, simdOptions);
    if (pointResult.candidatesWithChamferPose.empty() || rowResult.candidatesWithChamferPose.empty() || simdResult.candidatesWithChamferPose.empty()) {
        return fail(errorMessage, QStringLiteral("backend comparison missing peak"));
    }
    const Pose2D p0 = pointResult.candidatesWithChamferPose.front().chamferL2PoseL2;
    const Pose2D p1 = rowResult.candidatesWithChamferPose.front().chamferL2PoseL2;
    const Pose2D p2 = simdResult.candidatesWithChamferPose.front().chamferL2PoseL2;
    if (std::abs(p0.x - p1.x) > 1.0 || std::abs(p0.y - p1.y) > 1.0 || std::abs(Geometry::angleDiffDeg(p0.angleDeg, p1.angleDeg)) > 10.0 ||
        std::abs(p1.x - p2.x) > 1.0 || std::abs(p1.y - p2.y) > 1.0 || std::abs(Geometry::angleDiffDeg(p1.angleDeg, p2.angleDeg)) > 10.0) {
        return fail(errorMessage, QStringLiteral("adaptive search backend peak mismatch"));
    }

    auto benchmarkBackend = [&](ChamferComputeBackend backend) {
        ChamferLevel2Options bench = options;
        bench.computeBackend = backend;
        QElapsedTimer timer;
        timer.start();
        for (int i = 0; i < 5; ++i) {
            (void)ChamferLevel2Matcher().match(model, preprocess, {candidate}, bench);
        }
        return timer.elapsed();
    };
    const qint64 scalarPointMs = benchmarkBackend(ChamferComputeBackend::ScalarPoint);
    const qint64 scalarRowMs = benchmarkBackend(ChamferComputeBackend::ScalarRow);
    const qint64 simdRowMs = benchmarkBackend(ChamferComputeBackend::SimdRow);
    qInfo() << "[ChamferLevel2Benchmark] scalarPointMs=" << scalarPointMs
            << "scalarRowMs=" << scalarRowMs
            << "simdRowMs=" << simdRowMs
            << "simdAvailable=" << chamferSimdAvailable();
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

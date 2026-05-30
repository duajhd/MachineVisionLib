#include "VisionTools/Matching/ResponseMatcher.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QElapsedTimer>
#include <QStringLiteral>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr double eps = 1.0e-6;

bool finitePoint(const cv::Point2f& p)
{
    return std::isfinite(p.x) && std::isfinite(p.y);
}

double clamp01(double v)
{
    if (!std::isfinite(v)) {
        return 0.0;
    }
    return std::clamp(v, 0.0, 1.0);
}

float sampleBilinear32F(const cv::Mat& mat, float x, float y, float borderValue)
{
    if (mat.empty() || mat.type() != CV_32F || x < 0.0f || y < 0.0f
        || x > static_cast<float>(mat.cols - 1) || y > static_cast<float>(mat.rows - 1)) {
        return borderValue;
    }

    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, mat.cols - 1);
    const int y1 = std::min(y0 + 1, mat.rows - 1);
    const float dx = x - static_cast<float>(x0);
    const float dy = y - static_cast<float>(y0);
    const float v00 = mat.at<float>(y0, x0);
    const float v10 = mat.at<float>(y0, x1);
    const float v01 = mat.at<float>(y1, x0);
    const float v11 = mat.at<float>(y1, x1);
    const float v0 = v00 * (1.0f - dx) + v10 * dx;
    const float v1 = v01 * (1.0f - dx) + v11 * dx;
    return v0 * (1.0f - dy) + v1 * dy;
}

cv::Rect validCenterRect(const RotatedTemplateView& view, const cv::Size& roiSize)
{
    if (!view.valid || roiSize.width <= 0 || roiSize.height <= 0) {
        return {};
    }
    const int x0 = static_cast<int>(std::ceil(-view.bboxLocal.x));
    const int y0 = static_cast<int>(std::ceil(-view.bboxLocal.y));
    const int x1 = static_cast<int>(std::floor(static_cast<double>(roiSize.width - 1)
        - (view.bboxLocal.x + view.bboxLocal.width)));
    const int y1 = static_cast<int>(std::floor(static_cast<double>(roiSize.height - 1)
        - (view.bboxLocal.y + view.bboxLocal.height)));
    if (x1 < x0 || y1 < y0) {
        return {};
    }
    return {x0, y0, x1 - x0 + 1, y1 - y0 + 1};
}

int normalToBin(const cv::Point2f& normal, NormalMatchMode mode, int binCount)
{
    if (binCount <= 0 || Geometry::norm(normal) <= eps) {
        return -1;
    }
    double angle = Geometry::normalizeAngleDeg(Geometry::radToDeg(std::atan2(-normal.y, normal.x)));
    const double range = mode == NormalMatchMode::Undirected ? 180.0 : 360.0;
    if (mode == NormalMatchMode::Undirected) {
        angle = std::fmod(angle, 180.0);
        if (angle < 0.0) {
            angle += 180.0;
        }
    }
    int bin = static_cast<int>(std::floor(angle / (range / static_cast<double>(binCount))));
    return std::clamp(bin, 0, binCount - 1);
}

std::vector<ShapePoint> prepareTemplatePoints(
    const TemplateModel& model,
    const ResponseSearchOptions& options,
    const ShapeMatchParams& params)
{
    std::vector<ShapePoint> points;
    points.reserve(model.points.size());
    for (const ShapePoint& point : model.points) {
        if (!finitePoint(point.p) || !std::isfinite(point.weight) || point.weight <= 0.0f) {
            continue;
        }
        if (options.useOrientation && Geometry::norm(point.n) <= eps) {
            continue;
        }
        if ((options.useOrientation && !finitePoint(point.n)) || !finitePoint(point.t)) {
            continue;
        }
        ShapePoint copy = point;
        copy.normalizeDirections();
        points.push_back(copy);
    }

    int maxPoints = options.maxTemplatePoints;
    if (maxPoints <= 0) {
        maxPoints = params.response.maxTemplatePointsForResponse;
    }
    maxPoints = std::max(1, maxPoints);
    if (static_cast<int>(points.size()) <= maxPoints) {
        return points;
    }

    std::stable_sort(points.begin(), points.end(), [](const ShapePoint& a, const ShapePoint& b) {
        if (a.contourId != b.contourId) {
            return a.contourId < b.contourId;
        }
        if (a.arcLength != b.arcLength) {
            return a.arcLength < b.arcLength;
        }
        return a.weight > b.weight;
    });

    std::vector<ShapePoint> sampled;
    sampled.reserve(static_cast<size_t>(maxPoints));
    const double step = static_cast<double>(points.size()) / static_cast<double>(maxPoints);
    for (int i = 0; i < maxPoints; ++i) {
        const size_t index = std::min(points.size() - 1, static_cast<size_t>(std::floor(i * step)));
        sampled.push_back(points[index]);
    }
    return sampled;
}

RotatedTemplateView rotateTemplatePoints(const std::vector<ShapePoint>& points, double angleDeg)
{
    RotatedTemplateView view;
    view.angleDeg = Geometry::normalizeAngleDeg(angleDeg);
    view.points.reserve(points.size());

    float minX = std::numeric_limits<float>::max();
    float minY = std::numeric_limits<float>::max();
    float maxX = -std::numeric_limits<float>::max();
    float maxY = -std::numeric_limits<float>::max();

    for (size_t i = 0; i < points.size(); ++i) {
        const ShapePoint& src = points[i];
        RotatedTemplatePoint point;
        point.p = Geometry::rotateImagePointCCW(src.p, angleDeg);
        point.n = Geometry::rotateImagePointCCW(src.n, angleDeg);
        point.t = Geometry::rotateImagePointCCW(src.t, angleDeg);
        point.weight = std::max(1.0e-3f, src.weight);
        point.gradMag = src.gradMag;
        point.polarity = src.polarity;
        point.sourceIndex = static_cast<int>(i);
        if (!finitePoint(point.p) || !finitePoint(point.n) || !std::isfinite(point.weight)) {
            continue;
        }
        point.n = Geometry::normalized(point.n);
        point.t = ShapePoint::normalToTangent(point.n);
        minX = std::min(minX, point.p.x);
        minY = std::min(minY, point.p.y);
        maxX = std::max(maxX, point.p.x);
        maxY = std::max(maxY, point.p.y);
        view.totalWeight += point.weight;
        view.points.push_back(point);
    }

    if (!view.points.empty() && view.totalWeight > eps) {
        view.bboxLocal = cv::Rect2f(minX, minY, maxX - minX, maxY - minY);
        view.valid = true;
    }
    return view;
}

cv::Mat squaredClippedDistance(const cv::Mat& distanceMap, double maxDistance)
{
    cv::Mat clipped(distanceMap.size(), CV_32F);
    const float maxD = static_cast<float>(maxDistance);
    for (int y = 0; y < distanceMap.rows; ++y) {
        const float* src = distanceMap.ptr<float>(y);
        float* dst = clipped.ptr<float>(y);
        for (int x = 0; x < distanceMap.cols; ++x) {
            const float d = std::min(std::max(src[x], 0.0f), maxD);
            dst[x] = d * d;
        }
    }
    return clipped;
}

bool buildKernelForPoints(
    const std::vector<const RotatedTemplatePoint*>& points,
    cv::Mat* kernel,
    cv::Point* anchor,
    double* totalWeight)
{
    if (!kernel || !anchor || !totalWeight || points.empty()) {
        return false;
    }

    int minX = std::numeric_limits<int>::max();
    int minY = std::numeric_limits<int>::max();
    int maxX = std::numeric_limits<int>::min();
    int maxY = std::numeric_limits<int>::min();
    *totalWeight = 0.0;

    for (const RotatedTemplatePoint* point : points) {
        const int ix = static_cast<int>(std::round(point->p.x));
        const int iy = static_cast<int>(std::round(point->p.y));
        minX = std::min(minX, ix);
        minY = std::min(minY, iy);
        maxX = std::max(maxX, ix);
        maxY = std::max(maxY, iy);
        *totalWeight += point->weight;
    }

    if (*totalWeight <= eps || maxX < minX || maxY < minY) {
        return false;
    }

    *kernel = cv::Mat::zeros(maxY - minY + 1, maxX - minX + 1, CV_32F);
    for (const RotatedTemplatePoint* point : points) {
        const int ix = static_cast<int>(std::round(point->p.x));
        const int iy = static_cast<int>(std::round(point->p.y));
        kernel->at<float>(iy - minY, ix - minX) += point->weight;
    }
    *anchor = cv::Point(-minX, -minY);
    return true;
}

bool computeResponseFromCost(
    const cv::Mat& costSum,
    double totalWeight,
    const cv::Rect& validRect,
    const ResponseSearchOptions& options,
    const ShapeMatchParams& params,
    cv::Mat* responseMap,
    AngleScoreInfo* scoreInfo,
    double* meanChamferDistance)
{
    if (!responseMap || !scoreInfo || costSum.empty() || totalWeight <= eps || validRect.empty()) {
        return false;
    }

    responseMap->create(costSum.size(), CV_32F);
    responseMap->setTo(0.0f);
    const double sigma = std::max(params.response.chamferSigma, eps);

    double bestScore = -1.0;
    cv::Point bestPoint;
    double bestDistance = params.response.maxDistance;

    for (int y = validRect.y; y < validRect.y + validRect.height; ++y) {
        if (y < 0 || y >= costSum.rows) {
            continue;
        }
        for (int x = validRect.x; x < validRect.x + validRect.width; ++x) {
            if (x < 0 || x >= costSum.cols) {
                continue;
            }
            if (options.positionStep > 1
                && (((x - validRect.x) % options.positionStep) != 0
                    || ((y - validRect.y) % options.positionStep) != 0)) {
                responseMap->at<float>(y, x) = 0.0f;
                continue;
            }
            const double meanSq = std::max(0.0, static_cast<double>(costSum.at<float>(y, x)) / totalWeight);
            const double rms = std::sqrt(meanSq);
            const double response = clamp01(std::exp(-rms / sigma));
            responseMap->at<float>(y, x) = static_cast<float>(response);
            if (response > bestScore) {
                bestScore = response;
                bestPoint = {x, y};
                bestDistance = rms;
            }
        }
    }

    if (bestScore < 0.0) {
        return false;
    }
    scoreInfo->maxScore = bestScore;
    scoreInfo->bestCenterLocal = cv::Point2f(static_cast<float>(bestPoint.x), static_cast<float>(bestPoint.y));
    if (meanChamferDistance) {
        *meanChamferDistance = bestDistance;
    }
    return true;
}

bool distanceOnlyResponse(
    const cv::Mat& distanceMap,
    const RotatedTemplateView& view,
    const ResponseSearchOptions& options,
    const ShapeMatchParams& params,
    cv::Mat* responseMap,
    AngleScoreInfo* scoreInfo,
    double* meanChamferDistance)
{
    if (distanceMap.empty() || distanceMap.type() != CV_32F || !view.valid) {
        return false;
    }
    const cv::Rect validRect = validCenterRect(view, distanceMap.size());
    if (validRect.empty()) {
        return false;
    }

    cv::Mat distanceSq = squaredClippedDistance(distanceMap, params.response.maxDistance);
    cv::Mat costMap = cv::Mat::zeros(distanceMap.size(), CV_32F);
    double totalWeight = 0.0;
    for (const RotatedTemplatePoint& point : view.points) {
        const int ox = static_cast<int>(std::round(point.p.x));
        const int oy = static_cast<int>(std::round(point.p.y));
        totalWeight += point.weight;
        for (int y = validRect.y; y < validRect.y + validRect.height; ++y) {
            if (y < 0 || y >= costMap.rows) {
                continue;
            }
            const int sy = y + oy;
            if (sy < 0 || sy >= distanceSq.rows) {
                continue;
            }
            for (int x = validRect.x; x < validRect.x + validRect.width; ++x) {
                if (x < 0 || x >= costMap.cols) {
                    continue;
                }
                const int sx = x + ox;
                if (sx < 0 || sx >= distanceSq.cols) {
                    continue;
                }
                costMap.at<float>(y, x) += point.weight * distanceSq.at<float>(sy, sx);
            }
        }
    }
    if (totalWeight <= eps) {
        return false;
    }
    scoreInfo->angleDeg = view.angleDeg;
    return computeResponseFromCost(costMap, totalWeight, validRect, options, params,
        responseMap, scoreInfo, meanChamferDistance);
}

bool buildOrientedDistanceMaps(
    const RoiEdgeData& roiEdge,
    const ResponseSearchOptions& options,
    const ShapeMatchParams& params,
    OrientedDistanceMapSet* maps)
{
    if (!maps || roiEdge.roiSize.width <= 0 || roiEdge.roiSize.height <= 0 || options.orientationBinCount <= 0) {
        return false;
    }

    maps->clear();
    maps->binCount = options.orientationBinCount;
    maps->orientationMode = options.orientationMode;
    maps->edgeBins.assign(static_cast<size_t>(maps->binCount), cv::Mat::zeros(roiEdge.roiSize, CV_8UC1));
    maps->distanceMaps.resize(static_cast<size_t>(maps->binCount));

    for (const ShapePoint& point : roiEdge.points) {
        if (!finitePoint(point.p) || Geometry::norm(point.n) <= eps) {
            continue;
        }
        const int ix = static_cast<int>(std::round(point.p.x));
        const int iy = static_cast<int>(std::round(point.p.y));
        if (ix < 0 || iy < 0 || ix >= roiEdge.roiSize.width || iy >= roiEdge.roiSize.height) {
            continue;
        }
        const int bin = normalToBin(point.n, options.orientationMode, maps->binCount);
        if (bin < 0) {
            continue;
        }
        for (int spread = -options.orientationBinNeighborSpread; spread <= options.orientationBinNeighborSpread; ++spread) {
            int b = (bin + spread) % maps->binCount;
            if (b < 0) {
                b += maps->binCount;
            }
            maps->edgeBins[static_cast<size_t>(b)].at<uchar>(iy, ix) = 255;
        }
    }

    const float maxD = static_cast<float>(params.response.maxDistance);
    for (int b = 0; b < maps->binCount; ++b) {
        const cv::Mat& edge = maps->edgeBins[static_cast<size_t>(b)];
        std::vector<cv::Point> edgePixels;
        edgePixels.reserve(static_cast<size_t>(std::max(1, cv::countNonZero(edge))));
        for (int y = 0; y < edge.rows; ++y) {
            const uchar* row = edge.ptr<uchar>(y);
            for (int x = 0; x < edge.cols; ++x) {
                if (row[x] != 0) {
                    edgePixels.emplace_back(x, y);
                }
            }
        }
        cv::Mat distance(edge.size(), CV_32F, cv::Scalar(maxD));
        if (edgePixels.empty()) {
            maps->distanceMaps[static_cast<size_t>(b)] = distance;
            continue;
        }
        const float maxD2 = maxD * maxD;
        for (int y = 0; y < distance.rows; ++y) {
            float* row = distance.ptr<float>(y);
            for (int x = 0; x < distance.cols; ++x) {
                float best = maxD2;
                for (const cv::Point& p : edgePixels) {
                    const float dx = static_cast<float>(x - p.x);
                    const float dy = static_cast<float>(y - p.y);
                    const float d2 = dx * dx + dy * dy;
                    if (d2 < best) {
                        best = d2;
                    }
                }
                row[x] = std::sqrt(best);
            }
        }
        maps->distanceMaps[static_cast<size_t>(b)] = distance;
    }

    maps->valid = true;
    return true;
}

bool orientedBinnedResponse(
    const OrientedDistanceMapSet& maps,
    const std::vector<cv::Mat>& distanceSqByBin,
    const RotatedTemplateView& view,
    const ResponseSearchOptions& options,
    const ShapeMatchParams& params,
    cv::Mat* responseMap,
    AngleScoreInfo* scoreInfo,
    double* meanChamferDistance)
{
    if (!maps.valid || !view.valid || maps.distanceMaps.empty()) {
        return false;
    }
    const cv::Size roiSize = maps.distanceMaps.front().size();
    const cv::Rect validRect = validCenterRect(view, roiSize);
    if (validRect.empty()) {
        return false;
    }

    double totalWeight = 0.0;
    cv::Mat costSum = cv::Mat::zeros(roiSize, CV_32F);
    for (const RotatedTemplatePoint& point : view.points) {
        const int bin = normalToBin(point.n, options.orientationMode, maps.binCount);
        if (bin < 0) {
            continue;
        }
        const cv::Mat& distanceSq = distanceSqByBin[static_cast<size_t>(bin)];
        const int ox = static_cast<int>(std::round(point.p.x));
        const int oy = static_cast<int>(std::round(point.p.y));
        totalWeight += point.weight;
        for (int y = validRect.y; y < validRect.y + validRect.height; ++y) {
            if (y < 0 || y >= costSum.rows) {
                continue;
            }
            const int sy = y + oy;
            if (sy < 0 || sy >= distanceSq.rows) {
                continue;
            }
            for (int x = validRect.x; x < validRect.x + validRect.width; ++x) {
                if (x < 0 || x >= costSum.cols) {
                    continue;
                }
                const int sx = x + ox;
                if (sx < 0 || sx >= distanceSq.cols) {
                    continue;
                }
                costSum.at<float>(y, x) += point.weight * distanceSq.at<float>(sy, sx);
            }
        }
    }

    if (totalWeight <= eps) {
        return false;
    }

    scoreInfo->angleDeg = view.angleDeg;
    return computeResponseFromCost(costSum, totalWeight, validRect, options, params,
        responseMap, scoreInfo, meanChamferDistance);
}

double evaluateNearestNormalScore(
    const RoiEdgeData& roiEdge,
    const RotatedTemplateView& view,
    const cv::Point2f& center,
    const ShapeMatchParams& params,
    const ResponseSearchOptions& options,
    double* meanChamferDistance,
    double* orientationConsistency)
{
    const cv::Mat& distanceMap = roiEdge.maps.distanceMap;
    const bool hasNormals = !roiEdge.maps.nearestNormalX.empty()
        && !roiEdge.maps.nearestNormalY.empty()
        && roiEdge.maps.nearestNormalX.type() == CV_32F
        && roiEdge.maps.nearestNormalY.type() == CV_32F;
    if (!hasNormals || distanceMap.empty()) {
        return -1.0;
    }

    double weightedScore = 0.0;
    double totalWeight = 0.0;
    double weightedDistance = 0.0;
    double weightedOrientation = 0.0;
    for (const RotatedTemplatePoint& point : view.points) {
        const cv::Point2f p(center.x + point.p.x, center.y + point.p.y);
        if (p.x < 0.0f || p.y < 0.0f || p.x > distanceMap.cols - 1 || p.y > distanceMap.rows - 1) {
            continue;
        }
        const float d = std::min(sampleBilinear32F(distanceMap, p.x, p.y, static_cast<float>(params.response.maxDistance)),
            static_cast<float>(params.response.maxDistance));
        const cv::Point2f roiNormal(
            sampleBilinear32F(roiEdge.maps.nearestNormalX, p.x, p.y, 0.0f),
            sampleBilinear32F(roiEdge.maps.nearestNormalY, p.x, p.y, 0.0f));
        double orientationScore = 1.0;
        if (Geometry::norm(roiNormal) > eps && Geometry::norm(point.n) > eps) {
            const double dot = Geometry::dot(Geometry::normalized(point.n), Geometry::normalized(roiNormal));
            orientationScore = options.orientationMode == NormalMatchMode::Undirected
                ? std::abs(dot)
                : std::max(0.0, dot);
            orientationScore = std::pow(clamp01(orientationScore), params.response.orientationGamma);
        }
        const double distanceScore = std::exp(-static_cast<double>(d) / std::max(params.response.chamferSigma, eps));
        const double w = point.weight;
        weightedScore += w * distanceScore * orientationScore;
        weightedDistance += w * d;
        weightedOrientation += w * orientationScore;
        totalWeight += w;
    }
    if (totalWeight <= eps) {
        return -1.0;
    }
    if (meanChamferDistance) {
        *meanChamferDistance = weightedDistance / totalWeight;
    }
    if (orientationConsistency) {
        *orientationConsistency = weightedOrientation / totalWeight;
    }
    return clamp01(weightedScore / totalWeight);
}

std::vector<double> coarseAngles(const ShapeMatchParams& params)
{
    std::vector<double> angles;
    for (double a = params.response.angleStartDeg; a < params.response.angleEndDeg - eps; a += params.response.coarseAngleStepDeg) {
        angles.push_back(a);
    }
    if (angles.empty()) {
        angles.push_back(params.response.angleStartDeg);
    }
    return angles;
}

std::vector<double> fineAngles(double coarseBest, const ShapeMatchParams& params)
{
    std::vector<double> angles;
    const int range = params.response.fineAngleRangeDeg;
    if (range <= 0) {
        angles.push_back(coarseBest);
        return angles;
    }
    for (double a = coarseBest - range; a <= coarseBest + range + eps; a += params.response.fineAngleStepDeg) {
        angles.push_back(a);
    }
    return angles;
}

std::vector<double> directAngles(const ShapeMatchParams& params)
{
    std::vector<double> angles;
    const int step = std::max(1, std::min(params.response.coarseAngleStepDeg, params.response.fineAngleStepDeg));
    for (double a = params.response.angleStartDeg; a < params.response.angleEndDeg - eps; a += step) {
        angles.push_back(a);
    }
    if (angles.empty()) {
        angles.push_back(params.response.angleStartDeg);
    }
    return angles;
}

void rejectCandidate(
    const Candidate& input,
    const std::string& reason,
    const ResponseSearchOptions& options,
    std::vector<Candidate>* rejected)
{
    if (!options.keepRejectedCandidates || !rejected) {
        return;
    }
    Candidate c = input;
    c.rejected = true;
    c.rejectReason = QString::fromStdString(reason);
    c.initPose0.valid = false;
    c.refinedPose0.valid = false;
    rejected->push_back(c);
}

} // namespace

void OrientedDistanceMapSet::clear()
{
    binCount = 0;
    orientationMode = NormalMatchMode::Undirected;
    distanceMaps.clear();
    edgeBins.clear();
    valid = false;
}

void ResponseCandidateData::clear()
{
    candidateId = -1;
    roi0 = {};
    ok = false;
    message.clear();
    bestAngleDeg = 0.0;
    bestCenterLocal = {};
    bestCenter0 = {};
    bestScore = 0.0;
    bestResponseMap.release();
    coarseAngleScores.clear();
    fineAngleScores.clear();
    meanChamferDistance = 0.0;
    orientationConsistency = 0.0;
    validTemplatePointRatio = 1.0;
}

void ResponseSearchDebugData::clear()
{
    inputCandidates.clear();
    candidatesWithInitPose.clear();
    rejectedCandidates.clear();
    responseData.clear();
}

ResponseMatcher::ResponseMatcher()
    : params_(ShapeMatchParams::defaultParams())
{
}

ResponseMatcher::ResponseMatcher(const ShapeMatchParams& params)
    : params_(params)
{
    params_.normalize();
}

void ResponseMatcher::setParams(const ShapeMatchParams& params)
{
    params_ = params;
    params_.normalize();
}

const ShapeMatchParams& ResponseMatcher::params() const
{
    return params_;
}

ResponseSearchResult ResponseMatcher::searchFromRoiEdgeResult(
    const TemplateModel& templateModel,
    const RoiEdgeExtractionResult& roiEdgeResult,
    const ResponseSearchOptions& options) const
{
    if (!roiEdgeResult.ok) {
        ResponseSearchResult result;
        result.ok = false;
        result.message = "roi edge extraction result is not ok";
        result.validation.addError(QStringLiteral("roi edge extraction result is not ok"));
        return result;
    }
    return search(templateModel, roiEdgeResult.candidatesWithEdges, roiEdgeResult.roiEdges, options);
}

ResponseSearchResult ResponseMatcher::search(
    const TemplateModel& templateModel,
    const std::vector<Candidate>& candidates,
    const std::vector<RoiEdgeData>& roiEdges,
    const ResponseSearchOptions& options) const
{
    QElapsedTimer timer;
    timer.start();

    ResponseSearchResult result;
    result.debug.inputCandidates = candidates;

    ShapeMatchParams params = params_;
    params.normalize();

    auto fail = [&](const std::string& message) {
        result.ok = false;
        result.message = message;
        result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
        return result;
    };

    if (!templateModel.isValid() || !templateModel.valid) {
        result.validation.addError(QStringLiteral("invalid template model"));
        return fail("invalid template model");
    }
    if (!params.response.isValid()) {
        const QString message = QStringLiteral("invalid response parameters: angleStart=%1 angleEnd=%2 coarseStep=%3 fineStep=%4 fineRange=%5 sigma=%6 maxDistance=%7 maxTemplatePoints=%8 orientationGamma=%9")
            .arg(params.response.angleStartDeg)
            .arg(params.response.angleEndDeg)
            .arg(params.response.coarseAngleStepDeg)
            .arg(params.response.fineAngleStepDeg)
            .arg(params.response.fineAngleRangeDeg)
            .arg(params.response.chamferSigma)
            .arg(params.response.maxDistance)
            .arg(params.response.maxTemplatePointsForResponse)
            .arg(params.response.orientationGamma);
        result.validation.addError(message);
        return fail(message.toStdString());
    }
    if (options.orientationBinCount <= 0 || options.orientationBinNeighborSpread < 0 || options.positionStep < 1
        || options.topKPeaksPerAngle < 1 || options.minResponseScore < 0.0
        || options.minValidTemplatePointRatio < 0.0 || options.minValidTemplatePointRatio > 1.0
        || options.maxTemplatePoints < 0) {
        result.validation.addError(QStringLiteral("invalid response search options"));
        return fail("invalid response search options");
    }

    if (candidates.empty()) {
        result.ok = true;
        result.message = "no candidates";
        result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
        return result;
    }

    ResponseSearchOptions effectiveOptions = options;
    effectiveOptions.useOrientation = options.useOrientation && params.response.useOrientation;
    effectiveOptions.orientationMode = params.response.normalMatchMode;
    effectiveOptions.polarityMode = params.response.usePolarity ? params.response.polarityMode : PolarityMode::Ignore;
    effectiveOptions.keepBestResponseMap = options.keepBestResponseMap || params.response.keepBestResponseMap;

    const std::vector<ShapePoint> templatePoints = prepareTemplatePoints(templateModel, effectiveOptions, params);
    if (templatePoints.empty()) {
        result.validation.addError(QStringLiteral("not enough valid template points for response search"));
        return fail("not enough valid template points for response search");
    }

    std::unordered_map<int, const RoiEdgeData*> roiById;
    for (const RoiEdgeData& edge : roiEdges) {
        roiById[edge.candidateId] = &edge;
    }

    const size_t candidateCount = candidates.size();
    for (size_t candidateIndex = 0; candidateIndex < candidateCount; ++candidateIndex) {
        const Candidate& candidate = candidates[candidateIndex];
        ResponseCandidateData data;
        data.candidateId = candidate.id;

        const auto roiIt = roiById.find(candidate.id);
        if (roiIt == roiById.end()) {
            data.message = "missing roi edge data";
            result.responseData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }

        const RoiEdgeData& roiEdge = *roiIt->second;
        data.roi0 = roiEdge.roi0;
        if (!roiEdge.ok) {
            data.message = roiEdge.message.empty() ? "invalid roi edge data" : roiEdge.message;
            result.responseData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }
        if (roiEdge.roi0.empty() || roiEdge.roiSize.width <= 0 || roiEdge.roiSize.height <= 0) {
            data.message = "invalid roi";
            result.responseData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }
        if (roiEdge.maps.distanceMap.empty() || roiEdge.maps.distanceMap.type() != CV_32F
            || roiEdge.maps.distanceMap.size() != roiEdge.roiSize) {
            data.message = "missing roi distance map";
            result.responseData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }

        OrientedDistanceMapSet orientedMaps;
        std::vector<cv::Mat> orientedDistanceSq;
        bool useBinned = effectiveOptions.useOrientation
            && effectiveOptions.orientationMethod == ResponseOrientationMethod::OrientationBinnedDistance;
        if (useBinned && !buildOrientedDistanceMaps(roiEdge, effectiveOptions, params, &orientedMaps)) {
            result.validation.addWarning(QStringLiteral("orientation binned distance map failed; using distance-only response"));
            useBinned = false;
        }
        if (useBinned) {
            orientedDistanceSq.reserve(orientedMaps.distanceMaps.size());
            for (const cv::Mat& map : orientedMaps.distanceMaps) {
                orientedDistanceSq.push_back(squaredClippedDistance(map, params.response.maxDistance));
            }
        }

        auto evaluateAngle = [&](double angle, cv::Mat* responseMap, AngleScoreInfo* info, double* meanDistance, double* orientationConsistency) -> bool {
            RotatedTemplateView view = rotateTemplatePoints(templatePoints, angle);
            if (!view.valid) {
                return false;
            }

            bool ok = false;
            if (useBinned) {
                ok = orientedBinnedResponse(orientedMaps, orientedDistanceSq, view, effectiveOptions, params, responseMap, info, meanDistance);
            } else {
                ok = distanceOnlyResponse(roiEdge.maps.distanceMap, view, effectiveOptions, params, responseMap, info, meanDistance);
            }
            if (!ok) {
                return false;
            }

            if (effectiveOptions.useOrientation
                && effectiveOptions.orientationMethod == ResponseOrientationMethod::NearestNormalRerank) {
                double rerankDistance = 0.0;
                double rerankOrientation = 0.0;
                const double rerankScore = evaluateNearestNormalScore(roiEdge, view, info->bestCenterLocal,
                    params, effectiveOptions, &rerankDistance, &rerankOrientation);
                if (rerankScore >= 0.0) {
                    info->maxScore = rerankScore;
                    if (meanDistance) {
                        *meanDistance = rerankDistance;
                    }
                    if (orientationConsistency) {
                        *orientationConsistency = rerankOrientation;
                    }
                    if (responseMap && !responseMap->empty()) {
                        responseMap->at<float>(
                            static_cast<int>(std::round(info->bestCenterLocal.y)),
                            static_cast<int>(std::round(info->bestCenterLocal.x))) = static_cast<float>(rerankScore);
                    }
                } else {
                    result.validation.addWarning(QStringLiteral("nearest normal rerank unavailable; using distance-only response"));
                }
            }

            info->angleDeg = Geometry::normalizeAngleDeg(angle);
            return true;
        };

        std::vector<double> firstPassAngles = effectiveOptions.useCoarseToFine ? coarseAngles(params) : directAngles(params);
        AngleScoreInfo bestCoarse;
        bestCoarse.maxScore = -1.0;
        bool hasCoarse = false;
        cv::Mat scratchResponse;
        double scratchDistance = 0.0;
        double scratchOrientation = 0.0;

        for (double angle : firstPassAngles) {
            AngleScoreInfo info;
            cv::Mat response;
            double meanDistance = 0.0;
            double orientationConsistency = 0.0;
            if (!evaluateAngle(angle, &response, &info, &meanDistance, &orientationConsistency)) {
                continue;
            }
            if (effectiveOptions.keepAngleScoreCurve) {
                data.coarseAngleScores.push_back(info);
            }
            if (!hasCoarse || info.maxScore > bestCoarse.maxScore) {
                hasCoarse = true;
                bestCoarse = info;
                scratchResponse = response;
                scratchDistance = meanDistance;
                scratchOrientation = orientationConsistency;
            }
        }

        if (!hasCoarse) {
            data.message = "coarse response search failed";
            result.responseData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }

        AngleScoreInfo bestFinal = bestCoarse;
        cv::Mat bestResponse = scratchResponse;
        double bestDistance = scratchDistance;
        double bestOrientation = scratchOrientation;

        if (effectiveOptions.useCoarseToFine) {
            bool hasFine = false;
            for (double angle : fineAngles(bestCoarse.angleDeg, params)) {
                AngleScoreInfo info;
                cv::Mat response;
                double meanDistance = 0.0;
                double orientationConsistency = 0.0;
                if (!evaluateAngle(angle, &response, &info, &meanDistance, &orientationConsistency)) {
                    continue;
                }
                if (effectiveOptions.keepAngleScoreCurve) {
                    data.fineAngleScores.push_back(info);
                }
                if (!hasFine || info.maxScore > bestFinal.maxScore) {
                    hasFine = true;
                    bestFinal = info;
                    bestResponse = response;
                    bestDistance = meanDistance;
                    bestOrientation = orientationConsistency;
                }
            }
            if (!hasFine) {
                data.message = "fine response search failed";
                result.responseData.push_back(data);
                rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
                continue;
            }
        }

        data.bestAngleDeg = Geometry::normalizeAngleDeg(bestFinal.angleDeg);
        data.bestCenterLocal = bestFinal.bestCenterLocal;
        data.bestCenter0 = Geometry::roiLocalToImage(data.bestCenterLocal, roiEdge.roi0);
        data.bestScore = clamp01(bestFinal.maxScore);
        data.meanChamferDistance = bestDistance;
        data.orientationConsistency = clamp01(bestOrientation);
        data.validTemplatePointRatio = 1.0;
        data.ok = true;
        data.message = "ok";
        if (effectiveOptions.keepBestResponseMap && !bestResponse.empty()) {
            data.bestResponseMap = bestResponse.clone();
        }

        if (effectiveOptions.minResponseScore > 0.0 && data.bestScore < effectiveOptions.minResponseScore) {
            data.ok = false;
            data.message = "response score below threshold";
            result.responseData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }

        Candidate accepted = candidate;
        accepted.initPose0.x = data.bestCenter0.x;
        accepted.initPose0.y = data.bestCenter0.y;
        accepted.initPose0.angleDeg = data.bestAngleDeg;
        accepted.initPose0.score = data.bestScore;
        accepted.initPose0.valid = true;
        accepted.initPose0.normalizeAngle();
        accepted.refinedPose0.valid = false;
        accepted.responseScore = data.bestScore;
        accepted.finalScore = accepted.coarseScore > 0.0
            ? accepted.coarseScore * data.bestScore
            : data.bestScore;
        accepted.rejected = false;
        accepted.rejectReason.clear();

        result.candidatesWithInitPose.push_back(accepted);
        result.responseData.push_back(data);
    }

    result.ok = true;
    result.message = result.candidatesWithInitPose.empty()
        ? "no candidates with valid response"
        : "ok";
    result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;

    if (effectiveOptions.enableDebug || params.enableDebug) {
        result.debug.inputCandidates = candidates;
        result.debug.candidatesWithInitPose = result.candidatesWithInitPose;
        result.debug.rejectedCandidates = result.rejectedCandidates;
        result.debug.responseData = result.responseData;
    }

    return result;
}

} // namespace VisionTools::Matching::ShapeMatch

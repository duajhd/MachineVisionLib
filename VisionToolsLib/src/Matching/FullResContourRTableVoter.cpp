#include "VisionTools/Matching/FullResContourRTableVoter.h"

#include "VisionTools/Matching/LayeredRTableVoteMatcher.h"
#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QElapsedTimer>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kEps = 1.0e-9;

double orientationDegFromNormal(const cv::Point2f& n)
{
    return Geometry::normalizeAngleDeg(std::atan2(-n.y, n.x) * 180.0 / kPi);
}

int orientationBin(double angleDeg, int binCount)
{
    if (binCount <= 0) {
        return 0;
    }
    int bin = static_cast<int>(std::floor(Geometry::normalizeAngleDeg(angleDeg) / (360.0 / binCount)));
    return std::clamp(bin, 0, binCount - 1);
}

cv::Point2f normalizedOrZero(const cv::Point2f& v)
{
    const double len = std::hypot(v.x, v.y);
    if (len <= kEps || !std::isfinite(len)) {
        return {0.0f, 0.0f};
    }
    return {static_cast<float>(v.x / len), static_cast<float>(v.y / len)};
}

float percentile(std::vector<float> values, double p, float fallback)
{
    values.erase(std::remove_if(values.begin(), values.end(), [](float v) { return !std::isfinite(v); }), values.end());
    if (values.empty()) {
        return fallback;
    }
    std::sort(values.begin(), values.end());
    const size_t index = std::min(values.size() - 1, static_cast<size_t>(std::round(p * static_cast<double>(values.size() - 1))));
    return std::max(values[index], 1.0e-6f);
}

cv::Mat toGray0(const cv::Mat& image)
{
    if (image.empty()) {
        return {};
    }
    if (image.type() == CV_8UC1) {
        return image.clone();
    }
    cv::Mat gray;
    if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    } else if (image.channels() == 4) {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    }
    return gray;
}

struct Level2WorkingImages
{
    cv::Mat gray0;
    cv::Mat gray1;
    cv::Mat gray2;
    PyramidInfo geometry;
    bool valid = false;
};

Level2WorkingImages buildLevel2WorkingImages(const cv::Mat& gray0)
{
    Level2WorkingImages work;
    if (gray0.empty() || gray0.type() != CV_8UC1) {
        return work;
    }
    work.gray0 = gray0;
    cv::pyrDown(work.gray0, work.gray1);
    cv::pyrDown(work.gray1, work.gray2);
    work.geometry = PyramidInfo::fromSizes(work.gray0.size(), work.gray1.size(), work.gray2.size());
    work.valid = !work.gray2.empty() && work.geometry.isValid();
    return work;
}

FullResContourVoteOptions optionsForLevel2(const FullResContourVoteOptions& options,
                                           const PyramidInfo& geometry)
{
    FullResContourVoteOptions scaled = options;
    const double s = std::max(kEps, 0.5 * (geometry.level0ToLevel2.sx + geometry.level0ToLevel2.sy));
    auto scaleDouble = [&](double value) {
        return value * s;
    };
    auto scaleInt = [&](int value) {
        return std::max(1, static_cast<int>(std::lround(static_cast<double>(value) * s)));
    };

    scaled.minContourArcLength = scaleDouble(options.minContourArcLength);
    scaled.minSpacingPx = std::max(0.25, scaleDouble(options.minSpacingPx));
    scaled.maxSpacingPxForLowInfo = std::max(scaled.minSpacingPx, scaleDouble(options.maxSpacingPxForLowInfo));
    scaled.midSpacingPx = std::max(scaled.minSpacingPx, scaleDouble(options.midSpacingPx));
    scaled.xyBinSizePx = std::max(0.25, scaleDouble(options.xyBinSizePx));
    scaled.supportDistanceTolerancePx = std::max(0.75, scaleDouble(options.supportDistanceTolerancePx));
    scaled.directionScoreMaxDistancePx = std::max(1.0, scaleDouble(options.directionScoreMaxDistancePx));
    scaled.directionScoreSigma = std::max(0.5, scaleDouble(options.directionScoreSigma));
    scaled.scoringCropPaddingPx = scaleInt(options.scoringCropPaddingPx);
    scaled.directDistanceSearchStepPx = scaleInt(options.directDistanceSearchStepPx);
    scaled.directDistanceSearchWindowMinRadiusPx = scaleInt(options.directDistanceSearchWindowMinRadiusPx);
    scaled.directDistanceSearchWindowPaddingPx = std::max(0, static_cast<int>(std::lround(static_cast<double>(options.directDistanceSearchWindowPaddingPx) * s)));
    scaled.directDistanceContourNmsCenterPx = std::max(1.0, scaleDouble(options.directDistanceContourNmsCenterPx));
    if (options.nmsCenterDistancePx > 0.0) {
        scaled.nmsCenterDistancePx = scaleDouble(options.nmsCenterDistancePx);
    }
    return scaled;
}

TemplateVoteModel scaleVoteModelToLevel2(const TemplateVoteModel& model0,
                                         const PyramidInfo& geometry)
{
    TemplateVoteModel model2 = model0;
    for (TemplateVoteFeature& feature : model2.features) {
        feature.q0.x = static_cast<float>(feature.q0.x * geometry.level0ToLevel2.sx);
        feature.q0.y = static_cast<float>(feature.q0.y * geometry.level0ToLevel2.sy);
    }
    model2.templateRect2 = mapRectangle2ByCorners(model0.templateRect2, geometry.level0ToLevel2);
    return model2;
}

Pose2D mapPoseLevel2ToLevel0(const Pose2D& pose2, const PyramidInfo& geometry)
{
    Pose2D pose0 = pose2;
    const cv::Point2f center0 = Geometry::mapPoint({static_cast<float>(pose2.x), static_cast<float>(pose2.y)},
                                                   geometry.level2ToLevel0);
    pose0.x = center0.x;
    pose0.y = center0.y;
    pose0.angleDeg = Geometry::normalizeAngleDeg(pose2.angleDeg);
    return pose0;
}

FullResContourVotePose mapVotePoseLevel2ToLevel0(FullResContourVotePose pose2,
                                                 const PyramidInfo& geometry)
{
    pose2.pose0 = mapPoseLevel2ToLevel0(pose2.pose0, geometry);
    return pose2;
}

ObservedContourPoint mapObservedPointLevel2ToLevel0(ObservedContourPoint point2,
                                                    const PyramidInfo& geometry)
{
    point2.p0 = Geometry::mapPoint(point2.p0, geometry.level2ToLevel0);
    point2.arcLength *= 0.5 * (geometry.level2ToLevel0.sx + geometry.level2ToLevel0.sy);
    return point2;
}

ContourRectangle mapContourRectangleLevel2ToLevel0(ContourRectangle contour2,
                                                   const PyramidInfo& geometry)
{
    for (cv::Point& point : contour2.points) {
        const cv::Point2f p0 = Geometry::mapPoint({static_cast<float>(point.x), static_cast<float>(point.y)},
                                                  geometry.level2ToLevel0);
        point.x = cvRound(p0.x);
        point.y = cvRound(p0.y);
    }
    for (cv::Point2f& point : contour2.pointsF) {
        point = Geometry::mapPoint(point, geometry.level2ToLevel0);
    }
    contour2.bbox = Geometry::mapRectOutward(contour2.bbox, geometry.level2ToLevel0);
    contour2.rect2 = mapRectangle2ByCorners(contour2.rect2, geometry.level2ToLevel0);
    contour2.arcLength *= 0.5 * (geometry.level2ToLevel0.sx + geometry.level2ToLevel0.sy);
    return contour2;
}

cv::Rect rectFromPoseTemplate(const Pose2D& pose, const Rectangle2f& rect, int padding, cv::Size imageSize)
{
    Rectangle2f posed = rect;
    posed.center = Geometry::transformPoint(rect.center, pose);
    posed.angleDeg = static_cast<float>(Geometry::normalizeAngleDeg(rect.angleDeg + pose.angleDeg));
    const cv::Rect bbox = makeRectangle2FromPoints(rectangle2Corners(posed)).isValid()
        ? cv::boundingRect(rectangle2Corners(posed))
        : cv::Rect(cvRound(pose.x), cvRound(pose.y), 1, 1);
    return Geometry::clipRect(Geometry::inflateRect(bbox, padding), imageSize);
}

struct AccKey
{
    int x = 0;
    int y = 0;
    int a = 0;
    bool operator==(const AccKey& other) const { return x == other.x && y == other.y && a == other.a; }
};

struct AccKeyHash
{
    size_t operator()(const AccKey& key) const
    {
        size_t h = static_cast<size_t>(key.x) * 73856093u;
        h ^= static_cast<size_t>(key.y) * 19349663u;
        h ^= static_cast<size_t>(key.a) * 83492791u;
        return h;
    }
};

struct AccValue
{
    cv::Point2d centerSum;
    double angleSin = 0.0;
    double angleCos = 0.0;
    double voteWeight = 0.0;
    int voteCount = 0;
};

struct DirectionDistanceField
{
    cv::Rect roi0;
    std::vector<cv::Mat> distanceMaps;
    bool valid = false;
};

double spacingForPoint(const ObservedContourPoint& point, const FullResContourVoteOptions& options)
{
    double spacing = options.maxSpacingPxForLowInfo;
    if (point.informationScore >= options.highInformationThreshold) {
        spacing = options.minSpacingPx;
    } else if (point.informationScore >= options.midInformationThreshold) {
        spacing = options.midSpacingPx;
    }
    if (options.sparsifyStraightSegments && std::abs(point.curvature) < options.straightCurvatureThreshold) {
        spacing *= options.straightSegmentSpacingMultiplier;
    }
    return std::max(options.minSpacingPx, spacing);
}

bool farEnough(const ObservedContourPoint& point,
               const std::vector<ObservedContourPoint>& selected,
               double spacing)
{
    const double spacing2 = spacing * spacing;
    for (const ObservedContourPoint& existing : selected) {
        const cv::Point2f d = point.p0 - existing.p0;
        if (Geometry::dot(d, d) < spacing2) {
            return false;
        }
    }
    return true;
}

std::vector<ObservedContourPoint> computeObservedPoints(const std::vector<cv::Point>& contour,
                                                        int contourId,
                                                        const cv::Mat& gray,
                                                        const cv::Mat& gx,
                                                        const cv::Mat& gy,
                                                        const cv::Mat& mag,
                                                        const FullResContourVoteOptions& options)
{
    std::vector<ObservedContourPoint> points;
    if (contour.size() < 3) {
        return points;
    }
    points.resize(contour.size());
    std::vector<float> gradValues;
    std::vector<float> curvatureValues;
    std::vector<float> contrastValues;
    gradValues.reserve(contour.size());
    curvatureValues.reserve(contour.size());
    contrastValues.reserve(contour.size());
    double arc = 0.0;
    for (size_t i = 0; i < contour.size(); ++i) {
        const cv::Point& p = contour[i];
        const cv::Point& prev = contour[(i + contour.size() - 3) % contour.size()];
        const cv::Point& next = contour[(i + 3) % contour.size()];
        const cv::Point2f t = Geometry::normalized(cv::Point2f(static_cast<float>(next.x - prev.x),
                                                               static_cast<float>(next.y - prev.y)),
                                                   {1.0f, 0.0f});
        cv::Point2f n;
        float g = 0.0f;
        if (p.x >= 0 && p.x < gx.cols && p.y >= 0 && p.y < gx.rows) {
            n = {gx.at<float>(p.y, p.x), gy.at<float>(p.y, p.x)};
            g = mag.at<float>(p.y, p.x);
        }
        if (Geometry::norm(n) < options.gradientMagnitudeThreshold) {
            n = {-t.y, t.x};
        }
        n = Geometry::normalized(n, {-t.y, t.x});
        const cv::Point& p0 = contour[(i + contour.size() - 2) % contour.size()];
        const cv::Point& p1 = contour[(i + 2) % contour.size()];
        const cv::Point2f t0 = Geometry::normalized(cv::Point2f(static_cast<float>(p.x - p0.x), static_cast<float>(p.y - p0.y)), t);
        const cv::Point2f t1 = Geometry::normalized(cv::Point2f(static_cast<float>(p1.x - p.x), static_cast<float>(p1.y - p.y)), t);
        const float curvature = static_cast<float>(std::abs(Geometry::angleDiffDeg(orientationDegFromNormal({-t0.y, t0.x}),
                                                                                   orientationDegFromNormal({-t1.y, t1.x}))) / 180.0);
        const int xm = std::clamp(static_cast<int>(std::round(p.x - n.x * 2.0f)), 0, gray.cols - 1);
        const int ym = std::clamp(static_cast<int>(std::round(p.y - n.y * 2.0f)), 0, gray.rows - 1);
        const int xp = std::clamp(static_cast<int>(std::round(p.x + n.x * 2.0f)), 0, gray.cols - 1);
        const int yp = std::clamp(static_cast<int>(std::round(p.y + n.y * 2.0f)), 0, gray.rows - 1);
        const float contrast = static_cast<float>(std::abs(int(gray.at<uchar>(yp, xp)) - int(gray.at<uchar>(ym, xm))));
        if (i > 0) {
            const cv::Point& prevPoint = contour[i - 1];
            arc += std::hypot(static_cast<double>(p.x - prevPoint.x), static_cast<double>(p.y - prevPoint.y));
        }
        ObservedContourPoint point;
        point.contourId = contourId;
        point.index = static_cast<int>(i);
        point.p0 = {static_cast<float>(p.x), static_cast<float>(p.y)};
        point.normal = n;
        point.tangent = t;
        point.gradMag = g;
        point.curvature = curvature;
        point.cornerness = curvature;
        point.contrast = contrast;
        point.arcLength = arc;
        point.valid = true;
        points[i] = point;
        gradValues.push_back(g);
        curvatureValues.push_back(curvature);
        contrastValues.push_back(contrast);
    }
    const float gradP = percentile(gradValues, 0.90, 1.0f);
    const float curvP = percentile(curvatureValues, 0.90, 1.0f);
    const float contrastP = percentile(contrastValues, 0.90, 1.0f);
    for (ObservedContourPoint& point : points) {
        const double gradScore = std::clamp(point.gradMag / gradP, 0.0f, 1.0f);
        const double curvScore = std::clamp(std::abs(point.curvature) / curvP, 0.0f, 1.0f);
        const double contrastScore = std::clamp(point.contrast / contrastP, 0.0f, 1.0f);
        point.informationScore = static_cast<float>(std::clamp(options.gradientWeight * gradScore
                                                                   + options.curvatureWeight * curvScore
                                                                   + options.cornernessWeight * curvScore
                                                                   + options.contrastWeight * contrastScore
                                                                   + options.reliabilityWeight,
                                                               0.0,
                                                               1.0));
        point.weight = std::max(0.05f, 0.2f + 0.8f * point.informationScore);
    }
    return points;
}

std::vector<ObservedContourPoint> sampleObservedPoints(std::vector<ObservedContourPoint> points,
                                                       const FullResContourVoteOptions& options)
{
    std::vector<ObservedContourPoint> selected;
    if (points.empty()) {
        return selected;
    }
    std::sort(points.begin(), points.end(), [](const auto& a, const auto& b) {
        if (a.informationScore != b.informationScore) return a.informationScore > b.informationScore;
        if (a.cornerness != b.cornerness) return a.cornerness > b.cornerness;
        if (a.curvature != b.curvature) return a.curvature > b.curvature;
        if (a.gradMag != b.gradMag) return a.gradMag > b.gradMag;
        return a.index < b.index;
    });

    if (options.useArcLengthBuckets && options.arcLengthBucketCount > 0) {
        const double maxArc = std::max(1.0, std::max_element(points.begin(), points.end(), [](const auto& a, const auto& b) {
            return a.arcLength < b.arcLength;
        })->arcLength);
        for (int b = 0; b < options.arcLengthBucketCount; ++b) {
            const double a0 = maxArc * b / options.arcLengthBucketCount;
            const double a1 = maxArc * (b + 1) / options.arcLengthBucketCount;
            auto best = std::find_if(points.begin(), points.end(), [&](const auto& p) {
                return p.arcLength >= a0 && p.arcLength < a1;
            });
            if (best != points.end() && farEnough(*best, selected, options.minSpacingPx)) {
                selected.push_back(*best);
            }
        }
    }

    for (const ObservedContourPoint& point : points) {
        if (static_cast<int>(selected.size()) >= options.maxSampledPointsPerContour) {
            break;
        }
        if (farEnough(point, selected, spacingForPoint(point, options))) {
            selected.push_back(point);
        }
    }
    for (const ObservedContourPoint& point : points) {
        if (static_cast<int>(selected.size()) >= options.minSampledPointsPerContour
            || static_cast<int>(selected.size()) >= options.maxSampledPointsPerContour) {
            break;
        }
        if (farEnough(point, selected, options.minSpacingPx)) {
            selected.push_back(point);
        }
    }
    std::sort(selected.begin(), selected.end(), [](const auto& a, const auto& b) {
        return a.index < b.index;
    });
    return selected;
}

double supportOverlap(const FullResContourVotePose& a, const FullResContourVotePose& b)
{
    if (a.supportTemplateFeatureIds.empty() || b.supportTemplateFeatureIds.empty()) {
        return 0.0;
    }
    std::unordered_set<int> ids(a.supportTemplateFeatureIds.begin(), a.supportTemplateFeatureIds.end());
    int intersection = 0;
    for (int id : b.supportTemplateFeatureIds) {
        if (ids.find(id) != ids.end()) {
            ++intersection;
        }
    }
    return static_cast<double>(intersection) / static_cast<double>(std::min(a.supportTemplateFeatureIds.size(), b.supportTemplateFeatureIds.size()));
}

double scorePoseDistance(const TemplateVoteModel& voteModel,
                         const cv::Mat& edge,
                         const cv::Mat& gray,
                         const Pose2D& pose,
                         const FullResContourVoteOptions& options,
                         bool mirrorX,
                         bool mirrorY)
{
    if (edge.empty() || gray.empty() || voteModel.features.empty()) {
        return 0.0;
    }
    cv::Rect crop = rectFromPoseTemplate(pose, voteModel.templateRect2, options.scoringCropPaddingPx, edge.size());
    if (crop.empty()) {
        return 0.0;
    }
    cv::Mat cropEdge = edge(crop);
    cv::Mat cropGray = gray(crop);
    cv::Mat gx;
    cv::Mat gy;
    cv::Sobel(cropGray, gx, CV_32F, 1, 0, 3);
    cv::Sobel(cropGray, gy, CV_32F, 0, 1, 3);
    const int binCount = std::max(1, options.directionDistanceBinCount);
    const double binSizeDeg = 360.0 / static_cast<double>(binCount);
    std::vector<cv::Mat> binMasks(static_cast<size_t>(binCount));
    for (cv::Mat& mask : binMasks) {
        mask = cv::Mat(cropEdge.size(), CV_8U, cv::Scalar(255));
    }
    for (int y = 0; y < cropEdge.rows; ++y) {
        const uchar* edgeRow = cropEdge.ptr<uchar>(y);
        const float* gxRow = gx.ptr<float>(y);
        const float* gyRow = gy.ptr<float>(y);
        for (int x = 0; x < cropEdge.cols; ++x) {
            if (edgeRow[x] == 0) {
                continue;
            }
            const cv::Point2f normal = normalizedOrZero({gxRow[x], gyRow[x]});
            if (!std::isfinite(normal.x) || !std::isfinite(normal.y)) {
                continue;
            }
            const int bin = orientationBin(orientationDegFromNormal(normal), binCount);
            for (int delta = -options.directionBinTolerance; delta <= options.directionBinTolerance; ++delta) {
                const int b = (bin + delta + binCount) % binCount;
                binMasks[static_cast<size_t>(b)].at<uchar>(y, x) = 0;
            }
        }
    }
    std::vector<cv::Mat> distanceMaps(static_cast<size_t>(binCount));
    for (int bin = 0; bin < binCount; ++bin) {
        cv::distanceTransform(binMasks[static_cast<size_t>(bin)], distanceMaps[static_cast<size_t>(bin)], cv::DIST_L2, 3);
    }
    double sum = 0.0;
    double weightSum = 0.0;
    for (const TemplateVoteFeature& feature : voteModel.features) {
        cv::Point2f q = feature.q0;
        cv::Point2f normal = feature.normal;
        if (mirrorX) {
            q.x = -q.x;
            normal.x = -normal.x;
        }
        if (mirrorY) {
            q.y = -q.y;
            normal.y = -normal.y;
        }
        const cv::Point2f p = Geometry::transformPoint(q, pose);
        const cv::Point2f n = Geometry::rotateImagePointCCW(normal, pose.angleDeg);
        const int bin = orientationBin(orientationDegFromNormal(n), binCount);
        const int x = cvRound(p.x) - crop.x;
        const int y = cvRound(p.y) - crop.y;
        const cv::Mat& dist = distanceMaps[static_cast<size_t>(bin)];
        const double d = x >= 0 && x < dist.cols && y >= 0 && y < dist.rows
            ? std::min<double>(dist.at<float>(y, x), options.directionScoreMaxDistancePx)
            : options.directionScoreMaxDistancePx;
        sum += feature.weight * d;
        weightSum += feature.weight;
    }
    const double meanDistance = weightSum > kEps ? sum / weightSum : options.directionScoreMaxDistancePx;
    return std::exp(-meanDistance / std::max(kEps, options.directionScoreSigma));
}

DirectionDistanceField buildDirectionDistanceField(const cv::Mat& edge,
                                                   const cv::Mat& gray,
                                                   const cv::Rect& roi0,
                                                   const FullResContourVoteOptions& options)
{
    DirectionDistanceField field;
    if (edge.empty() || gray.empty()) {
        return field;
    }
    field.roi0 = Geometry::clipRect(roi0, edge.size());
    if (field.roi0.empty()) {
        return field;
    }

    const cv::Mat cropEdge = edge(field.roi0);
    const cv::Mat cropGray = gray(field.roi0);
    cv::Mat gx;
    cv::Mat gy;
    cv::Sobel(cropGray, gx, CV_32F, 1, 0, 3);
    cv::Sobel(cropGray, gy, CV_32F, 0, 1, 3);

    const int binCount = std::max(1, options.directionDistanceBinCount);
    std::vector<cv::Mat> binMasks(static_cast<size_t>(binCount));
    for (cv::Mat& mask : binMasks) {
        mask = cv::Mat(cropEdge.size(), CV_8U, cv::Scalar(255));
    }

    for (int y = 0; y < cropEdge.rows; ++y) {
        const uchar* edgeRow = cropEdge.ptr<uchar>(y);
        const float* gxRow = gx.ptr<float>(y);
        const float* gyRow = gy.ptr<float>(y);
        for (int x = 0; x < cropEdge.cols; ++x) {
            if (edgeRow[x] == 0) {
                continue;
            }
            const cv::Point2f normal = normalizedOrZero({gxRow[x], gyRow[x]});
            if (!std::isfinite(normal.x) || !std::isfinite(normal.y)) {
                continue;
            }
            const int bin = orientationBin(orientationDegFromNormal(normal), binCount);
            for (int delta = -options.directionBinTolerance; delta <= options.directionBinTolerance; ++delta) {
                const int b = (bin + delta + binCount) % binCount;
                binMasks[static_cast<size_t>(b)].at<uchar>(y, x) = 0;
            }
        }
    }

    field.distanceMaps.resize(static_cast<size_t>(binCount));
    for (int bin = 0; bin < binCount; ++bin) {
        cv::distanceTransform(binMasks[static_cast<size_t>(bin)], field.distanceMaps[static_cast<size_t>(bin)], cv::DIST_L2, 3);
    }
    field.valid = true;
    return field;
}

double scorePoseInDirectionDistanceField(const TemplateVoteModel& voteModel,
                                         const DirectionDistanceField& field,
                                         const Pose2D& pose,
                                         const FullResContourVoteOptions& options,
                                         double hardThreshold)
{
    if (!field.valid || voteModel.features.empty()) {
        return 0.0;
    }
    const int binCount = std::max(1, static_cast<int>(field.distanceMaps.size()));
    const double maxMeanDistance = hardThreshold > 0.0 && hardThreshold < 1.0
        ? -std::log(hardThreshold) * std::max(kEps, options.directionScoreSigma)
        : std::numeric_limits<double>::infinity();
    const double maxWeightedDistance = maxMeanDistance * std::max(kEps, voteModel.totalWeight);

    double sum = 0.0;
    double weightSum = 0.0;
    for (const TemplateVoteFeature& feature : voteModel.features) {
        const cv::Point2f p = Geometry::transformPoint(feature.q0, pose);
        const cv::Point2f n = Geometry::rotateImagePointCCW(feature.normal, pose.angleDeg);
        const int bin = orientationBin(orientationDegFromNormal(n), binCount);
        const int x = cvRound(p.x) - field.roi0.x;
        const int y = cvRound(p.y) - field.roi0.y;
        const cv::Mat& dist = field.distanceMaps[static_cast<size_t>(bin)];
        const double d = x >= 0 && x < dist.cols && y >= 0 && y < dist.rows
            ? std::min<double>(dist.at<float>(y, x), options.directionScoreMaxDistancePx)
            : options.directionScoreMaxDistancePx;
        sum += feature.weight * d;
        weightSum += feature.weight;
        if (sum > maxWeightedDistance) {
            return 0.0;
        }
    }

    const double meanDistance = weightSum > kEps ? sum / weightSum : options.directionScoreMaxDistancePx;
    return std::exp(-meanDistance / std::max(kEps, options.directionScoreSigma));
}

std::vector<FullResContourVotePose> selectDistanceScoringHypotheses(
    const std::vector<FullResContourVotePose>& sortedHypotheses,
    int maxCount,
    double minCenterDistancePx)
{
    if (maxCount <= 0 || static_cast<int>(sortedHypotheses.size()) <= maxCount) {
        return sortedHypotheses;
    }

    std::vector<FullResContourVotePose> selected;
    selected.reserve(static_cast<size_t>(maxCount));
    std::vector<unsigned char> used(sortedHypotheses.size(), 0);

    auto farFromSelected = [&](const FullResContourVotePose& candidate) {
        for (const FullResContourVotePose& kept : selected) {
            const double dx = candidate.pose0.x - kept.pose0.x;
            const double dy = candidate.pose0.y - kept.pose0.y;
            if (std::hypot(dx, dy) < minCenterDistancePx) {
                return false;
            }
        }
        return true;
    };

    for (size_t i = 0; i < sortedHypotheses.size() && static_cast<int>(selected.size()) < maxCount; ++i) {
        if (farFromSelected(sortedHypotheses[i])) {
            selected.push_back(sortedHypotheses[i]);
            used[i] = 1;
        }
    }

    for (size_t i = 0; i < sortedHypotheses.size() && static_cast<int>(selected.size()) < maxCount; ++i) {
        if (!used[i]) {
            selected.push_back(sortedHypotheses[i]);
        }
    }

    return selected;
}

Rectangle2f centeredTemplateRect2(const Rectangle2f& rect, const cv::Point2f& center0)
{
    Rectangle2f centered = rect;
    if (centered.isValid()) {
        centered.center -= center0;
    }
    return centered;
}

void normalizeTemplateVoteModelRect2(TemplateVoteModel& voteModel, const TemplateModel& model)
{
    if (!voteModel.templateRect2.isValid()) {
        return;
    }

    const double distanceToTemplateCenter = Geometry::norm(voteModel.templateRect2.center - model.center0);
    const double distanceToOrigin = Geometry::norm(voteModel.templateRect2.center);
    if (distanceToTemplateCenter < distanceToOrigin) {
        voteModel.templateRect2 = centeredTemplateRect2(voteModel.templateRect2, model.center0);
    }
}

LayeredRTableVoteOptions layeredOptionsFromFullResOptions(const FullResContourVoteOptions& options)
{
    LayeredRTableVoteOptions layered;
    layered.enabled = options.enabled;
    layered.angleStepDeg = options.angleBinSizeDeg;
    layered.angleLayerCount = static_cast<int>(std::lround(360.0 / std::max(kEps, layered.angleStepDeg)));
    layered.orientationBinCount = options.orientationBinCount;
    layered.orientationBinSizeDeg = 360.0 / std::max(1, layered.orientationBinCount);
    layered.orientationMode = options.useDirectedOrientation
        ? LayeredRTableVoteOptions::OrientationMode::Directed
        : LayeredRTableVoteOptions::OrientationMode::Undirected;
    layered.useAbsDot = options.useAbsDot;
    layered.orientationBinTolerance = 1;
    layered.useSoftBinResponse = true;
    layered.sameBinResponse = 1.0;
    layered.neighborBinResponse = 0.5;
    layered.secondNeighborBinResponse = 0.2;
    layered.gaussianSigma = options.gaussianSigma;
    layered.cannyLow = options.cannyLow;
    layered.cannyHigh = options.cannyHigh;
    layered.gradientMagnitudeThreshold = options.gradientMagnitudeThreshold;
    layered.useSampledContourPointsForObservedMaps = true;
    layered.maxTemplateFeatures = options.maxTemplateFeatures;
    layered.maxObservedPointsPerContour = options.maxSampledPointsPerContour;
    layered.highInformationThreshold = options.highInformationThreshold;
    layered.midInformationThreshold = options.midInformationThreshold;
    layered.minObservedPointSpacingPx = options.minSpacingPx;
    layered.lowInfoSpacingPx = options.maxSpacingPxForLowInfo;
    layered.midInfoSpacingPx = options.midSpacingPx;
    layered.highInfoSpacingPx = options.minSpacingPx;
    layered.minPointsPerContour = options.minSampledPointsPerContour;
    layered.arcBucketsPerContour = options.arcLengthBucketCount;
    layered.xyBinSizePx = 1.0;
    layered.searchPaddingPx = options.scoringCropPaddingPx;
    layered.voteBackend = LayeredRTableVoteOptions::VoteBackend::ForwardScatterSparse;
    layered.minVoteScore = 0.0;
    layered.maxPeaksPerAngle = std::max(1, options.maxAccumulatorPeaksPerContour);
    layered.maxPeaksPerContour = std::max(1, options.maxPoseHypothesesPerContour);
    layered.maxOutputPoses = std::max(1, options.maxPoseHypothesesPerContour);
    layered.localMaxWindowSize = 3;
    layered.enableSupportRefinement = true;
    layered.supportCenterTolerancePx = options.supportDistanceTolerancePx;
    layered.supportAngleToleranceDeg = options.angleBinSizeDeg * 2.0;
    layered.minTemplateSupportRatio = options.minTemplateSupportRatio;
    layered.minVoteCount = options.minVoteCount;
    layered.enableMirrorRejection = false;
    layered.nmsCenterDistancePx = options.nmsCenterDistancePx;
    layered.nmsCenterShortSideFactor = options.nmsCenterShortSideFactor;
    layered.nmsAngleThresholdDeg = options.nmsAngleThresholdDeg;
    layered.useSupportOverlapNms = options.useSupportOverlapNms;
    layered.supportOverlapThreshold = options.supportOverlapThreshold;
    layered.enableDebug = options.enableDebug && options.keepVoteDebug;
    layered.keepObservedBinMapsDebug = false;
    layered.keepAccumulatorDebug = false;
    layered.keepRTableDebug = false;
    return layered;
}

ObservedBinMaps buildLayeredObservedMapsForContour(const ContourRectangle& contour,
                                                   const std::vector<ObservedContourPoint>& sampled,
                                                   const LayeredRTableVoteOptions& layeredOptions,
                                                   cv::Size imageSize)
{
    cv::Rect searchRoi = Geometry::clipRect(Geometry::inflateRect(contour.bbox, layeredOptions.searchPaddingPx), imageSize);
    std::vector<RTableObservedPoint> points;
    points.reserve(sampled.size());
    for (const ObservedContourPoint& point : sampled) {
        if (!point.valid) {
            continue;
        }
        RTableObservedPoint out;
        out.p0 = point.p0;
        out.normal = point.normal;
        out.tangent = point.tangent;
        out.response = point.weight;
        out.informationScore = point.informationScore;
        out.id = point.index;
        out.contourId = point.contourId;
        out.valid = true;
        points.push_back(out);
    }
    return buildObservedBinMapsFromPoints(searchRoi, points, layeredOptions);
}

std::vector<int> angleLayerIndicesForContour(const ContourRectangle& contour,
                                             const Rectangle2f& templateRect2,
                                             const FullResContourVoteOptions& options,
                                             const LayeredRTableVoteOptions& layeredOptions)
{
    if (!options.restrictVoteAnglesByContourRect || !contour.rect2.isValid()
        || !templateRect2.isValid() || layeredOptions.angleLayerCount <= 0 || layeredOptions.angleStepDeg <= 0.0) {
        return {};
    }

    const double templateArea = rectangle2Area(templateRect2);
    const double contourArea = rectangle2Area(contour.rect2);
    const double areaRatio = templateArea > kEps ? contourArea / templateArea : 0.0;
    if (areaRatio < options.voteAngleAreaRatioMin || areaRatio > options.voteAngleAreaRatioMax) {
        return {};
    }

    std::vector<double> centers;
    const double base = Geometry::normalizeAngleDeg(static_cast<double>(contour.rect2.angleDeg) - static_cast<double>(templateRect2.angleDeg));
    centers.push_back(base);
    centers.push_back(Geometry::normalizeAngleDeg(base + 180.0));
    if (options.includePerpendicularVoteAngles) {
        centers.push_back(Geometry::normalizeAngleDeg(base + 90.0));
        centers.push_back(Geometry::normalizeAngleDeg(base + 270.0));
    }

    std::set<int> uniqueIndices;
    const int radius = std::max(0, static_cast<int>(std::ceil(options.voteAngleSearchWindowDeg / layeredOptions.angleStepDeg)));
    for (double center : centers) {
        const int centerIndex = static_cast<int>(std::lround(center / layeredOptions.angleStepDeg));
        for (int delta = -radius; delta <= radius; ++delta) {
            int index = (centerIndex + delta) % layeredOptions.angleLayerCount;
            if (index < 0) {
                index += layeredOptions.angleLayerCount;
            }
            const double angle = index * layeredOptions.angleStepDeg;
            if (std::abs(Geometry::angleDiffDeg(angle, center)) <= options.voteAngleSearchWindowDeg + 0.5 * layeredOptions.angleStepDeg) {
                uniqueIndices.insert(index);
            }
        }
    }
    return {uniqueIndices.begin(), uniqueIndices.end()};
}

std::vector<int> allAngleLayerIndices(const LayeredRTableVoteOptions& layeredOptions)
{
    std::vector<int> indices(static_cast<size_t>(std::max(0, layeredOptions.angleLayerCount)));
    std::iota(indices.begin(), indices.end(), 0);
    return indices;
}

cv::Rect directSearchWindowForContour(const ContourRectangle& contour,
                                      const TemplateVoteModel& voteModel,
                                      const DirectionDistanceField& field,
                                      const FullResContourVoteOptions& options)
{
    if (!field.valid || field.roi0.empty()) {
        return {};
    }
    const double templateLong = voteModel.templateRect2.isValid()
        ? rectangle2LongSide(voteModel.templateRect2)
        : static_cast<double>(std::max(contour.bbox.width, contour.bbox.height));
    const int radius = std::max(options.directDistanceSearchWindowMinRadiusPx,
                                static_cast<int>(std::ceil(templateLong * options.directDistanceSearchWindowLongSideFactor))
                                    + options.directDistanceSearchWindowPaddingPx);
    const cv::Point2f center = contour.rect2.isValid()
        ? contour.rect2.center
        : cv::Point2f(static_cast<float>(contour.bbox.x + contour.bbox.width * 0.5),
                      static_cast<float>(contour.bbox.y + contour.bbox.height * 0.5));
    const cv::Rect window(cvRound(center.x) - radius,
                          cvRound(center.y) - radius,
                          radius * 2 + 1,
                          radius * 2 + 1);
    return window & field.roi0;
}

void refineDirectDistanceSupport(FullResContourVotePose& pose,
                                 const TemplateVoteModel& voteModel,
                                 const std::vector<ObservedContourPoint>& sampled,
                                 const FullResContourVoteOptions& options)
{
    pose.supportTemplateFeatureIds.clear();
    pose.supportedTemplateFeatureCount = 0;
    pose.supportingObservedPointCount = 0;
    pose.templateSupportRatio = 0.0;
    if (!pose.pose0.valid || voteModel.features.empty() || sampled.empty()) {
        pose.finalScore = pose.distanceScore * (1.0 - std::clamp(options.directDistanceSupportScoreWeight, 0.0, 1.0));
        pose.pose0.score = pose.finalScore;
        pose.normalScore = pose.finalScore;
        return;
    }

    const double maxDistance2 = options.supportDistanceTolerancePx * options.supportDistanceTolerancePx;
    std::vector<unsigned char> observedUsed(sampled.size(), 0);
    double supportedWeight = 0.0;
    for (const TemplateVoteFeature& feature : voteModel.features) {
        const cv::Point2f expectedP = Geometry::transformPoint(feature.q0, pose.pose0);
        const cv::Point2f expectedN = Geometry::rotateImagePointCCW(feature.normal, pose.pose0.angleDeg);
        int bestObserved = -1;
        double bestDistance2 = maxDistance2;
        double bestNormalScore = -1.0;
        for (int i = 0; i < static_cast<int>(sampled.size()); ++i) {
            const ObservedContourPoint& observed = sampled[static_cast<size_t>(i)];
            if (!observed.valid) {
                continue;
            }
            const cv::Point2f d = observed.p0 - expectedP;
            const double distance2 = Geometry::dot(d, d);
            if (distance2 > bestDistance2) {
                continue;
            }
            double normalScore = Geometry::dot(expectedN, observed.normal);
            if (!options.useDirectedOrientation || options.useAbsDot) {
                normalScore = std::abs(normalScore);
            }
            if (normalScore < options.supportNormalConsistencyMin) {
                continue;
            }
            if (distance2 < bestDistance2 || normalScore > bestNormalScore) {
                bestDistance2 = distance2;
                bestNormalScore = normalScore;
                bestObserved = i;
            }
        }
        if (bestObserved >= 0) {
            pose.supportTemplateFeatureIds.push_back(feature.id);
            supportedWeight += feature.weight;
            if (!observedUsed[static_cast<size_t>(bestObserved)]) {
                observedUsed[static_cast<size_t>(bestObserved)] = 1;
                ++pose.supportingObservedPointCount;
            }
        }
    }

    pose.supportedTemplateFeatureCount = static_cast<int>(pose.supportTemplateFeatureIds.size());
    pose.templateSupportRatio = voteModel.totalWeight > kEps
        ? std::clamp(supportedWeight / voteModel.totalWeight, 0.0, 1.0)
        : 0.0;
    const double supportWeight = std::clamp(options.directDistanceSupportScoreWeight, 0.0, 1.0);
    pose.finalScore = pose.distanceScore * ((1.0 - supportWeight) + supportWeight * pose.templateSupportRatio);
    pose.pose0.score = pose.finalScore;
    pose.normalScore = pose.finalScore;
}

std::vector<FullResContourVotePose> nmsDirectContourCandidates(std::vector<FullResContourVotePose> candidates,
                                                               const FullResContourVoteOptions& options)
{
    std::sort(candidates.begin(), candidates.end(), [](const FullResContourVotePose& a, const FullResContourVotePose& b) {
        if (a.finalScore != b.finalScore) {
            return a.finalScore > b.finalScore;
        }
        if (a.distanceScore != b.distanceScore) {
            return a.distanceScore > b.distanceScore;
        }
        if (a.templateSupportRatio != b.templateSupportRatio) {
            return a.templateSupportRatio > b.templateSupportRatio;
        }
        return a.pose0.angleDeg < b.pose0.angleDeg;
    });

    std::vector<FullResContourVotePose> kept;
    kept.reserve(std::min(static_cast<int>(candidates.size()), options.directDistanceTopKPerContour));
    for (const FullResContourVotePose& candidate : candidates) {
        bool duplicate = false;
        for (const FullResContourVotePose& existing : kept) {
            const double centerDistance = std::hypot(candidate.pose0.x - existing.pose0.x,
                                                     candidate.pose0.y - existing.pose0.y);
            const double angleDistance = std::abs(Geometry::angleDiffDeg(candidate.pose0.angleDeg, existing.pose0.angleDeg));
            if (centerDistance <= options.directDistanceContourNmsCenterPx
                && angleDistance <= options.directDistanceContourNmsAngleDeg) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            kept.push_back(candidate);
            if (static_cast<int>(kept.size()) >= options.directDistanceTopKPerContour) {
                break;
            }
        }
    }
    return kept;
}

void pushTopDistanceCandidate(std::vector<FullResContourVotePose>& top,
                              FullResContourVotePose candidate,
                              int maxCount)
{
    if (maxCount <= 0) {
        return;
    }
    if (static_cast<int>(top.size()) < maxCount) {
        top.push_back(std::move(candidate));
        return;
    }
    auto weakest = std::min_element(top.begin(), top.end(), [](const FullResContourVotePose& a, const FullResContourVotePose& b) {
        return a.distanceScore < b.distanceScore;
    });
    if (weakest != top.end() && candidate.distanceScore > weakest->distanceScore) {
        *weakest = std::move(candidate);
    }
}

std::vector<FullResContourVotePose> directDirectionDistanceSearch(
    const ContourRectangle& contour,
    const TemplateVoteModel& voteModel,
    const DirectionDistanceField& field,
    const std::vector<ObservedContourPoint>& sampled,
    const FullResContourVoteOptions& options,
    const LayeredRTableVoteOptions& layeredOptions,
    const std::vector<int>& angleLayerIndices)
{
    std::vector<FullResContourVotePose> top;
    if (!field.valid || voteModel.features.empty()) {
        return top;
    }

    const int step = std::max(1, options.directDistanceSearchStepPx);
    const int preSupportTopK = std::max(options.directDistanceTopKPerContour, options.directDistanceTopKPerContour * 4);
    const std::vector<int> activeAngles = angleLayerIndices.empty()
        ? allAngleLayerIndices(layeredOptions)
        : angleLayerIndices;
    const cv::Rect searchWindow = directSearchWindowForContour(contour, voteModel, field, options);
    if (searchWindow.empty()) {
        return top;
    }

    auto evaluate = [&](int x, int y, int angleIndex) {
        Pose2D pose;
        pose.x = x;
        pose.y = y;
        pose.angleDeg = Geometry::normalizeAngleDeg(angleIndex * layeredOptions.angleStepDeg);
        pose.valid = true;
        const double score = scorePoseInDirectionDistanceField(voteModel,
                                                               field,
                                                               pose,
                                                               options,
                                                               options.minDirectDistanceSearchScore);
        if (score < options.minDirectDistanceSearchScore) {
            return;
        }
        FullResContourVotePose out;
        out.pose0 = pose;
        out.distanceScore = score;
        out.finalScore = score;
        out.normalScore = score;
        out.pose0.score = score;
        out.voteScore = 0.0;
        out.templateSupportRatio = 0.0;
        out.voteCount = 0;
        out.supportedTemplateFeatureCount = 0;
        out.supportingObservedPointCount = 0;
        out.contourId = contour.contourId;
        out.valid = true;
        pushTopDistanceCandidate(top, std::move(out), preSupportTopK);
    };

    for (int angleIndex : activeAngles) {
        if (angleIndex < 0 || angleIndex >= layeredOptions.angleLayerCount) {
            continue;
        }
        for (int y = searchWindow.y; y < searchWindow.y + searchWindow.height; y += step) {
            for (int x = searchWindow.x; x < searchWindow.x + searchWindow.width; x += step) {
                evaluate(x, y, angleIndex);
            }
        }
        evaluate(cvRound(contour.rect2.center.x), cvRound(contour.rect2.center.y), angleIndex);
    }

    std::vector<FullResContourVotePose> supported;
    supported.reserve(top.size());
    for (FullResContourVotePose& candidate : top) {
        refineDirectDistanceSupport(candidate, voteModel, sampled, options);
        if (candidate.supportedTemplateFeatureCount < options.minSupportedTemplateFeatureCount
            || candidate.templateSupportRatio < options.minTemplateSupportRatio) {
            candidate.rejectReason = "insufficient direct distance support";
            continue;
        }
        if (candidate.finalScore < options.minDirectDistanceSearchScore) {
            candidate.rejectReason = "direct distance support score too low";
            continue;
        }
        supported.push_back(std::move(candidate));
    }
    return nmsDirectContourCandidates(std::move(supported), options);
}

} // namespace

ValidationResult FullResContourVoteOptions::validate(const std::string& prefix) const
{
    ValidationResult result;
    auto error = [&](const char* name) { result.addError(QString::fromStdString(prefix + "." + name)); };
    if (minAreaRatio <= 0.0) error("minAreaRatio");
    if (minLongSideRatio <= 0.0) error("minLongSideRatio");
    if (minShortSideRatio <= 0.0) error("minShortSideRatio");
    if (maxSampledPointsPerContour <= 0) error("maxSampledPointsPerContour");
    if (minSampledPointsPerContour < 0) error("minSampledPointsPerContour");
    if (minSpacingPx <= 0.0) error("minSpacingPx");
    if (maxSpacingPxForLowInfo < minSpacingPx) error("maxSpacingPxForLowInfo");
    if (arcLengthBucketCount <= 0) error("arcLengthBucketCount");
    if (orientationBinCount <= 0) error("orientationBinCount");
    if (directionDistanceBinCount <= 0) error("directionDistanceBinCount");
    if (xyBinSizePx <= 0.0) error("xyBinSizePx");
    if (angleBinSizeDeg <= 0.0) error("angleBinSizeDeg");
    if (minTemplateSupportRatio < 0.0 || minTemplateSupportRatio > 1.0) error("minTemplateSupportRatio");
    if (minMirrorSeparation < 0.0) error("minMirrorSeparation");
    if (minNormalToMirrorRatio < 1.0) error("minNormalToMirrorRatio");
    if (useDirectedOrientation && useAbsDot) error("useAbsDot");
    if (voteAngleAreaRatioMin <= 0.0 || voteAngleAreaRatioMax < voteAngleAreaRatioMin) error("voteAngleAreaRatio");
    if (voteAngleSearchWindowDeg < 0.0) error("voteAngleSearchWindowDeg");
    if (directDistanceSearchStepPx <= 0) error("directDistanceSearchStepPx");
    if (directDistanceTopKPerContour <= 0) error("directDistanceTopKPerContour");
    if (minDirectDistanceSearchScore < 0.0) error("minDirectDistanceSearchScore");
    if (directDistanceSearchWindowLongSideFactor < 0.0) error("directDistanceSearchWindowLongSideFactor");
    if (directDistanceSearchWindowMinRadiusPx < 0) error("directDistanceSearchWindowMinRadiusPx");
    if (directDistanceSearchWindowPaddingPx < 0) error("directDistanceSearchWindowPaddingPx");
    if (directDistanceSupportScoreWeight < 0.0 || directDistanceSupportScoreWeight > 1.0) error("directDistanceSupportScoreWeight");
    if (directDistanceContourNmsCenterPx < 0.0) error("directDistanceContourNmsCenterPx");
    if (directDistanceContourNmsAngleDeg < 0.0) error("directDistanceContourNmsAngleDeg");
    return result;
}

TemplateVoteModel buildTemplateVoteModel(const TemplateModel& model, const FullResContourVoteOptions& options)
{
    TemplateVoteModel voteModel;
    voteModel.orientationBinCount = options.orientationBinCount;
    voteModel.orientationBinSizeDeg = 360.0 / std::max(1, options.orientationBinCount);
    voteModel.orientationBins.assign(static_cast<size_t>(voteModel.orientationBinCount), {});
    const Rectangle2f templateRect2Image0 = model.contourModel.rectangle2.isValid() ? model.contourModel.rectangle2 : model.rectangle2;
    voteModel.templateRect2 = centeredTemplateRect2(templateRect2Image0, model.center0);
    std::vector<int> order;
    order.reserve(model.points.size());
    for (int i = 0; i < static_cast<int>(model.points.size()); ++i) {
        if (model.points[static_cast<size_t>(i)].isValid()) {
            order.push_back(i);
        }
    }
    std::sort(order.begin(), order.end(), [&](int ai, int bi) {
        const ShapePoint& a = model.points[static_cast<size_t>(ai)];
        const ShapePoint& b = model.points[static_cast<size_t>(bi)];
        if (a.informationScore != b.informationScore) return a.informationScore > b.informationScore;
        if (a.cornerness != b.cornerness) return a.cornerness > b.cornerness;
        if (a.curvature != b.curvature) return std::abs(a.curvature) > std::abs(b.curvature);
        if (a.gradMag != b.gradMag) return a.gradMag > b.gradMag;
        return ai < bi;
    });
    if (static_cast<int>(order.size()) > options.maxTemplateFeatures) {
        order.resize(static_cast<size_t>(options.maxTemplateFeatures));
    }
    int id = 0;
    for (int sourceIndex : order) {
        const ShapePoint& point = model.points[static_cast<size_t>(sourceIndex)];
        TemplateVoteFeature feature;
        feature.id = id++;
        feature.q0 = point.p;
        feature.normal = Geometry::normalized(point.n, {1.0f, 0.0f});
        feature.tangent = Geometry::normalized(point.t, {-feature.normal.y, feature.normal.x});
        feature.orientationDeg = orientationDegFromNormal(feature.normal);
        feature.orientationBin = orientationBin(feature.orientationDeg, voteModel.orientationBinCount);
        feature.weight = std::max(0.05f, point.weight);
        feature.informationScore = point.informationScore;
        feature.curvature = point.curvature;
        feature.cornerness = point.cornerness;
        feature.gradMag = point.gradMag;
        feature.contrast = point.contrast;
        feature.polarity = point.polarity;
        feature.hasPolarity = point.polarity != 0;
        feature.contourId = point.contourId;
        feature.contourIndex = point.contourIndex;
        feature.valid = true;
        voteModel.orientationBins[static_cast<size_t>(feature.orientationBin)].push_back(static_cast<int>(voteModel.features.size()));
        voteModel.totalWeight += feature.weight;
        voteModel.features.push_back(feature);
    }
    voteModel.valid = !voteModel.features.empty() && voteModel.templateRect2.isValid() && voteModel.totalWeight > 0.0;
    return voteModel;
}

FullResContourRTableVoter::FullResContourRTableVoter()
    : params_(ShapeMatchParams::defaultParams())
{
}

FullResContourRTableVoter::FullResContourRTableVoter(const ShapeMatchParams& params)
    : params_(params)
{
}

void FullResContourRTableVoter::setParams(const ShapeMatchParams& params) { params_ = params; }
const ShapeMatchParams& FullResContourRTableVoter::params() const { return params_; }

FullResContourVoteResult FullResContourRTableVoter::match(const TemplateModel& templateModel,
                                                          const cv::Mat& image0,
                                                          const FullResContourVoteOptions& options) const
{
    QElapsedTimer totalTimer;
    totalTimer.start();
    FullResContourVoteResult result;
    const ValidationResult validation = options.validate();
    if (!validation.ok || !templateModel.isValid()) {
        result.message = "invalid FullResContourRTableVoter inputs";
        return result;
    }
    result.gray0 = toGray0(image0);
    if (result.gray0.empty()) {
        result.message = "input image must be gray/BGR/BGRA";
        return result;
    }
    const Level2WorkingImages level2 = buildLevel2WorkingImages(result.gray0);
    if (!level2.valid) {
        result.message = "failed to build level2 pyramid";
        return result;
    }
    const FullResContourVoteOptions options2 = optionsForLevel2(options, level2.geometry);

    QElapsedTimer stageTimer;
    stageTimer.start();
    cv::Mat blurred2 = level2.gray2;
    if (options2.gaussianSigma > 0.0) {
        cv::GaussianBlur(level2.gray2, blurred2, cv::Size(), options2.gaussianSigma, options2.gaussianSigma);
    }
    cv::Canny(blurred2, result.edgeBinary0, options2.cannyLow, options2.cannyHigh);
    cv::Mat gx;
    cv::Mat gy;
    cv::Mat mag;
    cv::Sobel(blurred2, gx, CV_32F, 1, 0, 3);
    cv::Sobel(blurred2, gy, CV_32F, 0, 1, 3);
    cv::magnitude(gx, gy, mag);
    if (options.enableDebug && options.keepEdgeDebug) {
        result.debug.gradMag0 = mag.clone();
    }
    result.profile.preprocessMs = stageTimer.nsecsElapsed() / 1000000.0;

    stageTimer.restart();
    TemplateVoteModel voteModel = templateModel.voteModel.valid
        ? templateModel.voteModel
        : buildTemplateVoteModel(templateModel, options);
    normalizeTemplateVoteModelRect2(voteModel, templateModel);
    if (!voteModel.valid) {
        result.message = "template vote model is empty";
        return result;
    }
    TemplateVoteModel voteModel2 = scaleVoteModelToLevel2(voteModel, level2.geometry);
    if (!voteModel2.valid || !voteModel2.templateRect2.isValid()) {
        result.message = "level2 template vote model is empty";
        return result;
    }
    LayeredRTableVoteOptions layeredOptions = layeredOptionsFromFullResOptions(options2);
    result.profile.templateModelMs = stageTimer.nsecsElapsed() / 1000000.0;
    result.profile.templateFeatureCount = static_cast<int>(voteModel2.features.size());
    const double templateArea = std::max(kEps, rectangle2Area(voteModel2.templateRect2));
    const double templateLong = std::max(kEps, rectangle2LongSide(voteModel.templateRect2));
    const double templateShort = std::max(kEps, rectangle2ShortSide(voteModel.templateRect2));

    stageTimer.restart();
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(result.edgeBinary0.clone(), contours, options.retrievalMode, options.approximationMode);
    result.profile.rawContourCount = static_cast<int>(contours.size());
    std::vector<ContourRectangle> contourRectangles2;
    std::vector<std::vector<ObservedContourPoint>> sampledByContour;
    std::vector<FullResContourVotePose> hypotheses;

    int contourId = 0;
    for (const std::vector<cv::Point>& contour : contours) {
        const double arc = cv::arcLength(contour, false);
        if (static_cast<int>(contour.size()) < options2.minContourPointCount || arc < options2.minContourArcLength) {
            ++contourId;
            continue;
        }
        std::vector<cv::Point2f> pointsF;
        pointsF.reserve(contour.size());
        for (const cv::Point& p : contour) {
            pointsF.push_back({static_cast<float>(p.x), static_cast<float>(p.y)});
        }
        Rectangle2f rect = makeRectangle2FromPoints(pointsF);
        if (!rect.isValid()) {
            rect = makeRectangle2FromAxisAlignedRect(cv::boundingRect(contour));
        }
        const double areaRatio = rectangle2Area(rect) / templateArea;
        const double longRatio = rectangle2LongSide(rect) / templateLong;
        const double shortRatio = rectangle2ShortSide(rect) / templateShort;
        if (areaRatio < options2.minAreaRatio
            || (options2.enableSideLengthFilter && (longRatio < options2.minLongSideRatio || shortRatio < options2.minShortSideRatio))) {
            ++contourId;
            continue;
        }
        ContourRectangle cr;
        cr.contourId = contourId;
        cr.points = contour;
        cr.pointsF = pointsF;
        cr.bbox = cv::boundingRect(contour);
        cr.rect2 = rect;
        cr.arcLength = arc;
        cr.accepted = true;
        contourRectangles2.push_back(cr);
        ++contourId;
    }
    if (static_cast<int>(contourRectangles2.size()) > options2.maxContoursAfterRectFilter) {
        std::sort(contourRectangles2.begin(), contourRectangles2.end(), [&](const ContourRectangle& a, const ContourRectangle& b) {
            const double da = std::abs(rectangle2Area(a.rect2) / templateArea - 1.0);
            const double db = std::abs(rectangle2Area(b.rect2) / templateArea - 1.0);
            if (da != db) return da < db;
            if (a.points.size() != b.points.size()) return a.points.size() > b.points.size();
            return a.contourId < b.contourId;
        });
        contourRectangles2.resize(static_cast<size_t>(options2.maxContoursAfterRectFilter));
    }
    result.contourRectangles.reserve(contourRectangles2.size());
    for (const ContourRectangle& cr2 : contourRectangles2) {
        result.contourRectangles.push_back(mapContourRectangleLevel2ToLevel0(cr2, level2.geometry));
    }
    result.profile.acceptedContourCount = static_cast<int>(contourRectangles2.size());
    result.profile.findContoursAndRectFilterMs = stageTimer.nsecsElapsed() / 1000000.0;

    for (const ContourRectangle& cr : contourRectangles2) {
        stageTimer.restart();
        std::vector<ObservedContourPoint> observed = computeObservedPoints(cr.points, cr.contourId, level2.gray2, gx, gy, mag, options2);
        std::vector<ObservedContourPoint> sampled = sampleObservedPoints(std::move(observed), options2);
        result.profile.samplingMs += stageTimer.nsecsElapsed() / 1000000.0;
        result.profile.sampledPointCount += static_cast<int>(sampled.size());
        if (options.enableDebug && options.keepSampledPointDebug) {
            std::vector<ObservedContourPoint> sampled0;
            sampled0.reserve(sampled.size());
            for (const ObservedContourPoint& point2 : sampled) {
                sampled0.push_back(mapObservedPointLevel2ToLevel0(point2, level2.geometry));
            }
            sampledByContour.push_back(std::move(sampled0));
        }
        stageTimer.restart();
        const std::vector<int> angleLayerIndices = angleLayerIndicesForContour(cr, voteModel2.templateRect2, options2, layeredOptions);
        const cv::Rect searchRoi0 = Geometry::clipRect(Geometry::inflateRect(cr.bbox, options2.scoringCropPaddingPx), level2.gray2.size());
        const DirectionDistanceField field = buildDirectionDistanceField(result.edgeBinary0, level2.gray2, searchRoi0, options2);
        std::vector<FullResContourVotePose> contourHypotheses =
            directDirectionDistanceSearch(cr, voteModel2, field, sampled, options2, layeredOptions, angleLayerIndices);
        result.profile.distanceScoringMs += stageTimer.nsecsElapsed() / 1000000.0;
        for (FullResContourVotePose& pose : contourHypotheses) {
            pose = mapVotePoseLevel2ToLevel0(std::move(pose), level2.geometry);
            if (options.enableDebug && options.keepVoteDebug) {
                result.debug.accumulatorPeakPoses.push_back(pose);
            }
            if (options.enableDebug && options.keepDistanceScoreDebug) {
                result.debug.distanceScoredHypotheses.push_back(pose);
            }
            hypotheses.push_back(std::move(pose));
        }
    }
    result.debug.sampledPoints = std::move(sampledByContour);
    result.profile.rawHypothesisCount = static_cast<int>(hypotheses.size());
    if (options.enableDebug && options.keepVoteDebug) {
        result.debug.supportPassedHypotheses = hypotheses;
    }

    std::sort(hypotheses.begin(), hypotheses.end(), [](const auto& a, const auto& b) {
        if (a.finalScore != b.finalScore) return a.finalScore > b.finalScore;
        if (a.distanceScore != b.distanceScore) return a.distanceScore > b.distanceScore;
        return a.contourId < b.contourId;
    });
    if (static_cast<int>(hypotheses.size()) > options.maxHypothesesForDistanceScoring) {
        const double diversityDistance = options.nmsCenterDistancePx > 0.0
            ? options.nmsCenterDistancePx
            : std::max(3.0, options.nmsCenterShortSideFactor * templateShort);
        hypotheses = selectDistanceScoringHypotheses(hypotheses,
                                                     options.maxHypothesesForDistanceScoring,
                                                     diversityDistance);
    }
    cv::Mat mirrorEdge0;
    if (options.enableMirrorRejection) {
        cv::Mat mirrorBlurred = result.gray0;
        if (options.gaussianSigma > 0.0) {
            cv::GaussianBlur(result.gray0, mirrorBlurred, cv::Size(), options.gaussianSigma, options.gaussianSigma);
        }
        cv::Canny(mirrorBlurred, mirrorEdge0, options.cannyLow, options.cannyHigh);
    }
    for (FullResContourVotePose& pose : hypotheses) {
        ++result.profile.distanceScoredHypothesisCount;
        pose.pose0.score = pose.finalScore;
        pose.normalScore = pose.finalScore;
        const double minAcceptedDistanceScore = std::max(options.minDirectDistanceSearchScore, options.minDirectionDistanceScore);
        if (pose.distanceScore < options.minDirectDistanceSearchScore || pose.finalScore < minAcceptedDistanceScore) {
            pose.rejectReason = "directional distance score too low";
            result.rejectedPoses.push_back(pose);
            continue;
        }
        if (options.enableMirrorRejection) {
            stageTimer.restart();
            double mirrorScore = 0.0;
            if (options.mirrorMode == FullResContourVoteOptions::MirrorMode::MirrorX
                || options.mirrorMode == FullResContourVoteOptions::MirrorMode::Both) {
                mirrorScore = std::max(mirrorScore, scorePoseDistance(voteModel, mirrorEdge0, result.gray0, pose.pose0, options, true, false));
            }
            if (options.mirrorMode == FullResContourVoteOptions::MirrorMode::MirrorY
                || options.mirrorMode == FullResContourVoteOptions::MirrorMode::Both) {
                mirrorScore = std::max(mirrorScore, scorePoseDistance(voteModel, mirrorEdge0, result.gray0, pose.pose0, options, false, true));
            }
            pose.mirrorScore = mirrorScore;
            result.profile.mirrorRejectionMs += stageTimer.nsecsElapsed() / 1000000.0;
            const double ratio = pose.normalScore / std::max(pose.mirrorScore, kEps);
            if ((options.rejectIfMirrorBetter && pose.mirrorScore >= pose.normalScore)
                || pose.normalScore - pose.mirrorScore < options.minMirrorSeparation
                || ratio < options.minNormalToMirrorRatio) {
                pose.mirrorRejected = true;
                pose.rejectReason = "mirror score too close or better";
                result.rejectedPoses.push_back(pose);
                continue;
            }
        }
        pose.valid = true;
        result.debug.rawHypotheses.push_back(pose);
    }
    stageTimer.restart();
    std::sort(result.debug.rawHypotheses.begin(), result.debug.rawHypotheses.end(), [](const auto& a, const auto& b) {
        if (a.finalScore != b.finalScore) return a.finalScore > b.finalScore;
        if (a.templateSupportRatio != b.templateSupportRatio) return a.templateSupportRatio > b.templateSupportRatio;
        if (a.voteCount != b.voteCount) return a.voteCount > b.voteCount;
        return a.contourId < b.contourId;
    });
    const double centerThreshold = options.nmsCenterDistancePx > 0.0
        ? options.nmsCenterDistancePx
        : std::max(3.0, options.nmsCenterShortSideFactor * templateShort);
    for (const FullResContourVotePose& pose : result.debug.rawHypotheses) {
        bool duplicate = false;
        for (const FullResContourVotePose& kept : result.poses) {
            const double centerDistance = std::hypot(pose.pose0.x - kept.pose0.x, pose.pose0.y - kept.pose0.y);
            const bool centerClose = centerDistance <= centerThreshold;
            const bool angleClose = std::abs(Geometry::angleDiffDeg(pose.pose0.angleDeg, kept.pose0.angleDeg)) <= options.nmsAngleThresholdDeg;
            const bool supportDuplicate = options.useSupportOverlapNms
                && supportOverlap(pose, kept) >= options.supportOverlapThreshold
                && centerClose;
            if ((centerClose && angleClose) || supportDuplicate) {
                duplicate = true;
                result.debug.nmsSuppressedPoses.push_back(pose);
                break;
            }
        }
        if (!duplicate) {
            result.poses.push_back(pose);
            if (static_cast<int>(result.poses.size()) >= options.maxOutputPoses) {
                break;
            }
        }
    }
    result.ok = !result.poses.empty();
    result.message = result.ok ? "ok" : "no accepted full-res direction distance pose";
    result.elapsedMs = totalTimer.nsecsElapsed() / 1000000.0;
    result.profile.nmsMs = stageTimer.nsecsElapsed() / 1000000.0;
    result.profile.acceptedPoseCount = static_cast<int>(result.poses.size());
    result.profile.rejectedPoseCount = static_cast<int>(result.rejectedPoses.size());
    result.profile.elapsedMs = result.elapsedMs;
    return result;
}

bool fullResContourRTableVoterSelfTest(QString* errorMessage)
{
    auto fail = [&](const QString& message) {
        if (errorMessage) {
            *errorMessage = message;
        }
        return false;
    };
    TemplateModel model;
    model.valid = true;
    model.imageSize = {40, 20};
    model.rectangle2 = {{0.0f, 0.0f}, 0.0f, 40.0f, 20.0f, true};
    model.bbox0 = {-20, -10, 40, 20};
    model.foregroundArea0 = 800.0;
    model.updateGeometryFromBBoxAndForegroundArea();
    for (int x = -20; x <= 20; x += 4) {
        ShapePoint p;
        p.p = {static_cast<float>(x), -10.0f};
        p.n = {0.0f, -1.0f};
        p.t = {1.0f, 0.0f};
        p.gradMag = 100.0f;
        p.informationScore = (x == -20 || x == 20) ? 1.0f : 0.5f;
        p.weight = 1.0f;
        model.points.push_back(p);
    }
    for (int y = -6; y <= 6; y += 4) {
        ShapePoint p;
        p.p = {-20.0f, static_cast<float>(y)};
        p.n = {-1.0f, 0.0f};
        p.t = {0.0f, 1.0f};
        p.gradMag = 100.0f;
        p.informationScore = 0.7f;
        p.weight = 1.0f;
        model.points.push_back(p);
    }
    for (int x = -20; x <= 20; x += 4) {
        ShapePoint p;
        p.p = {static_cast<float>(x), 10.0f};
        p.n = {0.0f, 1.0f};
        p.t = {1.0f, 0.0f};
        p.gradMag = 100.0f;
        p.informationScore = (x == -20 || x == 20) ? 1.0f : 0.5f;
        p.weight = 1.0f;
        model.points.push_back(p);
    }
    for (int y = -6; y <= 6; y += 4) {
        ShapePoint p;
        p.p = {20.0f, static_cast<float>(y)};
        p.n = {1.0f, 0.0f};
        p.t = {0.0f, 1.0f};
        p.gradMag = 100.0f;
        p.informationScore = 0.7f;
        p.weight = 1.0f;
        model.points.push_back(p);
    }
    FullResContourVoteOptions options;
    options.enableMirrorRejection = false;
    options.enableSideLengthFilter = false;
    options.minAreaRatio = 0.10;
    options.normalConsistencyMin = 0.10;
    options.supportNormalConsistencyMin = 0.10;
    options.supportDistanceTolerancePx = 6.0;
    options.minVoteCount = 3;
    options.minSupportedTemplateFeatureCount = 3;
    options.minTemplateSupportRatio = 0.05;
    options.minDirectionDistanceScore = 0.05;
    options.minDirectDistanceSearchScore = 0.05;
    model.voteModel = buildTemplateVoteModel(model, options);
    if (!model.voteModel.valid) {
        return fail(QStringLiteral("vote model invalid"));
    }
    cv::Mat image(160, 200, CV_8UC1, cv::Scalar(0));
    cv::RotatedRect rr({100.0f, 80.0f}, {40.0f, 20.0f}, -15.0f);
    cv::Point2f corners[4];
    rr.points(corners);
    std::vector<cv::Point> poly;
    for (const cv::Point2f& c : corners) {
        poly.push_back({cvRound(c.x), cvRound(c.y)});
    }
    cv::fillConvexPoly(image, poly, cv::Scalar(255), cv::LINE_AA);
    FullResContourVoteResult result = FullResContourRTableVoter().match(model, image, options);
    if (!result.ok || result.poses.empty()) {
        QString reason;
        if (!result.rejectedPoses.empty()) {
            reason = QString::fromStdString(result.rejectedPoses.front().rejectReason);
        }
        return fail(QStringLiteral("full-res contour vote produced no pose: %1 rectangles=%2 rejected=%3 firstReject=%4 sampledGroups=%5")
                        .arg(QString::fromStdString(result.message))
                        .arg(static_cast<int>(result.contourRectangles.size()))
                        .arg(static_cast<int>(result.rejectedPoses.size()))
                        .arg(reason)
                        .arg(static_cast<int>(result.debug.sampledPoints.size())));
    }
    bool foundClosePose = false;
    Pose2D bestPose = result.poses.front().pose0;
    for (const FullResContourVotePose& candidate : result.poses) {
        const Pose2D pose = candidate.pose0;
        const double centerError = std::hypot(pose.x - 100.0, pose.y - 80.0);
        const double angleError = std::min(std::abs(Geometry::angleDiffDeg(pose.angleDeg, 15.0)),
                                           std::abs(Geometry::angleDiffDeg(pose.angleDeg, 195.0)));
        if (centerError < std::hypot(bestPose.x - 100.0, bestPose.y - 80.0)) {
            bestPose = pose;
        }
        if (centerError <= 25.0 && angleError <= 20.0) {
            foundClosePose = true;
            break;
        }
    }
    if (!foundClosePose) {
        return fail(QStringLiteral("no close pose, nearest x=%1 y=%2 angle=%3 score=%4 poses=%5")
                        .arg(bestPose.x, 0, 'f', 2)
                        .arg(bestPose.y, 0, 'f', 2)
                        .arg(bestPose.angleDeg, 0, 'f', 2)
                        .arg(bestPose.score, 0, 'f', 3)
                        .arg(static_cast<int>(result.poses.size())));
    }
    if (result.debug.sampledPoints.empty()) {
        return fail(QStringLiteral("sampled point debug missing"));
    }
    return true;
}

bool fullResContourRTableVoterBenchmark(QString* report)
{
    QString error;
    const bool ok = fullResContourRTableVoterSelfTest(&error);
    if (report) {
        *report = ok ? QStringLiteral("FullResContourRTableVoter benchmark smoke test passed") : error;
    }
    return ok;
}

} // namespace VisionTools::Matching::ShapeMatch

#include "VisionTools/Matching/EdgeIntersectionPoseEstimator.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"
#include "VisionTools/Matching/ShapeMatchImageUtils.h"

#include <QElapsedTimer>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <unordered_set>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr double eps = 1.0e-6;

bool finite(double v) { return std::isfinite(v); }

void setFailure(EdgeIntersectionPoseResult& result, const QString& message, const QElapsedTimer& timer)
{
    result.ok = false;
    result.message = message.toStdString();
    result.validation.addError(message);
    result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
}

cv::Rect inflateAndClip(const cv::Rect& rect, int padding, cv::Size size)
{
    return Geometry::clipRect(Geometry::inflateRect(rect, std::max(0, padding)), size);
}

std::vector<ShapePoint> sampledTemplatePoints(const TemplateModel& model, int maxPoints)
{
    std::vector<ShapePoint> points = model.points;
    if (maxPoints > 0 && static_cast<int>(points.size()) > maxPoints) {
        std::vector<ShapePoint> sampled;
        sampled.reserve(static_cast<size_t>(maxPoints));
        const double step = static_cast<double>(points.size()) / static_cast<double>(maxPoints);
        for (int i = 0; i < maxPoints; ++i) {
            const size_t idx = std::min(points.size() - 1, static_cast<size_t>(std::floor(i * step)));
            sampled.push_back(points[idx]);
        }
        return sampled;
    }
    return points;
}

struct KernelData
{
    cv::Mat weighted;
    cv::Mat unweighted;
    cv::Point anchor;
    double totalWeight = 0.0;
    std::vector<cv::Point> offsets;
};

KernelData buildKernel(const std::vector<ShapePoint>& points,
                       double angleDeg,
                       const Scale2D& level0ToLevel2,
                       bool useWeights)
{
    struct WeightedOffset { int x; int y; float w; };
    std::vector<WeightedOffset> offsets;
    offsets.reserve(points.size());
    int minX = std::numeric_limits<int>::max();
    int minY = std::numeric_limits<int>::max();
    int maxX = std::numeric_limits<int>::min();
    int maxY = std::numeric_limits<int>::min();
    double total = 0.0;
    for (const ShapePoint& p : points) {
        const cv::Point2f r0 = Geometry::rotateImagePointCCW(p.p, angleDeg);
        const int x = static_cast<int>(std::round(r0.x * level0ToLevel2.sx));
        const int y = static_cast<int>(std::round(r0.y * level0ToLevel2.sy));
        const float w = useWeights ? std::max(1.0e-6f, p.weight) : 1.0f;
        offsets.push_back({x, y, w});
        minX = std::min(minX, x);
        minY = std::min(minY, y);
        maxX = std::max(maxX, x);
        maxY = std::max(maxY, y);
        total += w;
    }
    KernelData data;
    if (offsets.empty() || total <= 0.0) {
        return data;
    }
    data.weighted = cv::Mat::zeros(maxY - minY + 1, maxX - minX + 1, CV_32F);
    data.unweighted = cv::Mat::zeros(data.weighted.size(), CV_32F);
    data.anchor = {-minX, -minY};
    data.offsets.reserve(offsets.size());
    for (const WeightedOffset& o : offsets) {
        const int kx = o.x - minX;
        const int ky = o.y - minY;
        data.weighted.at<float>(ky, kx) += o.w;
        data.unweighted.at<float>(ky, kx) += 1.0f;
        data.offsets.push_back({o.x, o.y});
    }
    data.totalWeight = total;
    return data;
}

std::vector<cv::Point> supportPixels(const cv::Mat& maskCrop, const cv::Rect& searchRect, const KernelData& kernel, const cv::Point& centerLocal)
{
    std::set<std::pair<int, int>> unique;
    for (const cv::Point& offset : kernel.offsets) {
        const int x = centerLocal.x + offset.x;
        const int y = centerLocal.y + offset.y;
        if (x >= 0 && y >= 0 && x < maskCrop.cols && y < maskCrop.rows && maskCrop.at<uchar>(y, x) != 0) {
            unique.insert({searchRect.x + x, searchRect.y + y});
        }
    }
    std::vector<cv::Point> out;
    out.reserve(unique.size());
    for (const auto& p : unique) {
        out.push_back({p.first, p.second});
    }
    return out;
}

double supportOverlapRatio(const std::vector<cv::Point>& a, const std::vector<cv::Point>& b)
{
    if (a.empty() || b.empty()) {
        return 0.0;
    }
    std::unordered_set<long long> setA;
    setA.reserve(a.size() * 2);
    for (const cv::Point& p : a) {
        setA.insert((static_cast<long long>(p.y) << 32) ^ static_cast<unsigned int>(p.x));
    }
    int overlap = 0;
    for (const cv::Point& p : b) {
        if (setA.count((static_cast<long long>(p.y) << 32) ^ static_cast<unsigned int>(p.x)) != 0) {
            ++overlap;
        }
    }
    return static_cast<double>(overlap) / static_cast<double>(std::min(a.size(), b.size()));
}

double defaultCenterThreshold(const TemplateModel& model, const Scale2D& scale)
{
    const double shortSide2 = rectangle2ShortSide(model.rectangle2) * std::min(scale.sx, scale.sy);
    return std::max(3.0, 0.35 * shortSide2);
}

bool duplicatePeak(const EdgeIntersectionPeak& a,
                   const EdgeIntersectionPeak& b,
                   const TemplateModel& model,
                   const Scale2D& scale,
                   const EdgeIntersectionPoseOptions& options,
                   QString* reason)
{
    const double centerThreshold = options.nmsCenterDistanceL2 > 0.0
        ? options.nmsCenterDistanceL2
        : defaultCenterThreshold(model, scale);
    const bool centerClose = Geometry::norm(a.centerL2 - b.centerL2) <= centerThreshold;
    const bool angleClose = options.nmsIgnoreAngle
        || symmetryAwareAngleDiffDeg(a.angleDeg, b.angleDeg, options.rotationalSymmetryOrder) <= options.nmsAngleThresholdDeg;
    if (options.useSupportOverlapNms && !a.supportPixelsL2.empty() && !b.supportPixelsL2.empty()) {
        const double overlap = supportOverlapRatio(a.supportPixelsL2, b.supportPixelsL2);
        if (overlap >= options.nmsSupportOverlapThreshold && (centerClose || angleClose)) {
            if (reason) *reason = QStringLiteral("duplicate by support overlap");
            return true;
        }
        return false;
    }
    if (centerClose && angleClose) {
        if (reason) *reason = QStringLiteral("duplicate by center-angle");
        return true;
    }
    return false;
}

Pose2D pose0FromPeak(const EdgeIntersectionPeak& peak, const PyramidInfo& geometry)
{
    const cv::Point2f center0 = Geometry::mapPoint(peak.centerL2, geometry.level2ToLevel0);
    Pose2D pose;
    pose.x = center0.x;
    pose.y = center0.y;
    pose.angleDeg = Geometry::normalizeAngleDeg(peak.angleDeg);
    pose.score = peak.intersectionRatio;
    pose.valid = true;
    return pose;
}

} // namespace

void EdgeIntersectionPoseOptions::normalize()
{
    minIntersectionRatio = std::clamp(minIntersectionRatio, 0.0, 1.0);
    if (!finite(angleStartDeg)) angleStartDeg = 0.0;
    if (!finite(angleEndDeg) || angleEndDeg <= angleStartDeg) angleEndDeg = angleStartDeg + 360.0;
    angleStepDeg = std::max(1.0e-6, angleStepDeg);
    positionStep = std::max(1, positionStep);
    maxTemplatePoints = std::max(0, maxTemplatePoints);
    edgeToleranceRadius = std::max(0, edgeToleranceRadius);
    searchPaddingL2 = std::max(0, searchPaddingL2);
    minOverlapPointCount = std::max(0, minOverlapPointCount);
    maxPosesPerComponent = std::max(0, maxPosesPerComponent);
    topPeaksPerAngle = std::max(1, topPeaksPerAngle);
    maxPeakCandidatesPerComponent = std::max(1, maxPeakCandidatesPerComponent);
    localMaxWindowSize = std::max(3, localMaxWindowSize);
    if (localMaxWindowSize % 2 == 0) ++localMaxWindowSize;
    nmsCenterDistanceL2 = std::max(0.0, nmsCenterDistanceL2);
    nmsAngleThresholdDeg = std::max(0.0, nmsAngleThresholdDeg);
    rotationalSymmetryOrder = std::max(1, rotationalSymmetryOrder);
    nmsSupportOverlapThreshold = std::clamp(nmsSupportOverlapThreshold, 0.0, 1.0);
    nmsObbIoUThreshold = std::clamp(nmsObbIoUThreshold, 0.0, 1.0);
}

bool EdgeIntersectionPoseOptions::isValid() const
{
    return minIntersectionRatio >= 0.0 && minIntersectionRatio <= 1.0
        && finite(angleStartDeg) && finite(angleEndDeg) && angleEndDeg > angleStartDeg
        && angleStepDeg > 0.0 && positionStep >= 1 && maxTemplatePoints >= 0
        && edgeToleranceRadius >= 0 && searchPaddingL2 >= 0 && minOverlapPointCount >= 0
        && maxPosesPerComponent >= 0 && topPeaksPerAngle >= 1 && maxPeakCandidatesPerComponent >= 1
        && localMaxWindowSize >= 3 && localMaxWindowSize % 2 == 1
        && nmsCenterDistanceL2 >= 0.0 && nmsAngleThresholdDeg >= 0.0 && rotationalSymmetryOrder >= 1
        && nmsSupportOverlapThreshold >= 0.0 && nmsSupportOverlapThreshold <= 1.0
        && nmsObbIoUThreshold >= 0.0 && nmsObbIoUThreshold <= 1.0;
}

double symmetryAwareAngleDiffDeg(double a, double b, int symmetryOrder)
{
    const int order = std::max(1, symmetryOrder);
    const double period = 360.0 / static_cast<double>(order);
    double diff = std::abs(Geometry::angleDiffDeg(a, b));
    diff = std::fmod(diff, period);
    return std::min(diff, period - diff);
}

EdgeIntersectionPoseEstimator::EdgeIntersectionPoseEstimator()
    : params_(ShapeMatchParams::defaultParams())
{
}

EdgeIntersectionPoseEstimator::EdgeIntersectionPoseEstimator(const ShapeMatchParams& params)
    : params_(params)
{
}

void EdgeIntersectionPoseEstimator::setParams(const ShapeMatchParams& params) { params_ = params; }
const ShapeMatchParams& EdgeIntersectionPoseEstimator::params() const { return params_; }

EdgeIntersectionPoseResult EdgeIntersectionPoseEstimator::estimate(
    const TemplateModel& templateModel,
    const CandidateGenerationResult& generationResult,
    const std::vector<Candidate>& candidates,
    const PyramidInfo& geometry,
    const EdgeIntersectionPoseOptions& inputOptions) const
{
    QElapsedTimer timer;
    timer.start();
    EdgeIntersectionPoseResult result;
    EdgeIntersectionPoseOptions options = inputOptions;
    options.normalize();
    if (!options.enabled) {
        result.ok = true;
        result.message = "disabled";
        result.candidatesWithIntersectionPose = candidates;
        return result;
    }
    if (!options.isValid()) {
        setFailure(result, QStringLiteral("invalid edge intersection pose options"), timer);
        return result;
    }
    if (!templateModel.isValid() || !templateModel.rectangle2.isValid()) {
        setFailure(result, QStringLiteral("invalid template model for edge intersection pose"), timer);
        return result;
    }
    if (generationResult.labels2.empty() || generationResult.labels2.type() != CV_32SC1) {
        setFailure(result, QStringLiteral("missing connected component labels for edge intersection pose estimation"), timer);
        return result;
    }
    if (!geometry.isValid()) {
        setFailure(result, QStringLiteral("invalid pyramid geometry for edge intersection pose"), timer);
        return result;
    }

    const int maxPoints = options.maxTemplatePoints > 0 ? options.maxTemplatePoints : params_.response.maxTemplatePointsForResponse;
    const std::vector<ShapePoint> templatePoints = sampledTemplatePoints(templateModel, std::max(1, maxPoints));
    if (templatePoints.empty()) {
        setFailure(result, QStringLiteral("invalid template points for edge intersection pose"), timer);
        return result;
    }

    for (const Candidate& candidate : candidates) {
        EdgeIntersectionCandidateData data;
        data.candidateId = candidate.id;
        data.labelId = candidate.labelId;
        if (candidate.labelId <= 0) {
            data.message = "missing label id";
            result.data.push_back(data);
            if (options.rejectIfBelowThreshold) {
                Candidate rejected = candidate;
                rejected.rejected = true;
                rejected.rejectReason = QStringLiteral("missing label id");
                result.rejectedCandidates.push_back(rejected);
            }
            continue;
        }

        const cv::Rect searchRect = inflateAndClip(candidate.rectL2, options.searchPaddingL2, generationResult.labels2.size());
        if (searchRect.empty()) {
            data.message = "no valid component mask";
            result.data.push_back(data);
            continue;
        }
        cv::Mat componentMask(searchRect.size(), CV_8UC1, cv::Scalar(0));
        for (int y = 0; y < searchRect.height; ++y) {
            const int* src = generationResult.labels2.ptr<int>(searchRect.y + y);
            uchar* dst = componentMask.ptr<uchar>(y);
            for (int x = 0; x < searchRect.width; ++x) {
                dst[x] = src[searchRect.x + x] == candidate.labelId ? 255 : 0;
            }
        }
        if (cv::countNonZero(componentMask) <= 0) {
            data.message = "no valid component mask";
            result.data.push_back(data);
            continue;
        }
        if (options.edgeToleranceRadius > 0) {
            const int k = 2 * options.edgeToleranceRadius + 1;
            cv::dilate(componentMask, componentMask, cv::getStructuringElement(cv::MORPH_ELLIPSE, {k, k}));
        }
        cv::Mat componentFloat;
        componentMask.convertTo(componentFloat, CV_32F, 1.0 / 255.0);

        for (double angle = options.angleStartDeg; angle < options.angleEndDeg - eps; angle += options.angleStepDeg) {
            const KernelData kernel = buildKernel(templatePoints, angle, geometry.level0ToLevel2, options.useTemplatePointWeights);
            if (kernel.weighted.empty() || kernel.totalWeight <= 0.0) {
                continue;
            }
            cv::Mat overlapMap;
            cv::Mat countMap;
            try {
                cv::filter2D(componentFloat, overlapMap, CV_32F, kernel.weighted, kernel.anchor, 0.0, cv::BORDER_CONSTANT);
                cv::filter2D(componentFloat, countMap, CV_32F, kernel.unweighted, kernel.anchor, 0.0, cv::BORDER_CONSTANT);
            } catch (const cv::Exception& e) {
                data.message = std::string("filter2D failed: ") + e.what();
                continue;
            }
            cv::Mat intersectionMap = overlapMap / kernel.totalWeight;
            if (options.keepBestIntersectionMap
                && (data.bestIntersectionMap.empty()
                    || cv::norm(intersectionMap, cv::NORM_INF) > cv::norm(data.bestIntersectionMap, cv::NORM_INF))) {
                data.bestIntersectionMap = intersectionMap.clone();
            }

            cv::Mat localMax;
            cv::dilate(intersectionMap, localMax,
                       cv::getStructuringElement(cv::MORPH_RECT, {options.localMaxWindowSize, options.localMaxWindowSize}));
            std::vector<EdgeIntersectionPeak> anglePeaks;
            for (int y = 0; y < intersectionMap.rows; y += options.positionStep) {
                const float* scoreRow = intersectionMap.ptr<float>(y);
                const float* maxRow = localMax.ptr<float>(y);
                const float* countRow = countMap.ptr<float>(y);
                for (int x = 0; x < intersectionMap.cols; x += options.positionStep) {
                    const double score = scoreRow[x];
                    const int count = static_cast<int>(std::round(countRow[x]));
                    if (score + eps < options.minIntersectionRatio || count < options.minOverlapPointCount
                        || std::abs(score - maxRow[x]) > eps) {
                        continue;
                    }
                    EdgeIntersectionPeak peak;
                    peak.sourceCandidateId = candidate.id;
                    peak.labelId = candidate.labelId;
                    peak.centerInSearchCrop = {static_cast<float>(x), static_cast<float>(y)};
                    peak.centerL2 = {static_cast<float>(searchRect.x + x), static_cast<float>(searchRect.y + y)};
                    peak.angleDeg = Geometry::normalizeAngleDeg(angle);
                    peak.intersectionRatio = std::clamp(score, 0.0, 1.0);
                    peak.overlapWeight = overlapMap.at<float>(y, x);
                    peak.totalTemplateWeight = kernel.totalWeight;
                    peak.overlapPointCount = count;
                    peak.searchRectL2 = searchRect;
                    peak.supportPixelsL2 = supportPixels(componentMask, searchRect, kernel, {x, y});
                    peak.valid = true;
                    anglePeaks.push_back(std::move(peak));
                }
            }
            std::stable_sort(anglePeaks.begin(), anglePeaks.end(), [](const EdgeIntersectionPeak& a, const EdgeIntersectionPeak& b) {
                if (a.intersectionRatio != b.intersectionRatio) return a.intersectionRatio > b.intersectionRatio;
                if (a.overlapPointCount != b.overlapPointCount) return a.overlapPointCount > b.overlapPointCount;
                if (a.centerL2.x != b.centerL2.x) return a.centerL2.x < b.centerL2.x;
                return a.centerL2.y < b.centerL2.y;
            });
            if (static_cast<int>(anglePeaks.size()) > options.topPeaksPerAngle) {
                anglePeaks.resize(static_cast<size_t>(options.topPeaksPerAngle));
            }
            data.peakCandidates.insert(data.peakCandidates.end(), anglePeaks.begin(), anglePeaks.end());
        }

        std::stable_sort(data.peakCandidates.begin(), data.peakCandidates.end(), [](const EdgeIntersectionPeak& a, const EdgeIntersectionPeak& b) {
            if (a.intersectionRatio != b.intersectionRatio) return a.intersectionRatio > b.intersectionRatio;
            if (a.overlapPointCount != b.overlapPointCount) return a.overlapPointCount > b.overlapPointCount;
            if (a.angleDeg != b.angleDeg) return a.angleDeg < b.angleDeg;
            if (a.centerL2.x != b.centerL2.x) return a.centerL2.x < b.centerL2.x;
            return a.centerL2.y < b.centerL2.y;
        });
        if (static_cast<int>(data.peakCandidates.size()) > options.maxPeakCandidatesPerComponent) {
            data.peakCandidates.resize(static_cast<size_t>(options.maxPeakCandidatesPerComponent));
        }

        for (EdgeIntersectionPeak peak : data.peakCandidates) {
            bool duplicate = false;
            for (const EdgeIntersectionPeak& accepted : data.acceptedPeaks) {
                QString reason;
                if (duplicatePeak(peak, accepted, templateModel, geometry.level0ToLevel2, options, &reason)) {
                    peak.suppressReason = reason;
                    data.suppressedPeaks.push_back(std::move(peak));
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) {
                continue;
            }
            data.acceptedPeaks.push_back(peak);
            if (options.maxPosesPerComponent > 0 && static_cast<int>(data.acceptedPeaks.size()) >= options.maxPosesPerComponent) {
                break;
            }
        }

        for (size_t i = 0; i < data.acceptedPeaks.size(); ++i) {
            const EdgeIntersectionPeak& peak = data.acceptedPeaks[i];
            EdgeIntersectionPose pose;
            pose.valid = true;
            pose.sourceCandidateId = candidate.id;
            pose.labelId = candidate.labelId;
            pose.centerL2 = peak.centerL2;
            pose.pose0 = pose0FromPeak(peak, geometry);
            pose.angleDeg = peak.angleDeg;
            pose.intersectionRatio = peak.intersectionRatio;
            pose.overlapWeight = peak.overlapWeight;
            pose.totalTemplateWeight = peak.totalTemplateWeight;
            pose.overlapPointCount = peak.overlapPointCount;
            pose.searchRectL2 = peak.searchRectL2;
            if (options.keepAcceptedSupportPixels) {
                pose.supportPixelsL2 = peak.supportPixelsL2;
            }
            data.poses.push_back(pose);

            Candidate clone = candidate;
            clone.id = candidate.id * 1000 + static_cast<int>(i);
            clone.sourceCandidateId = candidate.id;
            clone.labelId = candidate.labelId;
            clone.edgeIntersectionCenterL2 = peak.centerL2;
            clone.edgeIntersectionAngleDeg = Geometry::normalizeAngleDeg(peak.angleDeg);
            clone.edgeIntersectionRatio = peak.intersectionRatio;
            clone.edgeIntersectionOverlapWeight = peak.overlapWeight;
            clone.edgeIntersectionOverlapPointCount = peak.overlapPointCount;
            clone.hasEdgeIntersectionPose = true;
            clone.needsIntersectionPose = false;
            clone.edgeIntersectionPose0 = pose.pose0;
            if (options.writeToInitPose0) {
                clone.initPose0 = pose.pose0;
            }
            clone.centerL2 = peak.centerL2;
            clone.center0 = {static_cast<float>(pose.pose0.x), static_cast<float>(pose.pose0.y)};
            clone.coarseScore = std::clamp(clone.coarseScore * peak.intersectionRatio, 0.0, 1.0);
            clone.finalScore = clone.coarseScore;
            result.candidatesWithIntersectionPose.push_back(std::move(clone));
        }
        data.ok = !data.poses.empty();
        data.message = data.ok ? "ok" : "edge intersection ratio below threshold";
        if (!data.ok && options.rejectIfBelowThreshold) {
            Candidate rejected = candidate;
            rejected.rejected = true;
            rejected.rejectReason = QStringLiteral("edge intersection ratio below threshold");
            result.rejectedCandidates.push_back(rejected);
        } else if (!data.ok) {
            result.candidatesWithIntersectionPose.push_back(candidate);
        }
        result.data.push_back(std::move(data));
    }

    result.ok = true;
    result.message = "ok";
    result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
    return result;
}

namespace {

bool fail(QString* errorMessage, const QString& message)
{
    if (errorMessage) {
        *errorMessage = message;
    }
    return false;
}

TemplateModel makeIntersectionTemplate()
{
    TemplateModel model;
    model.name = QStringLiteral("intersection-template");
    model.version = QStringLiteral("test");
    model.imageSize = {40, 30};
    model.bbox0 = {10, 10, 20, 10};
    model.center0 = {20.0f, 15.0f};
    model.foregroundArea0 = 200.0;
    model.updateGeometryFromBBoxAndForegroundArea();
    model.rectangle2 = makeRectangle2FromAxisAlignedRect(model.bbox0);
    for (int x = -10; x <= 10; ++x) {
        ShapePoint top;
        top.p = {static_cast<float>(x), -5.0f};
        top.n = {0.0f, -1.0f};
        top.t = {1.0f, 0.0f};
        top.weight = 1.0f;
        model.points.push_back(top);
        ShapePoint bottom = top;
        bottom.p.y = 5.0f;
        bottom.n = {0.0f, 1.0f};
        model.points.push_back(bottom);
    }
    for (int y = -4; y <= 4; ++y) {
        ShapePoint left;
        left.p = {-10.0f, static_cast<float>(y)};
        left.n = {-1.0f, 0.0f};
        left.t = {0.0f, 1.0f};
        left.weight = 1.0f;
        model.points.push_back(left);
        ShapePoint right = left;
        right.p.x = 10.0f;
        right.n = {1.0f, 0.0f};
        model.points.push_back(right);
    }
    model.valid = true;
    return model;
}

void drawTemplateSupport(cv::Mat& labels, const TemplateModel& model, const cv::Point& center, int label)
{
    for (const ShapePoint& p : model.points) {
        const int x = center.x + static_cast<int>(std::round(p.p.x));
        const int y = center.y + static_cast<int>(std::round(p.p.y));
        if (x >= 0 && y >= 0 && x < labels.cols && y < labels.rows) {
            labels.at<int>(y, x) = label;
        }
    }
}

bool testSingleAndMultiTarget(QString* errorMessage)
{
    const TemplateModel model = makeIntersectionTemplate();
    CandidateGenerationResult generation;
    generation.ok = true;
    generation.labels2 = cv::Mat(80, 120, CV_32SC1, cv::Scalar(0));
    drawTemplateSupport(generation.labels2, model, {35, 40}, 1);
    drawTemplateSupport(generation.labels2, model, {80, 40}, 1);
    for (int x = 46; x < 69; ++x) {
        generation.labels2.at<int>(40, x) = 1;
    }

    Candidate component;
    component.id = 2;
    component.labelId = 1;
    component.sourceCandidateId = 2;
    component.rectL2 = {24, 34, 67, 13};
    component.rect0 = component.rectL2;
    component.centerL2 = {57.5f, 40.0f};
    component.center0 = component.centerL2;
    component.rectangle2L2 = makeRectangle2FromAxisAlignedRect(component.rectL2);
    component.rectangle2_0 = component.rectangle2L2;
    component.bboxArea0 = component.rect0.area();
    component.aspectRatio = static_cast<double>(component.rect0.width) / component.rect0.height;

    EdgeIntersectionPoseOptions options;
    options.angleStepDeg = 90.0;
    options.minIntersectionRatio = 0.5;
    options.minOverlapPointCount = 20;
    options.maxPosesPerComponent = 2;
    options.topPeaksPerAngle = 10;
    options.maxPeakCandidatesPerComponent = 50;
    options.edgeToleranceRadius = 0;
    options.searchPaddingL2 = 2;
    options.nmsCenterDistanceL2 = 8.0;
    options.useSupportOverlapNms = true;

    const PyramidInfo geometry = PyramidInfo::fromSizes({120, 80}, {120, 80}, {120, 80});
    const EdgeIntersectionPoseResult result =
        EdgeIntersectionPoseEstimator(ShapeMatchParams::defaultParams()).estimate(model, generation, {component}, geometry, options);
    if (!result.ok || result.candidatesWithIntersectionPose.size() != 2 || result.data.empty()) {
        return fail(errorMessage, QStringLiteral("edge intersection multi-target estimation failed"));
    }
    if (result.data.front().peakCandidates.size() < 2 || result.data.front().acceptedPeaks.size() != 2) {
        return fail(errorMessage, QStringLiteral("edge intersection should keep multiple local peaks"));
    }
    const Candidate& a = result.candidatesWithIntersectionPose[0];
    const Candidate& b = result.candidatesWithIntersectionPose[1];
    if (!a.hasEdgeIntersectionPose || !b.hasEdgeIntersectionPose
        || a.sourceCandidateId != component.id || b.sourceCandidateId != component.id
        || a.labelId != component.labelId || b.labelId != component.labelId
        || a.id == b.id) {
        return fail(errorMessage, QStringLiteral("edge intersection candidate clone metadata is invalid"));
    }
    if (a.edgeIntersectionRatio < 0.5 || b.edgeIntersectionRatio < 0.5) {
        return fail(errorMessage, QStringLiteral("edge intersection ratio should pass threshold"));
    }
    return true;
}

} // namespace

bool edgeIntersectionPoseEstimatorSelfTest(QString* errorMessage)
{
    if (!testSingleAndMultiTarget(errorMessage)) {
        return false;
    }
    if (errorMessage) {
        errorMessage->clear();
    }
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

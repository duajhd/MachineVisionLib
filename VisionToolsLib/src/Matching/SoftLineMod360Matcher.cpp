#include "VisionTools/Matching/SoftLineMod360Matcher.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QElapsedTimer>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr double kEps = 1.0e-9;
constexpr uchar kInvalidOrientation = 255;

double clamp01(double value)
{
    return std::isfinite(value) ? std::clamp(value, 0.0, 1.0) : 0.0;
}

double circularAngleDiffDeg(double a, double b)
{
    return std::abs(Geometry::angleDiffDeg(a, b));
}

double orientationRangeDeg(const SoftLineMod360Options& options)
{
    return options.orientationMode == SoftLineMod360Options::OrientationMode::Directed ? 360.0 : 180.0;
}

double orientationDegFromNormal(const cv::Point2f& normal, const SoftLineMod360Options& options)
{
    if (!std::isfinite(normal.x) || !std::isfinite(normal.y) || Geometry::norm(normal) <= 1.0e-6) {
        return -1.0;
    }
    const cv::Point2f n = Geometry::normalized(normal);
    double angle = Geometry::normalizeAngleDeg(Geometry::radToDeg(std::atan2(-n.y, n.x)));
    if (orientationRangeDeg(options) == 180.0 && angle >= 180.0) {
        angle -= 180.0;
    }
    return angle;
}

int orientationBinFromDeg(double angleDeg, const SoftLineMod360Options& options)
{
    if (!std::isfinite(angleDeg) || options.orientationBinCount <= 0) {
        return -1;
    }
    const double range = orientationRangeDeg(options);
    double angle = Geometry::normalizeAngleDeg(angleDeg);
    if (range == 180.0 && angle >= 180.0) {
        angle -= 180.0;
    }
    const double binSize = range / options.orientationBinCount;
    return std::clamp(static_cast<int>(std::floor(angle / binSize)), 0, options.orientationBinCount - 1);
}

int orientationBinFromNormal(const cv::Point2f& normal, const SoftLineMod360Options& options)
{
    return orientationBinFromDeg(orientationDegFromNormal(normal, options), options);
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

double softResponseForBin(int expectedBin, double observedAngleDeg, int observedBin, const SoftLineMod360Options& options)
{
    if (expectedBin < 0 || observedBin < 0 || expectedBin >= options.orientationBinCount || observedBin >= options.orientationBinCount) {
        return 0.0;
    }
    const int rawDistance = std::abs(expectedBin - observedBin);
    const int binDistance = std::min(rawDistance, options.orientationBinCount - rawDistance);
    if (binDistance > options.orientationBinTolerance) {
        return 0.0;
    }
    if (!options.enableSoftBinResponse) {
        return binDistance == 0 ? 1.0 : 0.0;
    }
    if (options.useCosineBinSimilarity) {
        const double range = orientationRangeDeg(options);
        const double binSize = range / options.orientationBinCount;
        const double expectedCenter = Geometry::normalizeAngleDeg(expectedBin * binSize + binSize * 0.5);
        const double diff = range == 180.0
            ? std::min(std::abs(expectedCenter - observedAngleDeg), range - std::abs(expectedCenter - observedAngleDeg))
            : circularAngleDiffDeg(expectedCenter, observedAngleDeg);
        const double limit = (static_cast<double>(options.orientationBinTolerance) + 0.5) * binSize;
        if (diff > limit) {
            return 0.0;
        }
        const double sigma = std::max(1.0e-6, options.orientationSigmaDeg);
        return clamp01(std::exp(-(diff * diff) / (2.0 * sigma * sigma)));
    }
    if (binDistance == 0) return clamp01(options.sameBinResponse);
    if (binDistance == 1) return clamp01(options.neighborBinResponse);
    if (binDistance == 2) return clamp01(options.secondNeighborBinResponse);
    return 0.0;
}

struct FeatureRecord
{
    SoftLineModFeature0 feature;
    double priority = 0.0;
    bool coverage = false;
};

std::vector<int> selectedFeatureOrder(const TemplateModel& model, std::vector<FeatureRecord>& records, const SoftLineMod360Options& options)
{
    std::set<int> selected;
    auto selectIndex = [&](int index, bool coverage) {
        if (index < 0 || index >= static_cast<int>(records.size())) {
            return;
        }
        selected.insert(index);
        records[static_cast<size_t>(index)].coverage = records[static_cast<size_t>(index)].coverage || coverage;
    };

    if (options.enforceContourCoverage) {
        std::map<int, std::vector<int>> byContour;
        for (int i = 0; i < static_cast<int>(records.size()); ++i) {
            byContour[records[static_cast<size_t>(i)].feature.contourId].push_back(i);
        }
        for (auto& item : byContour) {
            std::vector<int>& indices = item.second;
            std::sort(indices.begin(), indices.end(), [&](int a, int b) {
                const auto& fa = records[static_cast<size_t>(a)].feature;
                const auto& fb = records[static_cast<size_t>(b)].feature;
                if (fa.contourIndex != fb.contourIndex) return fa.contourIndex < fb.contourIndex;
                return fa.sourcePointIndex < fb.sourcePointIndex;
            });
            const int take = std::min(options.minFeaturesPerContour, static_cast<int>(indices.size()));
            for (int i = 0; i < take; ++i) {
                const int pos = static_cast<int>(std::floor(static_cast<double>(i) * indices.size() / std::max(1, take)));
                selectIndex(indices[static_cast<size_t>(std::min(pos, static_cast<int>(indices.size()) - 1))], true);
            }
            const int bucketCount = std::max(1, options.arcBucketsPerContour);
            const float maxArc = indices.empty() ? 1.0f : std::max(1.0f, model.points[static_cast<size_t>(records[static_cast<size_t>(indices.back())].feature.sourcePointIndex)].arcLength);
            for (int bucket = 0; bucket < bucketCount; ++bucket) {
                int best = -1;
                double bestPriority = -1.0;
                for (int index : indices) {
                    const ShapePoint& point = model.points[static_cast<size_t>(records[static_cast<size_t>(index)].feature.sourcePointIndex)];
                    const int b = std::clamp(static_cast<int>(std::floor(point.arcLength / maxArc * bucketCount)), 0, bucketCount - 1);
                    if (b == bucket && records[static_cast<size_t>(index)].priority > bestPriority) {
                        best = index;
                        bestPriority = records[static_cast<size_t>(index)].priority;
                    }
                }
                selectIndex(best, true);
            }
        }
    }

    std::vector<int> order(records.size());
    for (int i = 0; i < static_cast<int>(order.size()); ++i) order[static_cast<size_t>(i)] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const FeatureRecord& ra = records[static_cast<size_t>(a)];
        const FeatureRecord& rb = records[static_cast<size_t>(b)];
        if (ra.coverage != rb.coverage) return ra.coverage > rb.coverage;
        if (std::abs(ra.priority - rb.priority) > 1.0e-9) return ra.priority > rb.priority;
        return ra.feature.sourcePointIndex < rb.feature.sourcePointIndex;
    });
    for (int index : order) {
        if (static_cast<int>(selected.size()) >= options.maxTemplateFeatures) {
            break;
        }
        selectIndex(index, false);
    }

    std::vector<int> out(selected.begin(), selected.end());
    std::sort(out.begin(), out.end(), [&](int a, int b) {
        const FeatureRecord& ra = records[static_cast<size_t>(a)];
        const FeatureRecord& rb = records[static_cast<size_t>(b)];
        if (ra.coverage != rb.coverage) return ra.coverage > rb.coverage;
        if (std::abs(ra.priority - rb.priority) > 1.0e-9) return ra.priority > rb.priority;
        return ra.feature.sourcePointIndex < rb.feature.sourcePointIndex;
    });
    if (static_cast<int>(out.size()) > options.maxTemplateFeatures) {
        out.resize(static_cast<size_t>(options.maxTemplateFeatures));
    }
    std::sort(out.begin(), out.end(), [&](int a, int b) {
        const auto& fa = records[static_cast<size_t>(a)].feature;
        const auto& fb = records[static_cast<size_t>(b)].feature;
        if (fa.contourId != fb.contourId) return fa.contourId < fb.contourId;
        if (fa.contourIndex != fb.contourIndex) return fa.contourIndex < fb.contourIndex;
        return fa.sourcePointIndex < fb.sourcePointIndex;
    });
    return out;
}

SoftLineModAngleTemplate0 buildAngleTemplate0(const TemplateModel& model, double angleDeg, const SoftLineMod360Options& options)
{
    std::vector<FeatureRecord> records;
    records.reserve(model.points.size());
    for (int i = 0; i < static_cast<int>(model.points.size()); ++i) {
        const ShapePoint& point = model.points[static_cast<size_t>(i)];
        if (!point.isValid() || point.weight <= 0.0f) {
            continue;
        }
        SoftLineModFeature0 feature;
        feature.p0 = Geometry::rotateImagePointCCW(point.p, angleDeg);
        feature.normal = Geometry::normalized(Geometry::rotateImagePointCCW(point.n, angleDeg));
        feature.tangent = Geometry::normalized(Geometry::rotateImagePointCCW(point.t, angleDeg));
        feature.preciseOrientationDeg = orientationDegFromNormal(feature.normal, options);
        feature.orientationBin = orientationBinFromDeg(feature.preciseOrientationDeg, options);
        if (feature.orientationBin < 0) {
            continue;
        }
        const double info = options.useInformationScore ? clamp01(point.informationScore) : clamp01(point.reliability);
        const double weightScale = options.minFeatureWeight + info * (options.maxFeatureWeight - options.minFeatureWeight);
        feature.weight = static_cast<float>(options.useFeatureWeights ? std::max(kEps, point.weight * weightScale) : 1.0);
        feature.informationScore = static_cast<float>(info);
        feature.gradMag = point.gradMag;
        feature.contrast = point.contrast;
        feature.curvature = point.curvature;
        feature.cornerness = point.cornerness;
        feature.polarity = point.polarity;
        feature.hasPolarity = point.polarity != 0;
        feature.contourId = point.contourId;
        feature.contourIndex = point.contourIndex;
        feature.sourcePointIndex = i;
        feature.valid = true;

        const double priority = 0.50 * info
            + 0.20 * clamp01(std::abs(point.curvature) / 0.25)
            + 0.15 * clamp01(point.cornerness)
            + 0.10 * clamp01(point.gradMag / 255.0)
            + 0.05 * clamp01(std::abs(point.contrast) / 255.0);
        records.push_back({feature, priority, false});
    }

    SoftLineModAngleTemplate0 tmpl;
    tmpl.angleDeg = angleDeg;
    for (int index : selectedFeatureOrder(model, records, options)) {
        tmpl.features.push_back(records[static_cast<size_t>(index)].feature);
    }
    if (!tmpl.features.empty()) {
        float minX = tmpl.features.front().p0.x;
        float maxX = tmpl.features.front().p0.x;
        float minY = tmpl.features.front().p0.y;
        float maxY = tmpl.features.front().p0.y;
        for (const SoftLineModFeature0& feature : tmpl.features) {
            tmpl.totalWeight += feature.weight;
            minX = std::min(minX, feature.p0.x);
            maxX = std::max(maxX, feature.p0.x);
            minY = std::min(minY, feature.p0.y);
            maxY = std::max(maxY, feature.p0.y);
        }
        tmpl.bbox0 = {minX, minY, std::max(0.0f, maxX - minX), std::max(0.0f, maxY - minY)};
        tmpl.valid = tmpl.totalWeight > 0.0;
    }
    return tmpl;
}

struct MergeKey
{
    int dx = 0;
    int dy = 0;
    int bin = 0;
    bool operator==(const MergeKey& other) const { return dx == other.dx && dy == other.dy && bin == other.bin; }
};

struct MergeKeyHash
{
    size_t operator()(const MergeKey& key) const
    {
        return (static_cast<size_t>(key.dx) * 73856093u)
            ^ (static_cast<size_t>(key.dy) * 19349663u)
            ^ (static_cast<size_t>(key.bin) * 83492791u);
    }
};

std::vector<SoftLineModAngleTemplateL2> buildTemplatesL2(const SoftLineMod360TemplateCache& cache, const Scale2D& level0ToLevel2)
{
    std::vector<SoftLineModAngleTemplateL2> out;
    out.reserve(cache.angles.size());
    for (const SoftLineModAngleTemplate0& source : cache.angles) {
        SoftLineModAngleTemplateL2 tmpl;
        tmpl.angleDeg = source.angleDeg;
        std::unordered_map<MergeKey, SoftLineModFeatureL2, MergeKeyHash> merged;
        for (const SoftLineModFeature0& feature0 : source.features) {
            if (!feature0.valid || feature0.orientationBin < 0) {
                continue;
            }
            const int dx = cvRound(feature0.p0.x * level0ToLevel2.sx);
            const int dy = cvRound(feature0.p0.y * level0ToLevel2.sy);
            MergeKey key{dx, dy, feature0.orientationBin};
            auto it = merged.find(key);
            if (it == merged.end() || feature0.informationScore > it->second.informationScore) {
                SoftLineModFeatureL2 feature;
                feature.dx = dx;
                feature.dy = dy;
                feature.orientationBin = feature0.orientationBin;
                feature.preciseOrientationDeg = feature0.preciseOrientationDeg;
                feature.normal = feature0.normal;
                feature.tangent = feature0.tangent;
                feature.weight = feature0.weight;
                feature.informationScore = feature0.informationScore;
                feature.polarity = feature0.polarity;
                feature.hasPolarity = feature0.hasPolarity;
                feature.sourcePointIndex = feature0.sourcePointIndex;
                feature.contourId = feature0.contourId;
                feature.valid = true;
                merged[key] = feature;
            } else {
                it->second.weight += feature0.weight * 0.25f;
            }
        }
        for (const auto& item : merged) {
            tmpl.features.push_back(item.second);
        }
        std::sort(tmpl.features.begin(), tmpl.features.end(), [](const auto& a, const auto& b) {
            if (a.dy != b.dy) return a.dy < b.dy;
            if (a.dx != b.dx) return a.dx < b.dx;
            return a.orientationBin < b.orientationBin;
        });
        if (!tmpl.features.empty()) {
            int minX = tmpl.features.front().dx;
            int maxX = tmpl.features.front().dx;
            int minY = tmpl.features.front().dy;
            int maxY = tmpl.features.front().dy;
            for (const SoftLineModFeatureL2& feature : tmpl.features) {
                tmpl.totalWeight += feature.weight;
                minX = std::min(minX, feature.dx);
                maxX = std::max(maxX, feature.dx);
                minY = std::min(minY, feature.dy);
                maxY = std::max(maxY, feature.dy);
            }
            tmpl.bboxL2 = {minX, minY, maxX - minX + 1, maxY - minY + 1};
            tmpl.valid = tmpl.totalWeight > 0.0;
        }
        out.push_back(std::move(tmpl));
    }
    return out;
}

void summarizeTemplateFeatures(const std::vector<SoftLineModAngleTemplateL2>& templates,
                               int* minFeatures,
                               int* maxFeatures,
                               double* avgFeatures)
{
    if (minFeatures) *minFeatures = 0;
    if (maxFeatures) *maxFeatures = 0;
    if (avgFeatures) *avgFeatures = 0.0;
    if (templates.empty()) return;
    int minValue = std::numeric_limits<int>::max();
    int maxValue = 0;
    qint64 total = 0;
    for (const auto& tmpl : templates) {
        const int count = static_cast<int>(tmpl.features.size());
        minValue = std::min(minValue, count);
        maxValue = std::max(maxValue, count);
        total += count;
    }
    if (minFeatures) *minFeatures = minValue == std::numeric_limits<int>::max() ? 0 : minValue;
    if (maxFeatures) *maxFeatures = maxValue;
    if (avgFeatures) *avgFeatures = static_cast<double>(total) / templates.size();
}

cv::Rect searchRoiForCandidate(const Candidate& candidate,
                               const std::vector<SoftLineModAngleTemplateL2>& templates,
                               cv::Size imageSize,
                               const SoftLineMod360Options& options)
{
    cv::Rect roi = cv::boundingRect(rectangle2Corners(candidate.rectangle2L2));
    roi = Geometry::inflateRect(roi, options.searchPaddingL2);
    if (options.ensureTemplateFitsSearchRoi) {
        int maxW = 0;
        int maxH = 0;
        for (const auto& tmpl : templates) {
            maxW = std::max(maxW, tmpl.bboxL2.width);
            maxH = std::max(maxH, tmpl.bboxL2.height);
        }
        if (maxW > roi.width || maxH > roi.height) {
            const cv::Point2f c = candidate.rectangle2L2.center;
            roi = Geometry::rectFromCenterSize(c, cv::Size2f(static_cast<float>(std::max(roi.width, maxW + options.searchPaddingL2 * 2)),
                                                             static_cast<float>(std::max(roi.height, maxH + options.searchPaddingL2 * 2))));
        }
    }
    return Geometry::clipRect(roi, imageSize);
}

double evaluateAt(const SoftOrientationDataL2& data,
                  const SoftLineModAngleTemplateL2& tmpl,
                  cv::Point2f center,
                  qint64* pointEvaluations = nullptr)
{
    if (!data.valid || !tmpl.valid || tmpl.totalWeight <= 0.0) {
        return 0.0;
    }
    const int cx = cvRound(center.x);
    const int cy = cvRound(center.y);
    double numerator = 0.0;
    for (const SoftLineModFeatureL2& feature : tmpl.features) {
        if (pointEvaluations) ++(*pointEvaluations);
        const int x = cx + feature.dx;
        const int y = cy + feature.dy;
        double response = 0.0;
        if (feature.orientationBin >= 0
            && feature.orientationBin < static_cast<int>(data.responseMaps.size())
            && y >= 0 && y < data.responseMaps[static_cast<size_t>(feature.orientationBin)].rows
            && x >= 0 && x < data.responseMaps[static_cast<size_t>(feature.orientationBin)].cols) {
            response = data.responseMaps[static_cast<size_t>(feature.orientationBin)].ptr<float>(y)[x];
        }
        numerator += feature.weight * response;
    }
    return clamp01(numerator / tmpl.totalWeight);
}

bool isLocalMaximum(const cv::Mat& map, int x, int y, int window)
{
    const float center = map.ptr<float>(y)[x];
    const int r = window / 2;
    for (int yy = std::max(0, y - r); yy <= std::min(map.rows - 1, y + r); ++yy) {
        const float* row = map.ptr<float>(yy);
        for (int xx = std::max(0, x - r); xx <= std::min(map.cols - 1, x + r); ++xx) {
            if ((xx != x || yy != y) && row[xx] > center) {
                return false;
            }
        }
    }
    return true;
}

std::vector<SoftLineMod360Peak> peaksFromAngleMap(const cv::Mat& angleMap,
                                                  const cv::Rect& roi,
                                                  double angleDeg,
                                                  int angleIndex,
                                                  const SoftLineMod360Options& options)
{
    std::vector<SoftLineMod360Peak> peaks;
    for (int ly = 0; ly < angleMap.rows; ++ly) {
        const float* row = angleMap.ptr<float>(ly);
        for (int lx = 0; lx < angleMap.cols; ++lx) {
            const double score = row[lx];
            if (score < options.minAcceptScore || !isLocalMaximum(angleMap, lx, ly, options.localMaxWindowSize)) {
                continue;
            }
            SoftLineMod360Peak peak;
            peak.centerL2 = {static_cast<float>(roi.x + lx), static_cast<float>(roi.y + ly)};
            peak.angleDeg = Geometry::normalizeAngleDeg(angleDeg);
            peak.score = score;
            peak.normalScore = score;
            peak.angleIndex = angleIndex;
            peak.valid = true;
            peaks.push_back(peak);
            if (!options.allowMultiplePeaks) {
                return peaks;
            }
        }
    }
    return peaks;
}

std::vector<SoftLineMod360Peak> nmsPeaks(std::vector<SoftLineMod360Peak> peaks,
                                         const TemplateModel& model,
                                         const Scale2D& level0ToLevel2,
                                         const SoftLineMod360Options& options)
{
    std::sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) {
        if (std::abs(a.score - b.score) > 1.0e-9) return a.score > b.score;
        if (a.angleIndex != b.angleIndex) return a.angleIndex < b.angleIndex;
        if (a.centerL2.y != b.centerL2.y) return a.centerL2.y < b.centerL2.y;
        return a.centerL2.x < b.centerL2.x;
    });
    const Rectangle2f templateRect = model.contourModel.rectangle2.isValid() ? model.contourModel.rectangle2 : model.rectangle2;
    const double shortSideL2 = rectangle2ShortSide(templateRect) * std::max(1.0e-6, std::min(level0ToLevel2.sx, level0ToLevel2.sy));
    const double centerThreshold = options.nmsCenterDistanceL2 > 0.0
        ? options.nmsCenterDistanceL2
        : std::max(3.0, options.nmsCenterShortSideFactor * shortSideL2);
    std::vector<SoftLineMod360Peak> out;
    for (const auto& peak : peaks) {
        bool duplicate = false;
        for (const auto& kept : out) {
            const double dx = peak.centerL2.x - kept.centerL2.x;
            const double dy = peak.centerL2.y - kept.centerL2.y;
            if (std::sqrt(dx * dx + dy * dy) <= centerThreshold
                && circularAngleDiffDeg(peak.angleDeg, kept.angleDeg) <= options.nmsAngleThresholdDeg) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            out.push_back(peak);
            if (static_cast<int>(out.size()) >= options.maxPeaksPerRoi) {
                break;
            }
        }
    }
    return out;
}

SoftLineModAngleTemplateL2 mirroredTemplate(const SoftLineModAngleTemplateL2& tmpl,
                                            bool mirrorX,
                                            const SoftLineMod360Options& options)
{
    SoftLineModAngleTemplateL2 mirror = tmpl;
    mirror.features.clear();
    mirror.totalWeight = 0.0;
    for (SoftLineModFeatureL2 feature : tmpl.features) {
        if (mirrorX) {
            feature.dx = -feature.dx;
            feature.normal.x = -feature.normal.x;
            feature.tangent.x = -feature.tangent.x;
        } else {
            feature.dy = -feature.dy;
            feature.normal.y = -feature.normal.y;
            feature.tangent.y = -feature.tangent.y;
        }
        feature.normal = Geometry::normalized(feature.normal);
        feature.tangent = Geometry::normalized(feature.tangent);
        feature.preciseOrientationDeg = orientationDegFromNormal(feature.normal, options);
        feature.orientationBin = orientationBinFromDeg(feature.preciseOrientationDeg, options);
        if (feature.orientationBin < 0) {
            continue;
        }
        mirror.totalWeight += feature.weight;
        mirror.features.push_back(feature);
    }
    mirror.valid = mirror.totalWeight > 0.0 && !mirror.features.empty();
    return mirror;
}

double mirrorScore(const SoftOrientationDataL2& data,
                   const SoftLineModAngleTemplateL2& tmpl,
                   const SoftLineMod360Peak& peak,
                   const SoftLineMod360Options& options)
{
    double best = 0.0;
    if (options.mirrorMode == SoftLineMod360Options::MirrorMode::MirrorX
        || options.mirrorMode == SoftLineMod360Options::MirrorMode::Both) {
        best = std::max(best, evaluateAt(data, mirroredTemplate(tmpl, true, options), peak.centerL2));
    }
    if (options.mirrorMode == SoftLineMod360Options::MirrorMode::MirrorY
        || options.mirrorMode == SoftLineMod360Options::MirrorMode::Both) {
        best = std::max(best, evaluateAt(data, mirroredTemplate(tmpl, false, options), peak.centerL2));
    }
    return best;
}

TemplateModel makeSyntheticTemplateModel()
{
    TemplateModel model;
    model.name = QStringLiteral("soft_linemod360_test");
    model.version = QStringLiteral("test");
    model.imageSize = {64, 64};
    model.bbox0 = {-12, -12, 25, 25};
    model.center0 = {0.0f, 0.0f};
    model.rectangle2 = makeRectangle2FromAxisAlignedRect(cv::Rect(-12, -12, 25, 25));
    model.foregroundArea0 = 625.0;
    model.updateGeometryFromBBoxAndForegroundArea();
    model.valid = true;
    for (int i = 0; i < 24; ++i) {
        ShapePoint p;
        if (i < 8) {
            p.p = {static_cast<float>(i - 4), -8.0f};
            p.n = {0.0f, -1.0f};
        } else if (i < 16) {
            p.p = {4.0f, static_cast<float>(i - 12)};
            p.n = {1.0f, 0.0f};
        } else {
            p.p = {static_cast<float>(20 - i), static_cast<float>(i - 20)};
            p.n = Geometry::normalized(cv::Point2f(1.0f, -1.0f));
        }
        p.t = ShapePoint::normalToTangent(p.n);
        p.gradMag = 200.0f;
        p.contrast = 200.0f;
        p.informationScore = 1.0f;
        p.reliability = 1.0f;
        p.weight = 1.0f;
        p.contourId = 0;
        p.contourIndex = i;
        p.arcLength = static_cast<float>(i);
        p.normalizeDirections();
        model.points.push_back(p);
    }
    model.contours.push_back({});
    for (int i = 0; i < static_cast<int>(model.points.size()); ++i) {
        model.contours.front().push_back(i);
    }
    return model;
}

} // namespace

ValidationResult SoftLineMod360Options::validate(const std::string& prefix) const
{
    ValidationResult result;
    const QString p = QString::fromStdString(prefix);
    if (templateAngleCount != 360) result.addError(p + QStringLiteral(".templateAngleCount must be 360"));
    if (std::abs(templateAngleStepDeg - 1.0) > 1.0e-9) result.addError(p + QStringLiteral(".templateAngleStepDeg must be 1.0"));
    if (orientationBinCount != 18) result.addWarning(p + QStringLiteral(".orientationBinCount is expected to be 18"));
    if (orientationBinCount <= 0) result.addError(p + QStringLiteral(".orientationBinCount must be > 0"));
    if (std::abs(orientationBinSizeDeg - 360.0 / std::max(1, orientationBinCount)) > 1.0e-6) result.addWarning(p + QStringLiteral(".orientationBinSizeDeg should be 360/orientationBinCount"));
    if (orientationBinTolerance < 0) result.addError(p + QStringLiteral(".orientationBinTolerance must be >= 0"));
    if (!(sameBinResponse >= neighborBinResponse && neighborBinResponse >= secondNeighborBinResponse && secondNeighborBinResponse >= 0.0)) {
        result.addError(p + QStringLiteral(".bin responses must satisfy same >= neighbor >= second >= 0"));
    }
    if (spatialSpreadRadius < 0) result.addError(p + QStringLiteral(".spatialSpreadRadius must be >= 0"));
    if (maxTemplateFeatures <= 0) result.addError(p + QStringLiteral(".maxTemplateFeatures must be > 0"));
    if (minFeatureWeight <= 0.0) result.addError(p + QStringLiteral(".minFeatureWeight must be > 0"));
    if (maxFeatureWeight < minFeatureWeight) result.addError(p + QStringLiteral(".maxFeatureWeight must be >= minFeatureWeight"));
    if (minAcceptScore < 0.0 || minAcceptScore > 1.0) result.addError(p + QStringLiteral(".minAcceptScore must be in [0,1]"));
    if (strongScoreThreshold < 0.0 || strongScoreThreshold > 1.0) result.addError(p + QStringLiteral(".strongScoreThreshold must be in [0,1]"));
    if (localMaxWindowSize < 3 || localMaxWindowSize % 2 == 0) result.addError(p + QStringLiteral(".localMaxWindowSize must be odd and >= 3"));
    if (maxPeaksPerRoi <= 0) result.addError(p + QStringLiteral(".maxPeaksPerRoi must be > 0"));
    if (minNormalToMirrorRatio < 1.0) result.addError(p + QStringLiteral(".minNormalToMirrorRatio must be >= 1"));
    if (orientationMode == OrientationMode::Directed && useAbsDot) result.addError(p + QStringLiteral(".useAbsDot must be false in directed mode"));
    if (orientationMode == OrientationMode::Undirected) result.addWarning(QStringLiteral("Undirected orientation may accept reverse/mirror side."));
    if (!denseEveryPixelSearch) result.addError(p + QStringLiteral(".denseEveryPixelSearch must be true in this version"));
    return result;
}

SoftLineMod360TemplateCache buildSoftLineMod360TemplateCache(const TemplateModel& model, const SoftLineMod360Options& options)
{
    SoftLineMod360TemplateCache cache;
    cache.angleCount = options.templateAngleCount;
    cache.angleStepDeg = options.templateAngleStepDeg;
    cache.angles.reserve(static_cast<size_t>(options.templateAngleCount));
    for (int i = 0; i < options.templateAngleCount; ++i) {
        cache.angles.push_back(buildAngleTemplate0(model, static_cast<double>(i) * options.templateAngleStepDeg, options));
    }
    cache.valid = static_cast<int>(cache.angles.size()) == options.templateAngleCount
        && std::all_of(cache.angles.begin(), cache.angles.end(), [](const SoftLineModAngleTemplate0& tmpl) {
               return tmpl.valid && !tmpl.features.empty();
           });
    return cache;
}

SoftOrientationDataL2 buildSoftOrientationDataL2(const cv::Mat& gray2, const cv::Mat& edgeBinary2, const SoftLineMod360Options& options)
{
    SoftOrientationDataL2 data;
    if (gray2.empty() || options.orientationBinCount <= 0) {
        return data;
    }
    cv::Mat gray8;
    if (gray2.type() == CV_8UC1) {
        gray8 = gray2;
    } else {
        gray2.convertTo(gray8, CV_8U);
    }
    cv::Mat work = gray8;
    cv::Mat blurred;
    if (options.gaussianSigma > 0.0) {
        cv::GaussianBlur(gray8, blurred, cv::Size(), options.gaussianSigma, options.gaussianSigma);
        work = blurred;
    }
    cv::Sobel(work, data.gradX2, CV_32F, 1, 0, 3);
    cv::Sobel(work, data.gradY2, CV_32F, 0, 1, 3);
    cv::magnitude(data.gradX2, data.gradY2, data.gradMag2);
    data.edgeBinary2 = normalizeEdgeBinary(edgeBinary2);
    if (data.edgeBinary2.empty()) {
        cv::Canny(work, data.edgeBinary2, options.cannyLow, options.cannyHigh);
        data.edgeBinary2 = normalizeEdgeBinary(data.edgeBinary2);
    }
    data.orientationBin2 = cv::Mat(gray8.size(), CV_8UC1, cv::Scalar(kInvalidOrientation));
    data.orientationDeg2 = cv::Mat(gray8.size(), CV_32FC1, cv::Scalar(-1.0f));
    const double range = orientationRangeDeg(options);
    const double binSize = range / options.orientationBinCount;
    for (int y = 0; y < gray8.rows; ++y) {
        const float* gx = data.gradX2.ptr<float>(y);
        const float* gy = data.gradY2.ptr<float>(y);
        const float* mag = data.gradMag2.ptr<float>(y);
        const uchar* edge = data.edgeBinary2.ptr<uchar>(y);
        uchar* binRow = data.orientationBin2.ptr<uchar>(y);
        float* degRow = data.orientationDeg2.ptr<float>(y);
        for (int x = 0; x < gray8.cols; ++x) {
            if (options.requireEdgeBinary && edge[x] == 0) {
                continue;
            }
            if (!std::isfinite(mag[x]) || mag[x] < options.gradientMagnitudeThreshold) {
                continue;
            }
            double angle = Geometry::normalizeAngleDeg(Geometry::radToDeg(std::atan2(-gy[x], gx[x])));
            if (range == 180.0 && angle >= 180.0) {
                angle -= 180.0;
            }
            binRow[x] = static_cast<uchar>(std::clamp(static_cast<int>(std::floor(angle / binSize)), 0, options.orientationBinCount - 1));
            degRow[x] = static_cast<float>(angle);
        }
    }
    data.responseMaps.resize(static_cast<size_t>(options.orientationBinCount));
    for (int expectedBin = 0; expectedBin < options.orientationBinCount; ++expectedBin) {
        cv::Mat map(gray8.size(), CV_32FC1, cv::Scalar(0.0f));
        for (int y = 0; y < gray8.rows; ++y) {
            const uchar* binRow = data.orientationBin2.ptr<uchar>(y);
            const float* degRow = data.orientationDeg2.ptr<float>(y);
            float* out = map.ptr<float>(y);
            for (int x = 0; x < gray8.cols; ++x) {
                if (binRow[x] == kInvalidOrientation) {
                    continue;
                }
                out[x] = static_cast<float>(softResponseForBin(expectedBin, degRow[x], binRow[x], options));
            }
        }
        if (options.spatialSpreadRadius > 0) {
            const int k = options.spatialSpreadRadius * 2 + 1;
            cv::Mat spread;
            cv::dilate(map, spread, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(k, k)));
            map = std::move(spread);
        }
        data.responseMaps[static_cast<size_t>(expectedBin)] = std::move(map);
    }
    data.valid = static_cast<int>(data.responseMaps.size()) == options.orientationBinCount;
    return data;
}

SoftLineMod360Matcher::SoftLineMod360Matcher()
    : params_(ShapeMatchParams::defaultParams())
{
}

SoftLineMod360Matcher::SoftLineMod360Matcher(const ShapeMatchParams& params)
    : params_(params)
{
}

void SoftLineMod360Matcher::setParams(const ShapeMatchParams& params)
{
    params_ = params;
}

const ShapeMatchParams& SoftLineMod360Matcher::params() const
{
    return params_;
}

SoftLineMod360Result SoftLineMod360Matcher::match(const TemplateModel& templateModel,
                                                  const ImagePreprocessResult& preprocessResult,
                                                  const std::vector<Candidate>& rectangleCandidates,
                                                  const SoftLineMod360Options& options) const
{
    QElapsedTimer totalTimer;
    totalTimer.start();
    SoftLineMod360Result result;
    result.validation = options.validate();
    if (!result.validation.ok) {
        result.message = result.validation.message().toStdString();
        return result;
    }
    if (!options.enabled) {
        result.ok = true;
        result.message = "disabled";
        return result;
    }
    if (!templateModel.isValid() || preprocessResult.pyramid.gray2.empty() || !preprocessResult.pyramid.geometry.isValid()) {
        result.message = "invalid SoftLineMod360 inputs";
        return result;
    }
    QElapsedTimer stageTimer;
    stageTimer.start();
    const cv::Mat edgeBinary2 = preprocessResult.level2.edgeBinary2.empty() ? preprocessResult.level2.edge2 : preprocessResult.level2.edgeBinary2;
    SoftOrientationDataL2 orientationData = buildSoftOrientationDataL2(preprocessResult.pyramid.gray2, edgeBinary2, options);
    result.profile.orientationBuildMs = stageTimer.nsecsElapsed() / 1000000.0;
    result.profile.orientationBinCount = options.orientationBinCount;
    if (!orientationData.valid) {
        result.message = "failed to build SoftLineMod360 orientation data";
        return result;
    }
    if (options.enableDebug && options.keepOrientationMapsDebug) {
        result.orientationData = orientationData;
    }

    stageTimer.restart();
    const bool canUseCache = templateModel.softLineMod360Cache.valid
        && templateModel.softLineMod360Cache.angleCount == options.templateAngleCount
        && std::abs(templateModel.softLineMod360Cache.angleStepDeg - options.templateAngleStepDeg) <= 1.0e-9;
    const SoftLineMod360TemplateCache cache = canUseCache
        ? templateModel.softLineMod360Cache
        : buildSoftLineMod360TemplateCache(templateModel, options);
    std::vector<SoftLineModAngleTemplateL2> templatesL2 = buildTemplatesL2(cache, preprocessResult.pyramid.geometry.level0ToLevel2);
    result.profile.templateL2BuildMs = stageTimer.nsecsElapsed() / 1000000.0;
    summarizeTemplateFeatures(templatesL2,
                              &result.profile.templateFeatureMin,
                              &result.profile.templateFeatureMax,
                              &result.profile.templateFeatureAvg);
    if (templatesL2.empty()) {
        result.message = "no SoftLineMod360 templates";
        return result;
    }

    result.profile.rectangleCandidateCount = static_cast<int>(rectangleCandidates.size());
    result.candidatesWithSoftLineModPose.reserve(rectangleCandidates.size() * static_cast<size_t>(options.maxPeaksPerRoi));
    result.rejectedCandidates.reserve(rectangleCandidates.size());
    result.candidateData.reserve(rectangleCandidates.size());
    QElapsedTimer searchTimer;
    searchTimer.start();
    const size_t rectangleCandidateCount = rectangleCandidates.size();
    for (size_t candidateIndex = 0; candidateIndex < rectangleCandidateCount; ++candidateIndex) {
        const Candidate& source = rectangleCandidates[candidateIndex];
        SoftLineMod360CandidateData data;
        data.candidateId = source.id;
        data.rectangle2L2 = source.rectangle2L2;
        data.searchRoiL2 = searchRoiForCandidate(source, templatesL2, preprocessResult.pyramid.gray2.size(), options);
        if (data.searchRoiL2.empty()) {
            data.message = "search ROI empty";
            result.candidateData.push_back(std::move(data));
            continue;
        }
        if (data.searchRoiL2.area() > options.maxSearchRoiAreaWarning) {
            result.validation.addWarning(QStringLiteral("softLineMod360 search ROI area exceeds warning threshold"));
        }

        std::vector<SoftLineMod360Peak> allPeaks;
        double bestScore = -1.0;
        int bestAngleIndex = -1;
        cv::Mat bestAngleMap;
        qint64 pointEvaluations = 0;
        for (int angleIndex = 0; angleIndex < static_cast<int>(templatesL2.size()); ++angleIndex) {
            const SoftLineModAngleTemplateL2& tmpl = templatesL2[static_cast<size_t>(angleIndex)];
            if (!tmpl.valid) {
                continue;
            }
            cv::Mat angleMap(data.searchRoiL2.size(), CV_32FC1, cv::Scalar(0.0f));
            for (int ly = 0; ly < angleMap.rows; ++ly) {
                float* row = angleMap.ptr<float>(ly);
                const int y = data.searchRoiL2.y + ly;
                for (int lx = 0; lx < angleMap.cols; ++lx) {
                    const int x = data.searchRoiL2.x + lx;
                    const double score = evaluateAt(orientationData, tmpl, {static_cast<float>(x), static_cast<float>(y)}, &pointEvaluations);
                    row[lx] = static_cast<float>(score);
                    if (score > bestScore) {
                        bestScore = score;
                        bestAngleIndex = angleIndex;
                    }
                }
            }
            if (options.keepBestResponseMap && angleIndex == bestAngleIndex) {
                angleMap.copyTo(bestAngleMap);
            }
            std::vector<SoftLineMod360Peak> anglePeaks = peaksFromAngleMap(angleMap,
                                                                           data.searchRoiL2,
                                                                           tmpl.angleDeg,
                                                                           angleIndex,
                                                                           options);
            allPeaks.insert(allPeaks.end(), anglePeaks.begin(), anglePeaks.end());
            if (options.keepBestResponseMap && angleIndex == bestAngleIndex) {
                angleMap.copyTo(data.bestResponseMap);
            }
        }
        result.profile.pointEvaluations += pointEvaluations;
        if (options.keepBestResponseMap && !bestAngleMap.empty()) {
            data.bestResponseMap = bestAngleMap;
        }
        QElapsedTimer nmsTimer;
        nmsTimer.start();
        std::vector<SoftLineMod360Peak> nms = nmsPeaks(allPeaks, templateModel, preprocessResult.pyramid.geometry.level0ToLevel2, options);
        data.peaks = nms;
        result.profile.peakNmsMs += nmsTimer.nsecsElapsed() / 1000000.0;
        int peakIndex = 0;
        for (SoftLineMod360Peak& peak : nms) {
            const int angleIndex = std::clamp(peak.angleIndex, 0, static_cast<int>(templatesL2.size()) - 1);
            const SoftLineModAngleTemplateL2& tmpl = templatesL2[static_cast<size_t>(angleIndex)];
            peak.normalScore = peak.score;
            peak.mirrorScore = options.enableMirrorRejection ? mirrorScore(orientationData, tmpl, peak, options) : 0.0;
            peak.mirrorSeparation = peak.normalScore - peak.mirrorScore;
            peak.normalToMirrorRatio = peak.normalScore / std::max(peak.mirrorScore, 1.0e-6);
            const bool mirrorReject = options.enableMirrorRejection
                && ((options.rejectIfMirrorBetter && peak.mirrorScore >= peak.normalScore)
                    || peak.mirrorSeparation < options.minMirrorSeparation
                    || peak.normalToMirrorRatio < options.minNormalToMirrorRatio);
            if (mirrorReject) {
                peak.mirrorRejected = true;
                peak.rejectReason = "mirror score too close or better";
                data.rejectedPeaks.push_back(peak);
                continue;
            }
            peak.center0 = Geometry::mapPoint(peak.centerL2, preprocessResult.pyramid.geometry.level2ToLevel0);
            Candidate candidate;
            candidate.id = source.id * 1000 + peakIndex++;
            candidate.sourceCandidateId = source.id;
            candidate.labelId = source.labelId;
            candidate.contourId = source.contourId;
            candidate.rectL2 = source.rectL2;
            candidate.centerL2 = source.centerL2;
            candidate.rect0 = source.rect0;
            candidate.center0 = source.center0;
            candidate.rectangle2L2 = source.rectangle2L2;
            candidate.rectangle2_0 = source.rectangle2_0;
            candidate.roi0 = source.roi0;
            candidate.area0 = source.area0;
            candidate.bboxArea0 = source.bboxArea0;
            candidate.aspectRatio = source.aspectRatio;
            candidate.fillRatio = source.fillRatio;
            candidate.coarseScore = source.coarseScore;
            candidate.responseScore = source.responseScore;
            candidate.softLineModPoseL2 = {peak.centerL2.x, peak.centerL2.y, Geometry::normalizeAngleDeg(peak.angleDeg), peak.score, true};
            candidate.softLineModPose0 = {peak.center0.x, peak.center0.y, Geometry::normalizeAngleDeg(peak.angleDeg), peak.score, true};
            candidate.initPose0 = candidate.softLineModPose0;
            candidate.softLineModScore = peak.score;
            candidate.softLineModNormalScore = peak.normalScore;
            candidate.softLineModMirrorScore = peak.mirrorScore;
            candidate.softLineModMirrorSeparation = peak.mirrorSeparation;
            candidate.softLineModNormalToMirrorRatio = peak.normalToMirrorRatio;
            candidate.softLineModAngleIndex = peak.angleIndex;
            candidate.hasSoftLineModPose = true;
            candidate.softLineModMirrorRejected = false;
            candidate.responseScore = std::max(candidate.responseScore, peak.score);
            result.candidatesWithSoftLineModPose.push_back(candidate);
            data.acceptedPeaks.push_back(peak);
        }
        if (data.acceptedPeaks.empty()) {
        }
        data.ok = !data.acceptedPeaks.empty();
        data.message = data.ok ? "ok" : "no accepted SoftLineMod360 peak";
        result.candidateData.push_back(std::move(data));
    }
    result.profile.denseSearchMs = searchTimer.nsecsElapsed() / 1000000.0;
    result.profile.acceptedCandidateCount = static_cast<int>(result.candidatesWithSoftLineModPose.size());
    result.profile.rejectedCandidateCount = 0;
    for (const SoftLineMod360CandidateData& data : result.candidateData) {
        if (!data.ok) {
            ++result.profile.rejectedCandidateCount;
        }
    }
    result.elapsedMs = totalTimer.nsecsElapsed() / 1000000.0;
    result.ok = true;
    result.message = result.candidatesWithSoftLineModPose.empty() ? "no SoftLineMod360 poses" : "ok";
    return result;
}

bool softLineMod360MatcherSelfTest(QString* errorMessage)
{
    SoftLineMod360Options options;
    options.minAcceptScore = 0.20;
    options.enableMirrorRejection = false;
    options.enableDebug = false;
    options.keepBestResponseMap = false;
    options.keepOrientationMapsDebug = false;
    const ValidationResult validation = options.validate();
    if (!validation.ok) {
        if (errorMessage) *errorMessage = validation.message();
        return false;
    }

    TemplateModel model = makeSyntheticTemplateModel();
    model.softLineMod360Cache = buildSoftLineMod360TemplateCache(model, options);
    if (!model.softLineMod360Cache.valid || model.softLineMod360Cache.angles.size() != 360) {
        if (errorMessage) *errorMessage = QStringLiteral("SoftLineMod360 cache invalid");
        return false;
    }
    for (int i = 0; i < 360; ++i) {
        const auto& angle = model.softLineMod360Cache.angles[static_cast<size_t>(i)];
        if (std::abs(angle.angleDeg - i) > 1.0e-9 || angle.features.empty() || angle.features.size() > 256) {
            if (errorMessage) *errorMessage = QStringLiteral("SoftLineMod360 angle template invalid");
            return false;
        }
        for (const auto& feature : angle.features) {
            if (feature.orientationBin < 0 || feature.orientationBin >= 18) {
                if (errorMessage) *errorMessage = QStringLiteral("SoftLineMod360 feature bin out of range");
                return false;
            }
        }
    }

    cv::Mat gray(96, 96, CV_8UC1, cv::Scalar(0));
    cv::line(gray, {40, 40}, {56, 40}, cv::Scalar(255), 2);
    cv::line(gray, {56, 40}, {56, 56}, cv::Scalar(255), 2);
    cv::line(gray, {56, 56}, {44, 48}, cv::Scalar(255), 2);
    cv::Mat edge;
    cv::Canny(gray, edge, 10, 30);
    SoftOrientationDataL2 orientation = buildSoftOrientationDataL2(gray, edge, options);
    if (!orientation.valid || orientation.responseMaps.size() != 18 || orientation.orientationBin2.empty()) {
        if (errorMessage) *errorMessage = QStringLiteral("SoftLineMod360 orientation data invalid");
        return false;
    }

    ImagePreprocessResult preprocess;
    preprocess.ok = true;
    preprocess.pyramid.gray0 = gray;
    preprocess.pyramid.gray1 = gray;
    preprocess.pyramid.gray2 = gray;
    preprocess.pyramid.geometry = PyramidInfo::fromSizes(gray.size(), gray.size(), gray.size());
    preprocess.level2.edgeBinary2 = edge;
    Candidate candidate;
    candidate.id = 1;
    candidate.rectL2 = {32, 32, 32, 32};
    candidate.rectangle2L2 = makeRectangle2FromAxisAlignedRect(candidate.rectL2);
    candidate.rectangle2_0 = candidate.rectangle2L2;
    candidate.rect0 = candidate.rectL2;
    candidate.roi0 = candidate.rectL2;
    candidate.centerL2 = {48.0f, 48.0f};
    candidate.center0 = candidate.centerL2;
    SoftLineMod360Matcher matcher;
    std::vector<Candidate> selfTestCandidates;
    selfTestCandidates.push_back(candidate);
    SoftLineMod360Result result = matcher.match(model, preprocess, selfTestCandidates, options);
    if (!result.ok || result.candidatesWithSoftLineModPose.empty()) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("SoftLineMod360 dense search failed: %1").arg(QString::fromStdString(result.message));
        }
        return false;
    }

    SoftLineMod360Options mirrorOptions = options;
    mirrorOptions.enableMirrorRejection = true;
    mirrorOptions.minMirrorSeparation = 0.0;
    mirrorOptions.minNormalToMirrorRatio = 1000.0;
    SoftLineMod360Result mirror = matcher.match(model, preprocess, selfTestCandidates, mirrorOptions);
    if (mirror.candidateData.empty() || mirror.candidateData.front().rejectedPeaks.empty()) {
        if (errorMessage) *errorMessage = QStringLiteral("SoftLineMod360 mirror rejection did not run");
        return false;
    }
    return true;
}

bool softLineMod360Benchmark(QString* report)
{
    QString error;
    const bool ok = softLineMod360MatcherSelfTest(&error);
    if (report) {
        *report = ok ? QStringLiteral("SoftLineMod360 benchmark smoke test passed") : error;
    }
    return ok;
}

} // namespace VisionTools::Matching::ShapeMatch

#include "VisionTools/Matching/LayeredRTableVoteMatcher.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr double kEps = 1.0e-9;

double orientationDegFromNormal(const cv::Point2f& normal)
{
    return Geometry::normalizeAngleDeg(Geometry::radToDeg(std::atan2(-static_cast<double>(normal.y),
                                                                     static_cast<double>(normal.x))));
}

int wrapBin(int bin, int count)
{
    if (count <= 0) {
        return 0;
    }
    int out = bin % count;
    if (out < 0) {
        out += count;
    }
    return out;
}

float pointInformation(const ShapePoint& point)
{
    const float explicitScore = std::clamp(point.informationScore, 0.0f, 1.0f);
    const float gradScore = std::clamp(point.gradMag / 255.0f, 0.0f, 1.0f);
    const float curvatureScore = std::clamp(std::abs(point.curvature), 0.0f, 1.0f);
    const float cornerScore = std::clamp(point.cornerness, 0.0f, 1.0f);
    return std::max(explicitScore, std::max(gradScore, std::max(curvatureScore, cornerScore)));
}

std::vector<int> selectTemplateFeatureIndices(const TemplateModel& model, const LayeredRTableVoteOptions& options)
{
    std::vector<int> indices;
    indices.reserve(model.points.size());
    for (int i = 0; i < static_cast<int>(model.points.size()); ++i) {
        const ShapePoint& p = model.points[static_cast<size_t>(i)];
        if (p.isValid() && p.weight > 0.0f) {
            indices.push_back(i);
        }
    }
    std::stable_sort(indices.begin(), indices.end(), [&](int lhs, int rhs) {
        const ShapePoint& a = model.points[static_cast<size_t>(lhs)];
        const ShapePoint& b = model.points[static_cast<size_t>(rhs)];
        const float ai = pointInformation(a);
        const float bi = pointInformation(b);
        if (std::abs(ai - bi) > 1.0e-6f) {
            return ai > bi;
        }
        if (std::abs(a.gradMag - b.gradMag) > 1.0e-6f) {
            return a.gradMag > b.gradMag;
        }
        if (std::abs(std::abs(a.curvature) - std::abs(b.curvature)) > 1.0e-6f) {
            return std::abs(a.curvature) > std::abs(b.curvature);
        }
        if (std::abs(a.cornerness - b.cornerness) > 1.0e-6f) {
            return a.cornerness > b.cornerness;
        }
        if (a.contourId != b.contourId) {
            return a.contourId < b.contourId;
        }
        return lhs < rhs;
    });
    if (options.maxTemplateFeatures > 0 && static_cast<int>(indices.size()) > options.maxTemplateFeatures) {
        indices.resize(static_cast<size_t>(options.maxTemplateFeatures));
    }
    std::sort(indices.begin(), indices.end());
    return indices;
}

int countLayerFeatures(const RTableAngleLayer& layer)
{
    std::set<int> ids;
    for (const RTableBinLayer& bin : layer.bins) {
        for (const RTableOffset& offset : bin.offsets) {
            if (offset.sourcePointIndex >= 0) {
                ids.insert(offset.sourcePointIndex);
            }
        }
    }
    return static_cast<int>(ids.size());
}

std::vector<LayeredRTableVotePeak> extractPeaks(const VoteAccumulatorResult& accum,
                                         const cv::Rect& searchRoi,
                                         const LayeredRTableVoteOptions& options)
{
    std::vector<LayeredRTableVotePeak> peaks;
    if (!accum.valid || accum.accumulator.empty() || accum.accumulator.type() != CV_32F) {
        return peaks;
    }
    const int halfWindow = std::max(1, options.localMaxWindowSize / 2);
    auto visitCell = [&](int x, int y) {
        const double score = accum.accumulator.at<float>(y, x);
            if (score < options.minVoteScore) {
                return;
            }
            bool localMax = true;
            for (int yy = std::max(0, y - halfWindow); yy <= std::min(accum.accumulator.rows - 1, y + halfWindow) && localMax; ++yy) {
                const float* nrow = accum.accumulator.ptr<float>(yy);
                for (int xx = std::max(0, x - halfWindow); xx <= std::min(accum.accumulator.cols - 1, x + halfWindow); ++xx) {
                    if ((xx != x || yy != y) && nrow[xx] > score) {
                        localMax = false;
                        break;
                    }
                }
            }
            if (!localMax) {
                return;
            }
            LayeredRTableVotePeak peak;
            peak.centerLocal = cv::Point2f(static_cast<float>(x), static_cast<float>(y));
            peak.center0 = cv::Point2f(static_cast<float>(searchRoi.x + x), static_cast<float>(searchRoi.y + y));
            peak.angleDeg = accum.angleDeg;
            peak.score = score;
            peak.normalScore = score;
            peak.angleLayerIndex = accum.angleLayerIndex;
            peak.valid = true;
            peaks.push_back(peak);
    };

    if (!accum.touchedCells.empty()) {
        for (const cv::Point& p : accum.touchedCells) {
            if (p.x >= 0 && p.y >= 0 && p.x < accum.accumulator.cols && p.y < accum.accumulator.rows) {
                visitCell(p.x, p.y);
            }
        }
    } else {
        for (int y = 0; y < accum.accumulator.rows; ++y) {
            for (int x = 0; x < accum.accumulator.cols; ++x) {
                visitCell(x, y);
            }
        }
    }
    std::sort(peaks.begin(), peaks.end(), [](const LayeredRTableVotePeak& a, const LayeredRTableVotePeak& b) {
        if (std::abs(a.score - b.score) > 1.0e-9) {
            return a.score > b.score;
        }
        if (a.center0.y != b.center0.y) {
            return a.center0.y < b.center0.y;
        }
        return a.center0.x < b.center0.x;
    });
    if (static_cast<int>(peaks.size()) > options.maxPeaksPerAngle) {
        peaks.resize(static_cast<size_t>(options.maxPeaksPerAngle));
    }
    return peaks;
}

double sampleMapAt(const cv::Mat& map, int x, int y)
{
    if (x < 0 || y < 0 || x >= map.cols || y >= map.rows || map.type() != CV_32F) {
        return 0.0;
    }
    return map.at<float>(y, x);
}

float sparseBinResponse(int binDelta, const LayeredRTableVoteOptions& options)
{
    const int absDelta = std::abs(binDelta);
    if (absDelta == 0) {
        return static_cast<float>(options.sameBinResponse);
    }
    if (!options.useSoftBinResponse || absDelta > options.orientationBinTolerance) {
        return 0.0f;
    }
    if (absDelta == 1) {
        return static_cast<float>(options.neighborBinResponse);
    }
    return static_cast<float>(options.secondNeighborBinResponse);
}

double mirrorScoreAtPeak(const ObservedBinMaps& observed,
                         const RTableAngleLayer& layer,
                         const LayeredRTableVotePeak& peak,
                         const LayeredRTableVoteOptions& options,
                         bool mirrorX,
                         bool mirrorY)
{
    double score = 0.0;
    double totalWeight = 0.0;
    for (const RTableBinLayer& bin : layer.bins) {
        for (const RTableOffset& offset : bin.offsets) {
            RTableOffset mirrored = offset;
            if (mirrorX) {
                mirrored.dx = -mirrored.dx;
                mirrored.normal.x = -mirrored.normal.x;
            }
            if (mirrorY) {
                mirrored.dy = -mirrored.dy;
                mirrored.normal.y = -mirrored.normal.y;
            }
            const int binIndex = quantizeRTableOrientationBin(mirrored.normal, options);
            const int sx = cvRound(peak.centerLocal.x) + mirrored.dx;
            const int sy = cvRound(peak.centerLocal.y) + mirrored.dy;
            score += sampleMapAt(observed.maps[static_cast<size_t>(binIndex)], sx, sy) * mirrored.weight;
            totalWeight += mirrored.weight;
        }
    }
    return totalWeight > kEps ? score / totalWeight : 0.0;
}

void refineSupportAndMirror(const ObservedBinMaps& observed,
                            const RTableAngleLayer& layer,
                            const LayeredRTableVoteOptions& options,
                            LayeredRTableVotePeak& peak)
{
    std::set<int> supportedTemplateIds;
    int voteCount = 0;
    const int denominator = std::max(1, countLayerFeatures(layer));
    for (const RTableObservedPoint& point : observed.sampledPoints) {
        if (!point.valid || point.orientationBin < 0 || point.orientationBin >= static_cast<int>(layer.bins.size())) {
            continue;
        }
        const RTableBinLayer& bin = layer.bins[static_cast<size_t>(point.orientationBin)];
        bool pointSupported = false;
        for (const RTableOffset& offset : bin.offsets) {
            const cv::Point2f expectedCenter(point.p0.x - static_cast<float>(offset.dx),
                                             point.p0.y - static_cast<float>(offset.dy));
            if (Geometry::norm(expectedCenter - peak.center0) <= options.supportCenterTolerancePx) {
                if (offset.sourcePointIndex >= 0) {
                    supportedTemplateIds.insert(offset.sourcePointIndex);
                }
                pointSupported = true;
            }
        }
        if (pointSupported) {
            ++voteCount;
        }
    }
    peak.voteCount = voteCount;
    peak.supportRatio = static_cast<double>(supportedTemplateIds.size()) / denominator;

    if (options.enableSupportRefinement
        && (peak.supportRatio < options.minTemplateSupportRatio || peak.voteCount < options.minVoteCount)) {
        peak.valid = false;
        peak.rejectReason = "support refinement rejected";
        return;
    }

    if (!options.enableMirrorRejection) {
        return;
    }

    double mirrorScore = 0.0;
    if (options.mirrorMode == LayeredRTableVoteOptions::MirrorMode::MirrorX
        || options.mirrorMode == LayeredRTableVoteOptions::MirrorMode::Both) {
        mirrorScore = std::max(mirrorScore, mirrorScoreAtPeak(observed, layer, peak, options, true, false));
    }
    if (options.mirrorMode == LayeredRTableVoteOptions::MirrorMode::MirrorY
        || options.mirrorMode == LayeredRTableVoteOptions::MirrorMode::Both) {
        mirrorScore = std::max(mirrorScore, mirrorScoreAtPeak(observed, layer, peak, options, false, true));
    }
    peak.mirrorScore = mirrorScore;
    const double ratio = peak.normalScore / std::max(mirrorScore, kEps);
    const bool mirrorBetter = options.rejectIfMirrorBetter && mirrorScore >= peak.normalScore;
    const bool tooClose = peak.normalScore - mirrorScore < options.minMirrorSeparation;
    const bool weakRatio = ratio < options.minNormalToMirrorRatio;
    if (mirrorBetter || tooClose || weakRatio) {
        peak.valid = false;
        peak.mirrorRejected = true;
        peak.rejectReason = "mirror rejected";
    }
}

std::vector<LayeredRTableVotePeak> nmsPeaks(std::vector<LayeredRTableVotePeak> peaks,
                                     const TemplateModel& model,
                                     const LayeredRTableVoteOptions& options)
{
    std::sort(peaks.begin(), peaks.end(), [](const LayeredRTableVotePeak& a, const LayeredRTableVotePeak& b) {
        if (std::abs(a.score - b.score) > 1.0e-9) {
            return a.score > b.score;
        }
        if (std::abs(a.angleDeg - b.angleDeg) > 1.0e-9) {
            return a.angleDeg < b.angleDeg;
        }
        return a.center0.x < b.center0.x;
    });

    const double shortSide = std::max(1.0, static_cast<double>(std::min(model.bbox0.width, model.bbox0.height)));
    const double centerThreshold = options.nmsCenterDistancePx > 0.0
        ? options.nmsCenterDistancePx
        : std::max(3.0, options.nmsCenterShortSideFactor * shortSide);

    std::vector<LayeredRTableVotePeak> kept;
    for (const LayeredRTableVotePeak& peak : peaks) {
        bool suppress = false;
        for (const LayeredRTableVotePeak& existing : kept) {
            if (Geometry::norm(peak.center0 - existing.center0) <= centerThreshold
                && std::abs(Geometry::angleDiffDeg(peak.angleDeg, existing.angleDeg)) <= options.nmsAngleThresholdDeg) {
                suppress = true;
                break;
            }
        }
        if (!suppress) {
            kept.push_back(peak);
            if (static_cast<int>(kept.size()) >= options.maxOutputPoses) {
                break;
            }
        }
    }
    return kept;
}

std::vector<int> activeAngleLayerIndices(const LayeredRTableTemplateCache& cache,
                                         const LayeredRTableVoteOptions& options)
{
    std::vector<int> indices;
    if (!options.enabledAngleLayerIndices.empty()) {
        std::set<int> unique;
        for (int index : options.enabledAngleLayerIndices) {
            if (index >= 0 && index < static_cast<int>(cache.layers.size())) {
                unique.insert(index);
            }
        }
        indices.assign(unique.begin(), unique.end());
        return indices;
    }
    indices.resize(cache.layers.size());
    std::iota(indices.begin(), indices.end(), 0);
    return indices;
}

} // namespace

ValidationResult LayeredRTableVoteOptions::validate(const std::string& prefix) const
{
    ValidationResult result;
    const QString p = QString::fromStdString(prefix);
    if (!(angleStepDeg > 0.0)) {
        result.addError(p + QStringLiteral(".angleStepDeg must be > 0"));
    }
    const int expectedLayers = angleStepDeg > 0.0 ? static_cast<int>(std::lround(360.0 / angleStepDeg)) : 0;
    if (angleLayerCount != expectedLayers) {
        result.addError(p + QStringLiteral(".angleLayerCount must equal round(360 / angleStepDeg)"));
    }
    if (orientationBinCount <= 0) {
        result.addError(p + QStringLiteral(".orientationBinCount must be > 0"));
    }
    if (orientationBinCount > 0 && std::abs(orientationBinSizeDeg - 360.0 / orientationBinCount) > 1.0e-6) {
        result.addError(p + QStringLiteral(".orientationBinSizeDeg must equal 360 / orientationBinCount"));
    }
    if (orientationBinTolerance < 0) {
        result.addError(p + QStringLiteral(".orientationBinTolerance must be >= 0"));
    }
    if (!(sameBinResponse >= neighborBinResponse && neighborBinResponse >= secondNeighborBinResponse && secondNeighborBinResponse >= 0.0)) {
        result.addError(p + QStringLiteral(".bin responses must satisfy same >= neighbor >= second >= 0"));
    }
    if (maxTemplateFeatures <= 0) {
        result.addError(p + QStringLiteral(".maxTemplateFeatures must be > 0"));
    }
    if (maxObservedPointsPerContour <= 0) {
        result.addError(p + QStringLiteral(".maxObservedPointsPerContour must be > 0"));
    }
    if (!(minObservedPointSpacingPx > 0.0 && lowInfoSpacingPx > 0.0 && midInfoSpacingPx > 0.0 && highInfoSpacingPx > 0.0)) {
        result.addError(p + QStringLiteral(".spacing values must be > 0"));
    }
    if (!(xyBinSizePx > 0.0)) {
        result.addError(p + QStringLiteral(".xyBinSizePx must be > 0"));
    }
    if (localMaxWindowSize < 3 || localMaxWindowSize % 2 == 0) {
        result.addError(p + QStringLiteral(".localMaxWindowSize must be odd and >= 3"));
    }
    if (minVoteScore < 0.0) {
        result.addError(p + QStringLiteral(".minVoteScore must be >= 0"));
    }
    if (minTemplateSupportRatio < 0.0 || minTemplateSupportRatio > 1.0) {
        result.addError(p + QStringLiteral(".minTemplateSupportRatio must be in [0,1]"));
    }
    if (minNormalToMirrorRatio < 1.0) {
        result.addError(p + QStringLiteral(".minNormalToMirrorRatio must be >= 1"));
    }
    if (orientationMode == OrientationMode::Directed && useAbsDot) {
        result.addError(p + QStringLiteral(".useAbsDot must be false for Directed orientation"));
    }
    return result;
}

void ObservedBinMaps::clear()
{
    *this = ObservedBinMaps();
}

int quantizeRTableOrientationBin(const cv::Point2f& normal, const LayeredRTableVoteOptions& options)
{
    if (options.orientationBinCount <= 0) {
        return 0;
    }
    const double period = options.orientationMode == LayeredRTableVoteOptions::OrientationMode::Undirected ? 180.0 : 360.0;
    const double binSize = period / options.orientationBinCount;
    double angle = orientationDegFromNormal(normal);
    if (options.orientationMode == LayeredRTableVoteOptions::OrientationMode::Undirected && angle >= 180.0) {
        angle -= 180.0;
    }
    return std::clamp(static_cast<int>(std::floor(angle / binSize)), 0, options.orientationBinCount - 1);
}

LayeredRTableTemplateCache buildLayeredRTableTemplateCache(const TemplateModel& model,
                                                           const LayeredRTableVoteOptions& options)
{
    LayeredRTableTemplateCache cache;
    cache.angleStepDeg = options.angleStepDeg;
    cache.angleLayerCount = options.angleLayerCount;
    cache.orientationBinCount = options.orientationBinCount;
    if (!model.isValid() || !options.validate().ok) {
        return cache;
    }
    const std::vector<int> selected = selectTemplateFeatureIndices(model, options);
    if (selected.empty()) {
        return cache;
    }

    cache.layers.resize(static_cast<size_t>(options.angleLayerCount));
    for (int layerIndex = 0; layerIndex < options.angleLayerCount; ++layerIndex) {
        RTableAngleLayer& layer = cache.layers[static_cast<size_t>(layerIndex)];
        layer.angleDeg = layerIndex * options.angleStepDeg;
        layer.bins.resize(static_cast<size_t>(options.orientationBinCount));
        std::vector<std::map<std::pair<int, int>, RTableOffset>> grouped(static_cast<size_t>(options.orientationBinCount));

        for (int pointIndex : selected) {
            const ShapePoint& point = model.points[static_cast<size_t>(pointIndex)];
            const cv::Point2f qRot = Geometry::rotateImagePointCCW(point.p, layer.angleDeg);
            const cv::Point2f normalRot = Geometry::normalized(Geometry::rotateImagePointCCW(point.n, layer.angleDeg), {1.0f, 0.0f});
            const cv::Point2f tangentRot = Geometry::normalized(Geometry::rotateImagePointCCW(point.t, layer.angleDeg), {-normalRot.y, normalRot.x});
            const int bin = quantizeRTableOrientationBin(normalRot, options);
            const int dx = cvRound(qRot.x);
            const int dy = cvRound(qRot.y);
            RTableOffset& out = grouped[static_cast<size_t>(bin)][{dx, dy}];
            if (!out.valid) {
                out.dx = dx;
                out.dy = dy;
                out.weight = 0.0f;
                out.normal = normalRot;
                out.tangent = tangentRot;
                out.sourcePointIndex = pointIndex;
                out.contourId = point.contourId;
                out.valid = true;
            }
            const float info = pointInformation(point);
            if (info > out.informationScore) {
                out.informationScore = info;
                out.normal = normalRot;
                out.tangent = tangentRot;
                out.sourcePointIndex = pointIndex;
                out.contourId = point.contourId;
            }
            out.weight += std::max(0.0f, point.weight);
        }

        int minDx = std::numeric_limits<int>::max();
        int minDy = std::numeric_limits<int>::max();
        int maxDx = std::numeric_limits<int>::lowest();
        int maxDy = std::numeric_limits<int>::lowest();
        for (int bin = 0; bin < options.orientationBinCount; ++bin) {
            RTableBinLayer& outBin = layer.bins[static_cast<size_t>(bin)];
            for (const auto& item : grouped[static_cast<size_t>(bin)]) {
                outBin.offsets.push_back(item.second);
                outBin.totalWeight += item.second.weight;
                layer.totalWeight += item.second.weight;
                minDx = std::min(minDx, item.second.dx);
                minDy = std::min(minDy, item.second.dy);
                maxDx = std::max(maxDx, item.second.dx);
                maxDy = std::max(maxDy, item.second.dy);
            }
            std::sort(outBin.offsets.begin(), outBin.offsets.end(), [](const RTableOffset& a, const RTableOffset& b) {
                if (a.dy != b.dy) {
                    return a.dy < b.dy;
                }
                if (a.dx != b.dx) {
                    return a.dx < b.dx;
                }
                return a.sourcePointIndex < b.sourcePointIndex;
            });
        }
        if (layer.totalWeight > 0.0) {
            layer.offsetBBox = cv::Rect(minDx, minDy, maxDx - minDx + 1, maxDy - minDy + 1);
            layer.valid = true;
        }
    }
    cache.valid = std::any_of(cache.layers.begin(), cache.layers.end(), [](const RTableAngleLayer& layer) {
        return layer.valid;
    });
    return cache;
}

ObservedBinMaps buildObservedBinMapsFromPoints(const cv::Rect& searchRoi,
                                               const std::vector<RTableObservedPoint>& points,
                                               const LayeredRTableVoteOptions& options)
{
    ObservedBinMaps observed;
    observed.searchRoi = searchRoi;
    if (searchRoi.width <= 0 || searchRoi.height <= 0 || options.orientationBinCount <= 0) {
        return observed;
    }
    observed.maps.resize(static_cast<size_t>(options.orientationBinCount));
    for (cv::Mat& map : observed.maps) {
        map = cv::Mat::zeros(searchRoi.size(), CV_32F);
    }

    auto writeResponse = [&](int bin, int x, int y, float value) {
        if (x < 0 || y < 0 || x >= searchRoi.width || y >= searchRoi.height) {
            return;
        }
        cv::Mat& map = observed.maps[static_cast<size_t>(wrapBin(bin, options.orientationBinCount))];
        float& cell = map.at<float>(y, x);
        cell = std::max(cell, value);
    };

    int id = 0;
    for (RTableObservedPoint point : points) {
        if (!point.valid) {
            continue;
        }
        point.orientationBin = quantizeRTableOrientationBin(point.normal, options);
        point.id = point.id >= 0 ? point.id : id;
        const int x = cvRound(point.p0.x) - searchRoi.x;
        const int y = cvRound(point.p0.y) - searchRoi.y;
        if (x < 0 || y < 0 || x >= searchRoi.width || y >= searchRoi.height) {
            ++id;
            continue;
        }
        const float same = static_cast<float>(options.sameBinResponse * point.response);
        writeResponse(point.orientationBin, x, y, same);
        if (options.useSoftBinResponse && options.orientationBinTolerance >= 1) {
            const float value = static_cast<float>(options.neighborBinResponse * point.response);
            writeResponse(point.orientationBin - 1, x, y, value);
            writeResponse(point.orientationBin + 1, x, y, value);
        }
        if (options.useSoftBinResponse && options.orientationBinTolerance >= 2) {
            const float value = static_cast<float>(options.secondNeighborBinResponse * point.response);
            writeResponse(point.orientationBin - 2, x, y, value);
            writeResponse(point.orientationBin + 2, x, y, value);
        }
        observed.sampledPoints.push_back(point);
        ++id;
        if (static_cast<int>(observed.sampledPoints.size()) >= options.maxObservedPointsPerContour) {
            break;
        }
    }
    observed.valid = !observed.sampledPoints.empty();
    return observed;
}

VoteAccumulatorResult accumulateOneAngleLayerForwardScatterSparse(const ObservedBinMaps& observed,
                                                                  const RTableAngleLayer& layer,
                                                                  const LayeredRTableVoteOptions& options)
{
    VoteAccumulatorResult result;
    result.angleDeg = layer.angleDeg;
    if (!observed.valid || !layer.valid || layer.bins.empty() || layer.totalWeight <= 0.0) {
        return result;
    }

    result.accumulator = cv::Mat::zeros(observed.searchRoi.size(), CV_32F);
    cv::Mat touched = cv::Mat::zeros(observed.searchRoi.size(), CV_8U);
    const int binCount = static_cast<int>(layer.bins.size());
    const int tolerance = options.useSoftBinResponse ? options.orientationBinTolerance : 0;
    for (const RTableObservedPoint& point : observed.sampledPoints) {
        if (!point.valid || point.orientationBin < 0) {
            continue;
        }
        const int px = cvRound(point.p0.x) - observed.searchRoi.x;
        const int py = cvRound(point.p0.y) - observed.searchRoi.y;
        if (px < 0 || py < 0 || px >= observed.searchRoi.width || py >= observed.searchRoi.height) {
            continue;
        }

        for (int delta = -tolerance; delta <= tolerance; ++delta) {
            const float response = sparseBinResponse(delta, options) * point.response;
            if (response <= 0.0f) {
                continue;
            }
            const int bin = wrapBin(point.orientationBin + delta, binCount);
            const RTableBinLayer& tableBin = layer.bins[static_cast<size_t>(bin)];
            for (const RTableOffset& offset : tableBin.offsets) {
                const int cx = px - offset.dx;
                const int cy = py - offset.dy;
                if (cx >= 0 && cy >= 0 && cx < result.accumulator.cols && cy < result.accumulator.rows) {
                    result.accumulator.at<float>(cy, cx) += response * offset.weight;
                    uchar& touchedCell = touched.at<uchar>(cy, cx);
                    if (touchedCell == 0) {
                        touchedCell = 1;
                        result.touchedCells.push_back({cx, cy});
                    }
                }
            }
        }
    }

    result.accumulator.convertTo(result.accumulator, CV_32F, 1.0 / layer.totalWeight);
    double maxVal = 0.0;
    cv::minMaxLoc(result.accumulator, nullptr, &maxVal);
    result.maxScore = maxVal;
    result.valid = true;
    return result;
}

VoteAccumulatorResult accumulateOneAngleLayerScatterDebug(const ObservedBinMaps& observed,
                                                          const RTableAngleLayer& layer,
                                                          const LayeredRTableVoteOptions&)
{
    VoteAccumulatorResult result;
    result.angleDeg = layer.angleDeg;
    if (!observed.valid || !layer.valid || observed.maps.empty() || layer.totalWeight <= 0.0) {
        return result;
    }
    result.accumulator = cv::Mat::zeros(observed.searchRoi.size(), CV_32F);
    const int binCount = std::min(static_cast<int>(observed.maps.size()), static_cast<int>(layer.bins.size()));
    for (int bin = 0; bin < binCount; ++bin) {
        const cv::Mat& map = observed.maps[static_cast<size_t>(bin)];
        for (int y = 0; y < map.rows; ++y) {
            const float* row = map.ptr<float>(y);
            for (int x = 0; x < map.cols; ++x) {
                const float response = row[x];
                if (response <= 0.0f) {
                    continue;
                }
                for (const RTableOffset& offset : layer.bins[static_cast<size_t>(bin)].offsets) {
                    const int cx = x - offset.dx;
                    const int cy = y - offset.dy;
                    if (cx >= 0 && cy >= 0 && cx < result.accumulator.cols && cy < result.accumulator.rows) {
                        result.accumulator.at<float>(cy, cx) += response * offset.weight;
                    }
                }
            }
        }
    }
    result.accumulator.convertTo(result.accumulator, CV_32F, 1.0 / layer.totalWeight);
    double maxVal = 0.0;
    cv::minMaxLoc(result.accumulator, nullptr, &maxVal);
    result.maxScore = maxVal;
    result.valid = true;
    return result;
}

LayeredRTableVoteResult LayeredRTableVoteMatcher::vote(const TemplateModel& model,
                                                       const ObservedBinMaps& observed,
                                                       const LayeredRTableVoteOptions& options) const
{
    LayeredRTableVoteResult result;
    result.validation = options.validate();
    if (!result.validation.ok || !options.enabled) {
        result.message = result.validation.message().toStdString();
        return result;
    }
    const bool cacheMatchesOptions = model.layeredRTable.valid
        && std::abs(model.layeredRTable.angleStepDeg - options.angleStepDeg) <= 1.0e-9
        && model.layeredRTable.angleLayerCount == options.angleLayerCount
        && model.layeredRTable.orientationBinCount == options.orientationBinCount;
    LayeredRTableTemplateCache rebuiltCache;
    const LayeredRTableTemplateCache* cache = &model.layeredRTable;
    if (!cacheMatchesOptions) {
        rebuiltCache = buildLayeredRTableTemplateCache(model, options);
        cache = &rebuiltCache;
    }
    if (!cache->valid || !observed.valid) {
        result.message = "invalid layered R-table inputs";
        return result;
    }

    if (options.enableDebug && options.keepObservedBinMapsDebug) {
        for (const cv::Mat& map : observed.maps) {
            result.debug.observedBinMaps.push_back(map.clone());
        }
        result.debug.observedSampledPoints = observed.sampledPoints;
    }
    const std::vector<int> activeLayers = activeAngleLayerIndices(*cache, options);
    for (int layerIndex : activeLayers) {
        const RTableAngleLayer& layer = cache->layers[static_cast<size_t>(layerIndex)];
        if (options.enableDebug && options.keepRTableDebug) {
            for (const RTableBinLayer& bin : layer.bins) {
                result.debug.rtableBinOccupancy.push_back(static_cast<int>(bin.offsets.size()));
            }
        }
        VoteAccumulatorResult accum;
        if (options.voteBackend == LayeredRTableVoteOptions::VoteBackend::ForwardScatterSparse) {
            accum = accumulateOneAngleLayerForwardScatterSparse(observed, layer, options);
        } else if (options.voteBackend == LayeredRTableVoteOptions::VoteBackend::ScatterScalarDebug) {
            accum = accumulateOneAngleLayerScatterDebug(observed, layer, options);
        }
        if (!accum.valid) {
            continue;
        }
        accum.angleLayerIndex = layerIndex;
        if (options.enableDebug && options.keepAccumulatorDebug && result.debug.accumulatorPeaks.size() < 4) {
            result.debug.accumulatorPeaks.push_back(accum);
        }
        std::vector<LayeredRTableVotePeak> layerPeaks = extractPeaks(accum, observed.searchRoi, options);
        for (LayeredRTableVotePeak& peak : layerPeaks) {
            peak.angleLayerIndex = accum.angleLayerIndex;
            refineSupportAndMirror(observed, layer, options, peak);
            if (options.enableDebug) {
                result.debug.rawPeaks.push_back(peak);
            }
            if (peak.valid) {
                if (options.enableDebug) {
                    result.debug.supportPassedPeaks.push_back(peak);
                }
                result.peaks.push_back(peak);
            }
        }
    }

    result.peaks = nmsPeaks(std::move(result.peaks), model, options);
    if (options.enableDebug) {
        result.debug.acceptedPeaks = result.peaks;
    }
    int candidateId = 0;
    result.candidates.reserve(result.peaks.size());
    for (const LayeredRTableVotePeak& peak : result.peaks) {
        Candidate& candidate = result.candidates.emplace_back();
        candidate.id = candidateId++;
        candidate.center0 = peak.center0;
        candidate.rtableVotePose0.x = peak.center0.x;
        candidate.rtableVotePose0.y = peak.center0.y;
        candidate.rtableVotePose0.angleDeg = Geometry::normalizeAngleDeg(peak.angleDeg);
        candidate.rtableVotePose0.score = peak.score;
        candidate.rtableVotePose0.valid = true;
        candidate.hasRTableVotePose = true;
        candidate.rtableVoteScore = peak.score;
        candidate.rtableVoteSupportRatio = peak.supportRatio;
        candidate.initPose0 = candidate.rtableVotePose0;
        candidate.finalScore = peak.score;
    }
    result.ok = !result.peaks.empty();
    result.message = result.ok ? "OK" : "no layered R-table peaks";
    return result;
}

bool layeredRTableVoteMatcherSelfTest(QString* errorMessage)
{
    LayeredRTableVoteOptions options;
    options.angleStepDeg = 90.0;
    options.angleLayerCount = 4;
    options.orientationBinCount = 4;
    options.orientationBinSizeDeg = 90.0;
    options.useSoftBinResponse = false;
    options.orientationBinTolerance = 0;
    options.minVoteScore = 0.0;
    options.enableSupportRefinement = false;
    options.enableMirrorRejection = false;
    options.maxPeaksPerAngle = 10;
    options.maxOutputPoses = 10;
    options.enableDebug = false;

    TemplateModel model;
    model.imageSize = {20, 20};
    model.bbox0 = cv::Rect(0, 0, 10, 10);
    model.center0 = {5.0f, 5.0f};
    model.foregroundArea0 = 100.0;
    model.updateGeometryFromBBoxAndForegroundArea();
    model.valid = true;

    ShapePoint p0;
    p0.p = {1.0f, 0.0f};
    p0.n = {1.0f, 0.0f};
    p0.t = {0.0f, 1.0f};
    p0.gradMag = 100.0f;
    p0.weight = 1.0f;
    p0.informationScore = 1.0f;
    p0.contourId = 0;
    p0.contourIndex = 0;
    ShapePoint p1 = p0;
    p1.p = {0.0f, 1.0f};
    p1.n = {0.0f, 1.0f};
    p1.t = {-1.0f, 0.0f};
    p1.contourIndex = 1;
    model.points = {p0, p1};
    model.contours = {{0, 1}};

    model.layeredRTable = buildLayeredRTableTemplateCache(model, options);
    if (!model.layeredRTable.valid || static_cast<int>(model.layeredRTable.layers.size()) != options.angleLayerCount) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("LayeredRTableBuild failed");
        }
        return false;
    }

    std::vector<RTableObservedPoint> obs;
    RTableObservedPoint o0;
    o0.p0 = {11.0f, 10.0f};
    o0.normal = {1.0f, 0.0f};
    o0.tangent = {0.0f, 1.0f};
    o0.valid = true;
    obs.push_back(o0);
    RTableObservedPoint o1;
    o1.p0 = {10.0f, 11.0f};
    o1.normal = {0.0f, 1.0f};
    o1.tangent = {-1.0f, 0.0f};
    o1.valid = true;
    obs.push_back(o1);

    ObservedBinMaps observed = buildObservedBinMapsFromPoints(cv::Rect(0, 0, 24, 24), obs, options);
    const RTableAngleLayer& layer0 = model.layeredRTable.layers.front();
    VoteAccumulatorResult scatter = accumulateOneAngleLayerScatterDebug(observed, layer0, options);
    VoteAccumulatorResult forward = accumulateOneAngleLayerForwardScatterSparse(observed, layer0, options);
    if (!forward.valid || cv::norm(scatter.accumulator, forward.accumulator, cv::NORM_INF) > 1.0e-5) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("ScatterVsForwardEquivalence failed");
        }
        return false;
    }

    LayeredRTableVoteResult vote = LayeredRTableVoteMatcher().vote(model, observed, options);
    if (!vote.ok || vote.peaks.empty() || Geometry::norm(vote.peaks.front().center0 - cv::Point2f(10.0f, 10.0f)) > 0.5) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("KnownPoseVote failed");
        }
        return false;
    }

    LayeredRTableVoteOptions mirrorOptions = options;
    mirrorOptions.enableMirrorRejection = true;
    mirrorOptions.minMirrorSeparation = 0.0;
    mirrorOptions.minNormalToMirrorRatio = 3.0;
    mirrorOptions.rejectIfMirrorBetter = true;
    LayeredRTableVotePeak peak = vote.peaks.front();
    peak.valid = true;
    refineSupportAndMirror(observed, layer0, mirrorOptions, peak);
    if (!peak.mirrorRejected) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("MirrorReject failed");
        }
        return false;
    }

    const int clutterCount = 100;
    std::vector<RTableObservedPoint> clutter;
    clutter.reserve(clutterCount);
    for (int i = 0; i < clutterCount; ++i) {
        RTableObservedPoint p;
        p.p0 = {static_cast<float>(i), 2.0f};
        p.normal = {1.0f, 0.0f};
        p.valid = true;
        clutter.push_back(p);
    }
    LayeredRTableVoteOptions downsampleOptions = options;
    downsampleOptions.maxObservedPointsPerContour = 16;
    ObservedBinMaps downsampled = buildObservedBinMapsFromPoints(cv::Rect(0, 0, 120, 8), clutter, downsampleOptions);
    if (static_cast<int>(downsampled.sampledPoints.size()) != downsampleOptions.maxObservedPointsPerContour) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("ClutterLineDownsample failed");
        }
        return false;
    }

    return true;
}

bool layeredRTableVoteMatcherBenchmark(QString* report)
{
    QString error;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = layeredRTableVoteMatcherSelfTest(&error);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (report) {
        *report = ok
            ? QStringLiteral("LayeredRTableVoteMatcher benchmark smoke test passed in %1 ms").arg(ms, 0, 'f', 3)
            : QStringLiteral("LayeredRTableVoteMatcher benchmark failed: %1").arg(error);
    }
    return ok;
}

} // namespace VisionTools::Matching::ShapeMatch



#include "VisionTools/Matching/LineModLevel2Matcher.h"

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
    if (!std::isfinite(value)) {
        return 0.0;
    }
    return std::clamp(value, 0.0, 1.0);
}

double orientationRangeDeg(const LineModLevel2Options& options)
{
    return options.orientationMode == LineModLevel2Options::OrientationMode::Directed ? 360.0 : 180.0;
}

int orientationBinFromNormal(const cv::Point2f& normal, const LineModLevel2Options& options)
{
    if (!std::isfinite(normal.x) || !std::isfinite(normal.y) || Geometry::norm(normal) <= 1.0e-6) {
        return -1;
    }
    const cv::Point2f n = Geometry::normalized(normal);
    double angle = Geometry::normalizeAngleDeg(Geometry::radToDeg(std::atan2(-n.y, n.x)));
    const double range = orientationRangeDeg(options);
    if (range == 180.0 && angle >= 180.0) {
        angle -= 180.0;
    }
    const double binSize = range / std::max(1, options.orientationBinCount);
    return std::clamp(static_cast<int>(std::floor(angle / binSize)), 0, options.orientationBinCount - 1);
}

int circularBinDistance(int a, int b, int count)
{
    const int d = std::abs(a - b);
    return std::min(d, count - d);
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

cv::Rect searchRoiForCandidate(const Candidate& candidate,
                               const std::vector<LineModTemplateL2>& templatesL2,
                               cv::Size imageSize,
                               const LineModLevel2Options& options)
{
    cv::Rect roi = cv::boundingRect(rectangle2Corners(candidate.rectangle2L2));
    roi = Geometry::inflateRect(roi, options.searchPaddingL2);
    if (options.ensureTemplateFitsSearchRoi) {
        int maxW = 0;
        int maxH = 0;
        for (const LineModTemplateL2& tmpl : templatesL2) {
            maxW = std::max(maxW, tmpl.bboxL2.width);
            maxH = std::max(maxH, tmpl.bboxL2.height);
        }
        if (maxW > roi.width || maxH > roi.height) {
            const cv::Point2f c = candidate.rectangle2L2.center;
            const int w = std::max(roi.width, maxW + options.searchPaddingL2 * 2);
            const int h = std::max(roi.height, maxH + options.searchPaddingL2 * 2);
            roi = Geometry::rectFromCenterSize(c, cv::Size2f(static_cast<float>(w), static_cast<float>(h)));
        }
    }
    return Geometry::clipRect(roi, imageSize);
}

LineModTemplateLut selectTemplateFeatures(const TemplateModel& model,
                                          double angleDeg,
                                          const LineModLevel2Options& options)
{
    struct Record
    {
        LineModTemplateFeature feature;
        double priority = 0.0;
        bool coverage = false;
    };

    std::vector<Record> records;
    records.reserve(model.points.size());
    for (int i = 0; i < static_cast<int>(model.points.size()); ++i) {
        const ShapePoint& point = model.points[static_cast<size_t>(i)];
        if (!point.isValid() || point.weight <= 0.0f) {
            continue;
        }
        LineModTemplateFeature feature;
        feature.p0 = Geometry::rotateImagePointCCW(point.p, angleDeg);
        feature.normal = Geometry::normalized(Geometry::rotateImagePointCCW(point.n, angleDeg));
        feature.tangent = Geometry::normalized(Geometry::rotateImagePointCCW(point.t, angleDeg));
        feature.orientationBin = orientationBinFromNormal(feature.normal, options);
        if (feature.orientationBin < 0) {
            continue;
        }
        const double info = options.useInformationScore ? clamp01(point.informationScore) : clamp01(point.reliability);
        const double weightScale = options.minFeatureWeight + info * (options.maxFeatureWeight - options.minFeatureWeight);
        feature.weight = static_cast<float>(options.useFeatureWeights ? std::max(kEps, point.weight * weightScale) : 1.0);
        feature.informationScore = static_cast<float>(info);
        feature.polarity = point.polarity;
        feature.hasPolarity = point.polarity != 0;
        feature.contourId = point.contourId;
        feature.contourIndex = point.contourIndex;
        feature.sourcePointIndex = i;
        feature.valid = true;

        const double priority = 0.55 * info
            + 0.20 * clamp01(std::abs(point.curvature) / 0.25)
            + 0.15 * clamp01(point.cornerness)
            + 0.10 * clamp01(point.reliability);
        records.push_back({feature, priority, false});
    }

    std::set<int> selected;
    auto selectIndex = [&](int index, bool coverage) {
        if (index < 0 || index >= static_cast<int>(records.size())) {
            return;
        }
        selected.insert(index);
        records[static_cast<size_t>(index)].coverage = records[static_cast<size_t>(index)].coverage || coverage;
    };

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
        for (int bucket = 0; bucket < bucketCount; ++bucket) {
            int best = -1;
            double bestPriority = -1.0;
            for (int index : indices) {
                const ShapePoint& point = model.points[static_cast<size_t>(records[static_cast<size_t>(index)].feature.sourcePointIndex)];
                const double s = indices.empty() ? 0.0 : point.arcLength;
                const double maxS = std::max(1.0f, model.points[static_cast<size_t>(records[static_cast<size_t>(indices.back())].feature.sourcePointIndex)].arcLength);
                const int b = std::clamp(static_cast<int>(std::floor(s / maxS * bucketCount)), 0, bucketCount - 1);
                if (b == bucket && records[static_cast<size_t>(index)].priority > bestPriority) {
                    best = index;
                    bestPriority = records[static_cast<size_t>(index)].priority;
                }
            }
            selectIndex(best, true);
        }
    }

    std::vector<int> order(records.size());
    for (int i = 0; i < static_cast<int>(order.size()); ++i) {
        order[static_cast<size_t>(i)] = i;
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const Record& ra = records[static_cast<size_t>(a)];
        const Record& rb = records[static_cast<size_t>(b)];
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

    std::vector<int> selectedOrder(selected.begin(), selected.end());
    std::sort(selectedOrder.begin(), selectedOrder.end(), [&](int a, int b) {
        const Record& ra = records[static_cast<size_t>(a)];
        const Record& rb = records[static_cast<size_t>(b)];
        if (ra.coverage != rb.coverage) return ra.coverage > rb.coverage;
        if (std::abs(ra.priority - rb.priority) > 1.0e-9) return ra.priority > rb.priority;
        return ra.feature.sourcePointIndex < rb.feature.sourcePointIndex;
    });
    if (static_cast<int>(selectedOrder.size()) > options.maxTemplateFeatures) {
        selectedOrder.resize(static_cast<size_t>(options.maxTemplateFeatures));
    }
    std::sort(selectedOrder.begin(), selectedOrder.end(), [&](int a, int b) {
        const auto& fa = records[static_cast<size_t>(a)].feature;
        const auto& fb = records[static_cast<size_t>(b)].feature;
        if (fa.contourId != fb.contourId) return fa.contourId < fb.contourId;
        return fa.contourIndex < fb.contourIndex;
    });

    LineModTemplateLut lut;
    lut.angleDeg = angleDeg;
    for (int index : selectedOrder) {
        lut.features.push_back(records[static_cast<size_t>(index)].feature);
    }
    if (!lut.features.empty()) {
        float minX = lut.features.front().p0.x;
        float maxX = lut.features.front().p0.x;
        float minY = lut.features.front().p0.y;
        float maxY = lut.features.front().p0.y;
        for (const LineModTemplateFeature& feature : lut.features) {
            lut.totalWeight += feature.weight;
            minX = std::min(minX, feature.p0.x);
            maxX = std::max(maxX, feature.p0.x);
            minY = std::min(minY, feature.p0.y);
            maxY = std::max(maxY, feature.p0.y);
        }
        lut.bbox0 = {minX, minY, std::max(0.0f, maxX - minX), std::max(0.0f, maxY - minY)};
        lut.valid = lut.totalWeight > 0.0;
    }
    return lut;
}

std::vector<LineModTemplateL2> buildTemplatesL2(const LineModTemplateCache& cache,
                                                const Scale2D& level0ToLevel2)
{
    struct Key
    {
        int dx = 0;
        int dy = 0;
        int bin = 0;
        bool operator==(const Key& other) const { return dx == other.dx && dy == other.dy && bin == other.bin; }
    };
    struct Hash
    {
        size_t operator()(const Key& key) const
        {
            return (static_cast<size_t>(key.dx) * 73856093u)
                ^ (static_cast<size_t>(key.dy) * 19349663u)
                ^ (static_cast<size_t>(key.bin) * 83492791u);
        }
    };

    std::vector<LineModTemplateL2> output;
    output.reserve(cache.rotations.size());
    for (const LineModTemplateLut& rotation : cache.rotations) {
        LineModTemplateL2 tmpl;
        tmpl.angleDeg = rotation.angleDeg;
        std::unordered_map<Key, LineModTemplateL2::Feature, Hash> merged;
        for (const LineModTemplateFeature& feature0 : rotation.features) {
            if (!feature0.valid || feature0.orientationBin < 0) {
                continue;
            }
            const int dx = cvRound(feature0.p0.x * level0ToLevel2.sx);
            const int dy = cvRound(feature0.p0.y * level0ToLevel2.sy);
            Key key{dx, dy, feature0.orientationBin};
            auto it = merged.find(key);
            if (it == merged.end() || feature0.informationScore > it->second.informationScore) {
                LineModTemplateL2::Feature f;
                f.dx = dx;
                f.dy = dy;
                f.orientationBin = feature0.orientationBin;
                f.normal = feature0.normal;
                f.tangent = feature0.tangent;
                f.weight = feature0.weight;
                f.informationScore = feature0.informationScore;
                f.polarity = feature0.polarity;
                f.hasPolarity = feature0.hasPolarity;
                f.contourId = feature0.contourId;
                f.sourcePointIndex = feature0.sourcePointIndex;
                f.valid = true;
                merged[key] = f;
            } else {
                it->second.weight += feature0.weight * 0.25f;
            }
        }
        tmpl.features.reserve(merged.size());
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
            for (const auto& feature : tmpl.features) {
                tmpl.totalWeight += feature.weight;
                minX = std::min(minX, feature.dx);
                maxX = std::max(maxX, feature.dx);
                minY = std::min(minY, feature.dy);
                maxY = std::max(maxY, feature.dy);
            }
            tmpl.bboxL2 = {minX, minY, maxX - minX + 1, maxY - minY + 1};
            tmpl.valid = tmpl.totalWeight > 0.0;
        }
        output.push_back(std::move(tmpl));
    }
    return output;
}

void summarizeTemplateFeatures(const std::vector<LineModTemplateL2>& templatesL2,
                               int* minFeatures,
                               int* maxFeatures,
                               double* avgFeatures)
{
    if (minFeatures) *minFeatures = 0;
    if (maxFeatures) *maxFeatures = 0;
    if (avgFeatures) *avgFeatures = 0.0;
    if (templatesL2.empty()) {
        return;
    }
    int minValue = std::numeric_limits<int>::max();
    int maxValue = 0;
    qint64 total = 0;
    for (const LineModTemplateL2& tmpl : templatesL2) {
        const int count = static_cast<int>(tmpl.features.size());
        minValue = std::min(minValue, count);
        maxValue = std::max(maxValue, count);
        total += count;
    }
    if (minFeatures) *minFeatures = minValue == std::numeric_limits<int>::max() ? 0 : minValue;
    if (maxFeatures) *maxFeatures = maxValue;
    if (avgFeatures) *avgFeatures = static_cast<double>(total) / templatesL2.size();
}

Level2OrientationData buildOrientationData(const cv::Mat& gray2,
                                           const cv::Mat& edgeBinary2,
                                           const LineModLevel2Options& options)
{
    Level2OrientationData data;
    if (gray2.empty() || options.orientationBinCount <= 0) {
        return data;
    }
    cv::Mat gray8;
    if (gray2.type() == CV_8UC1) {
        gray8 = gray2;
    } else {
        gray2.convertTo(gray8, CV_8U);
    }
    cv::Sobel(gray8, data.gradX2, CV_32F, 1, 0, 3);
    cv::Sobel(gray8, data.gradY2, CV_32F, 0, 1, 3);
    cv::magnitude(data.gradX2, data.gradY2, data.gradMag2);
    data.edgeMask2 = normalizeEdgeBinary(edgeBinary2);
    data.quantized2 = cv::Mat(gray8.size(), CV_8UC1, cv::Scalar(kInvalidOrientation));
    const double range = orientationRangeDeg(options);
    const double binSize = range / options.orientationBinCount;
    for (int y = 0; y < gray8.rows; ++y) {
        const float* gx = data.gradX2.ptr<float>(y);
        const float* gy = data.gradY2.ptr<float>(y);
        const float* mag = data.gradMag2.ptr<float>(y);
        const uchar* edge = data.edgeMask2.empty() ? nullptr : data.edgeMask2.ptr<uchar>(y);
        uchar* q = data.quantized2.ptr<uchar>(y);
        for (int x = 0; x < gray8.cols; ++x) {
            if (options.requireEdgeBinary && edge && edge[x] == 0) {
                continue;
            }
            if (!std::isfinite(mag[x]) || mag[x] < options.gradientMagnitudeThreshold) {
                continue;
            }
            double angle = Geometry::normalizeAngleDeg(Geometry::radToDeg(std::atan2(-gy[x], gx[x])));
            if (range == 180.0 && angle >= 180.0) {
                angle -= 180.0;
            }
            q[x] = static_cast<uchar>(std::clamp(static_cast<int>(std::floor(angle / binSize)), 0, options.orientationBinCount - 1));
        }
    }

    data.responseMaps.resize(static_cast<size_t>(options.orientationBinCount));
    for (int bin = 0; bin < options.orientationBinCount; ++bin) {
        cv::Mat mask(gray8.size(), CV_8UC1, cv::Scalar(0));
        for (int y = 0; y < data.quantized2.rows; ++y) {
            const uchar* q = data.quantized2.ptr<uchar>(y);
            uchar* row = mask.ptr<uchar>(y);
            for (int x = 0; x < data.quantized2.cols; ++x) {
                if (q[x] == kInvalidOrientation) {
                    continue;
                }
                if (circularBinDistance(bin, static_cast<int>(q[x]), options.orientationBinCount) <= options.orientationBinTolerance) {
                    row[x] = 255;
                }
            }
        }
        if (options.spatialSpreadRadius > 0) {
            const int k = options.spatialSpreadRadius * 2 + 1;
            cv::dilate(mask, mask, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(k, k)));
        }
        data.responseMaps[static_cast<size_t>(bin)] = std::move(mask);
    }
    data.valid = !data.responseMaps.empty();
    return data;
}

double evaluateLineModAt(const Level2OrientationData& data,
                         const LineModTemplateL2& tmpl,
                         cv::Point2f centerL2,
                         qint64* pointEvaluations = nullptr)
{
    if (!data.valid || !tmpl.valid || tmpl.totalWeight <= 0.0) {
        return 0.0;
    }
    const int cx = cvRound(centerL2.x);
    const int cy = cvRound(centerL2.y);
    double numerator = 0.0;
    for (const LineModTemplateL2::Feature& feature : tmpl.features) {
        if (pointEvaluations) {
            ++(*pointEvaluations);
        }
        const int x = cx + feature.dx;
        const int y = cy + feature.dy;
        double response = 0.0;
        if (feature.orientationBin >= 0
            && feature.orientationBin < static_cast<int>(data.responseMaps.size())
            && y >= 0 && y < data.responseMaps[static_cast<size_t>(feature.orientationBin)].rows
            && x >= 0 && x < data.responseMaps[static_cast<size_t>(feature.orientationBin)].cols) {
            response = data.responseMaps[static_cast<size_t>(feature.orientationBin)].ptr<uchar>(y)[x] > 0 ? 1.0 : 0.0;
        }
        numerator += static_cast<double>(feature.weight) * response;
    }
    return clamp01(numerator / tmpl.totalWeight);
}

std::vector<LineModL2Peak> searchWindow(const Level2OrientationData& data,
                                        const LineModTemplateL2& tmpl,
                                        const cv::Rect& roi,
                                        int angleIndex,
                                        int step,
                                        double threshold,
                                        qint64* pointEvaluations)
{
    std::vector<LineModL2Peak> peaks;
    if (roi.empty() || step <= 0) {
        return peaks;
    }
    for (int y = roi.y; y < roi.y + roi.height; y += step) {
        for (int x = roi.x; x < roi.x + roi.width; x += step) {
            const double score = evaluateLineModAt(data, tmpl, {static_cast<float>(x), static_cast<float>(y)}, pointEvaluations);
            if (score >= threshold) {
                LineModL2Peak peak;
                peak.centerL2 = {static_cast<float>(x), static_cast<float>(y)};
                peak.angleDeg = tmpl.angleDeg;
                peak.angleIndex = angleIndex;
                peak.score = score;
                peak.valid = true;
                peaks.push_back(peak);
            }
        }
    }
    return peaks;
}

void appendRefinedPeaks(std::vector<LineModL2Peak>& out,
                        const Level2OrientationData& data,
                        const LineModTemplateL2& tmpl,
                        const LineModL2Peak& seed,
                        const cv::Rect& searchRoi,
                        int radius,
                        int step,
                        double threshold,
                        qint64* pointEvaluations)
{
    cv::Rect window(cvRound(seed.centerL2.x) - radius,
                    cvRound(seed.centerL2.y) - radius,
                    radius * 2 + 1,
                    radius * 2 + 1);
    window &= searchRoi;
    std::vector<LineModL2Peak> peaks = searchWindow(data, tmpl, window, seed.angleIndex, step, threshold, pointEvaluations);
    out.insert(out.end(), peaks.begin(), peaks.end());
}

double angleDiffDeg(double a, double b)
{
    return std::abs(Geometry::angleDiffDeg(a, b));
}

std::vector<LineModL2Peak> nmsPeaks(std::vector<LineModL2Peak> peaks,
                                    const TemplateModel& model,
                                    const Scale2D& level0ToLevel2,
                                    const LineModLevel2Options& options)
{
    std::sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) {
        if (std::abs(a.score - b.score) > 1.0e-9) return a.score > b.score;
        if (a.angleIndex != b.angleIndex) return a.angleIndex < b.angleIndex;
        if (a.centerL2.y != b.centerL2.y) return a.centerL2.y < b.centerL2.y;
        return a.centerL2.x < b.centerL2.x;
    });

    const Rectangle2f templateRect = model.contourModel.rectangle2.isValid() ? model.contourModel.rectangle2 : model.rectangle2;
    const double shortSideL2 = rectangle2ShortSide(templateRect) * std::max(1.0e-6, std::min(level0ToLevel2.sx, level0ToLevel2.sy));
    const double centerThreshold = std::max(3.0, 0.35 * shortSideL2);
    std::vector<LineModL2Peak> output;
    for (const LineModL2Peak& peak : peaks) {
        bool duplicate = false;
        for (const LineModL2Peak& kept : output) {
            const double dx = peak.centerL2.x - kept.centerL2.x;
            const double dy = peak.centerL2.y - kept.centerL2.y;
            if (std::sqrt(dx * dx + dy * dy) <= centerThreshold && angleDiffDeg(peak.angleDeg, kept.angleDeg) <= options.angleStepDeg) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            output.push_back(peak);
            if (static_cast<int>(output.size()) >= options.maxPeaksPerRoi) {
                break;
            }
        }
    }
    return output;
}

LineModTemplateL2 mirroredTemplate(const LineModTemplateL2& tmpl,
                                   bool mirrorX,
                                   const LineModLevel2Options& options)
{
    LineModTemplateL2 mirror = tmpl;
    mirror.features.clear();
    mirror.totalWeight = 0.0;
    mirror.valid = false;
    mirror.features.reserve(tmpl.features.size());
    for (LineModTemplateL2::Feature feature : tmpl.features) {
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
        feature.orientationBin = orientationBinFromNormal(feature.normal, options);
        if (feature.orientationBin < 0) {
            continue;
        }
        mirror.totalWeight += feature.weight;
        mirror.features.push_back(feature);
    }
    mirror.valid = mirror.totalWeight > 0.0 && !mirror.features.empty();
    return mirror;
}

double mirrorScore(const Level2OrientationData& data,
                   const LineModTemplateL2& tmpl,
                   const LineModL2Peak& peak,
                   const LineModLevel2Options& options)
{
    double best = 0.0;
    if (options.mirrorMode == LineModLevel2Options::MirrorMode::MirrorX
        || options.mirrorMode == LineModLevel2Options::MirrorMode::Both) {
        best = std::max(best, evaluateLineModAt(data, mirroredTemplate(tmpl, true, options), peak.centerL2));
    }
    if (options.mirrorMode == LineModLevel2Options::MirrorMode::MirrorY
        || options.mirrorMode == LineModLevel2Options::MirrorMode::Both) {
        best = std::max(best, evaluateLineModAt(data, mirroredTemplate(tmpl, false, options), peak.centerL2));
    }
    return best;
}

} // namespace

ValidationResult LineModLevel2Options::validate(const std::string& prefix) const
{
    ValidationResult result;
    const QString p = QString::fromStdString(prefix);
    if (angleStepDeg <= 0.0) result.addError(p + QStringLiteral(".angleStepDeg must be > 0"));
    if (std::abs(angleStepDeg - 1.0) > 1.0e-6) result.addWarning(p + QStringLiteral(".angleStepDeg is expected to be 1"));
    if (orientationBinCount < 4) result.addError(p + QStringLiteral(".orientationBinCount must be >= 4"));
    if (orientationBinTolerance < 0) result.addError(p + QStringLiteral(".orientationBinTolerance must be >= 0"));
    if (spatialSpreadRadius < 0) result.addError(p + QStringLiteral(".spatialSpreadRadius must be >= 0"));
    if (maxTemplateFeatures <= 0) result.addError(p + QStringLiteral(".maxTemplateFeatures must be > 0"));
    if (!(lowScoreStepPx >= midScoreStepPx && midScoreStepPx >= highScoreStepPx && highScoreStepPx >= strongScoreStepPx && strongScoreStepPx >= 1)) {
        result.addError(p + QStringLiteral(".steps must satisfy low >= mid >= high >= strong >= 1"));
    }
    if (!(lowScoreThreshold <= midScoreThreshold && midScoreThreshold <= highScoreThreshold && highScoreThreshold <= strongScoreThreshold)) {
        result.addError(p + QStringLiteral(".thresholds must be ascending"));
    }
    if (localMaxWindowSize < 3 || localMaxWindowSize % 2 == 0) result.addError(p + QStringLiteral(".localMaxWindowSize must be odd and >= 3"));
    if (maxPeaksPerRoi <= 0) result.addError(p + QStringLiteral(".maxPeaksPerRoi must be > 0"));
    if (minAcceptScore < 0.0 || minAcceptScore > 1.0) result.addError(p + QStringLiteral(".minAcceptScore must be in [0,1]"));
    if (minMirrorSeparation < 0.0) result.addError(p + QStringLiteral(".minMirrorSeparation must be >= 0"));
    if (minNormalToMirrorRatio < 1.0) result.addError(p + QStringLiteral(".minNormalToMirrorRatio must be >= 1"));
    if (orientationMode == OrientationMode::Directed && useAbsDot) result.addError(p + QStringLiteral(".useAbsDot must be false in directed mode"));
    if (minFeatureWeight <= 0.0 || maxFeatureWeight < minFeatureWeight) result.addError(p + QStringLiteral(".feature weight range is invalid"));
    return result;
}

LineModTemplateCache buildLineModTemplateCache(const TemplateModel& model, const LineModLevel2Options& options)
{
    LineModTemplateCache cache;
    cache.angleStepDeg = options.angleStepDeg;
    cache.orientationBinCount = options.orientationBinCount;
    const int rotationCount = static_cast<int>(std::round(360.0 / std::max(options.angleStepDeg, 1.0e-6)));
    cache.rotations.reserve(static_cast<size_t>(rotationCount));
    for (int i = 0; i < rotationCount; ++i) {
        cache.rotations.push_back(selectTemplateFeatures(model, static_cast<double>(i) * cache.angleStepDeg, options));
    }
    cache.valid = static_cast<int>(cache.rotations.size()) == rotationCount
        && std::all_of(cache.rotations.begin(), cache.rotations.end(), [](const LineModTemplateLut& lut) { return lut.valid && !lut.features.empty(); });
    return cache;
}

LineModLevel2Matcher::LineModLevel2Matcher()
    : params_(ShapeMatchParams::defaultParams())
{
}

LineModLevel2Matcher::LineModLevel2Matcher(const ShapeMatchParams& params)
    : params_(params)
{
}

void LineModLevel2Matcher::setParams(const ShapeMatchParams& params)
{
    params_ = params;
}

const ShapeMatchParams& LineModLevel2Matcher::params() const
{
    return params_;
}

LineModLevel2Result LineModLevel2Matcher::match(const TemplateModel& templateModel,
                                                const ImagePreprocessResult& preprocessResult,
                                                const std::vector<Candidate>& rectangleCandidates,
                                                const LineModLevel2Options& options) const
{
    QElapsedTimer totalTimer;
    totalTimer.start();
    LineModLevel2Result result;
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
        result.message = "invalid linemod inputs";
        return result;
    }

    const cv::Mat edgeBinary2 = normalizeEdgeBinary(preprocessResult.level2.edgeBinary2.empty()
        ? preprocessResult.level2.edge2
        : preprocessResult.level2.edgeBinary2);

    QElapsedTimer stageTimer;
    stageTimer.start();
    result.orientationData = buildOrientationData(preprocessResult.pyramid.gray2, edgeBinary2, options);
    result.profile.orientationBuildMs = stageTimer.nsecsElapsed() / 1000000.0;
    if (!result.orientationData.valid) {
        result.message = "failed to build orientation response maps";
        return result;
    }

    stageTimer.restart();
    const bool canUsePrecomputedCache = templateModel.lineModCache.valid
        && templateModel.lineModCache.orientationBinCount == options.orientationBinCount
        && std::abs(templateModel.lineModCache.angleStepDeg - options.angleStepDeg) <= 1.0e-6;
    LineModTemplateCache cache = canUsePrecomputedCache ? templateModel.lineModCache : buildLineModTemplateCache(templateModel, options);
    std::vector<LineModTemplateL2> templatesL2 = buildTemplatesL2(cache, preprocessResult.pyramid.geometry.level0ToLevel2);
    result.profile.templateL2BuildMs = stageTimer.nsecsElapsed() / 1000000.0;
    result.profile.orientationBinCount = options.orientationBinCount;
    summarizeTemplateFeatures(templatesL2,
                              &result.profile.templateFeatureMin,
                              &result.profile.templateFeatureMax,
                              &result.profile.templateFeatureAvg);
    if (templatesL2.empty()) {
        result.message = "no linemod templates";
        return result;
    }

    result.profile.rectangleCandidateCount = static_cast<int>(rectangleCandidates.size());
    QElapsedTimer searchTimer;
    searchTimer.start();
    for (const Candidate& source : rectangleCandidates) {
        QElapsedTimer candidateTimer;
        candidateTimer.start();
        LineModL2CandidateData data;
        data.candidateId = source.id;
        data.rectangle2L2 = source.rectangle2L2;
        data.rectangle2_0 = source.rectangle2_0;
        data.searchRoiL2 = searchRoiForCandidate(source, templatesL2, preprocessResult.pyramid.gray2.size(), options);

        LineModL2CandidateProfile profile;
        profile.candidateId = source.id;
        profile.contourId = source.contourId;
        profile.searchRoiL2 = data.searchRoiL2;
        profile.angleCount = static_cast<int>(templatesL2.size());
        summarizeTemplateFeatures(templatesL2, &profile.featureCountMin, &profile.featureCountMax, &profile.featureCountAvg);

        if (data.searchRoiL2.empty()) {
            Candidate rejected = source;
            rejected.rejected = true;
            rejected.rejectReason = QStringLiteral("linemod search roi empty");
            result.rejectedCandidates.push_back(std::move(rejected));
            data.message = "search roi empty";
            profile.message = data.message;
            result.candidateData.push_back(std::move(data));
            result.profile.candidates.push_back(profile);
            continue;
        }

        qint64 pointEvaluations = 0;
        std::vector<LineModL2Peak> peaks;
        for (int angleIndex = 0; angleIndex < static_cast<int>(templatesL2.size()); ++angleIndex) {
            const LineModTemplateL2& tmpl = templatesL2[static_cast<size_t>(angleIndex)];
            std::vector<LineModL2Peak> coarse = searchWindow(result.orientationData, tmpl, data.searchRoiL2, angleIndex,
                                                             options.lowScoreStepPx, options.lowScoreThreshold, &pointEvaluations);
            std::sort(coarse.begin(), coarse.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
            if (static_cast<int>(coarse.size()) > options.maxCoarsePeaksPerAngle) {
                coarse.resize(static_cast<size_t>(options.maxCoarsePeaksPerAngle));
            }
            data.coarsePeaks.insert(data.coarsePeaks.end(), coarse.begin(), coarse.end());
            for (const LineModL2Peak& seed : coarse) {
                if (seed.score >= options.lowScoreThreshold) {
                    appendRefinedPeaks(data.refinedPeaks, result.orientationData, tmpl, seed, data.searchRoiL2,
                                       options.refineWindowRadiusPx, options.midScoreStepPx, options.midScoreThreshold, &pointEvaluations);
                }
                if (seed.score >= options.midScoreThreshold) {
                    appendRefinedPeaks(data.refinedPeaks, result.orientationData, tmpl, seed, data.searchRoiL2,
                                       options.refineWindowRadiusPx, options.highScoreStepPx, options.highScoreThreshold, &pointEvaluations);
                }
                if (seed.score >= options.strongScoreThreshold) {
                    appendRefinedPeaks(data.refinedPeaks, result.orientationData, tmpl, seed, data.searchRoiL2,
                                       options.strongRefineWindowRadiusPx, options.strongScoreStepPx, options.strongScoreThreshold, &pointEvaluations);
                }
            }
        }
        peaks = data.refinedPeaks.empty() ? data.coarsePeaks : data.refinedPeaks;
        peaks.erase(std::remove_if(peaks.begin(), peaks.end(), [&](const LineModL2Peak& peak) { return peak.score < options.minAcceptScore; }), peaks.end());
        std::vector<LineModL2Peak> accepted = nmsPeaks(peaks, templateModel, preprocessResult.pyramid.geometry.level0ToLevel2, options);
        for (LineModL2Peak& peak : accepted) {
            const LineModTemplateL2& tmpl = templatesL2[static_cast<size_t>(std::clamp(peak.angleIndex, 0, static_cast<int>(templatesL2.size()) - 1))];
            peak.normalScore = peak.score;
            peak.mirrorScore = options.enableMirrorRejection ? mirrorScore(result.orientationData, tmpl, peak, options) : 0.0;
            peak.mirrorSeparation = peak.normalScore - peak.mirrorScore;
            const bool ratioReject = peak.normalScore / std::max(peak.mirrorScore, 1.0e-6) < options.minNormalToMirrorRatio;
            if (options.enableMirrorRejection
                && ((options.rejectIfMirrorBetter && peak.mirrorScore >= peak.normalScore)
                    || peak.mirrorSeparation < options.minMirrorSeparation
                    || ratioReject)) {
                peak.mirrorRejected = true;
                peak.rejectReason = "mirror score too close or better";
                data.rejectedPeaks.push_back(peak);
                continue;
            }

            Candidate candidate = source;
            candidate.id = source.id * 1000 + static_cast<int>(data.acceptedPeaks.size());
            candidate.lineModPoseL2 = {peak.centerL2.x, peak.centerL2.y, Geometry::normalizeAngleDeg(peak.angleDeg), peak.score, true};
            candidate.lineModPose0.x = Geometry::mapPoint(peak.centerL2, preprocessResult.pyramid.geometry.level2ToLevel0).x;
            candidate.lineModPose0.y = Geometry::mapPoint(peak.centerL2, preprocessResult.pyramid.geometry.level2ToLevel0).y;
            candidate.lineModPose0.angleDeg = Geometry::normalizeAngleDeg(peak.angleDeg);
            candidate.lineModPose0.score = peak.score;
            candidate.lineModPose0.valid = true;
            candidate.initPose0 = candidate.lineModPose0;
            candidate.lineModScore = peak.score;
            candidate.lineModNormalScore = peak.normalScore;
            candidate.lineModMirrorScore = peak.mirrorScore;
            candidate.lineModMirrorSeparation = peak.mirrorSeparation;
            candidate.lineModAngleIndex = peak.angleIndex;
            candidate.hasLineModPose = true;
            candidate.responseScore = std::max(candidate.responseScore, peak.score);
            result.candidatesWithLineModPose.push_back(candidate);
            data.acceptedPeaks.push_back(peak);
        }
        if (data.acceptedPeaks.empty()) {
            Candidate rejected = source;
            rejected.rejected = true;
            rejected.rejectReason = data.rejectedPeaks.empty()
                ? QStringLiteral("no linemod peak above threshold")
                : QString::fromStdString(data.rejectedPeaks.front().rejectReason);
            result.rejectedCandidates.push_back(std::move(rejected));
        }
        profile.pointEvaluations = pointEvaluations;
        profile.acceptedPeakCount = static_cast<int>(data.acceptedPeaks.size());
        for (const LineModL2Peak& peak : data.acceptedPeaks) {
            profile.bestPeakScore = std::max(profile.bestPeakScore, peak.score);
        }
        profile.searchMs = candidateTimer.nsecsElapsed() / 1000000.0;
        profile.message = data.acceptedPeaks.empty() ? "no accepted linemod peak" : "ok";
        data.ok = !data.acceptedPeaks.empty();
        data.message = profile.message;
        result.profile.pointEvaluations += pointEvaluations;
        result.profile.candidates.push_back(profile);
        result.candidateData.push_back(std::move(data));
    }
    result.profile.searchMs = searchTimer.nsecsElapsed() / 1000000.0;
    result.profile.acceptedCandidateCount = static_cast<int>(result.candidatesWithLineModPose.size());
    result.profile.rejectedCandidateCount = static_cast<int>(result.rejectedCandidates.size());
    result.elapsedMs = totalTimer.nsecsElapsed() / 1000000.0;
    result.ok = true;
    result.message = result.candidatesWithLineModPose.empty() ? "no linemod poses" : "ok";
    return result;
}

bool lineModLevel2MatcherSelfTest(QString* errorMessage)
{
    LineModLevel2Options options;
    options.angleStepDeg = 1.0;
    ValidationResult validation = options.validate();
    if (!validation.ok) {
        if (errorMessage) *errorMessage = validation.message();
        return false;
    }
    cv::Mat gray(32, 32, CV_8UC1, cv::Scalar(0));
    cv::line(gray, {4, 16}, {28, 16}, cv::Scalar(255), 1);
    cv::Mat edge;
    cv::Canny(gray, edge, 10, 30);
    Level2OrientationData data = buildOrientationData(gray, edge, options);
    if (!data.valid || data.responseMaps.size() != static_cast<size_t>(options.orientationBinCount)) {
        if (errorMessage) *errorMessage = QStringLiteral("LineMod orientation data self-test failed");
        return false;
    }
    TemplateModel model;
    model.valid = true;
    for (int x = -12; x <= 12; ++x) {
        ShapePoint point;
        point.p = {static_cast<float>(x), 0.0f};
        point.n = {0.0f, -1.0f};
        point.t = {1.0f, 0.0f};
        point.weight = 1.0f;
        point.reliability = 1.0f;
        point.informationScore = 1.0f;
        point.contourId = 0;
        point.contourIndex = x + 12;
        point.arcLength = static_cast<float>(x + 12);
        point.normalizeDirections();
        model.points.push_back(point);
    }
    const LineModTemplateCache cache = buildLineModTemplateCache(model, options);
    if (!cache.valid || cache.rotations.size() != 360 || std::abs(cache.angleStepDeg - 1.0) > 1.0e-6) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("LineMod 360 rotation cache self-test failed: valid=%1 rotations=%2 angleStep=%3")
                .arg(cache.valid)
                .arg(static_cast<int>(cache.rotations.size()))
                .arg(cache.angleStepDeg);
        }
        return false;
    }
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

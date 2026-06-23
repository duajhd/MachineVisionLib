#include "VisionTools/Matching/PyramidShapeMatcher.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QElapsedTimer>

#include <opencv2/imgproc.hpp>
#include <opencv2/core/utility.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr uchar kInvalidBin = 255;
constexpr double kLevel3StrongEdgeLowScale = 1.5;
constexpr double kLevel3StrongEdgeHighScale = 1.5;
constexpr double kLevel3SimilarSideRatioMin = 0.75;
constexpr double kLevel3SimilarSideRatioMax = 1.35;
constexpr double kLevel2RefineAngleRangeDeg = 15.0;
constexpr double kLevel1RefineAngleRangeDeg = 8.0;
constexpr double kLevel3SimilarAngleRangeDeg = 15.0;

struct LevelData
{
    cv::Mat gray;
    cv::Mat edge;
    cv::Mat bins;
    cv::Mat responseMask;
    Scale2D toLevel0;
    Scale2D fromLevel0;
};

struct TemplateFeature
{
    cv::Point2f p0;
    cv::Point2f normal;
    float weight = 1.0f;
};

struct RotatedFeature
{
    int dx = 0;
    int dy = 0;
    int bin = -1;
    float weight = 1.0f;
};

struct RotatedTemplate
{
    double angleDeg = 0.0;
    std::vector<RotatedFeature> features;
    cv::Rect bbox;
    double totalWeight = 0.0;
};

struct Peak
{
    cv::Point2f center;
    double angleDeg = 0.0;
    double score = 0.0;
    int contourId = -1;
};

struct SearchRoiTrace
{
    int evaluatedPoseCount = 0;
    double bestScore = 0.0;
    cv::Point2f bestCenter;
    double bestAngleDeg = 0.0;
};

double elapsedMsSince(const QElapsedTimer& timer)
{
    return timer.nsecsElapsed() / 1000000.0;
}

bool ratioInRange(double value, double reference, double minRatio, double maxRatio)
{
    if (!std::isfinite(value) || !std::isfinite(reference) || reference <= 1.0e-9) {
        return false;
    }
    const double ratio = value / reference;
    return ratio >= minRatio && ratio <= maxRatio;
}

bool rectangleSizeSimilar(const Rectangle2f& candidate, const Rectangle2f& reference)
{
    return candidate.isValid()
        && reference.isValid()
        && ratioInRange(rectangle2LongSide(candidate),
                        rectangle2LongSide(reference),
                        kLevel3SimilarSideRatioMin,
                        kLevel3SimilarSideRatioMax)
        && ratioInRange(rectangle2ShortSide(candidate),
                        rectangle2ShortSide(reference),
                        kLevel3SimilarSideRatioMin,
                        kLevel3SimilarSideRatioMax);
}

double histogramEntropyRatio(const std::vector<float>& hist)
{
    double sum = 0.0;
    for (float value : hist) {
        if (value > 0.0f && std::isfinite(value)) {
            sum += value;
        }
    }
    if (sum <= 1.0e-9 || hist.size() < 2) {
        return 0.0;
    }
    double entropy = 0.0;
    for (float value : hist) {
        if (value <= 0.0f || !std::isfinite(value)) {
            continue;
        }
        const double p = static_cast<double>(value) / sum;
        entropy -= p * std::log(p);
    }
    return entropy / std::log(static_cast<double>(hist.size()));
}

bool hasIsotropicPointDistribution(const TemplateModel& model)
{
    if (model.points.size() < 24) {
        return false;
    }
    double xx = 0.0;
    double xy = 0.0;
    double yy = 0.0;
    int count = 0;
    for (const ShapePoint& point : model.points) {
        if (!point.isValid()) {
            continue;
        }
        xx += static_cast<double>(point.p.x) * static_cast<double>(point.p.x);
        xy += static_cast<double>(point.p.x) * static_cast<double>(point.p.y);
        yy += static_cast<double>(point.p.y) * static_cast<double>(point.p.y);
        ++count;
    }
    if (count < 24) {
        return false;
    }
    xx /= static_cast<double>(count);
    xy /= static_cast<double>(count);
    yy /= static_cast<double>(count);
    const double trace = xx + yy;
    const double det = xx * yy - xy * xy;
    const double disc = std::max(0.0, trace * trace * 0.25 - det);
    const double root = std::sqrt(disc);
    const double lambdaMax = trace * 0.5 + root;
    const double lambdaMin = trace * 0.5 - root;
    if (lambdaMin <= 1.0e-9) {
        return false;
    }
    return lambdaMax / lambdaMin <= 1.12;
}

bool isRotationAmbiguousTemplate(const TemplateModel& model)
{
    const Rectangle2f rect = model.rectangle2.isValid()
        ? model.rectangle2
        : makeRectangle2FromAxisAlignedRect(model.bbox0);
    if (!rect.isValid() || rectangle2Aspect(rect) > 1.08) {
        return false;
    }
    return hasIsotropicPointDistribution(model) && histogramEntropyRatio(model.orientationHist) >= 0.92;
}

cv::Mat toGray8(const cv::Mat& input)
{
    if (input.empty()) {
        return {};
    }
    cv::Mat gray;
    if (input.channels() == 1) {
        gray = input;
    } else if (input.channels() == 3) {
        cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
    } else if (input.channels() == 4) {
        cv::cvtColor(input, gray, cv::COLOR_BGRA2GRAY);
    } else {
        return {};
    }
    if (gray.type() == CV_8UC1) {
        return gray.clone();
    }
    cv::Mat gray8;
    gray.convertTo(gray8, CV_8U);
    return gray8;
}

std::vector<cv::Mat> buildMeanPyramid(const cv::Mat& gray0)
{
    std::vector<cv::Mat> levels;
    levels.reserve(4);
    levels.push_back(gray0.clone());
    for (int i = 1; i < 4; ++i) {
        const cv::Mat& prev = levels.back();
        const cv::Size nextSize(std::max(1, (prev.cols + 1) / 2), std::max(1, (prev.rows + 1) / 2));
        cv::Mat next;
        cv::resize(prev, next, nextSize, 0.0, 0.0, cv::INTER_AREA);
        levels.push_back(std::move(next));
    }
    return levels;
}

int orientationBin(const cv::Point2f& normal, int binCount)
{
    if (!std::isfinite(normal.x) || !std::isfinite(normal.y) || Geometry::norm(normal) <= 1.0e-6) {
        return -1;
    }
    const cv::Point2f n = Geometry::normalized(normal);
    double angle = Geometry::normalizeAngleDeg(Geometry::radToDeg(std::atan2(-n.y, n.x)));
    if (angle >= 180.0) {
        angle -= 180.0;
    }
    return std::clamp(static_cast<int>(std::floor(angle / 180.0 * binCount)), 0, binCount - 1);
}

int binDistance(int a, int b, int count)
{
    const int d = std::abs(a - b);
    return std::min(d, count - d);
}

LevelData makeLevelGeometry(const cv::Mat& gray, cv::Size fullLevelSize, cv::Size level0Size)
{
    LevelData data;
    data.gray = gray;
    data.toLevel0 = {static_cast<double>(level0Size.width) / std::max(1, fullLevelSize.width),
                     static_cast<double>(level0Size.height) / std::max(1, fullLevelSize.height)};
    data.fromLevel0 = {static_cast<double>(fullLevelSize.width) / std::max(1, level0Size.width),
                       static_cast<double>(fullLevelSize.height) / std::max(1, level0Size.height)};
    return data;
}

LevelData makeLevelGeometry(const cv::Mat& gray, cv::Size level0Size)
{
    return makeLevelGeometry(gray, gray.size(), level0Size);
}

cv::Vec2i bitForBin(int bin)
{
    cv::Vec2i bit(0, 0);
    if (bin < 0 || bin >= 64) {
        return bit;
    }
    const uint32_t value = uint32_t{1} << static_cast<uint32_t>(bin % 32);
    bit[bin / 32] = static_cast<int>(value);
    return bit;
}

cv::Vec2i softMaskForBin(int bin, int binCount)
{
    cv::Vec2i mask(0, 0);
    if (bin < 0 || binCount <= 0) {
        return mask;
    }
    const int prev = (bin + binCount - 1) % binCount;
    const int next = (bin + 1) % binCount;
    for (int candidate : {prev, bin, next}) {
        const cv::Vec2i bit = bitForBin(candidate);
        mask[0] |= bit[0];
        mask[1] |= bit[1];
    }
    return mask;
}

void orMaskAt(cv::Mat& responseMask, int x, int y, const cv::Vec2i& mask)
{
    cv::Vec2i& cell = responseMask.at<cv::Vec2i>(y, x);
    cell[0] |= mask[0];
    cell[1] |= mask[1];
}

bool containsBin(const cv::Vec2i& responseMask, int bin)
{
    const cv::Vec2i bit = bitForBin(bin);
    return ((responseMask[0] & bit[0]) != 0) || ((responseMask[1] & bit[1]) != 0);
}

void buildLevelResponses(LevelData& data,
                         const ShapeMatchParams& params,
                         const PyramidShapeMatchOptions& options,
                         int pyramidLevel)
{
    const cv::Mat& gray = data.gray;
    data.edge.release();
    data.bins.release();
    data.responseMask.release();
    if (gray.empty()) {
        return;
    }

    cv::Mat blurred;
    if (params.contourCoarse.gaussianSigma > 0.0) {
        cv::GaussianBlur(gray, blurred, cv::Size(3, 3), params.contourCoarse.gaussianSigma);
    } else {
        blurred = gray;
    }
    const bool strongLevel3Edges = pyramidLevel == 3;
    const double cannyLow = params.contourCoarse.cannyLow
        * (strongLevel3Edges ? kLevel3StrongEdgeLowScale : 1.0);
    const double cannyHigh = params.contourCoarse.cannyHigh
        * (strongLevel3Edges ? kLevel3StrongEdgeHighScale : 1.0);
    cv::Canny(blurred, data.edge, cannyLow, cannyHigh);

    cv::Mat gx;
    cv::Mat gy;
    cv::Mat gradMag;
    cv::Sobel(blurred, gx, CV_32F, 1, 0, 3);
    cv::Sobel(blurred, gy, CV_32F, 0, 1, 3);
    cv::magnitude(gx, gy, gradMag);
    if (strongLevel3Edges) {
        for (int y = 0; y < data.edge.rows; ++y) {
            uchar* edgeRow = data.edge.ptr<uchar>(y);
            const float* magRow = gradMag.ptr<float>(y);
            for (int x = 0; x < data.edge.cols; ++x) {
                if (edgeRow[x] != 0 && magRow[x] < cannyHigh) {
                    edgeRow[x] = 0;
                }
            }
        }
    }
    data.bins = cv::Mat(gray.size(), CV_8UC1, cv::Scalar(kInvalidBin));
    for (int y = 0; y < gray.rows; ++y) {
        const float* gxRow = gx.ptr<float>(y);
        const float* gyRow = gy.ptr<float>(y);
        const uchar* edgeRow = data.edge.ptr<uchar>(y);
        uchar* binRow = data.bins.ptr<uchar>(y);
        for (int x = 0; x < gray.cols; ++x) {
            if (edgeRow[x] == 0) {
                continue;
            }
            const int bin = orientationBin({gxRow[x], gyRow[x]}, options.orientationBinCount);
            if (bin >= 0) {
                binRow[x] = static_cast<uchar>(bin);
            }
        }
    }

    data.responseMask = cv::Mat(gray.size(), CV_32SC2, cv::Scalar(0, 0));
    const int spreadRadius = std::max(0, options.responseSpreadRadius);
    for (int y = 0; y < data.bins.rows; ++y) {
        const uchar* bins = data.bins.ptr<uchar>(y);
        for (int x = 0; x < data.bins.cols; ++x) {
            const uchar bin = bins[x];
            if (bin != kInvalidBin) {
                const cv::Vec2i mask = softMaskForBin(static_cast<int>(bin), options.orientationBinCount);
                for (int yy = std::max(0, y - spreadRadius); yy <= std::min(data.bins.rows - 1, y + spreadRadius); ++yy) {
                    for (int xx = std::max(0, x - spreadRadius); xx <= std::min(data.bins.cols - 1, x + spreadRadius); ++xx) {
                        orMaskAt(data.responseMask, xx, yy, mask);
                    }
                }
            }
        }
    }
}

void releaseLevelResponses(LevelData& data)
{
    data.edge.release();
    data.bins.release();
    data.responseMask.release();
}

std::vector<TemplateFeature> selectTemplateFeatures(const TemplateModel& model, int maxCount)
{
    std::vector<int> order(model.points.size());
    for (int i = 0; i < static_cast<int>(order.size()); ++i) {
        order[static_cast<size_t>(i)] = i;
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const ShapePoint& pa = model.points[static_cast<size_t>(a)];
        const ShapePoint& pb = model.points[static_cast<size_t>(b)];
        if (std::abs(pa.informationScore - pb.informationScore) > 1.0e-6f) return pa.informationScore > pb.informationScore;
        if (std::abs(pa.weight - pb.weight) > 1.0e-6f) return pa.weight > pb.weight;
        if (std::abs(pa.reliability - pb.reliability) > 1.0e-6f) return pa.reliability > pb.reliability;
        if (std::abs(pa.gradMag - pb.gradMag) > 1.0e-6f) return pa.gradMag > pb.gradMag;
        if (pa.contourId != pb.contourId) return pa.contourId < pb.contourId;
        return pa.contourIndex < pb.contourIndex;
    });
    if (maxCount > 0 && static_cast<int>(order.size()) > maxCount) {
        order.resize(static_cast<size_t>(maxCount));
    }
    std::vector<TemplateFeature> features;
    features.reserve(order.size());
    for (int index : order) {
        const ShapePoint& point = model.points[static_cast<size_t>(index)];
        if (!point.isValid() || point.weight <= 0.0f) {
            continue;
        }
        features.push_back({point.p, point.n, point.weight});
    }
    return features;
}

int adaptiveTemplatePointCount(const TemplateModel& model, const PyramidShapeMatchOptions& options)
{
    const int available = static_cast<int>(model.points.size());
    if (available <= options.adaptiveTemplatePointMin) {
        return std::max(16, available);
    }
    const double area = model.rectangle2.isValid()
        ? rectangle2Area(model.rectangle2)
        : static_cast<double>(std::max(1, model.bbox0.width) * std::max(1, model.bbox0.height));
    const int target = area < 60000.0 ? options.adaptiveTemplatePointMin : options.adaptiveTemplatePointMid;
    return std::clamp(target, 16, std::max(16, options.maxTemplatePoints));
}

std::vector<TemplateFeature> downsampleTemplateFeatures(const std::vector<TemplateFeature>& features, int targetCount)
{
    if (targetCount <= 0 || static_cast<int>(features.size()) <= targetCount) {
        return features;
    }
    std::vector<TemplateFeature> sampled;
    sampled.reserve(static_cast<size_t>(targetCount));
    for (int i = 0; i < targetCount; ++i) {
        const int sourceIndex = static_cast<int>(
            std::floor((static_cast<double>(i) + 0.5) * static_cast<double>(features.size()) / static_cast<double>(targetCount)));
        sampled.push_back(features[static_cast<size_t>(std::clamp(sourceIndex, 0, static_cast<int>(features.size()) - 1))]);
    }
    return sampled;
}

RotatedTemplate buildRotatedTemplate(const std::vector<TemplateFeature>& features,
                                     double angleDeg,
                                     const Scale2D& level0ToLevel,
                                     int orientationBinCount)
{
    RotatedTemplate tmpl;
    tmpl.angleDeg = Geometry::normalizeAngleDeg(angleDeg);
    tmpl.features.reserve(features.size());
    int minX = std::numeric_limits<int>::max();
    int minY = std::numeric_limits<int>::max();
    int maxX = std::numeric_limits<int>::min();
    int maxY = std::numeric_limits<int>::min();
    for (const TemplateFeature& feature : features) {
        const cv::Point2f p = Geometry::rotateImagePointCCW(feature.p0, angleDeg);
        const cv::Point2f n = Geometry::rotateImagePointCCW(feature.normal, angleDeg);
        RotatedFeature out;
        out.dx = cvRound(p.x * level0ToLevel.sx);
        out.dy = cvRound(p.y * level0ToLevel.sy);
        out.bin = orientationBin(n, orientationBinCount);
        out.weight = feature.weight;
        if (out.bin < 0) {
            continue;
        }
        minX = std::min(minX, out.dx);
        minY = std::min(minY, out.dy);
        maxX = std::max(maxX, out.dx);
        maxY = std::max(maxY, out.dy);
        tmpl.totalWeight += out.weight;
        tmpl.features.push_back(out);
    }
    if (!tmpl.features.empty()) {
        tmpl.bbox = cv::Rect(minX, minY, maxX - minX + 1, maxY - minY + 1);
    }
    return tmpl;
}

std::vector<RotatedTemplate> buildRotatedTemplates(const std::vector<TemplateFeature>& features,
                                                   const Scale2D& level0ToLevel,
                                                   double angleStepDeg,
                                                   double angleStartDeg,
                                                   double angleEndDeg,
                                                   int orientationBinCount)
{
    std::vector<RotatedTemplate> templates;
    const double step = std::max(1.0e-6, angleStepDeg);
    const double rawSpan = angleEndDeg - angleStartDeg;
    const bool fullCircle = std::abs(rawSpan) >= 360.0 - 1.0e-6;
    double span = fullCircle ? 360.0 : rawSpan;
    if (span < 0.0) {
        span += 360.0;
    }
    if (span <= 1.0e-6 && fullCircle) {
        span = 360.0;
    }
    const int count = fullCircle
        ? std::max(1, static_cast<int>(std::ceil(360.0 / step)))
        : (span <= 1.0e-6 ? 1 : std::max(1, static_cast<int>(std::floor(span / step)) + 1));
    templates.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        const double offset = fullCircle ? static_cast<double>(i) * step : std::min(static_cast<double>(i) * step, span);
        RotatedTemplate tmpl = buildRotatedTemplate(features,
                                                    Geometry::normalizeAngleDeg(angleStartDeg + offset),
                                                    level0ToLevel,
                                                    orientationBinCount);
        if (!tmpl.features.empty()) {
            templates.push_back(std::move(tmpl));
        }
    }
    return templates;
}

std::vector<Peak> suppressPeaks(std::vector<Peak> peaks, double nmsAngleStep, int maxPeaks)
{
    std::sort(peaks.begin(), peaks.end(), [](const Peak& a, const Peak& b) {
        if (std::abs(a.score - b.score) > 1.0e-9) return a.score > b.score;
        if (std::abs(a.angleDeg - b.angleDeg) > 1.0e-9) return a.angleDeg < b.angleDeg;
        if (a.center.y != b.center.y) return a.center.y < b.center.y;
        return a.center.x < b.center.x;
    });
    std::vector<Peak> nms;
    for (const Peak& peak : peaks) {
        bool duplicate = false;
        for (const Peak& kept : nms) {
            const double dx = peak.center.x - kept.center.x;
            const double dy = peak.center.y - kept.center.y;
            const double angleDiff = std::abs(Geometry::angleDiffDeg(peak.angleDeg, kept.angleDeg));
            const double oppositeDiff = std::abs(Geometry::angleDiffDeg(peak.angleDeg, Geometry::normalizeAngleDeg(kept.angleDeg + 180.0)));
            if (std::sqrt(dx * dx + dy * dy) <= 3.0
                && (angleDiff <= nmsAngleStep || oppositeDiff <= nmsAngleStep)) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            nms.push_back(peak);
            if (static_cast<int>(nms.size()) >= maxPeaks) {
                break;
            }
        }
    }
    return nms;
}

double evaluateAt(const LevelData& level, const RotatedTemplate& tmpl, const cv::Point2f& center)
{
    if (tmpl.features.empty() || tmpl.totalWeight <= 0.0) {
        return 0.0;
    }
    const int cx = cvRound(center.x);
    const int cy = cvRound(center.y);
    double hitWeight = 0.0;
    for (const RotatedFeature& feature : tmpl.features) {
        const int x = cx + feature.dx;
        const int y = cy + feature.dy;
        if (feature.bin >= 0 && !level.responseMask.empty()
            && y >= 0 && y < level.gray.rows && x >= 0 && x < level.gray.cols
            && containsBin(level.responseMask.at<cv::Vec2i>(y, x), feature.bin)) {
            hitWeight += feature.weight;
        }
    }
    return hitWeight / tmpl.totalWeight;
}

std::vector<Peak> searchRoi(const LevelData& level,
                            const std::vector<RotatedTemplate>& templates,
                            const cv::Rect& roi,
                            int contourId,
                            double centerAngle,
                            double halfAngleRange,
                            bool restrictAngle,
                            double nmsAngleStep,
                            int positionStep,
                            int maxPeaks,
                            double minScore,
                            SearchRoiTrace* trace = nullptr)
{
    std::vector<Peak> peaks;
    if (roi.empty() || templates.empty() || positionStep <= 0) {
        return peaks;
    }
    std::vector<std::vector<Peak>> perTemplate(templates.size());
    std::vector<SearchRoiTrace> perTemplateTrace(templates.size());
    const auto processTemplateRange = [&](int begin, int end) {
        for (int templateIndex = begin; templateIndex < end; ++templateIndex) {
            const RotatedTemplate& tmpl = templates[static_cast<size_t>(templateIndex)];
            if (restrictAngle && std::abs(Geometry::angleDiffDeg(tmpl.angleDeg, centerAngle)) > halfAngleRange) {
                continue;
            }
            if (tmpl.features.empty()) {
                continue;
            }
            const int x0 = std::max(roi.x, -tmpl.bbox.x);
            const int y0 = std::max(roi.y, -tmpl.bbox.y);
            const int x1 = std::min(roi.x + roi.width - 1, level.gray.cols - 1 - (tmpl.bbox.x + tmpl.bbox.width - 1));
            const int y1 = std::min(roi.y + roi.height - 1, level.gray.rows - 1 - (tmpl.bbox.y + tmpl.bbox.height - 1));
            if (x1 < x0 || y1 < y0) {
                continue;
            }
            std::vector<Peak>& localPeaks = perTemplate[static_cast<size_t>(templateIndex)];
            SearchRoiTrace& localTrace = perTemplateTrace[static_cast<size_t>(templateIndex)];
            for (int y = y0; y <= y1; y += positionStep) {
                for (int x = x0; x <= x1; x += positionStep) {
                    const double score = evaluateAt(level, tmpl, {static_cast<float>(x), static_cast<float>(y)});
                    ++localTrace.evaluatedPoseCount;
                    if (score > localTrace.bestScore) {
                        localTrace.bestScore = score;
                        localTrace.bestCenter = {static_cast<float>(x), static_cast<float>(y)};
                        localTrace.bestAngleDeg = Geometry::normalizeAngleDeg(tmpl.angleDeg);
                    }
                    if (score >= minScore) {
                        localPeaks.push_back({{static_cast<float>(x), static_cast<float>(y)},
                                              Geometry::normalizeAngleDeg(tmpl.angleDeg),
                                              score,
                                              contourId});
                    }
                }
            }
        }
    };
    const int workEstimate = std::max(1, roi.area()) * static_cast<int>(templates.size()) / std::max(1, positionStep * positionStep);
    if (workEstimate >= 200000) {
        cv::parallel_for_(cv::Range(0, static_cast<int>(templates.size())), [&](const cv::Range& range) {
            processTemplateRange(range.start, range.end);
        });
    } else {
        processTemplateRange(0, static_cast<int>(templates.size()));
    }
    for (std::vector<Peak>& local : perTemplate) {
        peaks.insert(peaks.end(), local.begin(), local.end());
    }
    if (trace) {
        *trace = {};
        for (const SearchRoiTrace& localTrace : perTemplateTrace) {
            trace->evaluatedPoseCount += localTrace.evaluatedPoseCount;
            if (localTrace.bestScore > trace->bestScore) {
                trace->bestScore = localTrace.bestScore;
                trace->bestCenter = localTrace.bestCenter;
                trace->bestAngleDeg = localTrace.bestAngleDeg;
            }
        }
    }
    return suppressPeaks(std::move(peaks), nmsAngleStep, maxPeaks);
}

std::vector<Peak> refinePeaksToLevel(const std::vector<Peak>& previous,
                                     const LevelData& prevLevel,
                                     const LevelData& level,
                                     const std::vector<RotatedTemplate>& templates,
                                     double angleStep,
                                     double halfAngleRange,
                                     int radius,
                                     int maxPeaks,
                                     double minScore)
{
    std::vector<Peak> out;
    if (previous.empty() || level.gray.empty() || level.responseMask.empty() || templates.empty()) {
        return out;
    }
    for (const Peak& seed : previous) {
        const cv::Point2f center0 = Geometry::mapPoint(seed.center, prevLevel.toLevel0);
        const cv::Point2f center = Geometry::mapPoint(center0, level.fromLevel0);
        const cv::Rect roi = Geometry::clipRect(cv::Rect(cvRound(center.x) - radius,
                                                         cvRound(center.y) - radius,
                                                         radius * 2 + 1,
                                                         radius * 2 + 1),
                                                level.gray.size());
        std::vector<Peak> local = searchRoi(level,
                                            templates,
                                            roi,
                                            seed.contourId,
                                            seed.angleDeg,
                                            halfAngleRange,
                                            true,
                                            angleStep,
                                            1,
                                            1,
                                            minScore);
        out.insert(out.end(), local.begin(), local.end());
    }
    std::sort(out.begin(), out.end(), [](const Peak& a, const Peak& b) { return a.score > b.score; });
    if (static_cast<int>(out.size()) > maxPeaks) {
        out.resize(static_cast<size_t>(maxPeaks));
    }
    return out;
}

Rectangle2f poseRectangle0(const TemplateModel& model, const Pose2D& pose)
{
    const Rectangle2f source = model.rectangle2.isValid()
        ? model.rectangle2
        : makeRectangle2FromAxisAlignedRect(model.bbox0);
    if (!source.isValid()) {
        return {};
    }

    const double sourceAspect = rectangle2Aspect(source);
    const bool sourceAngleAmbiguous = sourceAspect > 0.0 && sourceAspect <= 1.08;
    const double baseAngleDeg = sourceAngleAmbiguous ? 0.0 : static_cast<double>(source.angleDeg);

    Rectangle2f out;
    out.center = Geometry::transformPoint(source.center - model.center0, pose);
    out.angleDeg = static_cast<float>(Geometry::normalizeAngleDeg(baseAngleDeg + pose.angleDeg));
    out.length1 = source.length1;
    out.length2 = source.length2;
    out.valid = std::isfinite(out.center.x)
        && std::isfinite(out.center.y)
        && std::isfinite(out.angleDeg)
        && std::isfinite(out.length1)
        && std::isfinite(out.length2)
        && out.length1 > 0.0f
        && out.length2 > 0.0f;
    return out;
}

std::vector<PyramidShapeMatchPose> finalNms(std::vector<PyramidShapeMatchPose> poses,
                                            const TemplateModel& model,
                                            const PyramidShapeMatchOptions& options,
                                            int* suppressedCount)
{
    std::sort(poses.begin(), poses.end(), [](const auto& a, const auto& b) {
        return a.score > b.score;
    });
    const double shortSide = std::max(4.0, rectangle2ShortSide(model.rectangle2));
    const double centerThreshold = std::max(4.0, shortSide * options.nmsCenterRatio);
    std::vector<PyramidShapeMatchPose> out;
    for (const PyramidShapeMatchPose& pose : poses) {
        bool duplicate = false;
        for (const PyramidShapeMatchPose& kept : out) {
            const double dx = pose.pose0.x - kept.pose0.x;
            const double dy = pose.pose0.y - kept.pose0.y;
            const double angleDiff = std::abs(Geometry::angleDiffDeg(pose.pose0.angleDeg, kept.pose0.angleDeg));
            const double oppositeDiff = std::abs(Geometry::angleDiffDeg(pose.pose0.angleDeg, Geometry::normalizeAngleDeg(kept.pose0.angleDeg + 180.0)));
            const bool angleClose = options.finalNmsIgnoreAngle
                || angleDiff <= options.nmsAngleDeg
                || (options.mergeOppositeAngles && oppositeDiff <= options.nmsAngleDeg);
            if (std::sqrt(dx * dx + dy * dy) <= centerThreshold && angleClose) {
                duplicate = true;
                break;
            }
        }
        if (duplicate && suppressedCount) {
            ++(*suppressedCount);
        }
        if (!duplicate) {
            out.push_back(pose);
            if (static_cast<int>(out.size()) >= options.maxResults) {
                break;
            }
        }
    }
    return out;
}

std::unordered_map<int, int> peakCountByContour(const std::vector<Peak>& peaks)
{
    std::unordered_map<int, int> counts;
    for (const Peak& peak : peaks) {
        ++counts[peak.contourId];
    }
    return counts;
}

std::unordered_map<int, int> poseCountByContour(const std::vector<PyramidShapeMatchPose>& poses)
{
    std::unordered_map<int, int> counts;
    for (const PyramidShapeMatchPose& pose : poses) {
        ++counts[pose.sourceContourId];
    }
    return counts;
}

int countForContour(const std::unordered_map<int, int>& counts, int contourId)
{
    const auto it = counts.find(contourId);
    return it == counts.end() ? 0 : it->second;
}

void updateDropReason(PyramidLevel3AcceptedContourDebug& item)
{
    item.finalNmsSuppressedCount = std::max(0, item.finalPoseCountBeforeNms - item.finalPoseCountAfterNms);
    item.dropStage.clear();
    item.dropReason.clear();
    if (item.level3PeakCountBeforeLimit <= 0) {
        item.dropStage = "level3_search";
        if (item.evaluatedPoseCount <= 0) {
            item.dropReason = item.sizeSimilarToTemplate
                ? "center-align produced no valid template placement inside the 1x1 center ROI"
                : "search ROI produced no valid template placement";
        } else if (item.bestScore < item.minScore) {
            item.dropReason = "best response score is below minScore";
        } else {
            item.dropReason = item.sizeSimilarToTemplate
                ? "center-align angle windows produced no peak"
                : "level3 search produced no peak";
        }
    } else if (item.level3PeakCountAfterLimit <= 0) {
        item.dropStage = "level3_global_limit";
        item.dropReason = "level3 peaks were removed by maxTrackedPeaksPerLevel global top-K";
    } else if (item.level2PeakCount <= 0) {
        item.dropStage = "level2_refine";
        item.dropReason = "level2 local refine produced no surviving peak";
    } else if (item.level1PeakCount <= 0) {
        item.dropStage = "level1_refine";
        item.dropReason = "level1 local refine produced no surviving peak";
    } else if (item.finalPoseCountBeforeNms <= 0) {
        item.dropStage = "final_pose_build";
        item.dropReason = "no final pose was built from the refined peak";
    } else if (item.finalPoseCountAfterNms <= 0) {
        item.dropStage = "final_nms";
        item.dropReason = "final NMS suppressed all poses from this contour";
    } else {
        item.dropStage = "kept";
        item.dropReason = "kept in final output";
    }
}

} // namespace

void PyramidShapeMatchOptions::normalize()
{
    orientationBinCount = std::clamp(orientationBinCount, 4, 36);
    maxTemplatePoints = std::max(16, maxTemplatePoints);
    maxLevel3Contours = std::max(1, maxLevel3Contours);
    maxLevel3PeaksPerContour = std::max(1, maxLevel3PeaksPerContour);
    maxTrackedPeaksPerLevel = std::max(maxLevel3PeaksPerContour, maxTrackedPeaksPerLevel);
    maxResults = std::max(1, maxResults);
    adaptiveTemplatePointMin = std::clamp(adaptiveTemplatePointMin, 16, 512);
    adaptiveTemplatePointMid = std::clamp(adaptiveTemplatePointMid, adaptiveTemplatePointMin, 512);
    minLevel3RectangleAreaRatio = std::max(0.0, minLevel3RectangleAreaRatio);
    level3FastRejectAreaRatio = std::clamp(level3FastRejectAreaRatio, 0.0, 1.0);
    level3AngleStepDeg = std::max(1.0, level3AngleStepDeg);
    level2AngleStepDeg = std::max(1.0, level2AngleStepDeg);
    level1AngleStepDeg = std::max(1.0, level1AngleStepDeg);
    level0AngleStepDeg = std::max(1.0, level0AngleStepDeg);
    if (!std::isfinite(angleStartDeg)) {
        angleStartDeg = 0.0;
    }
    if (!std::isfinite(angleEndDeg)) {
        angleEndDeg = 360.0;
    }
    minScore = std::clamp(minScore, 0.0, 1.0);
    level3PositionStep = std::max(1, level3PositionStep);
    refineRadius = std::max(0, refineRadius);
    responseSpreadRadius = std::max(0, responseSpreadRadius);
    nmsCenterRatio = std::max(0.05, nmsCenterRatio);
    nmsAngleDeg = std::max(0.0, nmsAngleDeg);
}

PyramidShapeMatcher::PyramidShapeMatcher()
    : params_(ShapeMatchParams::defaultParams())
{
}

PyramidShapeMatcher::PyramidShapeMatcher(const ShapeMatchParams& params)
    : params_(params)
{
}

void PyramidShapeMatcher::setParams(const ShapeMatchParams& params) { params_ = params; }
const ShapeMatchParams& PyramidShapeMatcher::params() const { return params_; }

PyramidShapeMatchResult PyramidShapeMatcher::match(const TemplateModel& templateModel,
                                                   const cv::Mat& image,
                                                   const PyramidShapeMatchOptions& inputOptions) const
{
    QElapsedTimer timer;
    timer.start();
    PyramidShapeMatchResult result;
    PyramidShapeMatchOptions options = inputOptions;
    options.normalize();
    ShapeMatchParams params = params_;
    params.normalize();

    const cv::Mat gray0 = toGray8(image);
    if (gray0.empty()) {
        result.message = "input image must be convertible to 8-bit grayscale";
        return result;
    }
    if (!templateModel.isValid() || templateModel.points.empty()) {
        result.message = "template model is invalid";
        return result;
    }
    const bool rotationAmbiguousTemplate = isRotationAmbiguousTemplate(templateModel);
    const double searchAngleStartDeg = rotationAmbiguousTemplate ? 0.0 : options.angleStartDeg;
    const double searchAngleEndDeg = rotationAmbiguousTemplate ? 0.0 : options.angleEndDeg;

    QElapsedTimer stageTimer;
    stageTimer.start();
    const std::vector<cv::Mat> pyramid = buildMeanPyramid(gray0);
    result.profile.pyramidBuildMs = elapsedMsSince(stageTimer);

    stageTimer.restart();
    std::vector<LevelData> levels(4);
    levels[0] = makeLevelGeometry(pyramid[0], gray0.size());
    levels[1] = makeLevelGeometry(pyramid[1], gray0.size());
    levels[2] = makeLevelGeometry(pyramid[2], gray0.size());
    levels[3] = makeLevelGeometry(pyramid[3], gray0.size());
    buildLevelResponses(levels[3], params, options, 3);
    result.profile.levelDataMs = elapsedMsSince(stageTimer);
    result.profile.pyramidLevelCount = static_cast<int>(levels.size());

    stageTimer.restart();
    const int highInformationPointCount = std::min(128, std::max(16, options.maxTemplatePoints));
    const std::vector<TemplateFeature> highInformationFeatures = selectTemplateFeatures(templateModel, highInformationPointCount);
    const std::vector<TemplateFeature> templateFeatures = downsampleTemplateFeatures(highInformationFeatures, 64);
    result.profile.effectiveTemplatePointCount = static_cast<int>(templateFeatures.size());
    result.profile.templateSelectMs = elapsedMsSince(stageTimer);
    if (templateFeatures.empty()) {
        result.message = "no template features";
        return result;
    }
    stageTimer.restart();
    const std::vector<RotatedTemplate> templatesL3 =
        buildRotatedTemplates(templateFeatures,
                              levels[3].fromLevel0,
                              options.level3AngleStepDeg,
                              searchAngleStartDeg,
                              searchAngleEndDeg,
                              options.orientationBinCount);
    const std::vector<RotatedTemplate> templatesL2 =
        buildRotatedTemplates(templateFeatures,
                              levels[2].fromLevel0,
                              options.level2AngleStepDeg,
                              searchAngleStartDeg,
                              searchAngleEndDeg,
                              options.orientationBinCount);
    const std::vector<RotatedTemplate> templatesL1 =
        buildRotatedTemplates(templateFeatures,
                              levels[1].fromLevel0,
                              options.level1AngleStepDeg,
                              searchAngleStartDeg,
                              searchAngleEndDeg,
                              options.orientationBinCount);
    result.profile.templateCacheMs = elapsedMsSince(stageTimer);
    if (templatesL3.empty() || templatesL2.empty() || templatesL1.empty()) {
        result.message = "failed to build rotated template cache";
        return result;
    }

    const Rectangle2f templateRect0 = templateModel.rectangle2.isValid()
        ? templateModel.rectangle2
        : makeRectangle2FromAxisAlignedRect(templateModel.bbox0);
    const Rectangle2f templateRectL3 = mapRectangle2ByCorners(templateRect0, levels[3].fromLevel0);
    const double templateAreaL3 = rectangle2Area(templateRect0)
        * levels[3].fromLevel0.areaScale();
    const double minAreaL3 = templateAreaL3 * options.minLevel3RectangleAreaRatio;

    cv::Mat edgeWork = levels[3].edge.clone();
    std::vector<std::vector<cv::Point>> contours;
    stageTimer.restart();
    cv::findContours(edgeWork, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    result.profile.level3ContourMs = elapsedMsSince(stageTimer);
    result.profile.level3ContourCount = static_cast<int>(contours.size());

    std::vector<Peak> peaks;
    int contourId = 0;
    stageTimer.restart();
    for (const std::vector<cv::Point>& contour : contours) {
        if (contour.size() < 5) {
            ++result.profile.level3SmallContourRejectCount;
            ++contourId;
            continue;
        }
        const cv::Rect quickBox = cv::boundingRect(contour);
        if (quickBox.area() < minAreaL3 * options.level3FastRejectAreaRatio) {
            ++result.profile.level3FastRejectCount;
            ++contourId;
            continue;
        }
        const cv::RotatedRect minRect = cv::minAreaRect(contour);
        const Rectangle2f rect = makeRectangle2FromMinAreaRect(minRect);
        if (!rect.isValid() || rectangle2Area(rect) < minAreaL3) {
            ++result.profile.level3AreaRejectCount;
            ++contourId;
            continue;
        }
        ++result.profile.level3AcceptedRectCount;
        if (result.profile.level3AcceptedRectCount > options.maxLevel3Contours) {
            break;
        }
        const cv::Rect roi = Geometry::clipRect(cv::boundingRect(rectangle2Corners(rect)), levels[3].gray.size());
        if (roi.empty()) {
            ++contourId;
            continue;
        }
        std::vector<Peak> contourPeaks;
        PyramidLevel3AcceptedContourDebug contourDebug;
        contourDebug.acceptedIndex = static_cast<int>(result.level3AcceptedContours.size());
        contourDebug.contourId = contourId;
        contourDebug.rectL3 = rect;
        contourDebug.searchRoiL3 = roi;
        contourDebug.sizeSimilarToTemplate = rectangleSizeSimilar(rect, templateRectL3);
        contourDebug.minScore = options.minScore;
        contourDebug.centerAngleDeg = rect.angleDeg;
        contourDebug.halfAngleRangeDeg = contourDebug.sizeSimilarToTemplate ? kLevel3SimilarAngleRangeDeg : 180.0;
        if (contourDebug.sizeSimilarToTemplate) {
            const cv::Rect centerRoi = Geometry::clipRect(cv::Rect(cvRound(rect.center.x),
                                                                   cvRound(rect.center.y),
                                                                   1,
                                                                   1),
                                                          levels[3].gray.size());
            contourDebug.centerRoiL3 = centerRoi;
            contourDebug.searchMode = rotationAmbiguousTemplate
                ? "center_aligned_rotation_ambiguous"
                : "center_aligned_rect_angle_pm15_and_180";
            if (!centerRoi.empty()) {
                if (rotationAmbiguousTemplate) {
                    SearchRoiTrace trace;
                    contourPeaks = searchRoi(levels[3],
                                             templatesL3,
                                             centerRoi,
                                             contourId,
                                             0.0,
                                             0.0,
                                             false,
                                             options.level3AngleStepDeg,
                                             1,
                                             options.maxLevel3PeaksPerContour,
                                             options.minScore,
                                             &trace);
                    contourDebug.evaluatedPoseCount = trace.evaluatedPoseCount;
                    contourDebug.bestScore = trace.bestScore;
                    contourDebug.bestCenterL3 = trace.bestCenter;
                    contourDebug.bestAngleDeg = 0.0;
                    contourDebug.fullAngleAtCenterBestScore = trace.bestScore;
                    contourDebug.fullAngleAtCenterBestAngleDeg = 0.0;
                } else {
                    const double relativeRectAngle =
                        Geometry::normalizeAngleDeg(static_cast<double>(rect.angleDeg) - static_cast<double>(templateRectL3.angleDeg));
                    SearchRoiTrace trace0;
                    std::vector<Peak> peaks0 = searchRoi(levels[3],
                                                         templatesL3,
                                                         centerRoi,
                                                         contourId,
                                                         relativeRectAngle,
                                                         kLevel3SimilarAngleRangeDeg,
                                                         true,
                                                         options.level3AngleStepDeg,
                                                         1,
                                                         options.maxLevel3PeaksPerContour,
                                                         options.minScore,
                                                         &trace0);
                    const double oppositeAngle = Geometry::normalizeAngleDeg(relativeRectAngle + 180.0);
                    SearchRoiTrace trace180;
                    std::vector<Peak> peaks180 = searchRoi(levels[3],
                                                           templatesL3,
                                                           centerRoi,
                                                           contourId,
                                                           oppositeAngle,
                                                           kLevel3SimilarAngleRangeDeg,
                                                           true,
                                                           options.level3AngleStepDeg,
                                                           1,
                                                           options.maxLevel3PeaksPerContour,
                                                           options.minScore,
                                                           &trace180);
                    contourPeaks.reserve(peaks0.size() + peaks180.size());
                    contourPeaks.insert(contourPeaks.end(), peaks0.begin(), peaks0.end());
                    contourPeaks.insert(contourPeaks.end(), peaks180.begin(), peaks180.end());
                    contourPeaks = suppressPeaks(std::move(contourPeaks),
                                                 options.level3AngleStepDeg,
                                                 options.maxLevel3PeaksPerContour);
                    contourDebug.evaluatedPoseCount = trace0.evaluatedPoseCount + trace180.evaluatedPoseCount;
                    const SearchRoiTrace& bestTrace = trace0.bestScore >= trace180.bestScore ? trace0 : trace180;
                    contourDebug.bestScore = bestTrace.bestScore;
                    contourDebug.bestCenterL3 = bestTrace.bestCenter;
                    contourDebug.bestAngleDeg = bestTrace.bestAngleDeg;
                    contourDebug.fullAngleAtCenterBestScore = bestTrace.bestScore;
                    contourDebug.fullAngleAtCenterBestAngleDeg = bestTrace.bestAngleDeg;
                }
            }
        } else {
            contourDebug.searchMode = "roi_360";
            SearchRoiTrace trace;
            contourPeaks = searchRoi(levels[3],
                                     templatesL3,
                                     roi,
                                     contourId,
                                     0.0,
                                     180.0,
                                     false,
                                     options.level3AngleStepDeg,
                                     options.level3PositionStep,
                                     options.maxLevel3PeaksPerContour,
                                     options.minScore,
                                     &trace);
            contourDebug.evaluatedPoseCount = trace.evaluatedPoseCount;
            contourDebug.bestScore = trace.bestScore;
            contourDebug.bestCenterL3 = trace.bestCenter;
            contourDebug.bestAngleDeg = trace.bestAngleDeg;
        }
        contourDebug.level3PeakCountBeforeLimit = static_cast<int>(contourPeaks.size());
        result.level3AcceptedContours.push_back(contourDebug);
        peaks.insert(peaks.end(), contourPeaks.begin(), contourPeaks.end());
        ++contourId;
    }
    result.profile.level3SearchMs = elapsedMsSince(stageTimer);
    result.profile.level3PeakCount = static_cast<int>(peaks.size());
    if (peaks.empty()) {
        releaseLevelResponses(levels[3]);
        result.message = "no level3 peaks";
        result.profile.elapsedMs = elapsedMsSince(timer);
        return result;
    }
    std::sort(peaks.begin(), peaks.end(), [](const Peak& a, const Peak& b) { return a.score > b.score; });
    if (static_cast<int>(peaks.size()) > options.maxTrackedPeaksPerLevel) {
        peaks.resize(static_cast<size_t>(options.maxTrackedPeaksPerLevel));
    }
    result.profile.level3PeakCountAfterLimit = static_cast<int>(peaks.size());
    {
        const std::unordered_map<int, int> counts = peakCountByContour(peaks);
        for (PyramidLevel3AcceptedContourDebug& item : result.level3AcceptedContours) {
            item.level3PeakCountAfterLimit = countForContour(counts, item.contourId);
        }
    }
    releaseLevelResponses(levels[3]);

    stageTimer.restart();
    buildLevelResponses(levels[2], params, options, 2);
    peaks = refinePeaksToLevel(peaks,
                               levels[3],
                               levels[2],
                               templatesL2,
                               options.level2AngleStepDeg,
                               kLevel2RefineAngleRangeDeg,
                               options.refineRadius,
                               options.maxTrackedPeaksPerLevel,
                               options.minScore);
    releaseLevelResponses(levels[2]);
    result.profile.refineLevel2Ms = elapsedMsSince(stageTimer);
    result.profile.level2PeakCount = static_cast<int>(peaks.size());
    {
        const std::unordered_map<int, int> counts = peakCountByContour(peaks);
        for (PyramidLevel3AcceptedContourDebug& item : result.level3AcceptedContours) {
            item.level2PeakCount = countForContour(counts, item.contourId);
        }
    }
    stageTimer.restart();
    buildLevelResponses(levels[1], params, options, 1);
    peaks = refinePeaksToLevel(peaks,
                               levels[2],
                               levels[1],
                               templatesL1,
                               options.level1AngleStepDeg,
                               kLevel1RefineAngleRangeDeg,
                               options.refineRadius,
                               options.maxTrackedPeaksPerLevel,
                               options.minScore);
    releaseLevelResponses(levels[1]);
    result.profile.refineLevel1Ms = elapsedMsSince(stageTimer);
    result.profile.level1PeakCount = static_cast<int>(peaks.size());
    {
        const std::unordered_map<int, int> counts = peakCountByContour(peaks);
        for (PyramidLevel3AcceptedContourDebug& item : result.level3AcceptedContours) {
            item.level1PeakCount = countForContour(counts, item.contourId);
        }
    }
    result.profile.refineLevel0Ms = 0.0;
    result.profile.level0PeakCount = static_cast<int>(peaks.size());

    std::vector<PyramidShapeMatchPose> poses;
    poses.reserve(peaks.size());
    for (const Peak& peak : peaks) {
        const cv::Point2f center0 = Geometry::mapPoint(peak.center, levels[1].toLevel0);
        Pose2D pose;
        pose.x = center0.x;
        pose.y = center0.y;
        pose.angleDeg = rotationAmbiguousTemplate ? 0.0 : Geometry::normalizeAngleDeg(peak.angleDeg);
        pose.score = peak.score;
        pose.valid = true;
        PyramidShapeMatchPose out;
        out.pose0 = pose;
        out.score = peak.score;
        out.rectangle0 = poseRectangle0(templateModel, pose);
        out.roi0 = Geometry::clipRect(cv::boundingRect(rectangle2Corners(out.rectangle0)), gray0.size());
        out.sourceContourId = peak.contourId;
        poses.push_back(out);
    }

    result.profile.finalPoseCountBeforeNms = static_cast<int>(poses.size());
    {
        const std::unordered_map<int, int> counts = poseCountByContour(poses);
        for (PyramidLevel3AcceptedContourDebug& item : result.level3AcceptedContours) {
            item.finalPoseCountBeforeNms = countForContour(counts, item.contourId);
        }
    }
    stageTimer.restart();
    result.poses = finalNms(std::move(poses), templateModel, options, &result.profile.finalNmsSuppressedCount);
    result.profile.finalNmsMs = elapsedMsSince(stageTimer);
    result.profile.finalPoseCount = static_cast<int>(result.poses.size());
    result.profile.uniqueCenterCount = result.profile.finalPoseCount;
    {
        const std::unordered_map<int, int> counts = poseCountByContour(result.poses);
        for (PyramidLevel3AcceptedContourDebug& item : result.level3AcceptedContours) {
            item.finalPoseCountAfterNms = countForContour(counts, item.contourId);
            updateDropReason(item);
        }
    }
    result.ok = !result.poses.empty();
    result.message = result.ok ? "ok" : "no final poses";
    result.profile.elapsedMs = elapsedMsSince(timer);
    return result;
}

} // namespace VisionTools::Matching::ShapeMatch

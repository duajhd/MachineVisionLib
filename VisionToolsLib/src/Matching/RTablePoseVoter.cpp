#include "VisionTools/Matching/RTablePoseVoter.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QElapsedTimer>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <unordered_map>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr double kEps = 1.0e-6;

bool finitePoint(const cv::Point2f& p)
{
    return std::isfinite(p.x) && std::isfinite(p.y);
}

double orientationFromNormal(const cv::Point2f& n, bool undirected)
{
    const double angle = Geometry::normalizeAngleDeg(Geometry::radToDeg(std::atan2(-n.y, n.x)));
    return undirected ? normalizeAngle180Deg(angle) : angle;
}

double pointDistance(const cv::Point2f& a, const cv::Point2f& b)
{
    return Geometry::norm({a.x - b.x, a.y - b.y});
}

cv::Point2f scalePoint(const cv::Point2f& p, const Scale2D& scale)
{
    return {static_cast<float>(p.x * scale.sx), static_cast<float>(p.y * scale.sy)};
}

bool validationOk(const ValidationResult& validation)
{
    return validation.ok && validation.errors.empty();
}

bool addUniqueAnchor(std::vector<cv::Point2f>& anchors,
                     const cv::Point2f& p,
                     double minDistance)
{
    for (const cv::Point2f& existing : anchors) {
        if (pointDistance(existing, p) < minDistance) {
            return false;
        }
    }
    anchors.push_back(p);
    return true;
}

cv::Point2f sampleSobelNormal(const cv::Mat& gx,
                              const cv::Mat& gy,
                              const cv::Point2f& p)
{
    if (gx.empty() || gy.empty()) {
        return {};
    }
    const int x = cvRound(p.x);
    const int y = cvRound(p.y);
    if (x < 0 || y < 0 || x >= gx.cols || y >= gx.rows) {
        return {};
    }
    const float dx = gx.at<float>(y, x);
    const float dy = gy.at<float>(y, x);
    return Geometry::normalized({dx, dy});
}

cv::Point2f contourTangentAt(const std::vector<cv::Point>& contour, int index)
{
    if (contour.size() < 2) {
        return {1.0f, 0.0f};
    }
    const int n = static_cast<int>(contour.size());
    const cv::Point& prev = contour[static_cast<size_t>((index + n - 1) % n)];
    const cv::Point& next = contour[static_cast<size_t>((index + 1) % n)];
    return Geometry::normalized({static_cast<float>(next.x - prev.x), static_cast<float>(next.y - prev.y)}, {1.0f, 0.0f});
}

int nearestContourIndex(const std::vector<cv::Point>& contour, const cv::Point2f& p)
{
    int bestIndex = 0;
    double bestDistance = std::numeric_limits<double>::max();
    for (int i = 0; i < static_cast<int>(contour.size()); ++i) {
        const cv::Point& c = contour[static_cast<size_t>(i)];
        const double d = pointDistance({static_cast<float>(c.x), static_cast<float>(c.y)}, p);
        if (d < bestDistance) {
            bestDistance = d;
            bestIndex = i;
        }
    }
    return bestIndex;
}

struct AccKey
{
    int xBin = 0;
    int yBin = 0;
    int angleBin = 0;

    bool operator==(const AccKey& other) const
    {
        return xBin == other.xBin && yBin == other.yBin && angleBin == other.angleBin;
    }
};

struct AccKeyHash
{
    size_t operator()(const AccKey& key) const
    {
        size_t h = static_cast<size_t>(key.xBin) * 73856093u;
        h ^= static_cast<size_t>(key.yBin) * 19349663u;
        h ^= static_cast<size_t>(key.angleBin) * 83492791u;
        return h;
    }
};

struct AccValue
{
    double voteWeight = 0.0;
    int voteCount = 0;
    cv::Point2f centerSum;
    double angleSin = 0.0;
    double angleCos = 0.0;
};

double circularMeanDeg(const std::vector<std::pair<double, double>>& angles)
{
    double s = 0.0;
    double c = 0.0;
    for (const auto& item : angles) {
        const double rad = Geometry::degToRad(item.first);
        s += std::sin(rad) * item.second;
        c += std::cos(rad) * item.second;
    }
    return Geometry::normalizeAngleDeg(Geometry::radToDeg(std::atan2(s, c)));
}

cv::Point2f mirrorPoint(cv::Point2f p, RTablePoseVoterOptions::MirrorMode mode)
{
    if (mode == RTablePoseVoterOptions::MirrorMode::MirrorX) {
        p.x = -p.x;
    } else if (mode == RTablePoseVoterOptions::MirrorMode::MirrorY) {
        p.y = -p.y;
    }
    return p;
}

double supportScoreForPose(const RTableModel& rTable,
                           const std::vector<ObservedAnchor>& anchors,
                           const cv::Point2f& centerL2,
                           double angleDeg,
                           const Scale2D& level0ToLevel2,
                           const RTablePoseVoterOptions& options,
                           bool mirrored,
                           RTablePoseVoterOptions::MirrorMode mirrorMode)
{
    if (rTable.entries.empty() || anchors.empty() || rTable.totalWeight <= 0.0) {
        return 0.0;
    }
    double supportedWeight = 0.0;
    const double proximity = std::max(2.0, options.refineCenterWindowL2);
    for (const RTableEntry& entry : rTable.entries) {
        cv::Point2f q = entry.q0;
        cv::Point2f n = entry.normal;
        if (mirrored) {
            if (mirrorMode == RTablePoseVoterOptions::MirrorMode::MirrorX) {
                q.x = -q.x;
                n.x = -n.x;
            } else if (mirrorMode == RTablePoseVoterOptions::MirrorMode::MirrorY) {
                q.y = -q.y;
                n.y = -n.y;
            }
        }
        const cv::Point2f qRot2 = scalePoint(Geometry::rotateImagePointCCW(q, angleDeg), level0ToLevel2);
        const cv::Point2f projected{centerL2.x + qRot2.x, centerL2.y + qRot2.y};
        const cv::Point2f nRot = Geometry::normalized(Geometry::rotateImagePointCCW(n, angleDeg));
        bool supported = false;
        for (const ObservedAnchor& anchor : anchors) {
            if (pointDistance(projected, anchor.pL2) > proximity) {
                continue;
            }
            const double nc = options.useUndirectedOrientation
                ? std::abs(Geometry::dot(nRot, anchor.normal))
                : std::max(0.0, Geometry::dot(nRot, anchor.normal));
            if (nc >= options.normalConsistencyMin) {
                supported = true;
                break;
            }
        }
        if (supported) {
            supportedWeight += std::max(0.0f, entry.weight);
        }
    }
    return supportedWeight / std::max(kEps, rTable.totalWeight);
}

double templateShortSideL2(const TemplateModel& model, const PyramidInfo& geometry)
{
    const Rectangle2f rect = model.contourModel.rectangle2.isValid() ? model.contourModel.rectangle2 : model.rectangle2;
    const double short0 = rect.isValid() ? rectangle2ShortSide(rect) : std::min(model.bbox0.width, model.bbox0.height);
    return short0 * 0.5 * (geometry.level0ToLevel2.sx + geometry.level0ToLevel2.sy);
}

Candidate candidateWithPeak(const Candidate& base, const RTableVotePeak& peak)
{
    Candidate out = base;
    out.hasRtVotePose = true;
    out.rtVotePose0 = peak.pose0;
    out.rtVoteScore = peak.score;
    out.rtTemplateSupportRatio = peak.templateSupportRatio;
    out.rtNormalScore = peak.normalScore;
    out.rtMirrorScore = peak.mirrorScore;
    out.rtMirrorSeparation = peak.mirrorSeparation;
    out.mirrorRejected = false;
    out.rejected = false;
    out.rejectReason.clear();
    out.initPose0 = peak.pose0;
    return out;
}

bool supportOverlapDuplicate(const RTableVotePeak& a,
                             const RTableVotePeak& b,
                             double threshold)
{
    if (a.supportObservedAnchorIds.empty() || b.supportObservedAnchorIds.empty()) {
        return false;
    }
    std::set<int> aSet(a.supportObservedAnchorIds.begin(), a.supportObservedAnchorIds.end());
    int overlap = 0;
    for (int id : b.supportObservedAnchorIds) {
        if (aSet.find(id) != aSet.end()) {
            ++overlap;
        }
    }
    const int denom = std::min(static_cast<int>(a.supportObservedAnchorIds.size()),
                               static_cast<int>(b.supportObservedAnchorIds.size()));
    return denom > 0 && static_cast<double>(overlap) / denom >= threshold;
}

} // namespace

RTableVoteResult::RTableVoteResult() = default;
RTableVoteResult::RTableVoteResult(const RTableVoteResult& other) = default;
RTableVoteResult::RTableVoteResult(RTableVoteResult&& other) noexcept = default;
RTableVoteResult& RTableVoteResult::operator=(const RTableVoteResult& other) = default;
RTableVoteResult& RTableVoteResult::operator=(RTableVoteResult&& other) noexcept = default;
RTableVoteResult::~RTableVoteResult() = default;

ValidationResult RTablePoseVoterOptions::validate(const std::string& prefix) const
{
    ValidationResult result;
    const QString p = QString::fromStdString(prefix);
    auto error = [&](const char* name) {
        result.addError(QStringLiteral("%1.%2 is invalid").arg(p, QString::fromLatin1(name)));
    };
    if (maxTemplateEntries <= 0) error("maxTemplateEntries");
    if (maxObservedAnchorsPerContour <= 0) error("maxObservedAnchorsPerContour");
    if (orientationBinSizeDeg <= 0.0) error("orientationBinSizeDeg");
    if (xyBinSizeL2 <= 0.0) error("xyBinSizeL2");
    if (angleBinSizeDeg <= 0.0) error("angleBinSizeDeg");
    if (maxAccumulatorPeaksPerContour <= 0) error("maxAccumulatorPeaksPerContour");
    if (maxOutputPosesPerContour <= 0) error("maxOutputPosesPerContour");
    if (minVoteCount < 0) error("minVoteCount");
    if (minTemplateSupportRatio < 0.0 || minTemplateSupportRatio > 1.0) error("minTemplateSupportRatio");
    if (minMirrorScoreMargin < 0.0) error("minMirrorScoreMargin");
    if (minNormalToMirrorRatio < 1.0) error("minNormalToMirrorRatio");
    if (supportOverlapThreshold < 0.0 || supportOverlapThreshold > 1.0) error("supportOverlapThreshold");
    return result;
}

RTableModel buildRTableModel(const TemplateModel& model, const RTablePoseVoterOptions& options)
{
    RTableModel table;
    table.orientationBinSizeDeg = options.orientationBinSizeDeg;
    table.undirectedOrientation = options.useUndirectedOrientation;
    const double binRange = table.undirectedOrientation ? 180.0 : 360.0;
    table.binCount = std::max(1, static_cast<int>(std::ceil(binRange / table.orientationBinSizeDeg)));
    table.bins.assign(static_cast<size_t>(table.binCount), {});

    std::vector<int> indices;
    indices.reserve(model.points.size());
    for (int i = 0; i < static_cast<int>(model.points.size()); ++i) {
        const ShapePoint& point = model.points[static_cast<size_t>(i)];
        if (!point.isValid() || !finitePoint(point.p) || point.weight <= 0.0f || Geometry::norm(point.n) <= kEps) {
            continue;
        }
        indices.push_back(i);
    }

    std::stable_sort(indices.begin(), indices.end(), [&](int a, int b) {
        const ShapePoint& pa = model.points[static_cast<size_t>(a)];
        const ShapePoint& pb = model.points[static_cast<size_t>(b)];
        const double sa = std::abs(pa.curvature) + pa.cornerness + pa.weight;
        const double sb = std::abs(pb.curvature) + pb.cornerness + pb.weight;
        if (sa != sb) return sa > sb;
        if (pa.contourId != pb.contourId) return pa.contourId < pb.contourId;
        return pa.contourIndex < pb.contourIndex;
    });
    if (static_cast<int>(indices.size()) > options.maxTemplateEntries) {
        indices.resize(static_cast<size_t>(options.maxTemplateEntries));
    }
    std::sort(indices.begin(), indices.end());

    table.entries.reserve(indices.size());
    for (int pointIndex : indices) {
        const ShapePoint& point = model.points[static_cast<size_t>(pointIndex)];
        RTableEntry entry;
        entry.id = static_cast<int>(table.entries.size());
        entry.q0 = point.p;
        entry.r0 = {-point.p.x, -point.p.y};
        entry.normal = Geometry::normalized(point.n);
        entry.tangent = Geometry::norm(point.t) > kEps ? Geometry::normalized(point.t) : ShapePoint::normalToTangent(entry.normal);
        entry.orientationDeg = orientationFromNormal(entry.normal, table.undirectedOrientation);
        entry.weight = std::max(0.0f, point.weight);
        entry.curvature = point.curvature;
        entry.cornerness = point.cornerness;
        entry.contourId = point.contourId;
        entry.contourIndex = point.contourIndex;
        entry.valid = true;
        const int bin = std::clamp(static_cast<int>(std::floor(entry.orientationDeg / table.orientationBinSizeDeg)),
                                   0,
                                   table.binCount - 1);
        table.bins[static_cast<size_t>(bin)].push_back(entry.id);
        table.totalWeight += entry.weight;
        table.entries.push_back(entry);
    }
    table.valid = !table.entries.empty() && table.totalWeight > 0.0;
    return table;
}

RTablePoseVoter::RTablePoseVoter()
    : params_(ShapeMatchParams::defaultParams())
{
}

RTablePoseVoter::RTablePoseVoter(const ShapeMatchParams& params)
    : params_(params)
{
}

void RTablePoseVoter::setParams(const ShapeMatchParams& params) { params_ = params; }
const ShapeMatchParams& RTablePoseVoter::params() const { return params_; }

std::vector<ObservedAnchor> RTablePoseVoter::extractObservedAnchors(const std::vector<cv::Point>& contour,
                                                                    int contourId,
                                                                    const cv::Mat& gray2,
                                                                    const RTablePoseVoterOptions& options) const
{
    if (static_cast<int>(contour.size()) < options.minContourPointCount ||
        [&]() {
            double length = 0.0;
            for (int i = 1; i < static_cast<int>(contour.size()); ++i) {
                const cv::Point d = contour[static_cast<size_t>(i)] - contour[static_cast<size_t>(i - 1)];
                length += std::sqrt(static_cast<double>(d.x * d.x + d.y * d.y));
            }
            return length;
        }() < options.minContourArcLength) {
        return {};
    }

    cv::Mat gray8;
    if (!gray2.empty() && gray2.channels() == 1) {
        if (gray2.type() == CV_8UC1) {
            gray8 = gray2;
        } else {
            gray2.convertTo(gray8, CV_8U);
        }
    }
    cv::Mat gx;
    cv::Mat gy;
    if (!gray8.empty()) {
        cv::Sobel(gray8, gx, CV_32F, 1, 0, 3);
        cv::Sobel(gray8, gy, CV_32F, 0, 1, 3);
    }

    std::vector<cv::Point2f> anchorPoints;
    if (options.useRdpAnchors) {
        std::vector<cv::Point2f> contourF;
        contourF.reserve(contour.size());
        for (const cv::Point& p : contour) {
            contourF.push_back({static_cast<float>(p.x), static_cast<float>(p.y)});
        }
        std::vector<cv::Point2f> approx;
        cv::approxPolyDP(contourF, approx, options.rdpEpsilonL2, false);
        for (const cv::Point2f& p : approx) {
            addUniqueAnchor(anchorPoints, {static_cast<float>(p.x), static_cast<float>(p.y)}, options.minObservedAnchorDistanceL2);
        }
    }
    if (options.useUniformAnchors) {
        double acc = 0.0;
        cv::Point prev = contour.front();
        for (int i = 0; i < static_cast<int>(contour.size()); ++i) {
            const cv::Point& p = contour[static_cast<size_t>(i)];
            const cv::Point d = p - prev;
            acc += std::sqrt(static_cast<double>(d.x * d.x + d.y * d.y));
            if (i == 0 || acc >= options.uniformAnchorStepL2) {
                addUniqueAnchor(anchorPoints, {static_cast<float>(p.x), static_cast<float>(p.y)}, options.minObservedAnchorDistanceL2);
                acc = 0.0;
            }
            prev = p;
        }
    }

    if (anchorPoints.empty()) {
        for (const cv::Point& p : contour) {
            addUniqueAnchor(anchorPoints, {static_cast<float>(p.x), static_cast<float>(p.y)}, options.minObservedAnchorDistanceL2);
            if (static_cast<int>(anchorPoints.size()) >= options.maxObservedAnchorsPerContour) {
                break;
            }
        }
    }
    if (static_cast<int>(anchorPoints.size()) > options.maxObservedAnchorsPerContour) {
        anchorPoints.resize(static_cast<size_t>(options.maxObservedAnchorsPerContour));
    }

    std::vector<ObservedAnchor> anchors;
    anchors.reserve(anchorPoints.size());
    for (const cv::Point2f& p : anchorPoints) {
        const int contourIndex = nearestContourIndex(contour, p);
        cv::Point2f normal = sampleSobelNormal(gx, gy, p);
        const cv::Point2f tangent = contourTangentAt(contour, contourIndex);
        if (Geometry::norm(normal) <= kEps) {
            normal = Geometry::normalized(Geometry::perpendicularCW(tangent), {0.0f, -1.0f});
        }
        ObservedAnchor anchor;
        anchor.id = static_cast<int>(anchors.size());
        anchor.contourId = contourId;
        anchor.pL2 = p;
        anchor.normal = Geometry::normalized(normal);
        anchor.tangent = tangent;
        anchor.orientationDeg = orientationFromNormal(anchor.normal, options.useUndirectedOrientation);
        anchor.weight = 1.0f;
        anchor.strength = 1.0f;
        anchor.valid = finitePoint(anchor.pL2) && Geometry::norm(anchor.normal) > kEps;
        if (anchor.valid) {
            anchors.push_back(anchor);
        }
    }
    return anchors;
}

RTableVoteResult RTablePoseVoter::vote(const TemplateModel& templateModel,
                                       const std::vector<Candidate>& contourCandidates,
                                       const std::vector<std::vector<cv::Point>>& contours,
                                       const cv::Mat& gray2,
                                       const PyramidInfo& geometry,
                                       const RTablePoseVoterOptions& options) const
{
    RTableVoteResult result;
    auto finish = [&]() {
        return result;
    };
    ValidationResult validation = options.validate();
    if (!validationOk(validation)) {
        result.message = "invalid RTablePoseVoter options";
        return finish();
    }
    if (!options.enabled) {
        result.ok = true;
        result.message = "disabled";
        return finish();
    }
    RTableModel builtRTable;
    const RTableModel* rTablePtr = &templateModel.rTable;
    if (!rTablePtr->valid) {
        builtRTable = buildRTableModel(templateModel, options);
        rTablePtr = &builtRTable;
    }
    const RTableModel& rTable = *rTablePtr;
    if (!rTable.valid) {
        result.message = "template RTable is empty";
        return finish();
    }
    if (!geometry.isValid()) {
        result.message = "invalid pyramid geometry";
        return finish();
    }

    const double shortSideL2 = std::max(1.0, templateShortSideL2(templateModel, geometry));
    const double nmsCenterThreshold = options.nmsCenterDistanceL2 > 0.0
        ? options.nmsCenterDistanceL2
        : std::max(3.0, options.nmsCenterShortSideFactor * shortSideL2);

    const int candidateCount = static_cast<int>(std::min<size_t>(contourCandidates.size(), static_cast<size_t>(std::numeric_limits<int>::max())));
    for (int candidateIndex = 0; candidateIndex < candidateCount; ++candidateIndex) {
        const Candidate& candidate = contourCandidates[static_cast<size_t>(candidateIndex)];
        if (candidate.contourId < 0 || candidate.contourId >= static_cast<int>(contours.size())) {
            Candidate rejected = candidate;
            rejected.rejected = true;
            rejected.rejectReason = QStringLiteral("contourId out of range");
            result.rejectedCandidates.push_back(rejected);
            continue;
        }
        const std::vector<ObservedAnchor> anchors =
            extractObservedAnchors(contours[static_cast<size_t>(candidate.contourId)], candidate.contourId, gray2, options);
        if (anchors.empty()) {
            Candidate rejected = candidate;
            rejected.rejected = true;
            rejected.rejectReason = QStringLiteral("no observed anchors");
            result.rejectedCandidates.push_back(rejected);
            continue;
        }

        std::unordered_map<AccKey, AccValue, AccKeyHash> acc;
        for (const ObservedAnchor& anchor : anchors) {
            for (const RTableEntry& entry : rTable.entries) {
                const double theta0 = Geometry::normalizeAngleDeg(anchor.orientationDeg - entry.orientationDeg);
                const double thetaValues[2] = {theta0, Geometry::normalizeAngleDeg(theta0 + 180.0)};
                const int thetaCount = options.useUndirectedOrientation ? 2 : 1;
                for (int ti = 0; ti < thetaCount; ++ti) {
                    const double theta = thetaValues[ti];
                    const cv::Point2f nRot = Geometry::normalized(Geometry::rotateImagePointCCW(entry.normal, theta));
                    const double nc = options.useUndirectedOrientation
                        ? std::abs(Geometry::dot(nRot, anchor.normal))
                        : std::max(0.0, Geometry::dot(nRot, anchor.normal));
                    if (nc < options.normalConsistencyMin) {
                        continue;
                    }
                    if (options.useTangentConsistency) {
                        const cv::Point2f tRot = Geometry::normalized(Geometry::rotateImagePointCCW(entry.tangent, theta));
                        const double tc = options.useUndirectedOrientation
                            ? std::abs(Geometry::dot(tRot, anchor.tangent))
                            : std::max(0.0, Geometry::dot(tRot, anchor.tangent));
                        if (tc < options.tangentConsistencyMin) {
                            continue;
                        }
                    }
                    const cv::Point2f qRot2 = scalePoint(Geometry::rotateImagePointCCW(entry.q0, theta),
                                                         geometry.level0ToLevel2);
                    const cv::Point2f center{anchor.pL2.x - qRot2.x, anchor.pL2.y - qRot2.y};
                    if (center.x < -shortSideL2 || center.y < -shortSideL2 ||
                        center.x > gray2.cols + shortSideL2 || center.y > gray2.rows + shortSideL2) {
                        continue;
                    }
                    const AccKey key{
                        static_cast<int>(std::floor(center.x / options.xyBinSizeL2)),
                        static_cast<int>(std::floor(center.y / options.xyBinSizeL2)),
                        static_cast<int>(std::floor(Geometry::normalizeAngleDeg(theta) / options.angleBinSizeDeg))
                    };
                    AccValue& value = acc[key];
                    const double w = entry.weight * anchor.weight * nc;
                    value.voteWeight += w;
                    value.voteCount += 1;
                    value.centerSum.x += static_cast<float>(center.x * w);
                    value.centerSum.y += static_cast<float>(center.y * w);
                    value.angleSin += std::sin(Geometry::degToRad(theta)) * w;
                    value.angleCos += std::cos(Geometry::degToRad(theta)) * w;
                }
            }
        }

        std::vector<std::pair<AccKey, AccValue>> top(acc.begin(), acc.end());
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) {
            if (a.second.voteWeight != b.second.voteWeight) return a.second.voteWeight > b.second.voteWeight;
            if (a.second.voteCount != b.second.voteCount) return a.second.voteCount > b.second.voteCount;
            if (a.first.xBin != b.first.xBin) return a.first.xBin < b.first.xBin;
            if (a.first.yBin != b.first.yBin) return a.first.yBin < b.first.yBin;
            return a.first.angleBin < b.first.angleBin;
        });
        if (static_cast<int>(top.size()) > options.maxAccumulatorPeaksPerContour) {
            top.resize(static_cast<size_t>(options.maxAccumulatorPeaksPerContour));
        }
        const double maxVoteWeight = top.empty() ? 1.0 : std::max(kEps, top.front().second.voteWeight);

        std::vector<RTableVotePeak> refined;
        for (const auto& item : top) {
            const AccKey& key = item.first;
            cv::Point2f peakCenter{static_cast<float>((key.xBin + 0.5) * options.xyBinSizeL2),
                                   static_cast<float>((key.yBin + 0.5) * options.xyBinSizeL2)};
            double peakAngle = Geometry::normalizeAngleDeg((key.angleBin + 0.5) * options.angleBinSizeDeg);
            if (item.second.voteWeight > kEps && options.refinePeakByWeightedMean) {
                peakCenter = {static_cast<float>(item.second.centerSum.x / item.second.voteWeight),
                              static_cast<float>(item.second.centerSum.y / item.second.voteWeight)};
                peakAngle = Geometry::normalizeAngleDeg(Geometry::radToDeg(std::atan2(item.second.angleSin, item.second.angleCos)));
            }

            std::set<int> templateSupport;
            std::set<int> anchorSupport;
            std::vector<std::pair<double, double>> supportAngles;
            cv::Point2f centerSum;
            double weightSum = 0.0;
            int supportVoteCount = 0;
            for (const ObservedAnchor& anchor : anchors) {
                for (const RTableEntry& entry : rTable.entries) {
                    const double theta0 = Geometry::normalizeAngleDeg(anchor.orientationDeg - entry.orientationDeg);
                    const double thetaValues[2] = {theta0, Geometry::normalizeAngleDeg(theta0 + 180.0)};
                    const int thetaCount = options.useUndirectedOrientation ? 2 : 1;
                    for (int ti = 0; ti < thetaCount; ++ti) {
                        const double theta = thetaValues[ti];
                        if (Geometry::angleDiffDeg(theta, peakAngle) > options.refineAngleWindowDeg) {
                            continue;
                        }
                        const cv::Point2f nRot = Geometry::normalized(Geometry::rotateImagePointCCW(entry.normal, theta));
                        const double nc = options.useUndirectedOrientation
                            ? std::abs(Geometry::dot(nRot, anchor.normal))
                            : std::max(0.0, Geometry::dot(nRot, anchor.normal));
                        if (nc < options.normalConsistencyMin) {
                            continue;
                        }
                        const cv::Point2f qRot2 = scalePoint(Geometry::rotateImagePointCCW(entry.q0, theta),
                                                             geometry.level0ToLevel2);
                        const cv::Point2f center{anchor.pL2.x - qRot2.x, anchor.pL2.y - qRot2.y};
                        if (pointDistance(center, peakCenter) > options.refineCenterWindowL2) {
                            continue;
                        }
                        const double w = entry.weight * anchor.weight * nc;
                        templateSupport.insert(entry.id);
                        anchorSupport.insert(anchor.id);
                        supportAngles.push_back({theta, w});
                        centerSum.x += static_cast<float>(center.x * w);
                        centerSum.y += static_cast<float>(center.y * w);
                        weightSum += w;
                        ++supportVoteCount;
                    }
                }
            }

            RTableVotePeak peak;
            peak.centerL2 = weightSum > kEps && options.refinePeakByWeightedMean
                ? cv::Point2f{static_cast<float>(centerSum.x / weightSum), static_cast<float>(centerSum.y / weightSum)}
                : peakCenter;
            peak.angleDeg = !supportAngles.empty() && options.refinePeakByWeightedMean
                ? circularMeanDeg(supportAngles)
                : peakAngle;
            peak.voteWeight = weightSum > 0.0 ? weightSum : item.second.voteWeight;
            peak.voteCount = supportVoteCount;
            peak.supportedTemplateEntryCount = static_cast<int>(templateSupport.size());
            peak.supportingObservedAnchorCount = static_cast<int>(anchorSupport.size());
            peak.templateSupportRatio = static_cast<double>(peak.supportedTemplateEntryCount) / std::max(1, static_cast<int>(rTable.entries.size()));
            peak.observedSupportRatio = static_cast<double>(peak.supportingObservedAnchorCount) / std::max(1, static_cast<int>(anchors.size()));
            peak.supportTemplateEntryIds.assign(templateSupport.begin(), templateSupport.end());
            peak.supportObservedAnchorIds.assign(anchorSupport.begin(), anchorSupport.end());
            const double normalizedWeight = std::clamp(peak.voteWeight / maxVoteWeight, 0.0, 1.0);
            peak.score = std::clamp(0.60 * peak.templateSupportRatio + 0.40 * normalizedWeight, 0.0, 1.0);

            if (peak.voteCount < options.minVoteCount ||
                peak.supportedTemplateEntryCount < options.minSupportedTemplateEntries ||
                peak.supportingObservedAnchorCount < options.minSupportingObservedAnchors ||
                peak.templateSupportRatio < options.minTemplateSupportRatio) {
                peak.rejectReason = "support below threshold";
                result.rejectedPeaks.push_back(peak);
                continue;
            }

            peak.normalScore = supportScoreForPose(rTable, anchors, peak.centerL2, peak.angleDeg,
                                                   geometry.level0ToLevel2, options, false,
                                                   RTablePoseVoterOptions::MirrorMode::MirrorX);
            double mirrorScore = 0.0;
            if (options.mirrorMode == RTablePoseVoterOptions::MirrorMode::MirrorX ||
                options.mirrorMode == RTablePoseVoterOptions::MirrorMode::Both) {
                mirrorScore = std::max(mirrorScore,
                                       supportScoreForPose(rTable, anchors, peak.centerL2, peak.angleDeg,
                                                           geometry.level0ToLevel2, options, true,
                                                           RTablePoseVoterOptions::MirrorMode::MirrorX));
            }
            if (options.mirrorMode == RTablePoseVoterOptions::MirrorMode::MirrorY ||
                options.mirrorMode == RTablePoseVoterOptions::MirrorMode::Both) {
                mirrorScore = std::max(mirrorScore,
                                       supportScoreForPose(rTable, anchors, peak.centerL2, peak.angleDeg,
                                                           geometry.level0ToLevel2, options, true,
                                                           RTablePoseVoterOptions::MirrorMode::MirrorY));
            }
            peak.mirrorScore = mirrorScore;
            peak.mirrorSeparation = peak.normalScore - peak.mirrorScore;
            if (options.enableMirrorRejection) {
                const bool mirrorBetter = options.rejectIfMirrorBetter && peak.mirrorScore >= peak.normalScore;
                const bool marginFail = peak.mirrorSeparation < options.minMirrorScoreMargin;
                const bool ratioFail = peak.normalScore / std::max(peak.mirrorScore, kEps) < options.minNormalToMirrorRatio;
                if (mirrorBetter || marginFail || ratioFail) {
                    peak.mirrorRejected = true;
                    peak.rejectReason = "mirror score too close or better";
                    result.rejectedPeaks.push_back(peak);
                    continue;
                }
            }

            const cv::Point2f center0 = Geometry::mapPoint(peak.centerL2, geometry.level2ToLevel0);
            peak.pose0.x = center0.x;
            peak.pose0.y = center0.y;
            peak.pose0.angleDeg = Geometry::normalizeAngleDeg(peak.angleDeg);
            peak.pose0.score = peak.score;
            peak.pose0.valid = true;
            peak.valid = true;
            refined.push_back(peak);
        }

        std::sort(refined.begin(), refined.end(), [](const RTableVotePeak& a, const RTableVotePeak& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.voteWeight != b.voteWeight) return a.voteWeight > b.voteWeight;
            return a.voteCount > b.voteCount;
        });

        std::vector<RTableVotePeak> kept;
        for (const RTableVotePeak& peak : refined) {
            bool duplicate = false;
            for (const RTableVotePeak& existing : kept) {
                const bool centerClose = pointDistance(peak.centerL2, existing.centerL2) <= nmsCenterThreshold;
                const bool angleClose = options.nmsIgnoreAngle ||
                    Geometry::angleDiffDeg(peak.angleDeg, existing.angleDeg) <= options.nmsAngleThresholdDeg;
                const bool overlap = options.useSupportOverlapNms &&
                    supportOverlapDuplicate(peak, existing, options.supportOverlapThreshold);
                if ((centerClose && angleClose) || overlap) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) {
                RTableVotePeak rejected = peak;
                rejected.rejectReason = "nms duplicate";
                result.rejectedPeaks.push_back(rejected);
                continue;
            }
            kept.push_back(peak);
            result.acceptedPeaks.push_back(peak);
            result.candidatesWithVotePose.push_back(candidateWithPeak(candidate, peak));
            if (static_cast<int>(kept.size()) >= options.maxOutputPosesPerContour) {
                break;
            }
        }
        if (kept.empty()) {
            Candidate rejected = candidate;
            rejected.rejected = true;
            rejected.rejectReason = QStringLiteral("no accepted RTable vote peak");
            result.rejectedCandidates.push_back(rejected);
        }
    }

    result.ok = true;
    result.message = result.candidatesWithVotePose.empty() ? "no accepted RTable vote pose" : "ok";
    return finish();
}

bool rTablePoseVoterSelfTest(QString* errorMessage)
{
    std::cout << "  build RTable" << std::endl;
    auto fail = [&](const QString& message) {
        if (errorMessage) {
            *errorMessage = message;
        }
        return false;
    };

    TemplateModel model;
    model.imageSize = {120, 120};
    model.center0 = {60.0f, 60.0f};
    model.bbox0 = {40, 40, 45, 35};
    model.updateGeometryFromBBoxAndForegroundArea();
    model.valid = true;
    for (int i = 0; i <= 24; ++i) {
        ShapePoint p;
        p.p = {static_cast<float>(i - 8), 0.0f};
        p.n = {0.0f, -1.0f};
        p.t = {1.0f, 0.0f};
        p.weight = 1.0f;
        p.contourId = 0;
        p.contourIndex = i;
        p.normalizeDirections();
        model.points.push_back(p);
    }
    for (int i = 1; i <= 18; ++i) {
        ShapePoint p;
        p.p = {-8.0f, static_cast<float>(i)};
        p.n = {-1.0f, 0.0f};
        p.t = {0.0f, 1.0f};
        p.weight = 1.0f;
        p.contourId = 0;
        p.contourIndex = 25 + i;
        p.normalizeDirections();
        model.points.push_back(p);
    }

    RTablePoseVoterOptions options;
    options.maxTemplateEntries = 128;
    options.minVoteCount = 4;
    options.minSupportedTemplateEntries = 4;
    options.minSupportingObservedAnchors = 4;
    options.minTemplateSupportRatio = 0.08;
    options.enableMirrorRejection = false;
    options.useRdpAnchors = false;
    options.normalConsistencyMin = 0.0;
    model.rTable = buildRTableModel(model, options);
    if (!model.rTable.valid || model.rTable.entries.empty() || model.rTable.bins.empty()) {
        return fail(QStringLiteral("RTable build failed"));
    }

    std::cout << "  build observed contour" << std::endl;
    const PyramidInfo geometry = PyramidInfo::fromSizes({160, 160}, {80, 80}, {80, 80});
    const cv::Point2f centerL2{42.0f, 37.0f};
    const double angleDeg = 30.0;
    std::vector<cv::Point> contour;
    for (const RTableEntry& entry : model.rTable.entries) {
        const cv::Point2f q2 = scalePoint(Geometry::rotateImagePointCCW(entry.q0, angleDeg), geometry.level0ToLevel2);
        contour.push_back({cvRound(centerL2.x + q2.x), cvRound(centerL2.y + q2.y)});
    }
    cv::Mat gray2(80, 80, CV_8UC1, cv::Scalar(0));
    for (const cv::Point& p : contour) {
        if (p.x >= 0 && p.y >= 0 && p.x < gray2.cols && p.y < gray2.rows) {
            gray2.at<uchar>(p.y, p.x) = 255;
        }
    }

    RTablePoseVoter voter;
    const std::vector<ObservedAnchor> anchors = voter.extractObservedAnchors(contour, 0, gray2, options);
    if (anchors.empty() || !anchors.front().valid) {
        return fail(QStringLiteral("observed anchor extraction failed"));
    }

    Candidate candidate;
    candidate.id = 0;
    candidate.contourId = 0;
    candidate.rectL2 = cv::boundingRect(contour);
    candidate.rect0 = Geometry::mapRectOutward(candidate.rectL2, geometry.level2ToLevel0);
    candidate.roi0 = candidate.rect0;
    candidate.centerL2 = centerL2;
    candidate.center0 = Geometry::mapPoint(centerL2, geometry.level2ToLevel0);
    candidate.initPose0.valid = true;
    std::vector<Candidate> candidates;
    candidates.push_back(candidate);
    std::vector<std::vector<cv::Point>> contours;
    contours.push_back(contour);
    RTableVoteResult vote = voter.vote(model, candidates, contours, gray2, geometry, options);
    if (!vote.ok) {
        return fail(QStringLiteral("RTable vote failed: %1").arg(QString::fromStdString(vote.message)));
    }
    if (vote.candidatesWithVotePose.empty()) {
        return fail(QStringLiteral("RTable vote produced no pose candidates"));
    }
    const Pose2D pose = vote.candidatesWithVotePose.front().rtVotePose0;
    if (!pose.valid) {
        return fail(QStringLiteral("RTable vote pose is invalid"));
    }
    if (std::abs(pose.x - centerL2.x * geometry.level2ToLevel0.sx) > 8.0 ||
        std::abs(pose.y - centerL2.y * geometry.level2ToLevel0.sy) > 8.0) {
        return fail(QStringLiteral("RTable vote pose center is not close enough"));
    }
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

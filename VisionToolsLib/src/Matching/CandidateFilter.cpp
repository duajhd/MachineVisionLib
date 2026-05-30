#include "VisionTools/Matching/CandidateFilter.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QElapsedTimer>

#include <algorithm>
#include <cmath>
#include <limits>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr double scoreSigma = 0.5;

void setFailure(CandidateFilterResult& result, const QString& message, const QElapsedTimer& timer)
{
    result.ok = false;
    result.message = message.toStdString();
    result.validation.addError(message);
    result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
}

bool validTemplateModel(const TemplateModel& model)
{
    return model.valid
        && model.bbox0.width > 0
        && model.bbox0.height > 0
        && model.foregroundArea0 > 0.0
        && model.bboxArea0 > 0.0
        && model.aspectRatio > 0.0
        && model.fillRatio > 0.0
        && model.rectangle2.isValid();
}

bool validateInputs(const TemplateModel& model,
                    cv::Size imageSize0,
                    const CandidateFilterOptions& options,
                    const ShapeMatchParams& params,
                    ValidationResult& validation)
{
    if (imageSize0.width <= 0 || imageSize0.height <= 0) {
        validation.addError(QStringLiteral("imageSize0 is invalid"));
    }
    if (!validTemplateModel(model)) {
        validation.addError(QStringLiteral("TemplateModel geometry is invalid"));
    }
    if (params.candidateFilter.foregroundAreaRatioMin > params.candidateFilter.foregroundAreaRatioMax
        || params.candidateFilter.bboxAreaRatioMin > params.candidateFilter.bboxAreaRatioMax
        || params.candidateFilter.aspectRatioMin > params.candidateFilter.aspectRatioMax
        || params.candidateFilter.fillRatioMin > params.candidateFilter.fillRatioMax
        || params.candidateFilter.obbLongSideRatioMin > params.candidateFilter.obbLongSideRatioMax
        || params.candidateFilter.obbShortSideRatioMin > params.candidateFilter.obbShortSideRatioMax
        || params.candidateFilter.obbAreaRatioMin > params.candidateFilter.obbAreaRatioMax
        || params.candidateFilter.obbAspectRatioMin > params.candidateFilter.obbAspectRatioMax
        || params.candidateFilter.maxCandidates <= 0) {
        validation.addError(QStringLiteral("candidateFilter raw parameter ranges are invalid"));
    }
    CandidateFilterParam filter = params.candidateFilter;
    filter.normalize();
    if (!filter.isValid()) {
        validation.addError(QStringLiteral("candidateFilter parameters are invalid"));
    }
    RoiParam roi = params.roi;
    if (params.roi.fixedPadding < 0
        || params.roi.paddingRatio < 0.0
        || params.roi.minRoiWidth <= 0
        || params.roi.minRoiHeight <= 0
        || params.roi.maxRoiWidth < params.roi.minRoiWidth
        || params.roi.maxRoiHeight < params.roi.minRoiHeight) {
        validation.addError(QStringLiteral("roi raw parameter ranges are invalid"));
    }
    roi.normalize();
    if (!roi.isValid()) {
        validation.addError(QStringLiteral("roi parameters are invalid"));
    }
    if (!std::isfinite(options.minRoiRetainedAreaRatio)
        || options.minRoiRetainedAreaRatio < 0.0
        || options.minRoiRetainedAreaRatio > 1.0) {
        validation.addError(QStringLiteral("minRoiRetainedAreaRatio must be in [0, 1]"));
    }
    return validation.ok;
}

double safeRatio(double numerator, double denominator)
{
    return denominator > 0.0 && std::isfinite(numerator) && std::isfinite(denominator)
        ? numerator / denominator
        : 0.0;
}

double ratioScore(double ratio)
{
    if (!std::isfinite(ratio) || ratio <= 0.0) {
        return 0.0;
    }
    return std::clamp(std::exp(-std::abs(std::log(ratio)) / scoreSigma), 0.0, 1.0);
}

bool inRange(double value, double minValue, double maxValue)
{
    return std::isfinite(value) && value >= minValue && value <= maxValue;
}

bool candidateBboxAtLeastTemplateSize(const Candidate& candidate, const TemplateModel& model)
{
    return candidate.rect0.width >= model.bbox0.width
        && candidate.rect0.height >= model.bbox0.height;
}

CandidateGeometryMetrics computeMetrics(const Candidate& candidate,
                                         const TemplateModel& model,
                                         const CandidateFilterParam& filter)
{
    CandidateGeometryMetrics metrics;
    const bool useAreaFilter = filter.areaFilterMode != CandidateAreaFilterMode::Disabled;
    const bool useFillFilter = filter.enableFillRatioFilter;
    if (useAreaFilter && (candidate.area0 <= 0.0 || !std::isfinite(candidate.area0))) {
        metrics.rejectReason = "invalid candidate area";
        return metrics;
    }
    if (candidate.bboxArea0 <= 0.0 || !std::isfinite(candidate.bboxArea0)) {
        metrics.rejectReason = "invalid candidate bbox area";
        return metrics;
    }
    if (candidate.aspectRatio <= 0.0 || !std::isfinite(candidate.aspectRatio)) {
        metrics.rejectReason = "invalid candidate aspect ratio";
        return metrics;
    }
    if (useFillFilter && (candidate.fillRatio <= 0.0 || !std::isfinite(candidate.fillRatio))) {
        metrics.rejectReason = "invalid candidate fill ratio";
        return metrics;
    }

    metrics.foregroundAreaRatio = safeRatio(candidate.area0, model.foregroundArea0);
    metrics.bboxAreaRatio = safeRatio(candidate.bboxArea0, model.bboxArea0);
    metrics.aspectRatioFactor = safeRatio(candidate.aspectRatio, model.aspectRatio);
    metrics.fillRatioFactor = safeRatio(candidate.fillRatio, model.fillRatio);
    metrics.obbLongSideRatio = safeRatio(rectangle2LongSide(candidate.rectangle2_0), rectangle2LongSide(model.rectangle2));
    metrics.obbShortSideRatio = safeRatio(rectangle2ShortSide(candidate.rectangle2_0), rectangle2ShortSide(model.rectangle2));
    metrics.obbAreaRatio = safeRatio(rectangle2Area(candidate.rectangle2_0), rectangle2Area(model.rectangle2));
    metrics.obbAspectRatioFactor = safeRatio(rectangle2Aspect(candidate.rectangle2_0), rectangle2Aspect(model.rectangle2));
    metrics.obbLongSideScore = ratioScore(metrics.obbLongSideRatio);
    metrics.obbShortSideScore = ratioScore(metrics.obbShortSideRatio);
    metrics.obbAreaScore = ratioScore(metrics.obbAreaRatio);
    metrics.obbAspectScore = ratioScore(metrics.obbAspectRatioFactor);

    if (candidateBboxAtLeastTemplateSize(candidate, model)) {
        metrics.bboxAreaScore = ratioScore(metrics.bboxAreaRatio);
        metrics.aspectRatioScore = ratioScore(metrics.aspectRatioFactor);
        metrics.coarseScore = std::clamp(std::max({metrics.bboxAreaScore,
                                                   metrics.obbAreaScore,
                                                   0.10}),
                                         0.0,
                                         1.0);
        metrics.pass = true;
        return metrics;
    }

    if (filter.areaFilterMode == CandidateAreaFilterMode::Disabled) {
        if (!candidate.rectangle2_0.isValid()) {
            metrics.rejectReason = "invalid candidate oriented rectangle";
            return metrics;
        }
        if (!inRange(metrics.bboxAreaRatio, filter.bboxAreaRatioMin, filter.bboxAreaRatioMax)) {
            metrics.rejectReason = "bbox area ratio out of range";
            return metrics;
        }
        if (!inRange(metrics.obbLongSideRatio, filter.obbLongSideRatioMin, filter.obbLongSideRatioMax)) {
            metrics.rejectReason = "oriented long side ratio out of range";
            return metrics;
        }
        if (!inRange(metrics.obbShortSideRatio, filter.obbShortSideRatioMin, filter.obbShortSideRatioMax)) {
            metrics.rejectReason = "oriented short side ratio out of range";
            return metrics;
        }
        if (!inRange(metrics.obbAreaRatio, filter.obbAreaRatioMin, filter.obbAreaRatioMax)) {
            metrics.rejectReason = "oriented area ratio out of range";
            return metrics;
        }
        if (!inRange(metrics.obbAspectRatioFactor, filter.obbAspectRatioMin, filter.obbAspectRatioMax)) {
            metrics.rejectReason = "oriented aspect ratio factor out of range";
            return metrics;
        }
        metrics.coarseScore = 0.30 * metrics.obbLongSideScore
            + 0.30 * metrics.obbShortSideScore
            + 0.25 * metrics.obbAreaScore
            + 0.15 * metrics.obbAspectScore;
        metrics.coarseScore = std::clamp(metrics.coarseScore, 0.0, 1.0);
        metrics.pass = true;
        return metrics;
    }

    if (useAreaFilter && !inRange(metrics.foregroundAreaRatio, filter.foregroundAreaRatioMin, filter.foregroundAreaRatioMax)) {
        metrics.rejectReason = "foreground area ratio out of range";
        return metrics;
    }
    if (!inRange(metrics.bboxAreaRatio, filter.bboxAreaRatioMin, filter.bboxAreaRatioMax)) {
        metrics.rejectReason = "bbox area ratio out of range";
        return metrics;
    }
    if (!inRange(metrics.aspectRatioFactor, filter.aspectRatioMin, filter.aspectRatioMax)) {
        metrics.rejectReason = "aspect ratio factor out of range";
        return metrics;
    }
    if (useFillFilter && !inRange(metrics.fillRatioFactor, filter.fillRatioMin, filter.fillRatioMax)) {
        metrics.rejectReason = "fill ratio factor out of range";
        return metrics;
    }

    metrics.foregroundAreaScore = ratioScore(metrics.foregroundAreaRatio);
    metrics.bboxAreaScore = ratioScore(metrics.bboxAreaRatio);
    metrics.aspectRatioScore = ratioScore(metrics.aspectRatioFactor);
    metrics.fillRatioScore = ratioScore(metrics.fillRatioFactor);
    if (filter.areaFilterMode == CandidateAreaFilterMode::ForegroundArea && useFillFilter) {
        metrics.coarseScore = 0.35 * metrics.foregroundAreaScore
            + 0.30 * metrics.bboxAreaScore
            + 0.20 * metrics.aspectRatioScore
            + 0.15 * metrics.fillRatioScore;
    } else if (filter.areaFilterMode == CandidateAreaFilterMode::ForegroundArea) {
        metrics.coarseScore = 0.45 * metrics.foregroundAreaScore
            + 0.35 * metrics.bboxAreaScore
            + 0.20 * metrics.aspectRatioScore;
    } else {
        metrics.coarseScore = 0.65 * metrics.bboxAreaScore + 0.35 * metrics.aspectRatioScore;
    }
    metrics.coarseScore = std::clamp(metrics.coarseScore, 0.0, 1.0);
    metrics.pass = true;
    return metrics;
}

cv::Rect2f rect2fFromRect(const cv::Rect& rect)
{
    return {static_cast<float>(rect.x),
            static_cast<float>(rect.y),
            static_cast<float>(rect.width),
            static_cast<float>(rect.height)};
}

int computeRoiPadding(const TemplateModel& model, const RoiParam& roi)
{
    const int maxSide = std::max(model.bbox0.width, model.bbox0.height);
    const double ratioPadding = roi.paddingRatio * static_cast<double>(maxSide);
    return std::max(0, static_cast<int>(std::ceil(std::max(static_cast<double>(roi.fixedPadding), ratioPadding))));
}

cv::Rect2f inflateRect2f(const cv::Rect2f& rect, float padding)
{
    return {rect.x - padding, rect.y - padding, rect.width + 2.0f * padding, rect.height + 2.0f * padding};
}

cv::Rect2f buildRectBasedRoi(const Candidate& candidate, int padding)
{
    return inflateRect2f(rect2fFromRect(candidate.rect0), static_cast<float>(padding));
}

cv::Rect2f buildCenterBasedTemplateRoi(const Candidate& candidate,
                                       const TemplateModel& model,
                                       const RoiParam& roi,
                                       int padding)
{
    const double templateWidth = static_cast<double>(model.bbox0.width);
    const double templateHeight = static_cast<double>(model.bbox0.height);
    const double diagonal = std::sqrt(templateWidth * templateWidth + templateHeight * templateHeight);
    double width = templateWidth;
    double height = templateHeight;
    if (roi.useTemplateDiagonal) {
        width = std::max(width, diagonal);
        height = std::max(height, diagonal);
    }
    width += 2.0 * padding;
    height += 2.0 * padding;
    cv::Point2f center = candidate.initPose0.valid
        ? cv::Point2f(static_cast<float>(candidate.initPose0.x), static_cast<float>(candidate.initPose0.y))
        : (candidate.edgeIntersectionPose0.valid
               ? cv::Point2f(static_cast<float>(candidate.edgeIntersectionPose0.x), static_cast<float>(candidate.edgeIntersectionPose0.y))
               : (candidate.rectangle2_0.isValid() ? candidate.rectangle2_0.center : candidate.center0));
    return {static_cast<float>(center.x - width * 0.5),
            static_cast<float>(center.y - height * 0.5),
            static_cast<float>(width),
            static_cast<float>(height)};
}

cv::Rect2f unionRect(const cv::Rect2f& a, const cv::Rect2f& b)
{
    const float left = std::min(a.x, b.x);
    const float top = std::min(a.y, b.y);
    const float right = std::max(a.x + a.width, b.x + b.width);
    const float bottom = std::max(a.y + a.height, b.y + b.height);
    return {left, top, std::max(0.0f, right - left), std::max(0.0f, bottom - top)};
}

cv::Rect2f limitRoiSizeAroundCenter(const cv::Rect2f& roi, const cv::Point2f& center, const RoiParam& roiParams)
{
    const float width = std::min(roi.width, static_cast<float>(roiParams.maxRoiWidth));
    const float height = std::min(roi.height, static_cast<float>(roiParams.maxRoiHeight));
    return {center.x - width * 0.5f, center.y - height * 0.5f, width, height};
}

cv::Rect rectOutward(const cv::Rect2f& rect)
{
    const int left = static_cast<int>(std::floor(rect.x));
    const int top = static_cast<int>(std::floor(rect.y));
    const int right = static_cast<int>(std::ceil(rect.x + rect.width));
    const int bottom = static_cast<int>(std::ceil(rect.y + rect.height));
    return {left, top, std::max(0, right - left), std::max(0, bottom - top)};
}

bool finalizeRoi(const cv::Rect2f& roiFloat,
                 const cv::Point2f& center,
                 cv::Size imageSize0,
                 const RoiParam& roiParams,
                 const CandidateFilterOptions& options,
                 cv::Rect2f* limitedRoi,
                 cv::Rect* clippedRoi,
                 std::string* rejectReason)
{
    if (roiFloat.width <= 0.0f || roiFloat.height <= 0.0f) {
        if (rejectReason) {
            *rejectReason = "roi is empty after clipping";
        }
        return false;
    }

    const cv::Rect2f limited = limitRoiSizeAroundCenter(roiFloat, center, roiParams);
    if (limitedRoi) {
        *limitedRoi = limited;
    }
    const double originalArea = std::max(0.0, static_cast<double>(limited.width) * static_cast<double>(limited.height));
    const cv::Rect clipped = Geometry::clipRect(rectOutward(limited), imageSize0);
    if (clippedRoi) {
        *clippedRoi = clipped;
    }
    if (clipped.empty()) {
        if (rejectReason) {
            *rejectReason = "roi is empty after clipping";
        }
        return false;
    }
    if (clipped.width < roiParams.minRoiWidth || clipped.height < roiParams.minRoiHeight) {
        if (rejectReason) {
            *rejectReason = "roi too small after clipping";
        }
        return false;
    }
    if (!options.allowClippedRoi) {
        const double clippedArea = static_cast<double>(clipped.area());
        const double retained = safeRatio(clippedArea, originalArea);
        if (retained < options.minRoiRetainedAreaRatio) {
            if (rejectReason) {
                *rejectReason = "roi clipped too much";
            }
            return false;
        }
    }
    return true;
}

cv::Rect2f buildUnclippedRoi(const Candidate& candidate,
                             const TemplateModel& model,
                             const RoiParam& roi,
                             const CandidateFilterOptions& options)
{
    const int padding = computeRoiPadding(model, roi);
    const cv::Rect2f rectBased = buildRectBasedRoi(candidate, padding);
    const cv::Rect2f centerBased = buildCenterBasedTemplateRoi(candidate, model, roi, padding);
    if (options.roiBuildMode == RoiBuildMode::FromCandidateRect) {
        return rectBased;
    }
    if (options.roiBuildMode == RoiBuildMode::FromCandidateCenterAndTemplate) {
        return centerBased;
    }
    return unionRect(rectBased, centerBased);
}

cv::Point2f roiCenterForCandidate(const Candidate& candidate)
{
    if (candidate.initPose0.valid) {
        return {static_cast<float>(candidate.initPose0.x), static_cast<float>(candidate.initPose0.y)};
    }
    if (candidate.edgeIntersectionPose0.valid) {
        return {static_cast<float>(candidate.edgeIntersectionPose0.x), static_cast<float>(candidate.edgeIntersectionPose0.y)};
    }
    if (candidate.rectangle2_0.isValid()) {
        return candidate.rectangle2_0.center;
    }
    if (candidate.center0.x != 0.0f || candidate.center0.y != 0.0f) {
        return candidate.center0;
    }
    return {static_cast<float>(candidate.rect0.x + candidate.rect0.width * 0.5),
            static_cast<float>(candidate.rect0.y + candidate.rect0.height * 0.5)};
}

void rejectCandidate(Candidate candidate,
                     const std::string& reason,
                     std::vector<Candidate>& rejected)
{
    candidate.rejected = true;
    candidate.rejectReason = QString::fromStdString(reason);
    candidate.roi0 = {};
    rejected.push_back(std::move(candidate));
}

double closenessToOne(double value)
{
    return std::isfinite(value) && value > 0.0 ? std::abs(std::log(value)) : std::numeric_limits<double>::infinity();
}

} // namespace

void CandidateFilterDebugData::clear()
{
    inputCandidates.clear();
    passedCandidates.clear();
    rejectedCandidates.clear();
    metrics.clear();
    unclippedRois0.clear();
    clippedRois0.clear();
}

CandidateFilter::CandidateFilter()
    : params_(ShapeMatchParams::defaultParams())
{
}

CandidateFilter::CandidateFilter(const ShapeMatchParams& params)
    : params_(params)
{
}

void CandidateFilter::setParams(const ShapeMatchParams& params)
{
    params_ = params;
}

const ShapeMatchParams& CandidateFilter::params() const
{
    return params_;
}

CandidateFilterResult CandidateFilter::filterFromGenerationResult(
    const CandidateGenerationResult& generationResult,
    const TemplateModel& templateModel,
    const cv::Size& imageSize0,
    const CandidateFilterOptions& options) const
{
    if (!generationResult.ok) {
        CandidateFilterResult result;
        result.ok = false;
        result.message = "candidate generation result is not ok";
        result.validation.addError(QStringLiteral("candidate generation result is not ok"));
        return result;
    }
    return filter(generationResult.candidates, templateModel, imageSize0, options);
}

CandidateFilterResult CandidateFilter::filter(
    const std::vector<Candidate>& rawCandidates,
    const TemplateModel& templateModel,
    const cv::Size& imageSize0,
    const CandidateFilterOptions& options) const
{
    QElapsedTimer timer;
    timer.start();

    CandidateFilterResult result;
    if (!validateInputs(templateModel, imageSize0, options, params_, result.validation)) {
        result.message = result.validation.message().toStdString();
        result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
        return result;
    }

    ShapeMatchParams params = params_;
    params.normalize();
    const bool wantDebug = options.enableDebug || params.enableDebug;
    CandidateFilterOptions actualOptions = options;
    actualOptions.imageSize0 = imageSize0;
    const CandidateFilterParam filterParams = params.candidateFilter;
    const RoiParam roiParams = params.roi;

    if (wantDebug) {
        result.debug.inputCandidates = rawCandidates;
    }

    if (rawCandidates.empty()) {
        result.ok = true;
        result.message = "no raw candidates";
        result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
        return result;
    }

    struct PassedRecord
    {
        Candidate candidate;
        CandidateGeometryMetrics metrics;
        cv::Rect2f unclippedRoi;
        cv::Rect clippedRoi;
    };
    std::vector<PassedRecord> passedRecords;
    std::vector<Candidate> rejected;
    std::vector<CandidateGeometryMetrics> allMetrics;
    allMetrics.reserve(rawCandidates.size());

    for (const Candidate& rawCandidate : rawCandidates) {
        Candidate candidate = rawCandidate;
        candidate.rejected = false;
        candidate.rejectReason.clear();
        CandidateGeometryMetrics metrics = computeMetrics(candidate, templateModel, filterParams);
        if (!metrics.pass
            && filterParams.allowLargeComponentForIntersectionSearch
            && filterParams.areaFilterMode == CandidateAreaFilterMode::Disabled
            && (metrics.rejectReason.find("oriented") != std::string::npos)
            && metrics.obbLongSideRatio > 0.0
            && metrics.obbShortSideRatio > 0.0
            && metrics.obbAreaRatio > 0.0
            && metrics.obbLongSideRatio <= filterParams.obbLongSideRatioMaxHard
            && metrics.obbShortSideRatio <= filterParams.obbShortSideRatioMaxHard
            && metrics.obbAreaRatio <= filterParams.obbAreaRatioMaxHard) {
            candidate.needsIntersectionPose = true;
            metrics.pass = true;
            metrics.rejectReason.clear();
            metrics.coarseScore = std::clamp(0.30 * metrics.obbLongSideScore
                    + 0.30 * metrics.obbShortSideScore
                    + 0.25 * metrics.obbAreaScore
                    + 0.15 * metrics.obbAspectScore,
                0.0,
                1.0);
        }
        if (!metrics.pass) {
            if (options.keepRejectedCandidates) {
                rejectCandidate(candidate, metrics.rejectReason, rejected);
            }
            allMetrics.push_back(metrics);
            continue;
        }

        candidate.coarseScore = metrics.coarseScore;
        // Phase 8 will replace finalScore with the full matching score.
        candidate.finalScore = metrics.coarseScore;
        candidate.responseScore = 0.0;
        candidate.refineScore = 0.0;

        cv::Rect2f unclippedRoi;
        cv::Rect clippedRoi;
        if (options.buildRoi) {
            const cv::Rect2f roiFloat = buildUnclippedRoi(candidate, templateModel, roiParams, actualOptions);
            std::string roiRejectReason;
            if (!finalizeRoi(roiFloat,
                             roiCenterForCandidate(candidate),
                             imageSize0,
                             roiParams,
                             actualOptions,
                             &unclippedRoi,
                             &clippedRoi,
                             &roiRejectReason)) {
                metrics.pass = false;
                metrics.rejectReason = roiRejectReason;
                if (options.keepRejectedCandidates) {
                    rejectCandidate(candidate, roiRejectReason, rejected);
                }
                allMetrics.push_back(metrics);
                continue;
            }
            candidate.roi0 = clippedRoi;
        } else {
            unclippedRoi = {};
            clippedRoi = {};
            candidate.roi0 = {};
        }

        passedRecords.push_back({candidate, metrics, unclippedRoi, clippedRoi});
        allMetrics.push_back(metrics);
    }

    std::stable_sort(passedRecords.begin(), passedRecords.end(), [](const PassedRecord& a, const PassedRecord& b) {
        if (a.candidate.coarseScore != b.candidate.coarseScore) {
            return a.candidate.coarseScore > b.candidate.coarseScore;
        }
        const double bboxA = closenessToOne(a.metrics.bboxAreaRatio);
        const double bboxB = closenessToOne(b.metrics.bboxAreaRatio);
        if (bboxA != bboxB) {
            return bboxA < bboxB;
        }
        const double fgA = closenessToOne(a.metrics.foregroundAreaRatio);
        const double fgB = closenessToOne(b.metrics.foregroundAreaRatio);
        if (fgA != fgB) {
            return fgA < fgB;
        }
        return a.candidate.id < b.candidate.id;
    });

    const int maxCandidates = std::max(1, filterParams.maxCandidates);
    if (static_cast<int>(passedRecords.size()) > maxCandidates) {
        for (size_t i = static_cast<size_t>(maxCandidates); i < passedRecords.size(); ++i) {
            if (options.rejectOverflowCandidates && options.keepRejectedCandidates) {
                rejectCandidate(passedRecords[i].candidate, "exceed maxCandidates", rejected);
            }
        }
        passedRecords.resize(static_cast<size_t>(maxCandidates));
    }

    result.candidates.reserve(passedRecords.size());
    for (const PassedRecord& record : passedRecords) {
        result.candidates.push_back(record.candidate);
    }
    result.rejectedCandidates = rejected;
    result.metrics = allMetrics;

    if (wantDebug) {
        result.debug.passedCandidates = result.candidates;
        result.debug.rejectedCandidates = result.rejectedCandidates;
        result.debug.metrics = result.metrics;
        result.debug.unclippedRois0.reserve(passedRecords.size());
        result.debug.clippedRois0.reserve(passedRecords.size());
        for (const PassedRecord& record : passedRecords) {
            result.debug.unclippedRois0.push_back(record.unclippedRoi);
            result.debug.clippedRois0.push_back(record.clippedRoi);
        }
    }

    result.ok = true;
    result.message = result.candidates.empty() ? "no candidates passed filter" : "ok";
    result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
    return result;
}

} // namespace VisionTools::Matching::ShapeMatch

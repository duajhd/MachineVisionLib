#include "VisionTools/Matching/ShapeMatchParams.h"

#include <algorithm>
#include <cmath>

namespace VisionTools::Matching::ShapeMatch {
namespace {

double jsonDouble(const QJsonObject& object, const QString& key, double fallback)
{
    const QJsonValue value = object.value(key);
    const double number = value.toDouble(fallback);
    return std::isfinite(number) ? number : fallback;
}

int jsonInt(const QJsonObject& object, const QString& key, int fallback)
{
    return object.value(key).toInt(fallback);
}

bool jsonBool(const QJsonObject& object, const QString& key, bool fallback)
{
    return object.value(key).isBool() ? object.value(key).toBool() : fallback;
}

int thresholdModeToInt(ThresholdMode mode)
{
    return static_cast<int>(mode);
}

ThresholdMode thresholdModeFromInt(int value)
{
    if (value < 0 || value > 2) {
        return ThresholdMode::Fixed;
    }
    return static_cast<ThresholdMode>(value);
}

int candidateMaskSourceToInt(CandidateMaskSource source)
{
    return static_cast<int>(source);
}

CandidateMaskSource candidateMaskSourceFromInt(int value)
{
    if (value < 0 || value > 2) {
        return CandidateMaskSource::EdgeStrength;
    }
    return static_cast<CandidateMaskSource>(value);
}

int candidateAreaFilterModeToInt(CandidateAreaFilterMode mode)
{
    return static_cast<int>(mode);
}

CandidateAreaFilterMode candidateAreaFilterModeFromInt(int value)
{
    if (value < 0 || value > 2) {
        return CandidateAreaFilterMode::Disabled;
    }
    return static_cast<CandidateAreaFilterMode>(value);
}

int normalMatchModeToInt(NormalMatchMode mode)
{
    return static_cast<int>(mode);
}

NormalMatchMode normalMatchModeFromInt(int value)
{
    return value == static_cast<int>(NormalMatchMode::Directed)
        ? NormalMatchMode::Directed
        : NormalMatchMode::Undirected;
}

int polarityModeToInt(PolarityMode mode)
{
    return static_cast<int>(mode);
}

PolarityMode polarityModeFromInt(int value)
{
    if (value < 0 || value > 2) {
        return PolarityMode::Ignore;
    }
    return static_cast<PolarityMode>(value);
}

int coarseCandidateModeToInt(CoarseCandidateMode mode)
{
    return static_cast<int>(mode);
}

CoarseCandidateMode coarseCandidateModeFromInt(int value)
{
    (void)value;
    return CoarseCandidateMode::ContourCoarseMatcher;
}

int level2ResponseModeToInt(Level2ResponseMode mode)
{
    return static_cast<int>(mode);
}

Level2ResponseMode level2ResponseModeFromInt(int value)
{
    if (value == static_cast<int>(Level2ResponseMode::OrientedChamfer)) {
        return Level2ResponseMode::OrientedChamfer;
    }
    if (value == static_cast<int>(Level2ResponseMode::LineModOrientationResponse)) {
        return Level2ResponseMode::LineModOrientationResponse;
    }
    return Level2ResponseMode::LineModOrientationResponse;
}

bool validRange(double minValue, double maxValue)
{
    return std::isfinite(minValue) && std::isfinite(maxValue) && minValue <= maxValue;
}

}

void EdgeExtractParam::normalize()
{
    gaussianSigma = std::max(0.0, gaussianSigma);
    cannyLow = std::clamp(cannyLow, 0.0, 255.0);
    cannyHigh = std::clamp(cannyHigh, 0.0, 255.0);
    if (cannyLow > cannyHigh) {
        std::swap(cannyLow, cannyHigh);
    }
    if (sobelAperture != 3 && sobelAperture != 5 && sobelAperture != 7) {
        sobelAperture = 3;
    }
    minEdgePointCount = std::max(0, minEdgePointCount);
}

bool EdgeExtractParam::isValid() const
{
    return std::isfinite(gaussianSigma)
        && std::isfinite(cannyLow)
        && std::isfinite(cannyHigh)
        && gaussianSigma >= 0.0
        && cannyLow >= 0.0
        && cannyHigh <= 255.0
        && cannyLow < cannyHigh
        && (sobelAperture == 3 || sobelAperture == 5 || sobelAperture == 7)
        && minEdgePointCount >= 0;
}

QJsonObject EdgeExtractParam::toJson() const
{
    return {
        {QStringLiteral("gaussianSigma"), gaussianSigma},
        {QStringLiteral("cannyLow"), cannyLow},
        {QStringLiteral("cannyHigh"), cannyHigh},
        {QStringLiteral("sobelAperture"), sobelAperture},
        {QStringLiteral("useL2Gradient"), useL2Gradient},
        {QStringLiteral("minEdgePointCount"), minEdgePointCount}
    };
}

EdgeExtractParam EdgeExtractParam::fromJson(const QJsonObject& object)
{
    EdgeExtractParam params;
    params.gaussianSigma = jsonDouble(object, QStringLiteral("gaussianSigma"), params.gaussianSigma);
    params.cannyLow = jsonDouble(object, QStringLiteral("cannyLow"), params.cannyLow);
    params.cannyHigh = jsonDouble(object, QStringLiteral("cannyHigh"), params.cannyHigh);
    params.sobelAperture = jsonInt(object, QStringLiteral("sobelAperture"), params.sobelAperture);
    params.useL2Gradient = jsonBool(object, QStringLiteral("useL2Gradient"), params.useL2Gradient);
    params.minEdgePointCount = jsonInt(object, QStringLiteral("minEdgePointCount"), params.minEdgePointCount);
    params.normalize();
    return params;
}

void SegmentationParam::normalize()
{
    thresholdLow = std::clamp(thresholdLow, 0, 255);
    thresholdHigh = std::clamp(thresholdHigh, 0, 255);
    if (thresholdLow > thresholdHigh) {
        std::swap(thresholdLow, thresholdHigh);
    }
    morphOpenSize = std::max(0, morphOpenSize);
    morphCloseSize = std::max(0, morphCloseSize);
    if (static_cast<int>(candidateMaskSource) < 0 || static_cast<int>(candidateMaskSource) > 2) {
        candidateMaskSource = CandidateMaskSource::EdgeStrength;
    }
}

bool SegmentationParam::isValid() const
{
    return thresholdLow >= 0 && thresholdLow <= 255
        && thresholdHigh >= 0 && thresholdHigh <= 255
        && thresholdLow <= thresholdHigh
        && morphOpenSize >= 0
        && morphCloseSize >= 0
        && static_cast<int>(candidateMaskSource) >= 0
        && static_cast<int>(candidateMaskSource) <= 2;
}

QJsonObject SegmentationParam::toJson() const
{
    return {
        {QStringLiteral("thresholdLow"), thresholdLow},
        {QStringLiteral("thresholdHigh"), thresholdHigh},
        {QStringLiteral("morphOpenSize"), morphOpenSize},
        {QStringLiteral("morphCloseSize"), morphCloseSize},
        {QStringLiteral("invert"), invert},
        {QStringLiteral("mode"), thresholdModeToInt(mode)},
        {QStringLiteral("candidateMaskSource"), candidateMaskSourceToInt(candidateMaskSource)}
    };
}

SegmentationParam SegmentationParam::fromJson(const QJsonObject& object)
{
    SegmentationParam params;
    params.thresholdLow = jsonInt(object, QStringLiteral("thresholdLow"), params.thresholdLow);
    params.thresholdHigh = jsonInt(object, QStringLiteral("thresholdHigh"), params.thresholdHigh);
    params.morphOpenSize = jsonInt(object, QStringLiteral("morphOpenSize"), params.morphOpenSize);
    params.morphCloseSize = jsonInt(object, QStringLiteral("morphCloseSize"), params.morphCloseSize);
    params.invert = jsonBool(object, QStringLiteral("invert"), params.invert);
    params.mode = thresholdModeFromInt(jsonInt(object, QStringLiteral("mode"), thresholdModeToInt(params.mode)));
    params.candidateMaskSource = candidateMaskSourceFromInt(jsonInt(object, QStringLiteral("candidateMaskSource"), candidateMaskSourceToInt(params.candidateMaskSource)));
    params.normalize();
    return params;
}

void CandidateFilterParam::normalize()
{
    foregroundAreaRatioMin = std::max(0.0, foregroundAreaRatioMin);
    foregroundAreaRatioMax = std::max(foregroundAreaRatioMin, foregroundAreaRatioMax);
    bboxAreaRatioMin = std::max(0.0, bboxAreaRatioMin);
    bboxAreaRatioMax = std::max(bboxAreaRatioMin, bboxAreaRatioMax);
    aspectRatioMin = std::max(0.0, aspectRatioMin);
    aspectRatioMax = std::max(aspectRatioMin, aspectRatioMax);
    fillRatioMin = std::max(0.0, fillRatioMin);
    fillRatioMax = std::max(fillRatioMin, fillRatioMax);
    obbLongSideRatioMin = std::max(0.0, obbLongSideRatioMin);
    obbLongSideRatioMax = std::max(obbLongSideRatioMin, obbLongSideRatioMax);
    obbShortSideRatioMin = std::max(0.0, obbShortSideRatioMin);
    obbShortSideRatioMax = std::max(obbShortSideRatioMin, obbShortSideRatioMax);
    obbAreaRatioMin = std::max(0.0, obbAreaRatioMin);
    obbAreaRatioMax = std::max(obbAreaRatioMin, obbAreaRatioMax);
    obbAspectRatioMin = std::max(0.0, obbAspectRatioMin);
    obbAspectRatioMax = std::max(obbAspectRatioMin, obbAspectRatioMax);
    obbLongSideRatioMaxHard = std::max(obbLongSideRatioMax, obbLongSideRatioMaxHard);
    obbShortSideRatioMaxHard = std::max(obbShortSideRatioMax, obbShortSideRatioMaxHard);
    obbAreaRatioMaxHard = std::max(obbAreaRatioMax, obbAreaRatioMaxHard);
    maxCandidates = std::max(1, maxCandidates);
    if (static_cast<int>(areaFilterMode) < 0 || static_cast<int>(areaFilterMode) > 2) {
        areaFilterMode = CandidateAreaFilterMode::Disabled;
    }
}

bool CandidateFilterParam::isValid() const
{
    return validRange(foregroundAreaRatioMin, foregroundAreaRatioMax)
        && validRange(bboxAreaRatioMin, bboxAreaRatioMax)
        && validRange(aspectRatioMin, aspectRatioMax)
        && validRange(fillRatioMin, fillRatioMax)
        && validRange(obbLongSideRatioMin, obbLongSideRatioMax)
        && validRange(obbShortSideRatioMin, obbShortSideRatioMax)
        && validRange(obbAreaRatioMin, obbAreaRatioMax)
        && validRange(obbAspectRatioMin, obbAspectRatioMax)
        && obbLongSideRatioMaxHard >= obbLongSideRatioMax
        && obbShortSideRatioMaxHard >= obbShortSideRatioMax
        && obbAreaRatioMaxHard >= obbAreaRatioMax
        && static_cast<int>(areaFilterMode) >= 0
        && static_cast<int>(areaFilterMode) <= 2
        && maxCandidates > 0;
}

QJsonObject CandidateFilterParam::toJson() const
{
    return {
        {QStringLiteral("foregroundAreaRatioMin"), foregroundAreaRatioMin},
        {QStringLiteral("foregroundAreaRatioMax"), foregroundAreaRatioMax},
        {QStringLiteral("bboxAreaRatioMin"), bboxAreaRatioMin},
        {QStringLiteral("bboxAreaRatioMax"), bboxAreaRatioMax},
        {QStringLiteral("aspectRatioMin"), aspectRatioMin},
        {QStringLiteral("aspectRatioMax"), aspectRatioMax},
        {QStringLiteral("fillRatioMin"), fillRatioMin},
        {QStringLiteral("fillRatioMax"), fillRatioMax},
        {QStringLiteral("obbLongSideRatioMin"), obbLongSideRatioMin},
        {QStringLiteral("obbLongSideRatioMax"), obbLongSideRatioMax},
        {QStringLiteral("obbShortSideRatioMin"), obbShortSideRatioMin},
        {QStringLiteral("obbShortSideRatioMax"), obbShortSideRatioMax},
        {QStringLiteral("obbAreaRatioMin"), obbAreaRatioMin},
        {QStringLiteral("obbAreaRatioMax"), obbAreaRatioMax},
        {QStringLiteral("obbAspectRatioMin"), obbAspectRatioMin},
        {QStringLiteral("obbAspectRatioMax"), obbAspectRatioMax},
        {QStringLiteral("maxCandidates"), maxCandidates},
        {QStringLiteral("areaFilterMode"), candidateAreaFilterModeToInt(areaFilterMode)},
        {QStringLiteral("useRectangle2FilterForEdgeMask"), useRectangle2FilterForEdgeMask},
        {QStringLiteral("enableForegroundAreaRatioFilter"), enableForegroundAreaRatioFilter},
        {QStringLiteral("allowLargeComponentForIntersectionSearch"), allowLargeComponentForIntersectionSearch},
        {QStringLiteral("obbLongSideRatioMaxHard"), obbLongSideRatioMaxHard},
        {QStringLiteral("obbShortSideRatioMaxHard"), obbShortSideRatioMaxHard},
        {QStringLiteral("obbAreaRatioMaxHard"), obbAreaRatioMaxHard},
        {QStringLiteral("enableFillRatioFilter"), enableFillRatioFilter}
    };
}

CandidateFilterParam CandidateFilterParam::fromJson(const QJsonObject& object)
{
    CandidateFilterParam params;
    params.foregroundAreaRatioMin = jsonDouble(object, QStringLiteral("foregroundAreaRatioMin"), params.foregroundAreaRatioMin);
    params.foregroundAreaRatioMax = jsonDouble(object, QStringLiteral("foregroundAreaRatioMax"), params.foregroundAreaRatioMax);
    params.bboxAreaRatioMin = jsonDouble(object, QStringLiteral("bboxAreaRatioMin"), params.bboxAreaRatioMin);
    params.bboxAreaRatioMax = jsonDouble(object, QStringLiteral("bboxAreaRatioMax"), params.bboxAreaRatioMax);
    params.aspectRatioMin = jsonDouble(object, QStringLiteral("aspectRatioMin"), params.aspectRatioMin);
    params.aspectRatioMax = jsonDouble(object, QStringLiteral("aspectRatioMax"), params.aspectRatioMax);
    params.fillRatioMin = jsonDouble(object, QStringLiteral("fillRatioMin"), params.fillRatioMin);
    params.fillRatioMax = jsonDouble(object, QStringLiteral("fillRatioMax"), params.fillRatioMax);
    params.obbLongSideRatioMin = jsonDouble(object, QStringLiteral("obbLongSideRatioMin"), params.obbLongSideRatioMin);
    params.obbLongSideRatioMax = jsonDouble(object, QStringLiteral("obbLongSideRatioMax"), params.obbLongSideRatioMax);
    params.obbShortSideRatioMin = jsonDouble(object, QStringLiteral("obbShortSideRatioMin"), params.obbShortSideRatioMin);
    params.obbShortSideRatioMax = jsonDouble(object, QStringLiteral("obbShortSideRatioMax"), params.obbShortSideRatioMax);
    params.obbAreaRatioMin = jsonDouble(object, QStringLiteral("obbAreaRatioMin"), params.obbAreaRatioMin);
    params.obbAreaRatioMax = jsonDouble(object, QStringLiteral("obbAreaRatioMax"), params.obbAreaRatioMax);
    params.obbAspectRatioMin = jsonDouble(object, QStringLiteral("obbAspectRatioMin"), params.obbAspectRatioMin);
    params.obbAspectRatioMax = jsonDouble(object, QStringLiteral("obbAspectRatioMax"), params.obbAspectRatioMax);
    params.maxCandidates = jsonInt(object, QStringLiteral("maxCandidates"), params.maxCandidates);
    params.areaFilterMode = candidateAreaFilterModeFromInt(jsonInt(object, QStringLiteral("areaFilterMode"), candidateAreaFilterModeToInt(params.areaFilterMode)));
    params.useRectangle2FilterForEdgeMask = jsonBool(object, QStringLiteral("useRectangle2FilterForEdgeMask"), params.useRectangle2FilterForEdgeMask);
    params.enableForegroundAreaRatioFilter = jsonBool(object, QStringLiteral("enableForegroundAreaRatioFilter"), params.enableForegroundAreaRatioFilter);
    params.allowLargeComponentForIntersectionSearch = jsonBool(object, QStringLiteral("allowLargeComponentForIntersectionSearch"), params.allowLargeComponentForIntersectionSearch);
    params.obbLongSideRatioMaxHard = jsonDouble(object, QStringLiteral("obbLongSideRatioMaxHard"), params.obbLongSideRatioMaxHard);
    params.obbShortSideRatioMaxHard = jsonDouble(object, QStringLiteral("obbShortSideRatioMaxHard"), params.obbShortSideRatioMaxHard);
    params.obbAreaRatioMaxHard = jsonDouble(object, QStringLiteral("obbAreaRatioMaxHard"), params.obbAreaRatioMaxHard);
    params.enableFillRatioFilter = jsonBool(object, QStringLiteral("enableFillRatioFilter"), params.enableFillRatioFilter);
    params.normalize();
    return params;
}

void RoiParam::normalize()
{
    fixedPadding = std::max(0, fixedPadding);
    paddingRatio = std::max(0.0, paddingRatio);
    minRoiWidth = std::max(1, minRoiWidth);
    minRoiHeight = std::max(1, minRoiHeight);
    maxRoiWidth = std::max(minRoiWidth, maxRoiWidth);
    maxRoiHeight = std::max(minRoiHeight, maxRoiHeight);
}

bool RoiParam::isValid() const
{
    return fixedPadding >= 0
        && std::isfinite(paddingRatio)
        && paddingRatio >= 0.0
        && minRoiWidth > 0
        && minRoiHeight > 0
        && maxRoiWidth >= minRoiWidth
        && maxRoiHeight >= minRoiHeight;
}

QJsonObject RoiParam::toJson() const
{
    return {
        {QStringLiteral("fixedPadding"), fixedPadding},
        {QStringLiteral("paddingRatio"), paddingRatio},
        {QStringLiteral("useTemplateDiagonal"), useTemplateDiagonal},
        {QStringLiteral("minRoiWidth"), minRoiWidth},
        {QStringLiteral("minRoiHeight"), minRoiHeight},
        {QStringLiteral("maxRoiWidth"), maxRoiWidth},
        {QStringLiteral("maxRoiHeight"), maxRoiHeight}
    };
}

RoiParam RoiParam::fromJson(const QJsonObject& object)
{
    RoiParam params;
    params.fixedPadding = jsonInt(object, QStringLiteral("fixedPadding"), params.fixedPadding);
    params.paddingRatio = jsonDouble(object, QStringLiteral("paddingRatio"), params.paddingRatio);
    params.useTemplateDiagonal = jsonBool(object, QStringLiteral("useTemplateDiagonal"), params.useTemplateDiagonal);
    params.minRoiWidth = jsonInt(object, QStringLiteral("minRoiWidth"), params.minRoiWidth);
    params.minRoiHeight = jsonInt(object, QStringLiteral("minRoiHeight"), params.minRoiHeight);
    params.maxRoiWidth = jsonInt(object, QStringLiteral("maxRoiWidth"), params.maxRoiWidth);
    params.maxRoiHeight = jsonInt(object, QStringLiteral("maxRoiHeight"), params.maxRoiHeight);
    params.normalize();
    return params;
}

void ResponseSearchParam::normalize()
{
    if (!std::isfinite(angleStartDeg)) {
        angleStartDeg = 0.0;
    }
    if (!std::isfinite(angleEndDeg) || angleEndDeg <= angleStartDeg) {
        angleEndDeg = angleStartDeg + 360.0;
    }
    coarseAngleStepDeg = std::max(1, coarseAngleStepDeg);
    fineAngleStepDeg = std::max(1, fineAngleStepDeg);
    fineAngleRangeDeg = std::max(0, fineAngleRangeDeg);
    chamferSigma = std::max(1.0e-6, chamferSigma);
    maxDistance = std::max(1.0e-6, maxDistance);
    maxTemplatePointsForResponse = std::max(1, maxTemplatePointsForResponse);
    orientationGamma = std::isfinite(orientationGamma) ? std::max(0.0, orientationGamma) : 1.0;
}

bool ResponseSearchParam::isValid() const
{
    return std::isfinite(angleStartDeg)
        && std::isfinite(angleEndDeg)
        && angleEndDeg > angleStartDeg
        && coarseAngleStepDeg > 0
        && fineAngleStepDeg > 0
        && fineAngleRangeDeg >= 0
        && std::isfinite(chamferSigma)
        && chamferSigma > 0.0
        && std::isfinite(maxDistance)
        && maxDistance > 0.0
        && maxTemplatePointsForResponse > 0
        && std::isfinite(orientationGamma)
        && orientationGamma >= 0.0;
}

QJsonObject ResponseSearchParam::toJson() const
{
    return {
        {QStringLiteral("enabled"), enabled},
        {QStringLiteral("angleStartDeg"), angleStartDeg},
        {QStringLiteral("angleEndDeg"), angleEndDeg},
        {QStringLiteral("coarseAngleStepDeg"), coarseAngleStepDeg},
        {QStringLiteral("fineAngleStepDeg"), fineAngleStepDeg},
        {QStringLiteral("fineAngleRangeDeg"), fineAngleRangeDeg},
        {QStringLiteral("chamferSigma"), chamferSigma},
        {QStringLiteral("maxDistance"), maxDistance},
        {QStringLiteral("useOrientation"), useOrientation},
        {QStringLiteral("usePolarity"), usePolarity},
        {QStringLiteral("maxTemplatePointsForResponse"), maxTemplatePointsForResponse},
        {QStringLiteral("normalMatchMode"), normalMatchModeToInt(normalMatchMode)},
        {QStringLiteral("polarityMode"), polarityModeToInt(polarityMode)},
        {QStringLiteral("orientationGamma"), orientationGamma},
        {QStringLiteral("keepBestResponseMap"), keepBestResponseMap}
    };
}

ResponseSearchParam ResponseSearchParam::fromJson(const QJsonObject& object)
{
    ResponseSearchParam params{};
    params.enabled = jsonBool(object, QStringLiteral("enabled"), params.enabled);
    params.angleStartDeg = jsonDouble(object, QStringLiteral("angleStartDeg"), params.angleStartDeg);
    params.angleEndDeg = jsonDouble(object, QStringLiteral("angleEndDeg"), params.angleEndDeg);
    params.coarseAngleStepDeg = jsonInt(object, QStringLiteral("coarseAngleStepDeg"), params.coarseAngleStepDeg);
    params.fineAngleStepDeg = jsonInt(object, QStringLiteral("fineAngleStepDeg"), params.fineAngleStepDeg);
    params.fineAngleRangeDeg = jsonInt(object, QStringLiteral("fineAngleRangeDeg"), params.fineAngleRangeDeg);
    params.chamferSigma = jsonDouble(object, QStringLiteral("chamferSigma"), params.chamferSigma);
    params.maxDistance = jsonDouble(object, QStringLiteral("maxDistance"), params.maxDistance);
    params.useOrientation = jsonBool(object, QStringLiteral("useOrientation"), params.useOrientation);
    params.usePolarity = jsonBool(object, QStringLiteral("usePolarity"), params.usePolarity);
    params.maxTemplatePointsForResponse = jsonInt(object, QStringLiteral("maxTemplatePointsForResponse"), params.maxTemplatePointsForResponse);
    params.normalMatchMode = normalMatchModeFromInt(jsonInt(object, QStringLiteral("normalMatchMode"), normalMatchModeToInt(params.normalMatchMode)));
    params.polarityMode = polarityModeFromInt(jsonInt(object, QStringLiteral("polarityMode"), polarityModeToInt(params.polarityMode)));
    params.orientationGamma = jsonDouble(object, QStringLiteral("orientationGamma"), params.orientationGamma);
    params.keepBestResponseMap = jsonBool(object, QStringLiteral("keepBestResponseMap"), params.keepBestResponseMap);
    params.normalize();
    return params;
}

void LmParam::normalize()
{
    iterations = std::clamp(iterations, 3, 5);
    initialLambda = std::max(1.0e-12, initialLambda);
    maxTranslationStep = std::max(0.0, maxTranslationStep);
    maxDx = std::max(0.0, maxDx);
    maxDy = std::max(0.0, maxDy);
    maxAngleStepDeg = std::max(0.0, maxAngleStepDeg);
    maxDthetaDeg = std::max(0.0, maxDthetaDeg);
    huberDelta = std::max(1.0e-12, huberDelta);
    minInlierRatio = std::clamp(minInlierRatio, 0.0, 1.0);
    maxRmsError = std::max(0.0, maxRmsError);
    minLmPoints = std::max(0, minLmPoints);
    maxTemplatePointsForRefine = std::max(1, maxTemplatePointsForRefine);
}

bool LmParam::isValid() const
{
    return iterations >= 3
        && iterations <= 5
        && std::isfinite(initialLambda)
        && initialLambda > 0.0
        && std::isfinite(maxTranslationStep)
        && maxTranslationStep >= 0.0
        && std::isfinite(maxDx)
        && maxDx >= 0.0
        && std::isfinite(maxDy)
        && maxDy >= 0.0
        && std::isfinite(maxAngleStepDeg)
        && maxAngleStepDeg >= 0.0
        && std::isfinite(maxDthetaDeg)
        && maxDthetaDeg >= 0.0
        && std::isfinite(huberDelta)
        && huberDelta > 0.0
        && std::isfinite(minInlierRatio)
        && minInlierRatio >= 0.0
        && minInlierRatio <= 1.0
        && std::isfinite(maxRmsError)
        && maxRmsError >= 0.0
        && minLmPoints >= 0
        && maxTemplatePointsForRefine > 0;
}

QJsonObject LmParam::toJson() const
{
    return {
        {QStringLiteral("iterations"), iterations},
        {QStringLiteral("initialLambda"), initialLambda},
        {QStringLiteral("maxTranslationStep"), maxTranslationStep},
        {QStringLiteral("maxDx"), maxDx},
        {QStringLiteral("maxDy"), maxDy},
        {QStringLiteral("maxAngleStepDeg"), maxAngleStepDeg},
        {QStringLiteral("maxDthetaDeg"), maxDthetaDeg},
        {QStringLiteral("huberDelta"), huberDelta},
        {QStringLiteral("minInlierRatio"), minInlierRatio},
        {QStringLiteral("maxRmsError"), maxRmsError},
        {QStringLiteral("minLmPoints"), minLmPoints},
        {QStringLiteral("maxTemplatePointsForRefine"), maxTemplatePointsForRefine},
        {QStringLiteral("useRobustLoss"), useRobustLoss},
        {QStringLiteral("useOrientationResidual"), useOrientationResidual}
    };
}

LmParam LmParam::fromJson(const QJsonObject& object)
{
    LmParam params{};
    params.iterations = jsonInt(object, QStringLiteral("iterations"), params.iterations);
    params.initialLambda = jsonDouble(object, QStringLiteral("initialLambda"), params.initialLambda);
    params.maxTranslationStep = jsonDouble(object, QStringLiteral("maxTranslationStep"), params.maxTranslationStep);
    params.maxDx = jsonDouble(object, QStringLiteral("maxDx"), params.maxDx);
    params.maxDy = jsonDouble(object, QStringLiteral("maxDy"), params.maxDy);
    params.maxAngleStepDeg = jsonDouble(object, QStringLiteral("maxAngleStepDeg"), params.maxAngleStepDeg);
    params.maxDthetaDeg = jsonDouble(object, QStringLiteral("maxDthetaDeg"), params.maxDthetaDeg);
    params.huberDelta = jsonDouble(object, QStringLiteral("huberDelta"), params.huberDelta);
    params.minInlierRatio = jsonDouble(object, QStringLiteral("minInlierRatio"), params.minInlierRatio);
    params.maxRmsError = jsonDouble(object, QStringLiteral("maxRmsError"), params.maxRmsError);
    params.minLmPoints = jsonInt(object, QStringLiteral("minLmPoints"), params.minLmPoints);
    params.maxTemplatePointsForRefine = jsonInt(object, QStringLiteral("maxTemplatePointsForRefine"), params.maxTemplatePointsForRefine);
    params.useRobustLoss = jsonBool(object, QStringLiteral("useRobustLoss"), params.useRobustLoss);
    params.useOrientationResidual = jsonBool(object, QStringLiteral("useOrientationResidual"), params.useOrientationResidual);
    params.normalize();
    return params;
}

void ContourCoarseMatcherParam::normalize()
{
    gaussianSigma = std::isfinite(gaussianSigma) ? std::max(0.0, gaussianSigma) : 0.0;
    cannyLow = std::isfinite(cannyLow) ? std::max(0.0, cannyLow) : 10.0;
    cannyHigh = std::isfinite(cannyHigh) ? std::max(0.0, cannyHigh) : 30.0;
    if (cannyHigh < cannyLow) {
        std::swap(cannyLow, cannyHigh);
    }
    edge.normalize();
    preContourOpenSize = std::max(0, preContourOpenSize);
    preContourCloseSize = std::max(0, preContourCloseSize);
    preContourDilateRadius = std::max(0, preContourDilateRadius);
    matchingToleranceDilateRadius = std::max(0, matchingToleranceDilateRadius);
    if (retrievalMode < 0 || retrievalMode > 4) {
        retrievalMode = 1;
    }
    if (approximationMode < 1 || approximationMode > 4) {
        approximationMode = 1;
    }
    minContourPointCount = std::max(0, minContourPointCount);
    minContourArcLength = std::max(0.0, minContourArcLength);
    ignoreImageBorderPixels = std::max(0, ignoreImageBorderPixels);
    minLongSideKeepRatio = std::max(0.0, minLongSideKeepRatio);
    minShortSideKeepRatio = std::max(0.0, minShortSideKeepRatio);
    minAreaKeepRatio = std::max(0.0, minAreaKeepRatio);
    maxContourCandidates = std::max(1, maxContourCandidates);
    descriptorWidth = std::max(1, descriptorWidth);
    descriptorHeight = std::max(1, descriptorHeight);
    descriptorDilateRadius = std::max(0, descriptorDilateRadius);
}

bool ContourCoarseMatcherParam::isValid() const
{
    return std::isfinite(gaussianSigma) && gaussianSigma >= 0.0
        && std::isfinite(cannyLow) && cannyLow >= 0.0
        && std::isfinite(cannyHigh) && cannyHigh >= 0.0
        && cannyLow <= cannyHigh
        && edge.isValid()
        && retrievalMode >= 0 && retrievalMode <= 4
        && approximationMode >= 1 && approximationMode <= 4
        && minContourPointCount >= 0
        && std::isfinite(minContourArcLength) && minContourArcLength >= 0.0
        && ignoreImageBorderPixels >= 0
        && std::isfinite(minLongSideKeepRatio) && minLongSideKeepRatio >= 0.0
        && std::isfinite(minShortSideKeepRatio) && minShortSideKeepRatio >= 0.0
        && std::isfinite(minAreaKeepRatio) && minAreaKeepRatio >= 0.0
        && maxContourCandidates > 0
        && descriptorWidth > 0
        && descriptorHeight > 0
        && descriptorDilateRadius >= 0;
}

QJsonObject ContourCoarseMatcherParam::toJson() const
{
    return {
        {QStringLiteral("enabled"), enabled},
        {QStringLiteral("gaussianSigma"), gaussianSigma},
        {QStringLiteral("cannyLow"), cannyLow},
        {QStringLiteral("cannyHigh"), cannyHigh},
        {QStringLiteral("usePreprocessLevel2Edge"), usePreprocessLevel2Edge},
        {QStringLiteral("useRawEdgeForContours"), useRawEdgeForContours},
        {QStringLiteral("enablePreContourMorphology"), enablePreContourMorphology},
        {QStringLiteral("preContourOpenSize"), preContourOpenSize},
        {QStringLiteral("preContourCloseSize"), preContourCloseSize},
        {QStringLiteral("preContourDilateRadius"), preContourDilateRadius},
        {QStringLiteral("matchingToleranceDilateRadius"), matchingToleranceDilateRadius},
        {QStringLiteral("edge"), edge.toJson()},
        {QStringLiteral("retrievalMode"), retrievalMode},
        {QStringLiteral("approximationMode"), approximationMode},
        {QStringLiteral("minContourPointCount"), minContourPointCount},
        {QStringLiteral("minContourArcLength"), minContourArcLength},
        {QStringLiteral("ignoreImageBorderPixels"), ignoreImageBorderPixels},
        {QStringLiteral("minLongSideKeepRatio"), minLongSideKeepRatio},
        {QStringLiteral("minShortSideKeepRatio"), minShortSideKeepRatio},
        {QStringLiteral("minAreaKeepRatio"), minAreaKeepRatio},
        {QStringLiteral("maxContourCandidates"), maxContourCandidates},
        {QStringLiteral("buildRoiFromPose"), buildRoiFromPose},
        {QStringLiteral("descriptorWidth"), descriptorWidth},
        {QStringLiteral("descriptorHeight"), descriptorHeight},
        {QStringLiteral("descriptorDilateRadius"), descriptorDilateRadius},
        {QStringLiteral("rasterizeContourLines"), rasterizeContourLines},
        {QStringLiteral("level2ResponseMode"), level2ResponseModeToInt(level2ResponseMode)},
        {QStringLiteral("enableDebug"), enableDebug}
    };
}

ContourCoarseMatcherParam ContourCoarseMatcherParam::fromJson(const QJsonObject& object)
{
    ContourCoarseMatcherParam params;
    params.enabled = jsonBool(object, QStringLiteral("enabled"), params.enabled);
    params.gaussianSigma = jsonDouble(object, QStringLiteral("gaussianSigma"), params.gaussianSigma);
    params.cannyLow = jsonDouble(object, QStringLiteral("cannyLow"), params.cannyLow);
    params.cannyHigh = jsonDouble(object, QStringLiteral("cannyHigh"), params.cannyHigh);
    params.usePreprocessLevel2Edge = jsonBool(object, QStringLiteral("usePreprocessLevel2Edge"), params.usePreprocessLevel2Edge);
    params.useRawEdgeForContours = jsonBool(object, QStringLiteral("useRawEdgeForContours"), params.useRawEdgeForContours);
    params.enablePreContourMorphology = jsonBool(object, QStringLiteral("enablePreContourMorphology"), params.enablePreContourMorphology);
    params.preContourOpenSize = jsonInt(object, QStringLiteral("preContourOpenSize"), params.preContourOpenSize);
    params.preContourCloseSize = jsonInt(object, QStringLiteral("preContourCloseSize"), params.preContourCloseSize);
    params.preContourDilateRadius = jsonInt(object, QStringLiteral("preContourDilateRadius"), params.preContourDilateRadius);
    params.matchingToleranceDilateRadius = jsonInt(object, QStringLiteral("matchingToleranceDilateRadius"), params.matchingToleranceDilateRadius);
    params.edge = EdgeExtractParam::fromJson(object.value(QStringLiteral("edge")).toObject());
    params.retrievalMode = jsonInt(object, QStringLiteral("retrievalMode"), params.retrievalMode);
    params.approximationMode = jsonInt(object, QStringLiteral("approximationMode"), params.approximationMode);
    params.minContourPointCount = jsonInt(object, QStringLiteral("minContourPointCount"), params.minContourPointCount);
    params.minContourArcLength = jsonDouble(object, QStringLiteral("minContourArcLength"), params.minContourArcLength);
    params.ignoreImageBorderPixels = jsonInt(object, QStringLiteral("ignoreImageBorderPixels"), params.ignoreImageBorderPixels);
    params.minLongSideKeepRatio = jsonDouble(object, QStringLiteral("minLongSideKeepRatio"), params.minLongSideKeepRatio);
    params.minShortSideKeepRatio = jsonDouble(object, QStringLiteral("minShortSideKeepRatio"), params.minShortSideKeepRatio);
    params.minAreaKeepRatio = jsonDouble(object, QStringLiteral("minAreaKeepRatio"), params.minAreaKeepRatio);
    params.maxContourCandidates = jsonInt(object, QStringLiteral("maxContourCandidates"), params.maxContourCandidates);
    params.buildRoiFromPose = jsonBool(object, QStringLiteral("buildRoiFromPose"), params.buildRoiFromPose);
    params.descriptorWidth = jsonInt(object, QStringLiteral("descriptorWidth"), params.descriptorWidth);
    params.descriptorHeight = jsonInt(object, QStringLiteral("descriptorHeight"), params.descriptorHeight);
    params.descriptorDilateRadius = jsonInt(object, QStringLiteral("descriptorDilateRadius"), params.descriptorDilateRadius);
    params.rasterizeContourLines = jsonBool(object, QStringLiteral("rasterizeContourLines"), params.rasterizeContourLines);
    params.level2ResponseMode = level2ResponseModeFromInt(jsonInt(object, QStringLiteral("level2ResponseMode"), level2ResponseModeToInt(params.level2ResponseMode)));
    params.enableDebug = jsonBool(object, QStringLiteral("enableDebug"), params.enableDebug);
    params.normalize();
    return params;
}

void ShapeMatchParams::normalize()
{
    templateEdge.normalize();
    roiEdge.normalize();
    level2Edge.normalize();
    segmentation.normalize();
    candidateFilter.normalize();
    roi.normalize();
    response.normalize();
    lm.normalize();
    contourCoarse.normalize();
    coarseCandidateMode = CoarseCandidateMode::ContourCoarseMatcher;
}

bool ShapeMatchParams::isValid() const
{
    return templateEdge.isValid()
        && roiEdge.isValid()
        && level2Edge.isValid()
        && segmentation.isValid()
        && candidateFilter.isValid()
        && roi.isValid()
        && response.isValid()
        && lm.isValid()
        && contourCoarse.isValid()
        && coarseCandidateMode == CoarseCandidateMode::ContourCoarseMatcher;
}

QJsonObject ShapeMatchParams::toJson() const
{
    return {
        {QStringLiteral("templateEdge"), templateEdge.toJson()},
        {QStringLiteral("roiEdge"), roiEdge.toJson()},
        {QStringLiteral("level2Edge"), level2Edge.toJson()},
        {QStringLiteral("segmentation"), segmentation.toJson()},
        {QStringLiteral("candidateFilter"), candidateFilter.toJson()},
        {QStringLiteral("roi"), roi.toJson()},
        {QStringLiteral("response"), response.toJson()},
        {QStringLiteral("lm"), lm.toJson()},
        {QStringLiteral("contourCoarse"), contourCoarse.toJson()},
        {QStringLiteral("coarseCandidateMode"), coarseCandidateModeToInt(coarseCandidateMode)},
        {QStringLiteral("enableDebug"), enableDebug}
    };
}

ShapeMatchParams ShapeMatchParams::fromJson(const QJsonObject& object)
{
    ShapeMatchParams params{};
    params.templateEdge = EdgeExtractParam::fromJson(object.value(QStringLiteral("templateEdge")).toObject());
    params.roiEdge = EdgeExtractParam::fromJson(object.value(QStringLiteral("roiEdge")).toObject());
    params.level2Edge = EdgeExtractParam::fromJson(object.value(QStringLiteral("level2Edge")).toObject());
    params.segmentation = SegmentationParam::fromJson(object.value(QStringLiteral("segmentation")).toObject());
    params.candidateFilter = CandidateFilterParam::fromJson(object.value(QStringLiteral("candidateFilter")).toObject());
    params.roi = RoiParam::fromJson(object.value(QStringLiteral("roi")).toObject());
    params.response = ResponseSearchParam::fromJson(object.value(QStringLiteral("response")).toObject());
    params.lm = LmParam::fromJson(object.value(QStringLiteral("lm")).toObject());
    params.contourCoarse = ContourCoarseMatcherParam::fromJson(object.value(QStringLiteral("contourCoarse")).toObject());
    params.coarseCandidateMode = coarseCandidateModeFromInt(jsonInt(object, QStringLiteral("coarseCandidateMode"), coarseCandidateModeToInt(params.coarseCandidateMode)));
    params.enableDebug = jsonBool(object, QStringLiteral("enableDebug"), params.enableDebug);
    params.normalize();
    return params;
}

QVariantMap ShapeMatchParams::toVariantMap() const
{
    return toJson().toVariantMap();
}

ShapeMatchParams ShapeMatchParams::defaultParams()
{
    ShapeMatchParams params{};
    params.normalize();
    return params;
}

} // namespace VisionTools::Matching::ShapeMatch

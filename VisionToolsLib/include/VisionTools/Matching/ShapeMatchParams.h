#pragma once

#include "VisionTools/VisionTools_global.h"

#include <QJsonObject>
#include <QVariantMap>

namespace VisionTools::Matching::ShapeMatch {

enum class ThresholdMode
{
    Fixed,
    Otsu,
    Adaptive
};

enum class CandidateMaskSource
{
    GrayIntensity,
    EdgeStrength,
    CannyBinary
};

enum class CandidateAreaFilterMode
{
    Disabled,
    ForegroundArea,
    EdgePixelArea
};

enum class NormalMatchMode
{
    Undirected,
    Directed
};

enum class PolarityMode
{
    Ignore,
    Soft,
    Strict
};

enum class CoarseCandidateMode
{
    ContourCoarseMatcher
};

enum class Level2ResponseMode
{
    OrientedChamfer,
    LineModOrientationResponse,
    SoftLineMod360
};

struct VISIONTOOLS_API EdgeExtractParam
{
    double gaussianSigma = 1.0;
    double cannyLow = 50.0;
    double cannyHigh = 150.0;
    int sobelAperture = 3;
    bool useL2Gradient = true;
    int minEdgePointCount = 20;

    void normalize();
    bool isValid() const;
    QJsonObject toJson() const;
    static EdgeExtractParam fromJson(const QJsonObject& object);
};

struct VISIONTOOLS_API SegmentationParam
{
    int thresholdLow = 20;
    int thresholdHigh = 255;
    int morphOpenSize = 0;
    int morphCloseSize = 0;
    bool invert = false;
    ThresholdMode mode = ThresholdMode::Fixed;
    CandidateMaskSource candidateMaskSource = CandidateMaskSource::EdgeStrength;

    void normalize();
    bool isValid() const;
    QJsonObject toJson() const;
    static SegmentationParam fromJson(const QJsonObject& object);
};

struct VISIONTOOLS_API CandidateFilterParam
{
    double foregroundAreaRatioMin = 0.6;
    double foregroundAreaRatioMax = 1.5;
    double bboxAreaRatioMin = 0.4;
    double bboxAreaRatioMax = 3.0;
    double aspectRatioMin = 0.3;
    double aspectRatioMax = 3.0;
    double fillRatioMin = 0.5;
    double fillRatioMax = 2.0;
    double obbLongSideRatioMin = 0.6;
    double obbLongSideRatioMax = 1.6;
    double obbShortSideRatioMin = 0.6;
    double obbShortSideRatioMax = 1.8;
    double obbAreaRatioMin = 0.4;
    double obbAreaRatioMax = 2.5;
    double obbAspectRatioMin = 0.4;
    double obbAspectRatioMax = 2.5;
    int maxCandidates = 32;
    CandidateAreaFilterMode areaFilterMode = CandidateAreaFilterMode::Disabled;
    bool useRectangle2FilterForEdgeMask = true;
    bool enableForegroundAreaRatioFilter = false;
    bool enableFillRatioFilter = false;
    bool allowLargeComponentForIntersectionSearch = true;
    double obbLongSideRatioMaxHard = 5.0;
    double obbShortSideRatioMaxHard = 5.0;
    double obbAreaRatioMaxHard = 10.0;

    void normalize();
    bool isValid() const;
    QJsonObject toJson() const;
    static CandidateFilterParam fromJson(const QJsonObject& object);
};

struct VISIONTOOLS_API RoiParam
{
    int fixedPadding = 8;
    double paddingRatio = 0.05;
    bool useTemplateDiagonal = true;
    int minRoiWidth = 16;
    int minRoiHeight = 16;
    int maxRoiWidth = 4096;
    int maxRoiHeight = 4096;

    void normalize();
    bool isValid() const;
    QJsonObject toJson() const;
    static RoiParam fromJson(const QJsonObject& object);
};

struct VISIONTOOLS_API ResponseSearchParam
{
    bool enabled = false;
    double angleStartDeg = 0.0;
    double angleEndDeg = 360.0;
    int coarseAngleStepDeg = 5;
    int fineAngleStepDeg = 1;
    int fineAngleRangeDeg = 5;
    double chamferSigma = 4.0;
    double maxDistance = 10.0;
    bool useOrientation = true;
    bool usePolarity = false;
    int maxTemplatePointsForResponse = 2000;
    NormalMatchMode normalMatchMode = NormalMatchMode::Undirected;
    PolarityMode polarityMode = PolarityMode::Ignore;
    double orientationGamma = 1.0;
    bool keepBestResponseMap = true;

    void normalize();
    bool isValid() const;
    QJsonObject toJson() const;
    static ResponseSearchParam fromJson(const QJsonObject& object);
};

struct VISIONTOOLS_API LmParam
{
    int iterations = 5;
    double initialLambda = 1.0e-2;
    double maxTranslationStep = 20.0;
    double maxDx = 20.0;
    double maxDy = 20.0;
    double maxAngleStepDeg = 10.0;
    double maxDthetaDeg = 10.0;
    double huberDelta = 3.0;
    double minInlierRatio = 0.5;
    double maxRmsError = 5.0;
    int minLmPoints = 20;
    int maxTemplatePointsForRefine = 5000;
    bool useRobustLoss = true;
    bool useOrientationResidual = false;

    void normalize();
    bool isValid() const;
    QJsonObject toJson() const;
    static LmParam fromJson(const QJsonObject& object);
};

struct VISIONTOOLS_API ContourCoarseMatcherParam
{
    bool enabled = true;
    double gaussianSigma = 0.8;
    double cannyLow = 10.0;
    double cannyHigh = 30.0;
    int retrievalMode = 1;
    int approximationMode = 1;
    int minContourPointCount = 5;
    double minContourArcLength = 5.0;

    // Deprecated, not used by the simplified contour rectangle extraction path.
    bool usePreprocessLevel2Edge = true;
    bool useRawEdgeForContours = true;
    bool enablePreContourMorphology = false;
    int preContourOpenSize = 0;
    int preContourCloseSize = 0;
    int preContourDilateRadius = 0;
    int matchingToleranceDilateRadius = 1;
    EdgeExtractParam edge;
    int ignoreImageBorderPixels = 0;
    double minLongSideKeepRatio = 0.80;
    double minShortSideKeepRatio = 0.80;
    double minAreaKeepRatio = 0.60;
    int maxContourCandidates = 256;
    bool buildRoiFromPose = true;

    // Deprecated, not used by the simplified contour rectangle extraction path.
    // Kept because TemplateBuilder still builds the legacy contour descriptor snapshot.
    int descriptorWidth = 64;
    int descriptorHeight = 64;
    int descriptorDilateRadius = 1;
    bool rasterizeContourLines = true;

    Level2ResponseMode level2ResponseMode = Level2ResponseMode::LineModOrientationResponse;
    bool enableDebug = true;

    void normalize();
    bool isValid() const;
    QJsonObject toJson() const;
    static ContourCoarseMatcherParam fromJson(const QJsonObject& object);
};

struct VISIONTOOLS_API ShapeMatchParams
{
    EdgeExtractParam templateEdge;
    EdgeExtractParam roiEdge;
    EdgeExtractParam level2Edge;
    SegmentationParam segmentation;
    CandidateFilterParam candidateFilter;
    RoiParam roi;
    ResponseSearchParam response;
    LmParam lm;
    ContourCoarseMatcherParam contourCoarse;
    CoarseCandidateMode coarseCandidateMode = CoarseCandidateMode::ContourCoarseMatcher;
    bool enableDebug = true;

    void normalize();
    bool isValid() const;
    QJsonObject toJson() const;
    static ShapeMatchParams fromJson(const QJsonObject& object);
    QVariantMap toVariantMap() const;
    static ShapeMatchParams defaultParams();
};

} // namespace VisionTools::Matching::ShapeMatch

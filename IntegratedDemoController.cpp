#include "IntegratedDemoController.h"

#include "ToolResultDisplayAdapter.h"
#include "VisionDisplay/VisionDisplayItem.h"
#include "VisionTools/Backend/DependencySelfTest.h"
#include "VisionTools/CaliperTool.h"
#include "VisionTools/FindCircleTool.h"
#include "VisionTools/FindEllipseTool.h"
#include "VisionTools/FindLineTool.h"
#include "VisionTools/ImageView.h"
#include "VisionTools/Matching/CandidateGenerationTypes.h"
#include "VisionTools/Matching/ContourCoarseMatcher.h"
#include "VisionTools/Matching/GrayMatcher.h"
#include "VisionTools/Matching/ImagePreprocessor.h"
#include "VisionTools/Matching/ShapeMatchGeometry.h"
#include "VisionTools/Matching/ShapeMatchImageUtils.h"
#include "VisionTools/Matching/TemplateBuilder.h"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QImageReader>
#include <QDebug>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLineF>
#include <QPainter>
#include <QPointF>
#include <QSaveFile>
#include <QStandardPaths>
#include <QUrl>
#include <QVariantList>
#include <QVariantMap>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <QStringList>

namespace {

constexpr double pi = 3.14159265358979323846;
constexpr double lineAngleDeg = 8.0;
constexpr double lineCenterX = 260.0;
constexpr double lineCenterY = 300.0;
constexpr double circleCenterX = 560.0;
constexpr double circleCenterY = 320.0;
constexpr double circleRadius = 96.0;
constexpr double regressionCircleCenterX = 400.0;
constexpr double regressionCircleCenterY = 300.0;
constexpr double regressionCircleRadius = 120.0;
constexpr double ellipseCenterX = 400.0;
constexpr double ellipseCenterY = 300.0;
constexpr double ellipseRadiusA = 180.0;
constexpr double ellipseRadiusB = 90.0;
constexpr double ellipseAngleDeg = 25.0;
constexpr char findLineRegionToolId[] = "FindLineRegion_1";
constexpr char findCircleCalipersToolId[] = "FindCircleCalipers_1";
constexpr char singleCaliperToolId[] = "SingleCaliperDebug_1";
constexpr char grayMatchToolId[] = "GrayMatch_1";
constexpr char shapeMatchToolId[] = "ShapeMatch_1";

VisionTools::RobustLossType robustLossFromName(const QString& lossType)
{
    if (lossType.compare(QStringLiteral("None"), Qt::CaseInsensitive) == 0) {
        return VisionTools::RobustLossType::None;
    }
    if (lossType.compare(QStringLiteral("Tukey"), Qt::CaseInsensitive) == 0) {
        return VisionTools::RobustLossType::Tukey;
    }
    return VisionTools::RobustLossType::Huber;
}

QString robustLossName(VisionTools::RobustLossType lossType)
{
    switch (lossType) {
    case VisionTools::RobustLossType::None:
        return QStringLiteral("None");
    case VisionTools::RobustLossType::Huber:
        return QStringLiteral("Huber");
    case VisionTools::RobustLossType::Tukey:
        return QStringLiteral("Tukey");
    }
    return QStringLiteral("Huber");
}

VisionTools::EdgePolarity edgePolarityFromName(const QString& name)
{
    if (name.compare(QStringLiteral("DarkToLight"), Qt::CaseInsensitive) == 0) {
        return VisionTools::EdgePolarity::DarkToLight;
    }
    if (name.compare(QStringLiteral("LightToDark"), Qt::CaseInsensitive) == 0) {
        return VisionTools::EdgePolarity::LightToDark;
    }
    return VisionTools::EdgePolarity::Any;
}

int intParam(const QVariantMap& params, const QString& key, int fallback)
{
    bool ok = false;
    const int value = params.value(key, fallback).toInt(&ok);
    return ok ? value : fallback;
}

double doubleParam(const QVariantMap& params, const QString& key, double fallback)
{
    bool ok = false;
    const double value = params.value(key, fallback).toDouble(&ok);
    return ok && std::isfinite(value) ? value : fallback;
}

bool boolParam(const QVariantMap& params, const QString& key, bool fallback)
{
    return params.contains(key) ? params.value(key).toBool() : fallback;
}

VisionTools::Matching::ShapeMatch::ThresholdMode thresholdModeFromUiIndex(int index)
{
    using namespace VisionTools::Matching::ShapeMatch;
    if (index == 1) {
        return ThresholdMode::Otsu;
    }
    if (index == 2) {
        return ThresholdMode::Adaptive;
    }
    return ThresholdMode::Fixed;
}

bool isDirectGray8Image(const QImage& image)
{
    return image.format() == QImage::Format_Grayscale8
        || image.format() == QImage::Format_Indexed8;
}

cv::Mat grayQImageToMat(const QImage& image)
{
    if (image.isNull()) {
        return {};
    }
    if (!isDirectGray8Image(image)) {
        return {};
    }

    cv::Mat mat(image.height(),
                image.width(),
                CV_8UC1,
                const_cast<uchar*>(image.constBits()),
                image.bytesPerLine());
    return mat.clone();
}

cv::Rect axisAlignedRectFromRectangle2(const VisionTools::Matching::ShapeMatch::Rectangle2f& rect)
{
    if (!rect.isValid()) {
        return {};
    }
    const std::vector<cv::Point2f> corners = VisionTools::Matching::ShapeMatch::rectangle2Corners(rect);
    if (corners.size() != 4) {
        return {};
    }
    float left = corners.front().x;
    float top = corners.front().y;
    float right = corners.front().x;
    float bottom = corners.front().y;
    for (const cv::Point2f& p : corners) {
        left = std::min(left, p.x);
        top = std::min(top, p.y);
        right = std::max(right, p.x);
        bottom = std::max(bottom, p.y);
    }
    const int x0 = static_cast<int>(std::floor(left));
    const int y0 = static_cast<int>(std::floor(top));
    const int x1 = static_cast<int>(std::ceil(right));
    const int y1 = static_cast<int>(std::ceil(bottom));
    return {x0, y0, std::max(0, x1 - x0), std::max(0, y1 - y0)};
}

VisionTools::Matching::ShapeMatch::ShapeMatchParams uiShapeMatchParams(const QVariantMap& overrides = QVariantMap())
{
    using namespace VisionTools::Matching::ShapeMatch;

    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    params.normalize();
    params.enableDebug = true;
    params.segmentation.thresholdLow = intParam(overrides, QStringLiteral("thresholdLow"), 20);
    params.segmentation.thresholdHigh = intParam(overrides, QStringLiteral("thresholdHigh"), 255);
    params.segmentation.morphOpenSize = intParam(overrides, QStringLiteral("morphOpenSize"), 0);
    params.segmentation.morphCloseSize = intParam(overrides, QStringLiteral("morphCloseSize"), 0);
    params.segmentation.invert = boolParam(overrides, QStringLiteral("invert"), false);
    params.segmentation.mode = thresholdModeFromUiIndex(intParam(overrides, QStringLiteral("thresholdMode"), 0));
    params.templateEdge.cannyLow = doubleParam(overrides, QStringLiteral("cannyLow"), params.templateEdge.cannyLow);
    params.templateEdge.cannyHigh = doubleParam(overrides, QStringLiteral("cannyHigh"), params.templateEdge.cannyHigh);
    params.templateEdge.gaussianSigma = doubleParam(overrides, QStringLiteral("gaussianSigma"), params.templateEdge.gaussianSigma);
    params.templateEdge.minEdgePointCount = intParam(overrides, QStringLiteral("minEdgePointCount"), params.templateEdge.minEdgePointCount);
    params.level2Edge.cannyLow = params.templateEdge.cannyLow;
    params.level2Edge.cannyHigh = params.templateEdge.cannyHigh;
    params.level2Edge.gaussianSigma = params.templateEdge.gaussianSigma;
    params.level2Edge.minEdgePointCount = params.templateEdge.minEdgePointCount;
    params.candidateFilter.foregroundAreaRatioMin = 0.03;
    params.candidateFilter.foregroundAreaRatioMax = 30.0;
    params.candidateFilter.bboxAreaRatioMin = 0.01;
    params.candidateFilter.bboxAreaRatioMax = 1000.0;
    params.candidateFilter.aspectRatioMin = 0.03;
    params.candidateFilter.aspectRatioMax = 30.0;
    params.candidateFilter.fillRatioMin = 0.01;
    params.candidateFilter.fillRatioMax = 30.0;
    params.candidateFilter.obbLongSideRatioMax = 1000.0;
    params.candidateFilter.obbShortSideRatioMax = 1000.0;
    params.candidateFilter.obbAreaRatioMax = 1000000.0;
    params.candidateFilter.obbLongSideRatioMaxHard = 1000.0;
    params.candidateFilter.obbShortSideRatioMaxHard = 1000.0;
    params.candidateFilter.obbAreaRatioMaxHard = 1000000.0;
    params.candidateFilter.maxCandidates = 1000;
    params.contourCoarse.maxContourCandidates = 1000;
    params.roi.fixedPadding = 20;
    params.roi.paddingRatio = 0.08;
    params.response.coarseAngleStepDeg = 15;
    params.response.fineAngleStepDeg = 2;
    params.response.fineAngleRangeDeg = 6;
    params.response.maxTemplatePointsForResponse = 1000;
    params.response.keepBestResponseMap = true;
    params.normalize();
    return params;
}

QRect normalizedImageRect(double x, double y, double width, double height, const QSize& imageSize)
{
    const QRect roi(static_cast<int>(std::round(x)),
                    static_cast<int>(std::round(y)),
                    static_cast<int>(std::round(width)),
                    static_cast<int>(std::round(height)));
    return roi.normalized().intersected(QRect(0, 0, imageSize.width(), imageSize.height()));
}

void addRotatedRectOverlay(VisionDisplay::VisionDisplayItem* display,
                           const QString& toolId,
                           const QString& prefix,
                           const VisionTools::Matching::ShapeMatch::Pose2D& pose,
                           const QSizeF& size,
                           int red,
                           int green,
                           int blue)
{
    if (!display || !pose.valid || size.width() <= 0.0 || size.height() <= 0.0) {
        return;
    }

    using namespace VisionTools::Matching::ShapeMatch;

    const float halfW = static_cast<float>(size.width() * 0.5);
    const float halfH = static_cast<float>(size.height() * 0.5);
    const std::array<cv::Point2f, 4> local = {
        cv::Point2f(-halfW, -halfH),
        cv::Point2f(halfW, -halfH),
        cv::Point2f(halfW, halfH),
        cv::Point2f(-halfW, halfH)
    };

    std::array<cv::Point2f, 4> pts;
    for (int i = 0; i < 4; ++i) {
        pts[static_cast<size_t>(i)] = Geometry::transformPoint(local[static_cast<size_t>(i)], pose);
    }
    for (int i = 0; i < 4; ++i) {
        const auto& a = pts[static_cast<size_t>(i)];
        const auto& b = pts[static_cast<size_t>((i + 1) % 4)];
        display->addToolLine(toolId,
                             QStringLiteral("%1_edge_%2").arg(prefix).arg(i),
                             a.x,
                             a.y,
                             b.x,
                             b.y,
                             red,
                             green,
                             blue);
    }
}

void addTemplateContourOverlay(VisionDisplay::VisionDisplayItem* display,
                               const QString& overlayId,
                               const VisionTools::Matching::ShapeMatch::TemplateModel& model)
{
    if (!display || !model.isValid()) {
        return;
    }

    constexpr int kMaxTemplateOverlayContours = 128;
    constexpr int kMaxTemplateOverlayPoints = 2500;
    VisionDisplay::VisionDisplayOverlayData overlay;
    int contourCount = 0;
    int totalPointCount = 0;
    for (const std::vector<int>& contour : model.contours) {
        if (contour.size() < 2) {
            continue;
        }
        if (contourCount >= kMaxTemplateOverlayContours || totalPointCount >= kMaxTemplateOverlayPoints) {
            break;
        }
        VisionDisplay::OverlayPolyline polyline;
        polyline.color = QColor(80, 220, 120);
        polyline.width = 1.8;
        const int remaining = std::max(1, kMaxTemplateOverlayPoints - totalPointCount);
        const int step = contour.size() > static_cast<size_t>(remaining)
            ? static_cast<int>(std::ceil(static_cast<double>(contour.size()) / remaining))
            : 1;
        polyline.points.reserve(static_cast<qsizetype>(std::min<int>(remaining, static_cast<int>(contour.size()))));
        for (int i = 0; i < static_cast<int>(contour.size()) && totalPointCount < kMaxTemplateOverlayPoints; i += step) {
            const int pointIndex = contour[static_cast<size_t>(i)];
            if (pointIndex < 0 || pointIndex >= static_cast<int>(model.points.size())) {
                continue;
            }
            const cv::Point2f imagePoint = model.points[static_cast<size_t>(pointIndex)].p + model.center0;
            polyline.points.push_back(QPointF(imagePoint.x, imagePoint.y));
            ++totalPointCount;
        }
        if (polyline.points.size() >= 2) {
            polyline.points.push_back(polyline.points.front());
        }
        if (polyline.points.size() >= 2) {
            overlay.polylines.push_back(polyline);
            ++contourCount;
        }
    }
    display->setOverlayData(overlayId, overlay);
}

QJsonObject rectToJson(const QRect& rect)
{
    QJsonObject object;
    object.insert(QStringLiteral("x"), rect.x());
    object.insert(QStringLiteral("y"), rect.y());
    object.insert(QStringLiteral("width"), rect.width());
    object.insert(QStringLiteral("height"), rect.height());
    return object;
}

QJsonObject cvRectToJson(const cv::Rect& rect)
{
    QJsonObject object;
    object.insert(QStringLiteral("x"), rect.x);
    object.insert(QStringLiteral("y"), rect.y);
    object.insert(QStringLiteral("width"), rect.width);
    object.insert(QStringLiteral("height"), rect.height);
    return object;
}

QJsonObject poseToJson(const VisionTools::Matching::ShapeMatch::Pose2D& pose)
{
    QJsonObject object;
    object.insert(QStringLiteral("valid"), pose.valid);
    object.insert(QStringLiteral("x"), pose.x);
    object.insert(QStringLiteral("y"), pose.y);
    object.insert(QStringLiteral("angleDeg"), pose.angleDeg);
    object.insert(QStringLiteral("score"), pose.score);
    return object;
}

QString defaultShapeMatchReportPath()
{
    QString baseDir = QDir::currentPath();
    QDir dir(baseDir);
    dir.mkpath(QStringLiteral("shape_match/reports"));
    return dir.filePath(QStringLiteral("shape_match/reports/latest_ui_coarse_match_report.json"));
}

bool saveJsonObject(const QString& path, const QJsonObject& object, QString* errorMessage)
{
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        if (errorMessage) {
            *errorMessage = file.errorString();
        }
        return false;
    }
    file.write(QJsonDocument(object).toJson(QJsonDocument::Indented));
    if (!file.commit()) {
        if (errorMessage) {
            *errorMessage = file.errorString();
        }
        return false;
    }
    return true;
}

bool saveCoarseFailureReport(const QString& message,
                             const QImage& image,
                             const QRect& templateRoi,
                             bool hasTemplate,
                             QString* reportPath,
                             QString* errorMessage)
{
    QJsonObject report;
    report.insert(QStringLiteral("type"), QStringLiteral("ShapeMatchUiCoarseRunReport"));
    report.insert(QStringLiteral("version"), 1);
    report.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    report.insert(QStringLiteral("ok"), false);
    report.insert(QStringLiteral("message"), message);
    report.insert(QStringLiteral("imageWidth"), image.isNull() ? 0 : image.width());
    report.insert(QStringLiteral("imageHeight"), image.isNull() ? 0 : image.height());
    report.insert(QStringLiteral("hasTemplate"), hasTemplate);
    report.insert(QStringLiteral("templateRoi0"), rectToJson(templateRoi));
    const QString path = defaultShapeMatchReportPath();
    if (reportPath) {
        *reportPath = path;
    }
    QString error;
    const bool ok = saveJsonObject(path, report, &error);
    if (!ok && errorMessage) {
        *errorMessage = error;
    }
    return ok;
}

VisionTools::EdgePolarity edgePolarityFromIndex(int index)
{
    switch (index) {
    case 0:
        return VisionTools::EdgePolarity::DarkToLight;
    case 1:
        return VisionTools::EdgePolarity::LightToDark;
    case 2:
        return VisionTools::EdgePolarity::Any;
    default:
        return VisionTools::EdgePolarity::Any;
    }
}

QString edgePolarityName(VisionTools::EdgePolarity polarity)
{
    switch (polarity) {
    case VisionTools::EdgePolarity::DarkToLight:
        return QStringLiteral("DarkToLight");
    case VisionTools::EdgePolarity::LightToDark:
        return QStringLiteral("LightToDark");
    case VisionTools::EdgePolarity::Any:
        return QStringLiteral("Any");
    }
    return QStringLiteral("Any");
}

double findLineSearchDirectionAngleDeg(int index)
{
    switch (index) {
    case 0:
        return 90.0;
    case 1:
        return -90.0;
    case 2:
        return 0.0;
    case 3:
        return 180.0;
    default:
        return 90.0;
    }
}

QString findLineSearchDirectionName(int index)
{
    switch (index) {
    case 0:
        return QStringLiteral("TopToBottom");
    case 1:
        return QStringLiteral("BottomToTop");
    case 2:
        return QStringLiteral("LeftToRight");
    case 3:
        return QStringLiteral("RightToLeft");
    default:
        return QStringLiteral("TopToBottom");
    }
}

VisionTools::EdgeSelection edgeSelectionFromName(const QString& name)
{
    if (name.compare(QStringLiteral("First"), Qt::CaseInsensitive) == 0) {
        return VisionTools::EdgeSelection::First;
    }
    if (name.compare(QStringLiteral("Last"), Qt::CaseInsensitive) == 0) {
        return VisionTools::EdgeSelection::Last;
    }
    if (name.compare(QStringLiteral("NearestToCenter"), Qt::CaseInsensitive) == 0) {
        return VisionTools::EdgeSelection::NearestToCenter;
    }
    if (name.compare(QStringLiteral("NearestToExpected"), Qt::CaseInsensitive) == 0) {
        return VisionTools::EdgeSelection::NearestToExpected;
    }
    if (name.compare(QStringLiteral("All"), Qt::CaseInsensitive) == 0) {
        return VisionTools::EdgeSelection::All;
    }
    return VisionTools::EdgeSelection::Strongest;
}

VisionTools::EdgeSelection edgeSelectionFromIndex(int index)
{
    switch (index) {
    case 0:
        return VisionTools::EdgeSelection::Strongest;
    case 1:
        return VisionTools::EdgeSelection::First;
    case 2:
        return VisionTools::EdgeSelection::Last;
    case 3:
        return VisionTools::EdgeSelection::NearestToCenter;
    case 4:
        return VisionTools::EdgeSelection::NearestToExpected;
    case 5:
        return VisionTools::EdgeSelection::All;
    default:
        return VisionTools::EdgeSelection::Strongest;
    }
}

QString edgeSelectionName(VisionTools::EdgeSelection selection)
{
    switch (selection) {
    case VisionTools::EdgeSelection::First:
        return QStringLiteral("First");
    case VisionTools::EdgeSelection::Last:
        return QStringLiteral("Last");
    case VisionTools::EdgeSelection::Strongest:
        return QStringLiteral("Strongest");
    case VisionTools::EdgeSelection::NearestToCenter:
        return QStringLiteral("NearestToCenter");
    case VisionTools::EdgeSelection::NearestToExpected:
        return QStringLiteral("NearestToExpected");
    case VisionTools::EdgeSelection::All:
        return QStringLiteral("All");
    }
    return QStringLiteral("Strongest");
}

double polarityResponse(double gradient, VisionTools::EdgePolarity polarity)
{
    switch (polarity) {
    case VisionTools::EdgePolarity::DarkToLight:
        return gradient;
    case VisionTools::EdgePolarity::LightToDark:
        return -gradient;
    case VisionTools::EdgePolarity::Any:
        return std::abs(gradient);
    }
    return 0.0;
}

QString formatDoubleArray(const std::vector<double>& values, int precision = 3)
{
    QStringList items;
    items.reserve(static_cast<int>(values.size()));
    for (double value : values) {
        items << QString::number(value, 'f', precision);
    }
    return QStringLiteral("[%1]").arg(items.join(QStringLiteral(", ")));
}

QString formatFindCircleDiagnostics(const VisionTools::FindCircleResult& result)
{
    QStringList lines;
    lines << QStringLiteral("FindCircle Diagnostics");
    lines << QStringLiteral("caliperCount=%1").arg(result.diagnostics.caliperCount);
    lines << QStringLiteral("selectedEdgeCount=%1").arg(result.diagnostics.selectedEdgeCount);
    lines << QStringLiteral("acceptedFitPointsCount=%1").arg(result.diagnostics.fitInputPointsCount);
    lines << QStringLiteral("rejectedByExpectedWindowCount=%1").arg(result.diagnostics.rejectedByExpectedWindowCount);
    lines << QStringLiteral("rejectedPointCount=%1").arg(static_cast<int>(result.rejectedEdgePoints.size()));
    lines << QStringLiteral("inlierCount=%1").arg(result.diagnostics.inlierCount);
    lines << QStringLiteral("outlierCount=%1").arg(result.diagnostics.outlierCount);
    lines << QStringLiteral("centerX=%1").arg(result.fitResult.circle.centerX, 0, 'f', 3);
    lines << QStringLiteral("centerY=%1").arg(result.fitResult.circle.centerY, 0, 'f', 3);
    lines << QStringLiteral("radius=%1").arg(result.fitResult.circle.radius, 0, 'f', 3);
    lines << QStringLiteral("rmsError=%1").arg(result.fitResult.rmsError, 0, 'f', 6);
    lines << QStringLiteral("score=%1").arg(result.fitResult.score, 0, 'f', 6);
    lines << QStringLiteral("message=%1").arg(result.message.isEmpty() && result.ok ? QStringLiteral("OK") : result.message);
    return lines.join(QLatin1Char('\n'));
}

QString formatFindLineDiagnostics(const VisionTools::FindLineResult& result)
{
    QStringList lines;
    lines << QStringLiteral("FindLine Diagnostics");
    lines << QStringLiteral("caliperCount=%1").arg(static_cast<int>(result.calipers.size()));
    lines << QStringLiteral("lineAngleDeg=%1").arg(result.searchRegion.angleDeg, 0, 'f', 3);
    lines << QStringLiteral("searchDirectionAngleDeg=%1").arg(result.searchRegion.searchDirectionAngleDeg, 0, 'f', 3);
    lines << QStringLiteral("selectedEdgeCount=%1").arg(static_cast<int>(result.edgePoints.size()));
    lines << QStringLiteral("inputPointCount=%1").arg(static_cast<int>(result.inputPoints.size()));
    lines << QStringLiteral("inlierCount=%1").arg(static_cast<int>(result.inlierPoints.size()));
    lines << QStringLiteral("outlierCount=%1").arg(static_cast<int>(result.outlierPoints.size()));
    lines << QStringLiteral("x1=%1").arg(result.fitResult.line.x1, 0, 'f', 3);
    lines << QStringLiteral("y1=%1").arg(result.fitResult.line.y1, 0, 'f', 3);
    lines << QStringLiteral("x2=%1").arg(result.fitResult.line.x2, 0, 'f', 3);
    lines << QStringLiteral("y2=%1").arg(result.fitResult.line.y2, 0, 'f', 3);
    lines << QStringLiteral("rmsError=%1").arg(result.rmsError, 0, 'f', 6);
    lines << QStringLiteral("maxError=%1").arg(result.maxError, 0, 'f', 6);
    lines << QStringLiteral("score=%1").arg(result.score, 0, 'f', 6);
    lines << QStringLiteral("message=%1").arg(result.message.isEmpty() && result.ok ? QStringLiteral("OK") : result.message);
    return lines.join(QLatin1Char('\n'));
}

bool isFiniteEdgePoint(const VisionTools::EdgePoint& edge);

int selectedEdgeIndex(const std::vector<VisionTools::EdgePoint>& candidates,
                      const std::vector<VisionTools::EdgePoint>& selectedEdges)
{
    if (candidates.empty() || selectedEdges.empty()) {
        return -1;
    }

    const VisionTools::EdgePoint selected = selectedEdges.front();
    if (!isFiniteEdgePoint(selected)) {
        return -1;
    }
    int bestIndex = -1;
    double bestDistance = std::numeric_limits<double>::max();
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (!isFiniteEdgePoint(candidates[i])) {
            continue;
        }
        const double dx = candidates[i].x - selected.x;
        const double dy = candidates[i].y - selected.y;
        const double distance = dx * dx + dy * dy;
        if (distance < bestDistance) {
            bestDistance = distance;
            bestIndex = static_cast<int>(i);
        }
    }
    return bestIndex;
}

QVariantMap edgePointMap(const VisionTools::EdgePoint& edge,
                         int index,
                         bool selected,
                         const QString& polarity,
                         bool withinExpected)
{
    QVariantMap point;
    point.insert(QStringLiteral("id"), QStringLiteral("candidate_%1").arg(index));
    point.insert(QStringLiteral("index"), index);
    point.insert(QStringLiteral("x"), edge.x);
    point.insert(QStringLiteral("y"), edge.y);
    point.insert(QStringLiteral("nx"), edge.nx);
    point.insert(QStringLiteral("ny"), edge.ny);
    point.insert(QStringLiteral("response"), edge.response);
    point.insert(QStringLiteral("position1D"), edge.position1D);
    point.insert(QStringLiteral("subIndex"), edge.subIndex);
    point.insert(QStringLiteral("valid"), edge.valid);
    point.insert(QStringLiteral("selected"), selected);
    point.insert(QStringLiteral("polarity"), polarity);
    point.insert(QStringLiteral("withinExpected"), withinExpected);
    return point;
}

QJsonObject edgePointJson(const VisionTools::EdgePoint& edge,
                          int index,
                          bool selected,
                          const QString& polarity,
                          bool withinExpected)
{
    QJsonObject point;
    point.insert(QStringLiteral("id"), QStringLiteral("candidate_%1").arg(index));
    point.insert(QStringLiteral("index"), index);
    point.insert(QStringLiteral("x"), edge.x);
    point.insert(QStringLiteral("y"), edge.y);
    point.insert(QStringLiteral("nx"), edge.nx);
    point.insert(QStringLiteral("ny"), edge.ny);
    point.insert(QStringLiteral("response"), edge.response);
    point.insert(QStringLiteral("position1D"), edge.position1D);
    point.insert(QStringLiteral("subIndex"), edge.subIndex);
    point.insert(QStringLiteral("valid"), edge.valid);
    point.insert(QStringLiteral("selected"), selected);
    point.insert(QStringLiteral("polarity"), polarity);
    point.insert(QStringLiteral("withinExpected"), withinExpected);
    return point;
}

QVariantMap profilePeakMap(int index,
                           double subIndex,
                           double position1D,
                           double response,
                           double gradient,
                           bool aboveMinResponse)
{
    QVariantMap peak;
    peak.insert(QStringLiteral("index"), index);
    peak.insert(QStringLiteral("subIndex"), subIndex);
    peak.insert(QStringLiteral("position1D"), position1D);
    peak.insert(QStringLiteral("response"), response);
    peak.insert(QStringLiteral("gradient"), gradient);
    peak.insert(QStringLiteral("aboveMinResponse"), aboveMinResponse);
    return peak;
}

QJsonObject profilePeakJson(int index,
                            double subIndex,
                            double position1D,
                            double response,
                            double gradient,
                            bool aboveMinResponse)
{
    QJsonObject peak;
    peak.insert(QStringLiteral("index"), index);
    peak.insert(QStringLiteral("subIndex"), subIndex);
    peak.insert(QStringLiteral("position1D"), position1D);
    peak.insert(QStringLiteral("response"), response);
    peak.insert(QStringLiteral("gradient"), gradient);
    peak.insert(QStringLiteral("aboveMinResponse"), aboveMinResponse);
    return peak;
}

bool isFiniteEdgePoint(const VisionTools::EdgePoint& edge)
{
    return std::isfinite(edge.x)
        && std::isfinite(edge.y)
        && std::isfinite(edge.nx)
        && std::isfinite(edge.ny)
        && std::isfinite(edge.response)
        && std::isfinite(edge.position1D)
        && std::isfinite(edge.subIndex);
}

QString displayNameFromPath(const QString& path)
{
    const int slashIndex = std::max(path.lastIndexOf(QLatin1Char('/')),
                                    path.lastIndexOf(QLatin1Char('\\')));
    if (slashIndex >= 0 && slashIndex + 1 < path.size()) {
        return path.mid(slashIndex + 1);
    }
    return path;
}

} // namespace

IntegratedDemoController::IntegratedDemoController(QObject* parent)
    : QObject(parent)
    , m_status(QStringLiteral("Ready"))
{
}

QString IntegratedDemoController::status() const
{
    return m_status;
}

void IntegratedDemoController::bindDisplay(QObject* displayObject)
{
    m_display = qobject_cast<VisionDisplay::VisionDisplayItem*>(displayObject);
    setStatus(QStringLiteral("Ready. Load an image or reset a synthetic image."));
}

void IntegratedDemoController::resetImage()
{
    m_image = createSyntheticImage();
    m_imageKind = DemoImageKind::CircleSynthetic;
    m_shapeTemplateModel.clear();
    m_shapeTemplateRoi = QRect();
    m_shapeMatchDiagnostics.clear();
    if (m_display) {
        m_display->setKeepViewTransformOnNewImage(false);
        m_display->setAutoFitOnNewImage(true);
        m_display->setImage(m_image);
        m_display->fitToWindow();
        m_display->clearAllToolGraphics();
        m_display->resetModelRoi();
        m_display->setModelRoiVisible(true);
        m_display->setModelRoiEditable(true);
    }
    setStatus(QStringLiteral("Synthetic circle image generated. Expected C=(%1,%2), R=%3")
                  .arg(circleCenterX, 0, 'f', 1)
                  .arg(circleCenterY, 0, 'f', 1)
                  .arg(circleRadius, 0, 'f', 1));
}

void IntegratedDemoController::resetEllipseImage()
{
    if (!m_display) {
        setStatus(QStringLiteral("Display not ready"));
        return;
    }

    m_image = createEllipseImage();
    m_imageKind = DemoImageKind::EllipseSynthetic;
    m_display->setKeepViewTransformOnNewImage(false);
    m_display->setAutoFitOnNewImage(true);
    m_display->setImage(m_image);
    m_display->fitToWindow();
    m_display->clearAllToolGraphics();
    setStatus(QStringLiteral("Synthetic ellipse image generated"));
}

void IntegratedDemoController::generateCircleTestImage()
{
    if (!m_display) {
        setStatus(QStringLiteral("Display not ready"));
        return;
    }

    m_image = createCircleRegressionImage();
    m_imageKind = DemoImageKind::CircleSynthetic;
    m_display->setKeepViewTransformOnNewImage(false);
    m_display->setAutoFitOnNewImage(true);
    m_display->setImage(m_image);
    m_display->fitToWindow();
    m_display->clearAllToolGraphics();
    m_circleDiagnostics.clear();
    setStatus(QStringLiteral("Circle regression image generated. Expected C=(400.0,300.0), R=120.0"));
}

bool IntegratedDemoController::loadImage(const QString& pathOrUrl)
{
    const QString path = localFilePath(pathOrUrl);
    QImageReader reader(path);
    reader.setAutoTransform(true);
    QImage image = reader.read();
    if (image.isNull()) {
        setStatus(QStringLiteral("Load image failed: %1").arg(reader.errorString()));
        return false;
    }

    if (!isDirectGray8Image(image)) {
        setStatus(QStringLiteral("Load image failed: image must be 8-bit grayscale"));
        return false;
    }

    m_image = image;
    m_imageKind = DemoImageKind::External;
    m_shapeTemplateModel.clear();
    m_shapeTemplateRoi = QRect();
    m_shapeMatchDiagnostics.clear();
    m_grayTemplate = VisionTools::Matching::GrayTemplate();
    m_grayTemplateRoi = QRect();
    m_grayMatchDiagnostics.clear();
    if (m_display) {
        m_display->setKeepViewTransformOnNewImage(false);
        m_display->setAutoFitOnNewImage(true);
        m_display->setImage(m_image);
        m_display->fitToWindow();
        m_display->clearAllToolGraphics();
        m_display->resetModelRoi();
        m_display->setModelRoiVisible(true);
        m_display->setModelRoiEditable(true);
    }
    setStatus(QStringLiteral("Loaded %1 (%2x%3)")
                  .arg(displayNameFromPath(path))
                  .arg(m_image.width())
                  .arg(m_image.height()));
    return true;
}

void IntegratedDemoController::createFindCircleCalipers()
{
    if (!m_display || m_image.isNull()) {
        setStatus(QStringLiteral("Load an image first"));
        return;
    }

    if (m_imageKind == DemoImageKind::CircleSynthetic) {
        createSyntheticCircleCalipers();
        setStatus(QStringLiteral("Circle calipers aligned to synthetic circle. Drag handles for manual regression checks."));
        return;
    }

    m_display->createEditableCircleCalipers(QString::fromLatin1(findCircleCalipersToolId),
                                            m_image.width() * 0.5,
                                            m_image.height() * 0.5,
                                            std::min(m_image.width(), m_image.height()) * 0.25,
                                            48.0,
                                            220.0,
                                            48);
    setStatus(QStringLiteral("Circle calipers created. Drag center to move; drag red handle to resize."));
}

void IntegratedDemoController::runCaliper()
{
    if (!m_display || m_image.isNull()) {
        setStatus(QStringLiteral("Display or image not ready"));
        return;
    }

    VisionTools::CaliperRegion region;
    region.centerX = lineCenterX;
    region.centerY = lineCenterY;
    region.length = 130.0;
    region.width = 42.0;
    region.angleDeg = lineAngleDeg + 90.0;

    VisionTools::CaliperParams params;
    params.sampleCount = 121;
    params.projectionCount = 9;
    params.smoothingSigma = 1.0;
    params.minResponse = 5.0;
    params.polarity = VisionTools::EdgePolarity::DarkToLight;
    params.selection = VisionTools::EdgeSelection::Strongest;
    params.enableSubpixel = true;

    VisionTools::CaliperTool tool;
    tool.setParams(params);
    const VisionTools::CaliperResult result = tool.run(VisionTools::ImageView(m_image), region);

    ToolResultDisplayAdapter::showCaliper(m_display, QStringLiteral("Caliper_1"), region, result);
    setStatus(QStringLiteral("Caliper_1 %1 candidates=%2")
                  .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                  .arg(static_cast<int>(result.candidates.size())));
}

void IntegratedDemoController::runFindLine()
{
    runFindLineWithParams(0, 5.0, 0, 15, 20.0, 120.0);
}

void IntegratedDemoController::runFindLineWithParams(int polarity,
                                                     double minResponse,
                                                     int searchDirection,
                                                     int caliperCount,
                                                     double projectionWidth,
                                                     double searchLength)
{
    if (!m_display || m_image.isNull()) {
        setStatus(QStringLiteral("Display or image not ready"));
        return;
    }

    VisionTools::LineSearchRegion region;
    QVariantMap editableRegion = m_display->editableCaliperGeometry(QString::fromLatin1(findLineRegionToolId));
    if (!editableRegion.value(QStringLiteral("valid")).toBool()
        || editableRegion.value(QStringLiteral("type")).toString() != QStringLiteral("line")) {
        m_display->createEditableLineCalipers(QString::fromLatin1(findLineRegionToolId),
                                              lineCenterX - 180.0,
                                              lineCenterY - std::tan(lineAngleDeg * pi / 180.0) * 180.0,
                                              lineCenterX + 180.0,
                                              lineCenterY + std::tan(lineAngleDeg * pi / 180.0) * 180.0,
                                              20.0,
                                              120.0,
                                              15);
        editableRegion = m_display->editableCaliperGeometry(QString::fromLatin1(findLineRegionToolId));
    }

    const QPointF p1(editableRegion.value(QStringLiteral("x1")).toDouble(),
                     editableRegion.value(QStringLiteral("y1")).toDouble());
    const QPointF p2(editableRegion.value(QStringLiteral("x2")).toDouble(),
                     editableRegion.value(QStringLiteral("y2")).toDouble());
    const QLineF editableLine(p1, p2);
    if (editableLine.length() < 1.0) {
        setStatus(QStringLiteral("FindLine region is too short"));
        return;
    }

    const QPointF center = (p1 + p2) * 0.5;
    region.centerX = center.x();
    region.centerY = center.y();
    region.length = editableLine.length();
    region.searchLength = std::max(1.0, searchLength);
    region.angleDeg = std::atan2(p2.y() - p1.y(), p2.x() - p1.x()) * 180.0 / pi;
    region.searchDirectionAngleDeg = findLineSearchDirectionAngleDeg(searchDirection);
    region.caliperCount = std::max(2, caliperCount);
    region.caliperWidth = std::max(1.0, projectionWidth);

    VisionTools::FindLineParams params;
    params.caliperParams.sampleCount = 101;
    params.caliperParams.projectionCount = 7;
    params.caliperParams.smoothingSigma = 1.0;
    params.caliperParams.minResponse = std::max(0.0, minResponse);
    params.caliperParams.polarity = edgePolarityFromIndex(polarity);
    params.caliperParams.selection = VisionTools::EdgeSelection::NearestToExpected;
    params.caliperParams.expectedPosition1D = 0.0;
    params.caliperParams.maxPositionDeviation = region.searchLength * 0.5;
    params.caliperParams.allowFallbackSelection = false;
    params.caliperParams.enableSubpixel = true;
    params.fitParams.maxResidual = 2.5;
    params.fitParams.minInlierCount = 6;
    params.minEdgeResponse = params.caliperParams.minResponse;

    VisionTools::FindLineTool tool;
    tool.setParams(params);
    const VisionTools::FindLineResult result = tool.run(VisionTools::ImageView(m_image), region);
    m_findLineDiagnostics = formatFindLineDiagnostics(result);
    m_findLineDiagnostics += QStringLiteral("\npolarity=%1\nsearchDirection=%2")
                                 .arg(edgePolarityName(params.caliperParams.polarity),
                                      findLineSearchDirectionName(searchDirection));
    qDebug().noquote() << m_findLineDiagnostics;

    ToolResultDisplayAdapter::showFindLine(m_display, QStringLiteral("FindLine_1"), region, result);
    setStatus(QStringLiteral("FindLine_1 %1 points=%2 rms=%3")
                  .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                  .arg(static_cast<int>(result.edgePoints.size()))
                  .arg(result.fitResult.rmsError, 0, 'f', 3));
}

QString IntegratedDemoController::runFindLineStabilityTest(int polarity,
                                                           double minResponse,
                                                           int searchDirection,
                                                           int caliperCount,
                                                           double projectionWidth,
                                                           double searchLength)
{
    if (!m_display || m_image.isNull()) {
        m_findLineDiagnostics = QStringLiteral("Display or image not ready");
        setStatus(m_findLineDiagnostics);
        return m_findLineDiagnostics;
    }

    QVariantMap editableRegion = m_display->editableCaliperGeometry(QString::fromLatin1(findLineRegionToolId));
    if (!editableRegion.value(QStringLiteral("valid")).toBool()
        || editableRegion.value(QStringLiteral("type")).toString() != QStringLiteral("line")) {
        m_display->createEditableLineCalipers(QString::fromLatin1(findLineRegionToolId),
                                              lineCenterX - 180.0,
                                              lineCenterY - std::tan(lineAngleDeg * pi / 180.0) * 180.0,
                                              lineCenterX + 180.0,
                                              lineCenterY + std::tan(lineAngleDeg * pi / 180.0) * 180.0,
                                              20.0,
                                              120.0,
                                              15);
        editableRegion = m_display->editableCaliperGeometry(QString::fromLatin1(findLineRegionToolId));
    }

    const QPointF p1(editableRegion.value(QStringLiteral("x1")).toDouble(),
                     editableRegion.value(QStringLiteral("y1")).toDouble());
    const QPointF p2(editableRegion.value(QStringLiteral("x2")).toDouble(),
                     editableRegion.value(QStringLiteral("y2")).toDouble());
    const QLineF editableLine(p1, p2);
    if (editableLine.length() < 1.0) {
        m_findLineDiagnostics = QStringLiteral("FindLine region is too short");
        setStatus(m_findLineDiagnostics);
        return m_findLineDiagnostics;
    }

    VisionTools::LineSearchRegion region;
    const QPointF center = (p1 + p2) * 0.5;
    region.centerX = center.x();
    region.centerY = center.y();
    region.length = editableLine.length();
    region.searchLength = std::max(1.0, searchLength);
    region.angleDeg = std::atan2(p2.y() - p1.y(), p2.x() - p1.x()) * 180.0 / pi;
    region.searchDirectionAngleDeg = findLineSearchDirectionAngleDeg(searchDirection);
    region.caliperCount = std::max(2, caliperCount);
    region.caliperWidth = std::max(1.0, projectionWidth);

    VisionTools::FindLineParams params;
    params.caliperParams.sampleCount = 101;
    params.caliperParams.projectionCount = 7;
    params.caliperParams.smoothingSigma = 1.0;
    params.caliperParams.minResponse = std::max(0.0, minResponse);
    params.caliperParams.polarity = edgePolarityFromIndex(polarity);
    params.caliperParams.selection = VisionTools::EdgeSelection::NearestToExpected;
    params.caliperParams.expectedPosition1D = 0.0;
    params.caliperParams.maxPositionDeviation = region.searchLength * 0.5;
    params.caliperParams.allowFallbackSelection = false;
    params.caliperParams.enableSubpixel = true;
    params.fitParams.maxResidual = 2.5;
    params.fitParams.minInlierCount = 6;
    params.minEdgeResponse = params.caliperParams.minResponse;

    VisionTools::FindLineTool tool;
    tool.setParams(params);

    QStringList lines;
    int okCount = 0;
    VisionTools::FindLineResult lastResult;
    lines << QStringLiteral("FindLine Stability Test");
    for (int i = 0; i < 20; ++i) {
        lastResult = tool.run(VisionTools::ImageView(m_image), region);
        if (lastResult.ok) {
            ++okCount;
        }
        QString line = QStringLiteral("#%1 ok=%2 points=%3 rms=%4 score=%5")
                           .arg(i + 1, 2, 10, QLatin1Char('0'))
                           .arg(lastResult.ok ? QStringLiteral("true") : QStringLiteral("false"))
                           .arg(static_cast<int>(lastResult.edgePoints.size()))
                           .arg(lastResult.rmsError, 0, 'f', 6)
                           .arg(lastResult.score, 0, 'f', 6);
        if (!lastResult.ok) {
            line += QStringLiteral(" message=%1").arg(lastResult.message);
        }
        lines << line;
    }
    lines << QStringLiteral("summary okCount=%1/20 finalMessage=%2")
                 .arg(okCount)
                 .arg(lastResult.message.isEmpty() && lastResult.ok ? QStringLiteral("OK") : lastResult.message);
    lines << QStringLiteral("polarity=%1").arg(edgePolarityName(params.caliperParams.polarity));
    lines << QStringLiteral("searchDirection=%1").arg(findLineSearchDirectionName(searchDirection));
    lines << formatFindLineDiagnostics(lastResult);

    m_findLineDiagnostics = lines.join(QLatin1Char('\n'));
    qDebug().noquote() << m_findLineDiagnostics;
    ToolResultDisplayAdapter::showFindLine(m_display, QStringLiteral("FindLine_1"), region, lastResult);
    setStatus(QStringLiteral("FindLine stability %1/20 OK").arg(okCount));
    return m_findLineDiagnostics;
}

void IntegratedDemoController::runFindCircle()
{
    runFindCircleWithParams(0, 5.0, 1, 48, 48.0, 120.0);
}

void IntegratedDemoController::runFindCircleWithParams(int polarity,
                                                       double minResponse,
                                                       int searchDirection,
                                                       int caliperCount,
                                                       double projectionWidth,
                                                       double searchLength)
{
    if (!m_display || m_image.isNull()) {
        setStatus(QStringLiteral("Display or image not ready"));
        return;
    }

    if (m_imageKind == DemoImageKind::EllipseSynthetic) {
        setStatus(QStringLiteral("Current image is the ellipse regression image. Click Reset Circle Image before Run FindCircle."));
        return;
    }

    QVariantMap calipers = m_display->editableCaliperGeometry(QString::fromLatin1(findCircleCalipersToolId));
    if (!calipers.value(QStringLiteral("valid")).toBool() || calipers.value(QStringLiteral("type")).toString() != QStringLiteral("circle")) {
        createFindCircleCalipers();
        calipers = m_display->editableCaliperGeometry(QString::fromLatin1(findCircleCalipersToolId));
    }

    VisionTools::CircleSearchRegion region;
    region.centerX = calipers.value(QStringLiteral("centerX")).toDouble();
    region.centerY = calipers.value(QStringLiteral("centerY")).toDouble();
    region.radius = calipers.value(QStringLiteral("radius")).toDouble();
    region.searchLength = std::max(1.0, searchLength);
    region.caliperWidth = std::max(1.0, projectionWidth);
    region.startAngleDeg = 0.0;
    region.spanAngleDeg = 360.0;
    region.caliperCount = std::max(3, caliperCount);
    region.searchDirection = searchDirection == 0
        ? VisionTools::CircleSearchDirection::Inward
        : VisionTools::CircleSearchDirection::Outward;

    VisionTools::FindCircleParams params;
    params.caliperParams.sampleCount = 161;
    params.caliperParams.projectionCount = 9;
    params.caliperParams.smoothingSigma = 1.0;
    params.caliperParams.minResponse = std::max(0.0, minResponse);
    params.caliperParams.polarity = edgePolarityFromIndex(polarity);
    params.caliperParams.selection = VisionTools::EdgeSelection::Strongest;
    params.caliperParams.enableSubpixel = true;
    params.fitParams.maxResidual = 3.0;
    params.fitParams.minInlierCount = 12;
    params.fitParams.maxIterations = 20;
    params.fitParams.damping = 1.0e-3;
    params.fitParams.ransacResidual = 4.0;
    params.fitParams.huberDelta = 2.0;
    params.minEdgeResponse = params.caliperParams.minResponse;
    params.circleExpectedPositionTolerance = region.searchLength * 0.5;

    VisionTools::FindCircleTool tool;
    tool.setParams(params);
    const VisionTools::FindCircleResult result = tool.run(VisionTools::ImageView(m_image), region);
    m_findCircleDiagnostics = formatFindCircleDiagnostics(result);
    qDebug().noquote() << m_findCircleDiagnostics;

    m_display->clearToolGraphics(QStringLiteral("FindEllipse_1"));
    ToolResultDisplayAdapter::showFindCircle(m_display, QStringLiteral("FindCircle_1"), region, result);
    QString status = QStringLiteral("FindCircle_1 %1 points=%2 C=(%3,%4) R=%5 RMS=%6")
                  .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                  .arg(result.diagnostics.fitInputPointsCount)
                  .arg(result.fitResult.circle.centerX, 0, 'f', 2)
                  .arg(result.fitResult.circle.centerY, 0, 'f', 2)
                  .arg(result.fitResult.circle.radius, 0, 'f', 2)
                  .arg(result.fitResult.rmsError, 0, 'f', 3);
    if (!result.ok && !result.message.isEmpty()) {
        status += QStringLiteral(" message=%1").arg(result.message);
    }
    if (m_imageKind == DemoImageKind::CircleSynthetic && result.fitResult.ok) {
        status += QStringLiteral(" dC=(%1,%2) dR=%3")
                      .arg(result.fitResult.circle.centerX - circleCenterX, 0, 'f', 2)
                      .arg(result.fitResult.circle.centerY - circleCenterY, 0, 'f', 2)
                      .arg(result.fitResult.circle.radius - circleRadius, 0, 'f', 2);
    }
    setStatus(status);
}

QString IntegratedDemoController::runFindCircleStabilityTest(int polarity,
                                                             double minResponse,
                                                             int searchDirection,
                                                             int caliperCount,
                                                             double projectionWidth,
                                                             double searchLength)
{
    if (!m_display || m_image.isNull()) {
        m_findCircleDiagnostics = QStringLiteral("Display or image not ready");
        setStatus(m_findCircleDiagnostics);
        return m_findCircleDiagnostics;
    }

    if (m_imageKind == DemoImageKind::EllipseSynthetic) {
        m_findCircleDiagnostics = QStringLiteral("Current image is the ellipse regression image. Click Reset Circle Image before Run FindCircle.");
        setStatus(m_findCircleDiagnostics);
        return m_findCircleDiagnostics;
    }

    QVariantMap calipers = m_display->editableCaliperGeometry(QString::fromLatin1(findCircleCalipersToolId));
    if (!calipers.value(QStringLiteral("valid")).toBool() || calipers.value(QStringLiteral("type")).toString() != QStringLiteral("circle")) {
        createFindCircleCalipers();
        calipers = m_display->editableCaliperGeometry(QString::fromLatin1(findCircleCalipersToolId));
    }

    VisionTools::CircleSearchRegion region;
    region.centerX = calipers.value(QStringLiteral("centerX")).toDouble();
    region.centerY = calipers.value(QStringLiteral("centerY")).toDouble();
    region.radius = calipers.value(QStringLiteral("radius")).toDouble();
    region.searchLength = std::max(1.0, searchLength);
    region.caliperWidth = std::max(1.0, projectionWidth);
    region.startAngleDeg = 0.0;
    region.spanAngleDeg = 360.0;
    region.caliperCount = std::max(3, caliperCount);
    region.searchDirection = searchDirection == 0
        ? VisionTools::CircleSearchDirection::Inward
        : VisionTools::CircleSearchDirection::Outward;

    VisionTools::FindCircleParams params;
    params.caliperParams.sampleCount = 161;
    params.caliperParams.projectionCount = 9;
    params.caliperParams.smoothingSigma = 1.0;
    params.caliperParams.minResponse = std::max(0.0, minResponse);
    params.caliperParams.polarity = edgePolarityFromIndex(polarity);
    params.caliperParams.selection = VisionTools::EdgeSelection::Strongest;
    params.caliperParams.enableSubpixel = true;
    params.fitParams.maxResidual = 3.0;
    params.fitParams.minInlierCount = 12;
    params.fitParams.maxIterations = 20;
    params.fitParams.damping = 1.0e-3;
    params.fitParams.ransacResidual = 4.0;
    params.fitParams.huberDelta = 2.0;
    params.minEdgeResponse = params.caliperParams.minResponse;
    params.circleExpectedPositionTolerance = region.searchLength * 0.5;

    VisionTools::FindCircleTool tool;
    tool.setParams(params);

    QStringList lines;
    int okCount = 0;
    VisionTools::FindCircleResult lastResult;
    lines << QStringLiteral("FindCircle Stability Test");
    for (int i = 0; i < 20; ++i) {
        lastResult = tool.run(VisionTools::ImageView(m_image), region);
        if (lastResult.ok) {
            ++okCount;
        }
        QString line = QStringLiteral("#%1 ok=%2 center=(%3,%4) radius=%5 RMS=%6 score=%7 accepted=%8")
                           .arg(i + 1, 2, 10, QLatin1Char('0'))
                           .arg(lastResult.ok ? QStringLiteral("true") : QStringLiteral("false"))
                           .arg(lastResult.fitResult.circle.centerX, 0, 'f', 3)
                           .arg(lastResult.fitResult.circle.centerY, 0, 'f', 3)
                           .arg(lastResult.fitResult.circle.radius, 0, 'f', 3)
                           .arg(lastResult.fitResult.rmsError, 0, 'f', 6)
                           .arg(lastResult.fitResult.score, 0, 'f', 6)
                           .arg(lastResult.diagnostics.fitInputPointsCount);
        if (!lastResult.ok) {
            line += QStringLiteral(" message=%1").arg(lastResult.message);
        }
        lines << line;
    }
    lines << QStringLiteral("summary okCount=%1/20 finalMessage=%2")
                 .arg(okCount)
                 .arg(lastResult.message.isEmpty() && lastResult.ok ? QStringLiteral("OK") : lastResult.message);
    lines << formatFindCircleDiagnostics(lastResult);

    m_findCircleDiagnostics = lines.join(QLatin1Char('\n'));
    qDebug().noquote() << m_findCircleDiagnostics;

    ToolResultDisplayAdapter::showFindCircle(m_display, QStringLiteral("FindCircle_1"), region, lastResult);
    setStatus(QStringLiteral("FindCircle stability %1/20 OK").arg(okCount));
    return m_findCircleDiagnostics;
}

void IntegratedDemoController::runFindCircleRegression()
{
    runFindCircleRegressionInternal(false, QStringLiteral("Regression"));
}

void IntegratedDemoController::runFindCircleRegressionRobustOff()
{
    runFindCircleRegressionInternal(true, QStringLiteral("Robust Off"));
}

void IntegratedDemoController::runFindCircleRegressionCurrentSettings()
{
    runFindCircleRegressionInternal(false, QStringLiteral("Current Settings"));
}

QVariantMap IntegratedDemoController::runSingleCaliperDebug(double centerX,
                                                            double centerY,
                                                            double searchLength,
                                                            double projectionWidth,
                                                            double searchDirectionAngleDeg,
                                                            int polarity,
                                                            int edgeSelection,
                                                            double minResponse,
                                                            int projectionCount,
                                                            double smoothingSigma,
                                                            double expectedPosition1D,
                                                            double maxPositionDeviation,
                                                            int fallbackEdgeSelection)
{
    QVariantMap output;
    output.insert(QStringLiteral("ok"), false);
    output.insert(QStringLiteral("message"), QString());
    output.insert(QStringLiteral("status"), QString());
    output.insert(QStringLiteral("candidates"), QVariantList());
    output.insert(QStringLiteral("candidatesJson"), QStringLiteral("[]"));
    output.insert(QStringLiteral("profilePeaks"), QVariantList());
    output.insert(QStringLiteral("profilePeaksJson"), QStringLiteral("[]"));
    output.insert(QStringLiteral("selectedIndex"), -1);
    output.insert(QStringLiteral("hasSelected"), false);
    output.insert(QStringLiteral("centerX"), centerX);
    output.insert(QStringLiteral("centerY"), centerY);
    output.insert(QStringLiteral("searchLength"), searchLength);
    output.insert(QStringLiteral("projectionWidth"), projectionWidth);
    output.insert(QStringLiteral("caliperAngleDeg"), searchDirectionAngleDeg - 90.0);
    output.insert(QStringLiteral("searchDirectionAngleDeg"), searchDirectionAngleDeg);

    if (m_image.isNull()) {
        const QString status = QStringLiteral("Image not ready");
        output.insert(QStringLiteral("message"), status);
        output.insert(QStringLiteral("status"), status);
        m_singleCaliperDiagnostics = status;
        output.insert(QStringLiteral("diagnosticsPath"), saveSingleCaliperDiagnosticsToFile());
        setStatus(status);
        return output;
    }

    if (!std::isfinite(centerX) || !std::isfinite(centerY) || !std::isfinite(searchLength)
        || !std::isfinite(projectionWidth) || !std::isfinite(searchDirectionAngleDeg)
        || !std::isfinite(minResponse) || !std::isfinite(smoothingSigma)
        || !std::isfinite(expectedPosition1D) || !std::isfinite(maxPositionDeviation)) {
        const QString status = QStringLiteral("SingleCaliper input contains an invalid number");
        output.insert(QStringLiteral("message"), status);
        output.insert(QStringLiteral("status"), status);
        m_singleCaliperDiagnostics = status;
        output.insert(QStringLiteral("diagnosticsPath"), saveSingleCaliperDiagnosticsToFile());
        setStatus(status);
        return output;
    }

    VisionTools::CaliperRegion region;
    region.centerX = centerX;
    region.centerY = centerY;
    region.length = std::max(1.0, searchLength);
    region.width = std::max(0.0, projectionWidth);
    region.angleDeg = searchDirectionAngleDeg;

    VisionTools::CaliperParams params;
    params.sampleCount = 161;
    params.projectionCount = std::max(1, projectionCount);
    params.smoothingSigma = std::max(0.0, smoothingSigma);
    params.minResponse = std::max(0.0, minResponse);
    params.polarity = edgePolarityFromIndex(polarity);
    params.selection = edgeSelectionFromIndex(edgeSelection);
    params.fallbackSelection = edgeSelectionFromIndex(fallbackEdgeSelection);
    params.expectedPosition1D = expectedPosition1D;
    params.maxPositionDeviation = std::max(0.0, maxPositionDeviation);
    params.allowFallbackSelection = false;
    params.enableSubpixel = true;

    VisionTools::CaliperTool tool;
    tool.setParams(params);
    const VisionTools::CaliperResult result = tool.run(VisionTools::ImageView(m_image), region);

    const double angleRad = region.angleDeg * pi / 180.0;
    const double dirX = std::cos(angleRad);
    const double dirY = std::sin(angleRad);
    const double tanX = -dirY;
    const double tanY = dirX;
    const bool hasSelected = !result.selectedEdges.empty() && isFiniteEdgePoint(result.selectedEdges.front());
    const VisionTools::EdgePoint selected = hasSelected ? result.selectedEdges.front() : VisionTools::EdgePoint {};
    const int bestIndex = selectedEdgeIndex(result.candidates, result.selectedEdges);
    const bool selectedWithinExpected = hasSelected
        && std::abs(selected.position1D - params.expectedPosition1D) <= params.maxPositionDeviation;
    const QPointF expectedEdge(region.centerX + params.expectedPosition1D * dirX,
                               region.centerY + params.expectedPosition1D * dirY);

    const QString polarityText = edgePolarityName(params.polarity);
    const QString edgeSelectionText = edgeSelectionName(params.selection);
    const QString fallbackEdgeSelectionText = edgeSelectionName(params.fallbackSelection);

    QJsonArray candidatePointsJson;
    QVariantList candidatePoints;
    int filteredSelectedIndex = -1;
    for (size_t i = 0; i < result.candidates.size(); ++i) {
        if (!isFiniteEdgePoint(result.candidates[i])) {
            continue;
        }
        const bool selectedCandidate = hasSelected && static_cast<int>(i) == bestIndex;
        if (selectedCandidate) {
            filteredSelectedIndex = candidatePoints.size();
        }
        const bool withinExpected = std::abs(result.candidates[i].position1D - params.expectedPosition1D)
            <= params.maxPositionDeviation;
        const int filteredIndex = candidatePoints.size();
        candidatePoints.append(edgePointMap(result.candidates[i],
                                            filteredIndex,
                                            selectedCandidate,
                                            polarityText,
                                            withinExpected));
        candidatePointsJson.append(edgePointJson(result.candidates[i],
                                                 filteredIndex,
                                                 selectedCandidate,
                                                 polarityText,
                                                 withinExpected));
    }

    std::vector<double> responseArray;
    responseArray.reserve(result.gradient.size());
    for (double gradient : result.gradient) {
        responseArray.push_back(polarityResponse(gradient, params.polarity));
    }

    QJsonArray profilePeaksJson;
    QVariantList profilePeaks;
    const double step = result.smoothedProfile.size() > 1
        ? region.length / static_cast<double>(result.smoothedProfile.size() - 1)
        : 0.0;
    for (int i = 1; i + 1 < static_cast<int>(responseArray.size()); ++i) {
        const double response = responseArray[static_cast<size_t>(i)];
        if (response < responseArray[static_cast<size_t>(i - 1)]
            || response < responseArray[static_cast<size_t>(i + 1)]) {
            continue;
        }

        const double y0 = responseArray[static_cast<size_t>(i - 1)];
        const double y1 = response;
        const double y2 = responseArray[static_cast<size_t>(i + 1)];
        double delta = 0.0;
        const double denominator = y0 - 2.0 * y1 + y2;
        if (std::abs(denominator) > 1e-9) {
            delta = 0.5 * (y0 - y2) / denominator;
            delta = std::clamp(delta, -0.5, 0.5);
        }
        const double subIndex = static_cast<double>(i) + delta;
        const double position1D = -region.length * 0.5 + subIndex * step;
        const bool aboveMinResponse = response >= params.minResponse;
        profilePeaks.append(profilePeakMap(i,
                                           subIndex,
                                           position1D,
                                           response,
                                           result.gradient[static_cast<size_t>(i)],
                                           aboveMinResponse));
        profilePeaksJson.append(profilePeakJson(i,
                                                subIndex,
                                                position1D,
                                                response,
                                                result.gradient[static_cast<size_t>(i)],
                                                aboveMinResponse));
    }

    const int peakIndex = hasSelected ? static_cast<int>(std::round(selected.subIndex)) : -1;
    const double subpixelDelta = hasSelected ? selected.subIndex - static_cast<double>(peakIndex) : 0.0;

    QStringList lines;
    lines << QStringLiteral("Single Caliper Debug");
    lines << QStringLiteral("centerX=%1").arg(region.centerX, 0, 'f', 3);
    lines << QStringLiteral("centerY=%1").arg(region.centerY, 0, 'f', 3);
    lines << QStringLiteral("searchLength=%1").arg(region.length, 0, 'f', 3);
    lines << QStringLiteral("projectionWidth=%1").arg(region.width, 0, 'f', 3);
    lines << QStringLiteral("searchDirectionAngleDeg=%1").arg(region.angleDeg, 0, 'f', 3);
    lines << QStringLiteral("dirX=%1").arg(dirX, 0, 'f', 6);
    lines << QStringLiteral("dirY=%1").arg(dirY, 0, 'f', 6);
    lines << QStringLiteral("tanX=%1").arg(tanX, 0, 'f', 6);
    lines << QStringLiteral("tanY=%1").arg(tanY, 0, 'f', 6);
    lines << QStringLiteral("polarity=%1").arg(polarityText);
    lines << QStringLiteral("edgeSelection=%1").arg(edgeSelectionText);
    lines << QStringLiteral("fallbackEdgeSelection=%1").arg(fallbackEdgeSelectionText);
    lines << QStringLiteral("allowFallbackSelection=%1").arg(params.allowFallbackSelection ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("minResponse=%1").arg(params.minResponse, 0, 'f', 3);
    lines << QStringLiteral("projectionCount=%1").arg(params.projectionCount);
    lines << QStringLiteral("smoothingSigma=%1").arg(params.smoothingSigma, 0, 'f', 3);
    lines << QStringLiteral("expectedPosition1D=%1").arg(params.expectedPosition1D, 0, 'f', 3);
    lines << QStringLiteral("maxPositionDeviation=%1").arg(params.maxPositionDeviation, 0, 'f', 3);
    lines << QStringLiteral("ok=%1").arg(result.ok ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("message=%1").arg(result.message);
    lines << QStringLiteral("candidateCount=%1").arg(static_cast<int>(candidatePoints.size()));
    lines << QStringLiteral("selectedIndex=%1").arg(filteredSelectedIndex);
    lines << QStringLiteral("selectedWithinExpected=%1").arg(selectedWithinExpected ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("selectedByFallback=%1").arg(result.selectedByFallback ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("expected edge x=%1").arg(expectedEdge.x(), 0, 'f', 6);
    lines << QStringLiteral("expected edge y=%1").arg(expectedEdge.y(), 0, 'f', 6);
    lines << QStringLiteral("selected edge x=%1").arg(hasSelected ? selected.x : 0.0, 0, 'f', 6);
    lines << QStringLiteral("selected edge y=%1").arg(hasSelected ? selected.y : 0.0, 0, 'f', 6);
    lines << QStringLiteral("response=%1").arg(hasSelected ? selected.response : 0.0, 0, 'f', 6);
    lines << QStringLiteral("position1D=%1").arg(hasSelected ? selected.position1D : 0.0, 0, 'f', 6);
    lines << QStringLiteral("subIndex=%1").arg(hasSelected ? selected.subIndex : 0.0, 0, 'f', 6);
    lines << QStringLiteral("peakIndex=%1").arg(peakIndex);
    lines << QStringLiteral("subpixelDelta=%1").arg(subpixelDelta, 0, 'f', 6);
    lines << QStringLiteral("profile=%1").arg(formatDoubleArray(result.profile));
    lines << QStringLiteral("smoothedProfile=%1").arg(formatDoubleArray(result.smoothedProfile));
    lines << QStringLiteral("gradient=%1").arg(formatDoubleArray(result.gradient));
    lines << QStringLiteral("response array=%1").arg(formatDoubleArray(responseArray));
    lines << QStringLiteral("profile peaks:");
    for (const QVariant& value : profilePeaks) {
        const QVariantMap peak = value.toMap();
        lines << QStringLiteral("#%1 subIndex=%2 position1D=%3 response=%4 gradient=%5 aboveMinResponse=%6")
                     .arg(peak.value(QStringLiteral("index")).toInt())
                     .arg(peak.value(QStringLiteral("subIndex")).toDouble(), 0, 'f', 6)
                     .arg(peak.value(QStringLiteral("position1D")).toDouble(), 0, 'f', 6)
                     .arg(peak.value(QStringLiteral("response")).toDouble(), 0, 'f', 6)
                     .arg(peak.value(QStringLiteral("gradient")).toDouble(), 0, 'f', 6)
                     .arg(peak.value(QStringLiteral("aboveMinResponse")).toBool() ? QStringLiteral("true") : QStringLiteral("false"));
    }
    lines << QStringLiteral("candidates:");

    for (size_t i = 0; i < result.candidates.size(); ++i) {
        const VisionTools::EdgePoint& edge = result.candidates[i];
        if (!isFiniteEdgePoint(edge)) {
            lines << QStringLiteral("#%1 invalid non-finite candidate skipped").arg(static_cast<int>(i));
            continue;
        }
        const int candidatePeakIndex = static_cast<int>(std::round(edge.subIndex));
        const bool selectedCandidate = hasSelected && static_cast<int>(i) == bestIndex;
        const bool withinExpected = std::abs(edge.position1D - params.expectedPosition1D) <= params.maxPositionDeviation;
        lines << QStringLiteral("#%1 x=%2 y=%3 position1D=%4 subIndex=%5 response=%6 polarity=%7 selected=%8 withinExpected=%9 peakIndex=%10 subpixelDelta=%11")
                     .arg(static_cast<int>(i))
                     .arg(edge.x, 0, 'f', 6)
                     .arg(edge.y, 0, 'f', 6)
                     .arg(edge.position1D, 0, 'f', 6)
                     .arg(edge.subIndex, 0, 'f', 6)
                     .arg(edge.response, 0, 'f', 6)
                     .arg(polarityText)
                     .arg(selectedCandidate ? QStringLiteral("true") : QStringLiteral("false"))
                     .arg(withinExpected ? QStringLiteral("true") : QStringLiteral("false"))
                     .arg(candidatePeakIndex)
                     .arg(edge.subIndex - static_cast<double>(candidatePeakIndex), 0, 'f', 6);
    }

    m_singleCaliperDiagnostics = lines.join(QLatin1Char('\n'));
    qDebug().noquote() << m_singleCaliperDiagnostics;
    const QString diagnosticsPath = saveSingleCaliperDiagnosticsToFile();
    if (!diagnosticsPath.isEmpty()) {
        m_singleCaliperDiagnostics.append(QStringLiteral("\nSavedTo=%1").arg(diagnosticsPath));
    }

    const QString status = QStringLiteral("SingleCaliper %1 candidates=%2 selected=(%3,%4) response=%5 pos1D=%6")
                               .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                               .arg(static_cast<int>(result.candidates.size()))
                               .arg(hasSelected ? selected.x : 0.0, 0, 'f', 3)
                               .arg(hasSelected ? selected.y : 0.0, 0, 'f', 3)
                               .arg(hasSelected ? selected.response : 0.0, 0, 'f', 3)
                               .arg(hasSelected ? selected.position1D : 0.0, 0, 'f', 3);
    setStatus(status);

    output.insert(QStringLiteral("ok"), result.ok);
    output.insert(QStringLiteral("message"), result.message);
    output.insert(QStringLiteral("status"), status);
    output.insert(QStringLiteral("diagnosticsPath"), diagnosticsPath);
    output.insert(QStringLiteral("centerX"), region.centerX);
    output.insert(QStringLiteral("centerY"), region.centerY);
    output.insert(QStringLiteral("searchLength"), region.length);
    output.insert(QStringLiteral("projectionWidth"), region.width);
    output.insert(QStringLiteral("caliperAngleDeg"), region.angleDeg - 90.0);
    output.insert(QStringLiteral("searchDirectionAngleDeg"), region.angleDeg);
    output.insert(QStringLiteral("polarity"), polarityText);
    output.insert(QStringLiteral("edgeSelection"), edgeSelectionText);
    output.insert(QStringLiteral("fallbackEdgeSelection"), fallbackEdgeSelectionText);
    output.insert(QStringLiteral("allowFallbackSelection"), params.allowFallbackSelection);
    output.insert(QStringLiteral("selectedByFallback"), result.selectedByFallback);
    output.insert(QStringLiteral("selectedWithinExpected"), selectedWithinExpected);
    output.insert(QStringLiteral("minResponse"), params.minResponse);
    output.insert(QStringLiteral("projectionCount"), params.projectionCount);
    output.insert(QStringLiteral("smoothingSigma"), params.smoothingSigma);
    output.insert(QStringLiteral("expectedPosition1D"), params.expectedPosition1D);
    output.insert(QStringLiteral("maxPositionDeviation"), params.maxPositionDeviation);
    output.insert(QStringLiteral("candidateCount"), static_cast<int>(candidatePoints.size()));
    output.insert(QStringLiteral("selectedIndex"), filteredSelectedIndex);
    output.insert(QStringLiteral("hasSelected"), hasSelected && filteredSelectedIndex >= 0);
    output.insert(QStringLiteral("selectedX"), hasSelected ? selected.x : 0.0);
    output.insert(QStringLiteral("selectedY"), hasSelected ? selected.y : 0.0);
    output.insert(QStringLiteral("expectedX"), expectedEdge.x());
    output.insert(QStringLiteral("expectedY"), expectedEdge.y());
    output.insert(QStringLiteral("selectedResponse"), hasSelected ? selected.response : 0.0);
    output.insert(QStringLiteral("selectedPosition1D"), hasSelected ? selected.position1D : 0.0);
    output.insert(QStringLiteral("candidates"), candidatePoints);
    output.insert(QStringLiteral("candidatesJson"), QString::fromUtf8(QJsonDocument(candidatePointsJson).toJson(QJsonDocument::Compact)));
    output.insert(QStringLiteral("profilePeaks"), profilePeaks);
    output.insert(QStringLiteral("profilePeaksJson"), QString::fromUtf8(QJsonDocument(profilePeaksJson).toJson(QJsonDocument::Compact)));
    return output;
}

void IntegratedDemoController::clearSingleCaliperDebugGraphics()
{
    if (!m_display) {
        return;
    }
    m_display->clearToolGraphics(QString::fromLatin1(singleCaliperToolId));
    m_singleCaliperDiagnostics.clear();
    setStatus(QStringLiteral("Single Caliper debug graphics cleared"));
}

QString IntegratedDemoController::lastSingleCaliperDiagnostics() const
{
    return m_singleCaliperDiagnostics;
}

QString IntegratedDemoController::lastFindLineDiagnostics() const
{
    return m_findLineDiagnostics;
}

QString IntegratedDemoController::lastFindCircleDiagnostics() const
{
    return m_findCircleDiagnostics;
}

void IntegratedDemoController::runFindEllipse()
{
    runFindEllipseWithLoss(QStringLiteral("Huber"));
}

void IntegratedDemoController::runFindEllipseWithLoss(const QString& lossType)
{
    if (!m_display) {
        setStatus(QStringLiteral("Display not ready"));
        return;
    }

    const VisionTools::RobustLossType robustLoss = robustLossFromName(lossType);
    const QString robustName = robustLossName(robustLoss);

    m_image = createEllipseImage();
    m_imageKind = DemoImageKind::EllipseSynthetic;
    m_display->setKeepViewTransformOnNewImage(false);
    m_display->setAutoFitOnNewImage(true);
    m_display->setImage(m_image);
    m_display->fitToWindow();
    m_display->clearAllToolGraphics();

    VisionTools::FindEllipseParams params;
    params.centerX = ellipseCenterX - 2.0;
    params.centerY = ellipseCenterY + 2.0;
    params.radiusA = ellipseRadiusA - 4.0;
    params.radiusB = ellipseRadiusB + 2.0;
    params.angleDeg = ellipseAngleDeg - 2.0;
    params.startAngleDeg = 0.0;
    params.spanAngleDeg = 360.0;
    params.caliperCount = 48;
    params.searchLength = 75.0;
    params.projectionWidth = 12.0;
    params.polarity = VisionTools::EdgePolarity::DarkToLight;
    params.selection = VisionTools::EdgeSelection::Strongest;
    params.minResponse = 5.0;
    params.maxResidual = 3.0;
    params.maxIterations = 35;
    params.searchDirection = VisionTools::EllipseSearchDirection::FromOutsideToInside;
    params.enableRobustFiltering = false;
    params.robust.lossType = robustLoss;
    params.robust.huberDelta = 2.0;
    params.robust.tukeyC = 4.685;
    params.robust.irlsIterations = 12;
    params.robust.minWeight = 1.0e-6;

    VisionTools::FindEllipseTool tool;
    tool.setParams(params);
    const VisionTools::FindEllipseResult result = tool.run(VisionTools::ImageView(m_image));

    ToolResultDisplayAdapter::showFindEllipse(m_display, QStringLiteral("FindEllipse_1"), result);
    double minWeight = 1.0;
    for (double weight : result.pointWeights) {
        minWeight = std::min(minWeight, weight);
    }
    setStatus(QStringLiteral("FindEllipse_1 %1 loss=%2 A=%3 B=%4 angle=%5 RMS=%6 Max=%7 InlierRatio=%8 In=%9 Out=%10 minW=%11")
                  .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                  .arg(robustName)
                  .arg(result.fittedEllipse.radiusA, 0, 'f', 2)
                  .arg(result.fittedEllipse.radiusB, 0, 'f', 2)
                  .arg(result.fittedEllipse.angleDeg, 0, 'f', 2)
                  .arg(result.diagnostics.rmsError, 0, 'f', 3)
                  .arg(result.diagnostics.maxError, 0, 'f', 3)
                  .arg(result.diagnostics.inlierRatio, 0, 'f', 2)
                  .arg(result.diagnostics.inlierCount)
                  .arg(result.diagnostics.outlierCount)
                  .arg(minWeight, 0, 'g', 3));
}

void IntegratedDemoController::clearToolGraphics()
{
    if (!m_display) {
        return;
    }
    m_display->clearAllToolGraphics();
    setStatus(QStringLiteral("Tool graphics cleared"));
}

void IntegratedDemoController::clearCaliperGraphics()
{
    if (!m_display) {
        return;
    }
    m_display->clearToolGraphics(QStringLiteral("Caliper_1"));
    setStatus(QStringLiteral("Caliper_1 graphics cleared"));
}

void IntegratedDemoController::clearFindLineGraphics()
{
    if (!m_display) {
        return;
    }
    m_display->clearToolGraphics(QStringLiteral("FindLine_1"));
    setStatus(QStringLiteral("FindLine_1 graphics cleared"));
}

void IntegratedDemoController::clearFindCircleGraphics()
{
    if (!m_display) {
        return;
    }
    m_display->clearToolGraphics(QStringLiteral("FindCircle_1"));
    setStatus(QStringLiteral("FindCircle_1 graphics cleared"));
}

void IntegratedDemoController::clearFindEllipseGraphics()
{
    if (!m_display) {
        return;
    }
    m_display->clearToolGraphics(QStringLiteral("FindEllipse_1"));
    setStatus(QStringLiteral("FindEllipse_1 graphics cleared"));
}

bool IntegratedDemoController::buildGrayTemplateFromCurrentImage(double x, double y, double width, double height)
{
    if (m_image.isNull()) {
        m_grayMatchDiagnostics = QStringLiteral("GrayTemplate build failed: image not ready");
        setStatus(m_grayMatchDiagnostics);
        return false;
    }

    const QRect roi(static_cast<int>(std::round(x)),
                    static_cast<int>(std::round(y)),
                    static_cast<int>(std::round(width)),
                    static_cast<int>(std::round(height)));
    VisionTools::Matching::GrayMatcher matcher;
    m_grayTemplate = matcher.buildTemplate(m_image, roi);
    m_grayTemplateRoi = roi.normalized().intersected(QRect(0, 0, m_image.width(), m_image.height()));

    const bool ok = m_grayTemplate.isValid();
    QStringList lines;
    lines << QStringLiteral("GrayTemplate");
    lines << QStringLiteral("ok=%1").arg(ok ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("roi=(%1,%2,%3,%4)")
                 .arg(m_grayTemplateRoi.x())
                 .arg(m_grayTemplateRoi.y())
                 .arg(m_grayTemplateRoi.width())
                 .arg(m_grayTemplateRoi.height());
    lines << QStringLiteral("width=%1").arg(m_grayTemplate.width);
    lines << QStringLiteral("height=%1").arg(m_grayTemplate.height);
    lines << QStringLiteral("origin=(%1,%2)").arg(m_grayTemplate.originX, 0, 'f', 3).arg(m_grayTemplate.originY, 0, 'f', 3);
    lines << QStringLiteral("mean=%1").arg(m_grayTemplate.mean, 0, 'f', 6);
    lines << QStringLiteral("norm=%1").arg(m_grayTemplate.norm, 0, 'f', 6);
    lines << QStringLiteral("message=%1").arg(m_grayTemplate.message);
    m_grayMatchDiagnostics = lines.join(QLatin1Char('\n'));

    if (m_display) {
        m_display->clearToolGraphics(QString::fromLatin1(grayMatchToolId));
        m_display->addToolRect(QString::fromLatin1(grayMatchToolId),
                               QStringLiteral("template_roi"),
                               m_grayTemplateRoi.x(),
                               m_grayTemplateRoi.y(),
                               m_grayTemplateRoi.width(),
                               m_grayTemplateRoi.height(),
                               80,
                               220,
                               120);
        m_display->addToolStatusText(QString::fromLatin1(grayMatchToolId),
                                     m_grayTemplateRoi.x(),
                                     m_grayTemplateRoi.y() - 20.0,
                                     ok ? QStringLiteral("GrayTemplate OK") : m_grayTemplate.message,
                                     ok);
    }

    setStatus(ok ? QStringLiteral("Gray template built") : m_grayTemplate.message);
    return ok;
}

QVariantMap IntegratedDemoController::runGrayMatch(double searchX,
                                                   double searchY,
                                                   double searchWidth,
                                                   double searchHeight,
                                                   double minScore,
                                                   int stepX,
                                                   int stepY,
                                                   int topK,
                                                   bool enableSubpixelRefine)
{
    QVariantMap output;
    if (m_image.isNull()) {
        m_grayMatchDiagnostics = QStringLiteral("GrayMatch failed: image not ready");
        setStatus(m_grayMatchDiagnostics);
        output.insert(QStringLiteral("ok"), false);
        output.insert(QStringLiteral("message"), m_grayMatchDiagnostics);
        return output;
    }
    if (!m_grayTemplate.isValid()) {
        m_grayMatchDiagnostics = QStringLiteral("GrayMatch failed: build a valid template first");
        setStatus(m_grayMatchDiagnostics);
        output.insert(QStringLiteral("ok"), false);
        output.insert(QStringLiteral("message"), m_grayMatchDiagnostics);
        return output;
    }

    VisionTools::Matching::GrayMatchParams params;
    params.searchRoi = QRect(static_cast<int>(std::round(searchX)),
                             static_cast<int>(std::round(searchY)),
                             static_cast<int>(std::round(searchWidth)),
                             static_cast<int>(std::round(searchHeight)));
    params.minScore = std::clamp(minScore, -1.0, 1.0);
    params.pyramidLevels = 1;
    params.stepX = std::max(1, stepX);
    params.stepY = std::max(1, stepY);
    params.topK = std::max(1, topK);
    params.enableSubpixelRefine = enableSubpixelRefine;

    VisionTools::Matching::GrayMatcher matcher;
    const VisionTools::Matching::GrayMatchResult result = matcher.match(m_image, m_grayTemplate, params);

    QStringList lines;
    lines << QStringLiteral("GrayMatch");
    lines << QStringLiteral("ok=%1").arg(result.ok ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("x=%1").arg(result.x, 0, 'f', 3);
    lines << QStringLiteral("y=%1").arg(result.y, 0, 'f', 3);
    lines << QStringLiteral("centerX=%1").arg(result.x + m_grayTemplate.originX, 0, 'f', 3);
    lines << QStringLiteral("centerY=%1").arg(result.y + m_grayTemplate.originY, 0, 'f', 3);
    lines << QStringLiteral("score=%1").arg(result.score, 0, 'f', 6);
    lines << QStringLiteral("candidateCount=%1").arg(static_cast<int>(result.candidates.size()));
    lines << QStringLiteral("message=%1").arg(result.message);
    for (size_t i = 0; i < result.candidates.size(); ++i) {
        const auto& candidate = result.candidates[i];
        lines << QStringLiteral("candidate[%1] x=%2 y=%3 score=%4")
                     .arg(static_cast<int>(i))
                     .arg(candidate.x, 0, 'f', 3)
                     .arg(candidate.y, 0, 'f', 3)
                     .arg(candidate.score, 0, 'f', 6);
    }
    m_grayMatchDiagnostics = lines.join(QLatin1Char('\n'));

    if (m_display) {
        const QRect searchRoi = params.searchRoi.normalized().intersected(QRect(0, 0, m_image.width(), m_image.height()));
        m_display->clearToolGraphics(QString::fromLatin1(grayMatchToolId));
        m_display->addToolRect(QString::fromLatin1(grayMatchToolId),
                               QStringLiteral("template_roi"),
                               m_grayTemplateRoi.x(),
                               m_grayTemplateRoi.y(),
                               m_grayTemplateRoi.width(),
                               m_grayTemplateRoi.height(),
                               80,
                               220,
                               120);
        m_display->addToolRect(QString::fromLatin1(grayMatchToolId),
                               QStringLiteral("search_roi"),
                               searchRoi.x(),
                               searchRoi.y(),
                               searchRoi.width(),
                               searchRoi.height(),
                               80,
                               160,
                               255);
        if (!result.candidates.empty()) {
            m_display->addToolRect(QString::fromLatin1(grayMatchToolId),
                                   QStringLiteral("result_rect"),
                                   result.x,
                                   result.y,
                                   m_grayTemplate.width,
                                   m_grayTemplate.height,
                                   255,
                                   210,
                                   80);
            m_display->addToolPointMarker(QString::fromLatin1(grayMatchToolId),
                                          QStringLiteral("center"),
                                          result.x + m_grayTemplate.originX,
                                          result.y + m_grayTemplate.originY,
                                          40,
                                          255,
                                          120,
                                          15.0);
        }
        m_display->addToolStatusText(QString::fromLatin1(grayMatchToolId),
                                     result.x,
                                     result.y - 24.0,
                                     QStringLiteral("GrayMatch %1 Score=%2")
                                         .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                                         .arg(result.score, 0, 'f', 3),
                                     result.ok);
    }

    output.insert(QStringLiteral("ok"), result.ok);
    output.insert(QStringLiteral("x"), result.x);
    output.insert(QStringLiteral("y"), result.y);
    output.insert(QStringLiteral("score"), result.score);
    output.insert(QStringLiteral("message"), result.message);
    setStatus(QStringLiteral("GrayMatch %1 score=%2")
                  .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                  .arg(result.score, 0, 'f', 3));
    return output;
}

QString IntegratedDemoController::lastGrayMatchDiagnostics() const
{
    return m_grayMatchDiagnostics;
}

void IntegratedDemoController::clearGrayMatchGraphics()
{
    if (m_display) {
        m_display->clearToolGraphics(QString::fromLatin1(grayMatchToolId));
    }
    m_grayMatchDiagnostics.clear();
    setStatus(QStringLiteral("GrayMatch graphics cleared"));
}

void IntegratedDemoController::showEditableShapeTemplateRoi()
{
    if (!m_display) {
        setStatus(QStringLiteral("Display not ready"));
        return;
    }
    if (m_image.isNull()) {
        setStatus(QStringLiteral("Image not ready"));
        return;
    }
    m_display->resetModelRoi();
    m_display->setModelRoiVisible(true);
    m_display->setModelRoiEditable(true);
    setStatus(QStringLiteral("Edit the yellow model ROI, then click Build Shape Template"));
}

bool IntegratedDemoController::buildShapeTemplateFromCurrentModelRoi()
{
    return buildShapeTemplateFromCurrentModelRoiWithParams(QVariantMap());
}

bool IntegratedDemoController::buildShapeTemplateFromCurrentModelRoiWithParams(const QVariantMap& params)
{
    if (!m_display) {
        setStatus(QStringLiteral("Display not ready"));
        return false;
    }
    const QRectF roi = m_display->modelRoi();
    return buildShapeTemplateFromCurrentImageWithParams(roi.x(), roi.y(), roi.width(), roi.height(), params);
}

bool IntegratedDemoController::buildShapeTemplateFromCurrentImage(double x, double y, double width, double height)
{
    return buildShapeTemplateFromCurrentImageWithParams(x, y, width, height, QVariantMap());
}

bool IntegratedDemoController::buildShapeTemplateFromCurrentImageWithParams(double x,
                                                                            double y,
                                                                            double width,
                                                                            double height,
                                                                            const QVariantMap& uiParams)
{
    using namespace VisionTools::Matching::ShapeMatch;

    if (m_image.isNull()) {
        m_shapeMatchDiagnostics = QStringLiteral("Shape template build failed: image not ready");
        setStatus(m_shapeMatchDiagnostics);
        return false;
    }

    const QRect roi = normalizedImageRect(x, y, width, height, m_image.size());
    if (roi.width() < 16 || roi.height() < 16) {
        m_shapeMatchDiagnostics = QStringLiteral("Shape template build failed: ROI is too small");
        setStatus(m_shapeMatchDiagnostics);
        return false;
    }

    const cv::Mat gray0 = grayQImageToMat(m_image);
    if (gray0.empty()) {
        m_shapeMatchDiagnostics = QStringLiteral("Shape template build failed: input image must already be 8-bit grayscale");
        setStatus(m_shapeMatchDiagnostics);
        return false;
    }

    ShapeMatchParams params = uiShapeMatchParams(uiParams);
    TemplateBuildOptions options;
    options.name = "ui_shape_template";
    options.roi0 = cv::Rect(roi.x(), roi.y(), roi.width(), roi.height());
    options.useSegmentationWhenMaskEmpty = true;
    options.keepLargestForegroundRegion = boolParam(uiParams, QStringLiteral("keepLargestForegroundRegion"), true);
    options.minContourLength = intParam(uiParams, QStringLiteral("minContourLength"), options.minContourLength);
    options.enableDebug = true;

    QElapsedTimer buildTimer;
    buildTimer.start();
    const TemplateBuildResult result = TemplateBuilder(params).build(gray0, options);
    const qint64 buildElapsedMs = buildTimer.elapsed();
    m_shapeTemplateModel = result.model;
    m_shapeTemplateRoi = roi;
    qInfo() << "[ShapeMatch] template build elapsedMs" << buildElapsedMs
            << "ok" << result.ok
            << "points" << m_shapeTemplateModel.points.size()
            << "contours" << m_shapeTemplateModel.contours.size()
            << "contourModelValid" << m_shapeTemplateModel.contourModel.valid;

    QStringList lines;
    lines << QStringLiteral("Shape Template");
    lines << QStringLiteral("ok=%1").arg(result.ok ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("message=%1").arg(QString::fromStdString(result.message));
    lines << QStringLiteral("roi=(%1,%2,%3,%4)").arg(roi.x()).arg(roi.y()).arg(roi.width()).arg(roi.height());
    lines << QStringLiteral("thresholdMode=%1 threshold=[%2,%3] invert=%4 largestRegion=%5")
                 .arg(intParam(uiParams, QStringLiteral("thresholdMode"), 0))
                 .arg(params.segmentation.thresholdLow)
                 .arg(params.segmentation.thresholdHigh)
                 .arg(params.segmentation.invert ? QStringLiteral("true") : QStringLiteral("false"))
                 .arg(options.keepLargestForegroundRegion ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("canny=[%1,%2] sigma=%3 minContourLength=%4")
                 .arg(params.templateEdge.cannyLow, 0, 'f', 1)
                 .arg(params.templateEdge.cannyHigh, 0, 'f', 1)
                 .arg(params.templateEdge.gaussianSigma, 0, 'f', 2)
                 .arg(options.minContourLength);
    lines << QStringLiteral("pointCount=%1").arg(m_shapeTemplateModel.pointCount());
    lines << QStringLiteral("bbox=(%1,%2,%3,%4)")
                 .arg(m_shapeTemplateModel.bbox0.x)
                 .arg(m_shapeTemplateModel.bbox0.y)
                 .arg(m_shapeTemplateModel.bbox0.width)
                 .arg(m_shapeTemplateModel.bbox0.height);
    lines << QStringLiteral("center=(%1,%2)")
                 .arg(m_shapeTemplateModel.center0.x, 0, 'f', 2)
                 .arg(m_shapeTemplateModel.center0.y, 0, 'f', 2);
    m_shapeMatchDiagnostics = lines.join(QLatin1Char('\n'));

    if (m_display) {
        QElapsedTimer overlayTimer;
        overlayTimer.start();
        m_display->clearToolGraphics(QString::fromLatin1(shapeMatchToolId));
        addTemplateContourOverlay(m_display, QString::fromLatin1(shapeMatchToolId), m_shapeTemplateModel);
        m_display->addToolRect(QString::fromLatin1(shapeMatchToolId),
                               QStringLiteral("shape_template_roi"),
                               roi.x(),
                               roi.y(),
                               roi.width(),
                               roi.height(),
                               255,
                               190,
                               40);
        if (m_shapeTemplateModel.bbox0.width > 0 && m_shapeTemplateModel.bbox0.height > 0) {
            m_display->addToolRect(QString::fromLatin1(shapeMatchToolId),
                                   QStringLiteral("shape_template_bbox"),
                                   m_shapeTemplateModel.bbox0.x,
                                   m_shapeTemplateModel.bbox0.y,
                                   m_shapeTemplateModel.bbox0.width,
                                   m_shapeTemplateModel.bbox0.height,
                                   80,
                                   220,
                                   120);
        }
        m_display->addToolStatusText(QString::fromLatin1(shapeMatchToolId),
                                     roi.x(),
                                     roi.y() - 24.0,
                                     result.ok ? QStringLiteral("Shape Template OK points=%1").arg(m_shapeTemplateModel.pointCount())
                                               : QString::fromStdString(result.message),
                                     result.ok);
        qInfo() << "[ShapeMatch] template overlay elapsedMs" << overlayTimer.elapsed()
                << "points" << m_shapeTemplateModel.points.size()
                << "contours" << m_shapeTemplateModel.contours.size();
    }

    setStatus(result.ok ? QStringLiteral("Shape template built: %1 points").arg(m_shapeTemplateModel.pointCount())
                        : QString::fromStdString(result.message));
    return result.ok;
}

QVariantMap IntegratedDemoController::runCoarseShapeMatch()
{
    return runCoarseShapeMatchWithParams(QVariantMap());
}

QVariantMap IntegratedDemoController::runCoarseShapeMatchWithParams(const QVariantMap& uiParams)
{
    using namespace VisionTools::Matching::ShapeMatch;

    QVariantMap output;
    if (m_image.isNull()) {
        m_shapeMatchDiagnostics = QStringLiteral("Coarse shape match failed: image not ready");
        QString reportPath;
        QString reportError;
        const bool reportSaved = saveCoarseFailureReport(m_shapeMatchDiagnostics,
                                                         m_image,
                                                         m_shapeTemplateRoi,
                                                         m_shapeTemplateModel.isValid(),
                                                         &reportPath,
                                                         &reportError);
        m_shapeMatchDiagnostics += reportSaved
            ? QStringLiteral("\nreport=%1").arg(reportPath)
            : QStringLiteral("\nreport save failed=%1").arg(reportError);
        setStatus(reportSaved ? QStringLiteral("Coarse shape match failed, report saved")
                              : QStringLiteral("Coarse shape match failed, report save failed"));
        output.insert(QStringLiteral("ok"), false);
        output.insert(QStringLiteral("message"), m_shapeMatchDiagnostics);
        output.insert(QStringLiteral("reportSaved"), reportSaved);
        output.insert(QStringLiteral("reportPath"), reportPath);
        return output;
    }
    if (!m_shapeTemplateModel.isValid()) {
        m_shapeMatchDiagnostics = QStringLiteral("Coarse shape match failed: build a valid shape template first");
        QString reportPath;
        QString reportError;
        const bool reportSaved = saveCoarseFailureReport(m_shapeMatchDiagnostics,
                                                         m_image,
                                                         m_shapeTemplateRoi,
                                                         false,
                                                         &reportPath,
                                                         &reportError);
        m_shapeMatchDiagnostics += reportSaved
            ? QStringLiteral("\nreport=%1").arg(reportPath)
            : QStringLiteral("\nreport save failed=%1").arg(reportError);
        setStatus(reportSaved ? QStringLiteral("Coarse shape match failed, report saved")
                              : QStringLiteral("Coarse shape match failed, report save failed"));
        output.insert(QStringLiteral("ok"), false);
        output.insert(QStringLiteral("message"), m_shapeMatchDiagnostics);
        output.insert(QStringLiteral("reportSaved"), reportSaved);
        output.insert(QStringLiteral("reportPath"), reportPath);
        return output;
    }

    const cv::Mat gray0 = grayQImageToMat(m_image);
    if (gray0.empty()) {
        m_shapeMatchDiagnostics = QStringLiteral("Coarse shape match failed: input image must already be 8-bit grayscale");
        setStatus(m_shapeMatchDiagnostics);
        output.insert(QStringLiteral("ok"), false);
        output.insert(QStringLiteral("message"), m_shapeMatchDiagnostics);
        return output;
    }
    ShapeMatchParams params = uiShapeMatchParams(uiParams);

    PreprocessOptions preprocessOptions;
    preprocessOptions.enableDebug = true;
    const ImagePreprocessResult preprocess = ImagePreprocessor(params).preprocess(gray0, preprocessOptions);
    if (!preprocess.ok) {
        m_shapeMatchDiagnostics = QStringLiteral("Preprocess failed: %1").arg(QString::fromStdString(preprocess.message));
        QString reportPath;
        QString reportError;
        const bool reportSaved = saveCoarseFailureReport(m_shapeMatchDiagnostics,
                                                         m_image,
                                                         m_shapeTemplateRoi,
                                                         true,
                                                         &reportPath,
                                                         &reportError);
        m_shapeMatchDiagnostics += reportSaved
            ? QStringLiteral("\nreport=%1").arg(reportPath)
            : QStringLiteral("\nreport save failed=%1").arg(reportError);
        setStatus(reportSaved ? QStringLiteral("Preprocess failed, report saved")
                              : QStringLiteral("Preprocess failed, report save failed"));
        output.insert(QStringLiteral("ok"), false);
        output.insert(QStringLiteral("message"), m_shapeMatchDiagnostics);
        output.insert(QStringLiteral("reportSaved"), reportSaved);
        output.insert(QStringLiteral("reportPath"), reportPath);
        return output;
    }

    ContourCoarseMatcherParam contourOptions = params.contourCoarse;
    contourOptions.enableDebug = true;
    params.contourCoarse = contourOptions;
    QElapsedTimer coarseTimer;
    coarseTimer.start();
    const ContourCoarseResult contourCoarse =
        ContourCoarseMatcher(params).match(
            m_shapeTemplateModel,
            preprocess.pyramid.gray2,
            preprocess.level2.edgeBinary2.empty() ? preprocess.level2.edge2 : preprocess.level2.edgeBinary2,
            preprocess.pyramid.geometry,
            preprocess.pyramid.gray0.size(),
            contourOptions);
    const qint64 coarseElapsedMs = coarseTimer.elapsed();
    qInfo() << "[ShapeMatch] contour coarse elapsedMs" << coarseElapsedMs
            << "contours" << contourCoarse.rectangles.size()
            << "acceptedRectangles" << contourCoarse.acceptedRectangles.size()
            << "rejectedRectangles" << contourCoarse.rejectedRectangles.size()
            << "chamferL2Poses" << contourCoarse.candidatesWithChamferPose.size()
            << "chamferL2Rejected" << contourCoarse.rejectedCandidates.size();

    Rectangle2f templateRect2 = m_shapeTemplateModel.contourModel.rectangle2.isValid()
        ? m_shapeTemplateModel.contourModel.rectangle2
        : m_shapeTemplateModel.rectangle2;
    const cv::Rect templateOuterRect = templateRect2.isValid()
        ? axisAlignedRectFromRectangle2(templateRect2)
        : m_shapeTemplateModel.bbox0;
    const int templateWidth = std::max(0, templateOuterRect.width);
    const int templateHeight = std::max(0, templateOuterRect.height);
    const qint64 templateArea = static_cast<qint64>(templateWidth) * static_cast<qint64>(templateHeight);
    const double templateRect2Area = rectangle2Area(templateRect2);
    constexpr double kContourRoiAreaTolerance = 0.8;
    const double templateAreaThreshold = templateRect2Area * kContourRoiAreaTolerance;

    std::vector<const ContourRectangle*> selectedRectangles;
    selectedRectangles.reserve(contourCoarse.acceptedRectangles.size());
    for (const ContourRectangle& rectangle : contourCoarse.acceptedRectangles) {
        const Rectangle2f rect0 = mapRectangle2ByCorners(rectangle.rect2, preprocess.pyramid.geometry.level2ToLevel0);
        const cv::Rect roi0 = axisAlignedRectFromRectangle2(rect0);
        const qint64 roiArea = static_cast<qint64>(std::max(0, roi0.width)) * static_cast<qint64>(std::max(0, roi0.height));
        const double rect2Area0 = rectangle2Area(rect0);
        if (rect2Area0 >= templateAreaThreshold) {
            selectedRectangles.push_back(&rectangle);
        }
    }

    const bool hasChamferL2Poses = !contourCoarse.candidatesWithChamferPose.empty();
    const bool ok = contourCoarse.ok && (!selectedRectangles.empty() || hasChamferL2Poses);
    const QString selectionMessage = ok
        ? QStringLiteral("ok")
        : QStringLiteral("no contour Rectangle2 area >= template Rectangle2 area * 0.8");
    QStringList lines;
    lines << QStringLiteral("Contour Rectangles");
    lines << QStringLiteral("ok=%1").arg(ok ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("contours=%1 accepted=%2 rejected=%3")
                 .arg(static_cast<int>(contourCoarse.rectangles.size()))
                 .arg(static_cast<int>(contourCoarse.acceptedRectangles.size()))
                 .arg(static_cast<int>(contourCoarse.rejectedRectangles.size()));
    lines << QStringLiteral("selected=%1 templateRect2Area=%2 threshold=%3")
                 .arg(static_cast<int>(selectedRectangles.size()))
                 .arg(templateRect2Area, 0, 'f', 1)
                 .arg(templateAreaThreshold, 0, 'f', 1);
    lines << QStringLiteral("chamferL2Poses=%1 chamferL2Rejected=%2")
                 .arg(static_cast<int>(contourCoarse.candidatesWithChamferPose.size()))
                 .arg(static_cast<int>(contourCoarse.rejectedCandidates.size()));
    lines << QStringLiteral("canny=[%1,%2] sigma=%3")
                 .arg(params.contourCoarse.cannyLow, 0, 'f', 1)
                 .arg(params.contourCoarse.cannyHigh, 0, 'f', 1)
                 .arg(params.contourCoarse.gaussianSigma, 0, 'f', 2);
    lines << QStringLiteral("phase5To8=skipped");

    if (selectedRectangles.empty()) {
        lines << QStringLiteral("message=%1").arg(selectionMessage);
    }
    m_shapeMatchDiagnostics = lines.join(QLatin1Char('\n'));

    if (m_display) {
        m_display->clearToolGraphics(QString::fromLatin1(shapeMatchToolId));
        int markerIndex = 0;
        for (const Candidate& candidate : contourCoarse.candidatesWithChamferPose) {
            if (!candidate.hasChamferL2Pose || !candidate.chamferL2Pose0.valid) {
                continue;
            }
            m_display->addToolPointMarker(QString::fromLatin1(shapeMatchToolId),
                                          QStringLiteral("chamfer_l2_center_%1").arg(markerIndex++),
                                          candidate.chamferL2Pose0.x,
                                          candidate.chamferL2Pose0.y,
                                          80,
                                          220,
                                          120,
                                          18.0);
        }
        if (markerIndex == 0) {
            for (const ContourRectangle* rectangle : selectedRectangles) {
                const Rectangle2f rect0 = mapRectangle2ByCorners(rectangle->rect2, preprocess.pyramid.geometry.level2ToLevel0);
                m_display->addToolPointMarker(QString::fromLatin1(shapeMatchToolId),
                                              QStringLiteral("selected_center_%1").arg(markerIndex++),
                                              rect0.center.x,
                                              rect0.center.y,
                                              40,
                                              255,
                                              120,
                                              18.0);
            }
        }
    }

    QJsonObject report;
    report.insert(QStringLiteral("type"), QStringLiteral("ShapeMatchUiCoarseRunReport"));
    report.insert(QStringLiteral("version"), 1);
    report.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    report.insert(QStringLiteral("ok"), ok);
    report.insert(QStringLiteral("message"), selectionMessage);
    report.insert(QStringLiteral("imageWidth"), m_image.width());
    report.insert(QStringLiteral("imageHeight"), m_image.height());
    report.insert(QStringLiteral("templateRoi0"), rectToJson(m_shapeTemplateRoi));
    report.insert(QStringLiteral("templatePointCount"), m_shapeTemplateModel.pointCount());
    report.insert(QStringLiteral("templateBBox0"), cvRectToJson(m_shapeTemplateModel.bbox0));

    QJsonObject effectiveParams;
    effectiveParams.insert(QStringLiteral("level2CannyLow"), params.level2Edge.cannyLow);
    effectiveParams.insert(QStringLiteral("level2CannyHigh"), params.level2Edge.cannyHigh);
    effectiveParams.insert(QStringLiteral("level2GaussianSigma"), params.level2Edge.gaussianSigma);
    effectiveParams.insert(QStringLiteral("level2MinEdgePointCount"), params.level2Edge.minEdgePointCount);
    effectiveParams.insert(QStringLiteral("thresholdLow"), params.segmentation.thresholdLow);
    effectiveParams.insert(QStringLiteral("thresholdHigh"), params.segmentation.thresholdHigh);
    effectiveParams.insert(QStringLiteral("morphOpenSize"), params.segmentation.morphOpenSize);
    effectiveParams.insert(QStringLiteral("morphCloseSize"), params.segmentation.morphCloseSize);
    effectiveParams.insert(QStringLiteral("invert"), params.segmentation.invert);
    report.insert(QStringLiteral("effectiveParams"), effectiveParams);

    QJsonObject timings;
    timings.insert(QStringLiteral("preprocessMs"), preprocess.elapsedMs);
    timings.insert(QStringLiteral("contourRectanglesMs"), contourCoarse.elapsedMs);
    timings.insert(QStringLiteral("chamferL2ElapsedMs"), contourCoarse.chamferL2Profile.elapsedMs);
    timings.insert(QStringLiteral("chamferL2EdgeBinaryBuildMs"), contourCoarse.chamferL2Profile.edgeBinaryBuildMs);
    timings.insert(QStringLiteral("chamferL2DistanceTransformMs"), contourCoarse.chamferL2Profile.distanceTransformMs);
    timings.insert(QStringLiteral("chamferL2TemplateCacheBuildMs"), contourCoarse.chamferL2Profile.templateCacheBuildMs);
    timings.insert(QStringLiteral("chamferL2TemplateL2BuildMs"), contourCoarse.chamferL2Profile.templateL2BuildMs);
    timings.insert(QStringLiteral("chamferL2SearchMs"), contourCoarse.chamferL2Profile.searchMs);
    timings.insert(QStringLiteral("chamferL2NmsMs"), contourCoarse.chamferL2Profile.nmsMs);
    timings.insert(QStringLiteral("chamferL2OutputMs"), contourCoarse.chamferL2Profile.outputMs);
    timings.insert(QStringLiteral("candidateGenerationMs"), 0.0);
    timings.insert(QStringLiteral("candidateFilterMs"), 0.0);
    timings.insert(QStringLiteral("roiEdgeExtractionMs"), 0.0);
    timings.insert(QStringLiteral("responseSearchMs"), 0.0);
    report.insert(QStringLiteral("timings"), timings);

    QJsonObject counts;
    counts.insert(QStringLiteral("rawCandidates"), 0);
    counts.insert(QStringLiteral("filteredCandidates"), 0);
    counts.insert(QStringLiteral("filterRejectedCandidates"), 0);
    counts.insert(QStringLiteral("rawContours"), static_cast<int>(contourCoarse.rectangles.size()));
    counts.insert(QStringLiteral("acceptedContourRectangles"), static_cast<int>(contourCoarse.acceptedRectangles.size()));
    counts.insert(QStringLiteral("selectedContourRectangles"), static_cast<int>(selectedRectangles.size()));
    counts.insert(QStringLiteral("chamferL2Poses"), static_cast<int>(contourCoarse.candidatesWithChamferPose.size()));
    counts.insert(QStringLiteral("chamferL2RejectedCandidates"), static_cast<int>(contourCoarse.rejectedCandidates.size()));
    counts.insert(QStringLiteral("selectionRejectedContourRectangles"),
                  static_cast<int>(contourCoarse.acceptedRectangles.size() - selectedRectangles.size()));
    counts.insert(QStringLiteral("rejectedContourRectangles"), static_cast<int>(contourCoarse.rejectedRectangles.size()));
    counts.insert(QStringLiteral("templateOuterWidth"), templateWidth);
    counts.insert(QStringLiteral("templateOuterHeight"), templateHeight);
    counts.insert(QStringLiteral("templateOuterArea"), static_cast<double>(templateArea));
    counts.insert(QStringLiteral("templateRectangle2Area"), templateRect2Area);
    counts.insert(QStringLiteral("templateOuterAreaTolerance"), kContourRoiAreaTolerance);
    counts.insert(QStringLiteral("templateRectangle2AreaThreshold"), templateAreaThreshold);
    counts.insert(QStringLiteral("chamferTemplatePointCount"), contourCoarse.chamferL2Profile.templatePointCount);
    counts.insert(QStringLiteral("chamferTemplateCacheRotationCount"), contourCoarse.chamferL2Profile.templateCacheRotationCount);
    counts.insert(QStringLiteral("chamferTemplateL2RotationCount"), contourCoarse.chamferL2Profile.templateL2RotationCount);
    counts.insert(QStringLiteral("chamferTemplateOffsetMin"), contourCoarse.chamferL2Profile.templateOffsetMin);
    counts.insert(QStringLiteral("chamferTemplateOffsetMax"), contourCoarse.chamferL2Profile.templateOffsetMax);
    counts.insert(QStringLiteral("chamferTemplateOffsetAvg"), contourCoarse.chamferL2Profile.templateOffsetAvg);
    counts.insert(QStringLiteral("chamferTotalSearchRoiArea"), contourCoarse.chamferL2Profile.totalSearchRoiArea);
    counts.insert(QStringLiteral("chamferTotalEdgePointCountInSearchRoi"), contourCoarse.chamferL2Profile.totalEdgePointCountInSearchRoi);
    counts.insert(QStringLiteral("chamferTotalEdgePointCountInRectangle2"), contourCoarse.chamferL2Profile.totalEdgePointCountInRectangle2);
    counts.insert(QStringLiteral("chamferPointEvaluations"), static_cast<double>(contourCoarse.chamferL2Profile.pointEvaluations));
    counts.insert(QStringLiteral("chamferRowEvaluations"), static_cast<double>(contourCoarse.chamferL2Profile.rowEvaluations));
    counts.insert(QStringLiteral("chamferRowEvaluatedCenters"), static_cast<double>(contourCoarse.chamferL2Profile.rowEvaluatedCenters));
    counts.insert(QStringLiteral("chamferRefineCalls"), static_cast<double>(contourCoarse.chamferL2Profile.refineCalls));
    counts.insert(QStringLiteral("roiEdgeAcceptedCandidates"), 0);
    counts.insert(QStringLiteral("roiEdgeRejectedCandidates"), 0);
    counts.insert(QStringLiteral("responseCandidates"), 0);
    counts.insert(QStringLiteral("responseRejectedCandidates"), 0);
    report.insert(QStringLiteral("counts"), counts);

    QJsonObject chamferProfile;
    chamferProfile.insert(QStringLiteral("computeBackend"),
                          QString::fromStdString(contourCoarse.chamferL2Profile.computeBackend));
    chamferProfile.insert(QStringLiteral("simdAvailable"), contourCoarse.chamferL2Profile.simdAvailable);
    chamferProfile.insert(QStringLiteral("simdFallbackToScalarAllowed"),
                          contourCoarse.chamferL2Profile.simdFallbackToScalarAllowed);
    chamferProfile.insert(QStringLiteral("restrictAnglesToCandidateRectangle"),
                          contourCoarse.chamferL2Profile.restrictAnglesToCandidateRectangle);
    chamferProfile.insert(QStringLiteral("candidateAngleHalfRangeDeg"),
                          contourCoarse.chamferL2Profile.candidateAngleHalfRangeDeg);
    chamferProfile.insert(QStringLiteral("includeOppositeCandidateAngle"),
                          contourCoarse.chamferL2Profile.includeOppositeCandidateAngle);
    chamferProfile.insert(QStringLiteral("usedPrecomputedTemplateCache"),
                          contourCoarse.chamferL2Profile.usedPrecomputedTemplateCache);
    chamferProfile.insert(QStringLiteral("rectangleCandidateCount"),
                          contourCoarse.chamferL2Profile.rectangleCandidateCount);
    chamferProfile.insert(QStringLiteral("acceptedPoseCount"),
                          contourCoarse.chamferL2Profile.acceptedPoseCount);
    chamferProfile.insert(QStringLiteral("rejectedCandidateCount"),
                          contourCoarse.chamferL2Profile.rejectedCandidateCount);
    chamferProfile.insert(QStringLiteral("templatePointCount"),
                          contourCoarse.chamferL2Profile.templatePointCount);
    chamferProfile.insert(QStringLiteral("templateCacheRotationCount"),
                          contourCoarse.chamferL2Profile.templateCacheRotationCount);
    chamferProfile.insert(QStringLiteral("templateL2RotationCount"),
                          contourCoarse.chamferL2Profile.templateL2RotationCount);
    chamferProfile.insert(QStringLiteral("templateOffsetMin"),
                          contourCoarse.chamferL2Profile.templateOffsetMin);
    chamferProfile.insert(QStringLiteral("templateOffsetMax"),
                          contourCoarse.chamferL2Profile.templateOffsetMax);
    chamferProfile.insert(QStringLiteral("templateOffsetAvg"),
                          contourCoarse.chamferL2Profile.templateOffsetAvg);
    chamferProfile.insert(QStringLiteral("totalSearchRoiArea"),
                          contourCoarse.chamferL2Profile.totalSearchRoiArea);
    chamferProfile.insert(QStringLiteral("totalEdgePointCountInSearchRoi"),
                          contourCoarse.chamferL2Profile.totalEdgePointCountInSearchRoi);
    chamferProfile.insert(QStringLiteral("totalEdgePointCountInRectangle2"),
                          contourCoarse.chamferL2Profile.totalEdgePointCountInRectangle2);
    chamferProfile.insert(QStringLiteral("pointEvaluations"),
                          static_cast<double>(contourCoarse.chamferL2Profile.pointEvaluations));
    chamferProfile.insert(QStringLiteral("rowEvaluations"),
                          static_cast<double>(contourCoarse.chamferL2Profile.rowEvaluations));
    chamferProfile.insert(QStringLiteral("rowEvaluatedCenters"),
                          static_cast<double>(contourCoarse.chamferL2Profile.rowEvaluatedCenters));
    chamferProfile.insert(QStringLiteral("refineCalls"),
                          static_cast<double>(contourCoarse.chamferL2Profile.refineCalls));
    report.insert(QStringLiteral("chamferL2Profile"), chamferProfile);

    QJsonObject phaseMessages;
    phaseMessages.insert(QStringLiteral("contourRectangles"), QString::fromStdString(contourCoarse.message));
    phaseMessages.insert(QStringLiteral("chamferLevel2"),
                         hasChamferL2Poses ? QStringLiteral("ok") : QStringLiteral("no accepted Chamfer Level2 pose"));
    phaseMessages.insert(QStringLiteral("candidateGeneration"), QStringLiteral("skipped"));
    phaseMessages.insert(QStringLiteral("candidateFilter"), QStringLiteral("skipped"));
    phaseMessages.insert(QStringLiteral("edgeIntersection"), QStringLiteral("skipped"));
    phaseMessages.insert(QStringLiteral("roiEdgeExtraction"), QStringLiteral("skipped"));
    phaseMessages.insert(QStringLiteral("responseSearch"), QStringLiteral("skipped"));
    report.insert(QStringLiteral("phaseMessages"), phaseMessages);

    QJsonArray filteredArray;
    QJsonArray selectionRejectedArray;
    QJsonArray allAcceptedArray;
    for (const ContourRectangle* rectangle : selectedRectangles) {
        const Rectangle2f rect0 = mapRectangle2ByCorners(rectangle->rect2, preprocess.pyramid.geometry.level2ToLevel0);
        const cv::Rect roi0 = axisAlignedRectFromRectangle2(rect0);
        const qint64 roiArea = static_cast<qint64>(std::max(0, roi0.width)) * static_cast<qint64>(std::max(0, roi0.height));
        const double rect2Area0 = rectangle2Area(rect0);
        QJsonObject item;
        item.insert(QStringLiteral("contourId"), rectangle->contourId);
        item.insert(QStringLiteral("bboxL2"), cvRectToJson(rectangle->bbox));
        item.insert(QStringLiteral("roi0"), cvRectToJson(roi0));
        item.insert(QStringLiteral("roiArea"), static_cast<double>(roiArea));
        item.insert(QStringLiteral("rectangle2Area"), rect2Area0);
        item.insert(QStringLiteral("templateArea"), templateRect2Area);
        item.insert(QStringLiteral("areaThreshold"), templateAreaThreshold);
        item.insert(QStringLiteral("selected"), true);
        item.insert(QStringLiteral("selectionReason"), QStringLiteral("rectangle2Area >= templateRectangle2Area * 0.8"));
        item.insert(QStringLiteral("centerX"), rect0.center.x);
        item.insert(QStringLiteral("centerY"), rect0.center.y);
        item.insert(QStringLiteral("angleDeg"), rect0.angleDeg);
        item.insert(QStringLiteral("length1"), rect0.length1);
        item.insert(QStringLiteral("length2"), rect0.length2);
        filteredArray.append(item);
        allAcceptedArray.append(item);
    }
    report.insert(QStringLiteral("contourRectangles"), filteredArray);

    for (const ContourRectangle& rectangle : contourCoarse.acceptedRectangles) {
        const Rectangle2f rect0 = mapRectangle2ByCorners(rectangle.rect2, preprocess.pyramid.geometry.level2ToLevel0);
        const cv::Rect roi0 = axisAlignedRectFromRectangle2(rect0);
        const qint64 roiArea = static_cast<qint64>(std::max(0, roi0.width)) * static_cast<qint64>(std::max(0, roi0.height));
        const double rect2Area0 = rectangle2Area(rect0);
        bool selected = false;
        for (const ContourRectangle* selectedRectangle : selectedRectangles) {
            if (selectedRectangle->contourId == rectangle.contourId) {
                selected = true;
                break;
            }
        }
        if (selected) {
            continue;
        }

        QJsonObject item;
        item.insert(QStringLiteral("contourId"), rectangle.contourId);
        item.insert(QStringLiteral("bboxL2"), cvRectToJson(rectangle.bbox));
        item.insert(QStringLiteral("roi0"), cvRectToJson(roi0));
        item.insert(QStringLiteral("roiArea"), static_cast<double>(roiArea));
        item.insert(QStringLiteral("rectangle2Area"), rect2Area0);
        item.insert(QStringLiteral("templateArea"), templateRect2Area);
        item.insert(QStringLiteral("areaThreshold"), templateAreaThreshold);
        item.insert(QStringLiteral("selected"), false);
        item.insert(QStringLiteral("selectionReason"), QStringLiteral("rectangle2Area < templateRectangle2Area * 0.8"));
        item.insert(QStringLiteral("centerX"), rect0.center.x);
        item.insert(QStringLiteral("centerY"), rect0.center.y);
        item.insert(QStringLiteral("angleDeg"), rect0.angleDeg);
        item.insert(QStringLiteral("length1"), rect0.length1);
        item.insert(QStringLiteral("length2"), rect0.length2);
        selectionRejectedArray.append(item);
        allAcceptedArray.append(item);
    }
    report.insert(QStringLiteral("allAcceptedContourRectangles"), allAcceptedArray);
    report.insert(QStringLiteral("selectionRejectedContourRectangles"), selectionRejectedArray);

    QJsonArray chamferArray;
    for (const Candidate& candidate : contourCoarse.candidatesWithChamferPose) {
        QJsonObject item;
        item.insert(QStringLiteral("candidateId"), candidate.id);
        item.insert(QStringLiteral("contourId"), candidate.contourId);
        item.insert(QStringLiteral("hasChamferL2Pose"), candidate.hasChamferL2Pose);
        item.insert(QStringLiteral("chamferL2Score"), candidate.chamferL2Score);
        item.insert(QStringLiteral("meanDistance"), candidate.chamferL2MeanDistance);
        item.insert(QStringLiteral("angleIndex"), candidate.chamferL2AngleIndex);
        item.insert(QStringLiteral("xL2"), candidate.chamferL2PoseL2.x);
        item.insert(QStringLiteral("yL2"), candidate.chamferL2PoseL2.y);
        item.insert(QStringLiteral("x"), candidate.chamferL2Pose0.x);
        item.insert(QStringLiteral("y"), candidate.chamferL2Pose0.y);
        item.insert(QStringLiteral("angleDeg"), candidate.chamferL2Pose0.angleDeg);
        item.insert(QStringLiteral("valid"), candidate.chamferL2Pose0.valid);
        chamferArray.append(item);
    }
    report.insert(QStringLiteral("chamferL2Candidates"), chamferArray);

    QJsonArray chamferRejectedArray;
    for (const Candidate& candidate : contourCoarse.rejectedCandidates) {
        if (!candidate.hasChamferL2Pose && candidate.rejectReason.isEmpty()) {
            continue;
        }
        QJsonObject item;
        item.insert(QStringLiteral("candidateId"), candidate.id);
        item.insert(QStringLiteral("contourId"), candidate.contourId);
        item.insert(QStringLiteral("rejectReason"), candidate.rejectReason);
        item.insert(QStringLiteral("chamferL2Score"), candidate.chamferL2Score);
        chamferRejectedArray.append(item);
    }
    report.insert(QStringLiteral("chamferL2RejectedCandidates"), chamferRejectedArray);

    QJsonArray chamferDataArray;
    for (const ChamferL2CandidateData& data : contourCoarse.chamferL2CandidateData) {
        QJsonObject item;
        item.insert(QStringLiteral("candidateId"), data.candidateId);
        item.insert(QStringLiteral("searchRoiL2"), cvRectToJson(data.searchRoiL2));
        item.insert(QStringLiteral("coarsePeakCount"), static_cast<int>(data.coarsePeaks.size()));
        item.insert(QStringLiteral("refinedPeakCount"), static_cast<int>(data.refinedPeaks.size()));
        item.insert(QStringLiteral("acceptedPeakCount"), static_cast<int>(data.acceptedPeaks.size()));
        item.insert(QStringLiteral("ok"), data.ok);
        item.insert(QStringLiteral("message"), QString::fromStdString(data.message));
        QJsonArray peaks;
        for (const ChamferL2Peak& peak : data.acceptedPeaks) {
            QJsonObject peakJson;
            peakJson.insert(QStringLiteral("xL2"), peak.centerL2.x);
            peakJson.insert(QStringLiteral("yL2"), peak.centerL2.y);
            peakJson.insert(QStringLiteral("angleDeg"), peak.angleDeg);
            peakJson.insert(QStringLiteral("score"), peak.score);
            peakJson.insert(QStringLiteral("meanDistance"), peak.meanDistance);
            peakJson.insert(QStringLiteral("angleIndex"), peak.angleIndex);
            peaks.append(peakJson);
        }
        item.insert(QStringLiteral("acceptedPeaks"), peaks);
        item.insert(QStringLiteral("hasBestResponseMap"), !data.bestResponseMap.empty());
        chamferDataArray.append(item);
    }
    report.insert(QStringLiteral("chamferL2CandidateData"), chamferDataArray);

    QJsonArray chamferProfileCandidatesArray;
    for (const ChamferL2CandidateProfile& profile : contourCoarse.chamferL2Profile.candidates) {
        QJsonObject item;
        item.insert(QStringLiteral("candidateId"), profile.candidateId);
        item.insert(QStringLiteral("contourId"), profile.contourId);
        item.insert(QStringLiteral("searchRoiL2"), cvRectToJson(profile.searchRoiL2));
        item.insert(QStringLiteral("searchRoiArea"), profile.searchRoiArea);
        item.insert(QStringLiteral("edgePointCountInSearchRoi"), profile.edgePointCountInSearchRoi);
        item.insert(QStringLiteral("edgePointCountInRectangle2"), profile.edgePointCountInRectangle2);
        item.insert(QStringLiteral("angleCount"), profile.angleCount);
        item.insert(QStringLiteral("usedFullAngleFallback"), profile.usedFullAngleFallback);
        item.insert(QStringLiteral("templateOffsetMin"), profile.templateOffsetMin);
        item.insert(QStringLiteral("templateOffsetMax"), profile.templateOffsetMax);
        item.insert(QStringLiteral("templateOffsetAvg"), profile.templateOffsetAvg);
        item.insert(QStringLiteral("pointEvaluations"), static_cast<double>(profile.pointEvaluations));
        item.insert(QStringLiteral("rowEvaluations"), static_cast<double>(profile.rowEvaluations));
        item.insert(QStringLiteral("rowEvaluatedCenters"), static_cast<double>(profile.rowEvaluatedCenters));
        item.insert(QStringLiteral("refineCalls"), static_cast<double>(profile.refineCalls));
        item.insert(QStringLiteral("searchMs"), profile.searchMs);
        item.insert(QStringLiteral("nmsMs"), profile.nmsMs);
        item.insert(QStringLiteral("coarsePeakCount"), profile.coarsePeakCount);
        item.insert(QStringLiteral("refinedPeakCount"), profile.refinedPeakCount);
        item.insert(QStringLiteral("acceptedPeakCount"), profile.acceptedPeakCount);
        item.insert(QStringLiteral("rejectedPeakCount"), profile.rejectedPeakCount);
        item.insert(QStringLiteral("bestPeakScore"), profile.bestPeakScore);
        item.insert(QStringLiteral("bestPeakMeanDistance"), profile.bestPeakMeanDistance);
        item.insert(QStringLiteral("bestAcceptedScore"), profile.bestAcceptedScore);
        item.insert(QStringLiteral("ok"), profile.ok);
        item.insert(QStringLiteral("message"), QString::fromStdString(profile.message));
        chamferProfileCandidatesArray.append(item);
    }
    report.insert(QStringLiteral("chamferL2CandidateProfiles"), chamferProfileCandidatesArray);

    QJsonArray rawRejectedArray;
    for (const ContourRectangle& rectangle : contourCoarse.rejectedRectangles) {
        QJsonObject item;
        item.insert(QStringLiteral("contourId"), rectangle.contourId);
        item.insert(QStringLiteral("bboxL2"), cvRectToJson(rectangle.bbox));
        item.insert(QStringLiteral("pointCount"), static_cast<int>(rectangle.points.size()));
        item.insert(QStringLiteral("arcLength"), rectangle.arcLength);
        item.insert(QStringLiteral("rejectReason"), QString::fromStdString(rectangle.rejectReason));
        rawRejectedArray.append(item);
    }
    report.insert(QStringLiteral("rawRejectedContourRectangles"), rawRejectedArray);

    report.insert(QStringLiteral("responseCandidates"), QJsonArray());

    const QString reportPath = defaultShapeMatchReportPath();
    QString reportError;
    const bool reportSaved = saveJsonObject(reportPath, report, &reportError);

    output.insert(QStringLiteral("ok"), ok);
    output.insert(QStringLiteral("message"), selectionMessage);
    output.insert(QStringLiteral("rawCandidates"), 0);
    output.insert(QStringLiteral("filteredCandidates"), 0);
    output.insert(QStringLiteral("contourRectangles"), static_cast<int>(selectedRectangles.size()));
    output.insert(QStringLiteral("chamferL2Candidates"), static_cast<int>(contourCoarse.candidatesWithChamferPose.size()));
    output.insert(QStringLiteral("responseCandidates"), 0);
    output.insert(QStringLiteral("reportSaved"), reportSaved);
    output.insert(QStringLiteral("reportPath"), reportPath);
    QVariantList selectedOutput;
    for (const ContourRectangle* rectangle : selectedRectangles) {
        const Rectangle2f rect0 = mapRectangle2ByCorners(rectangle->rect2, preprocess.pyramid.geometry.level2ToLevel0);
        QVariantMap item;
        item.insert(QStringLiteral("contourId"), rectangle->contourId);
        item.insert(QStringLiteral("x"), rect0.center.x);
        item.insert(QStringLiteral("y"), rect0.center.y);
        item.insert(QStringLiteral("angleDeg"), rect0.angleDeg);
        selectedOutput.push_back(item);
    }
    output.insert(QStringLiteral("selectedRectangles"), selectedOutput);

    if (reportSaved) {
        lines << QStringLiteral("report=%1").arg(reportPath);
        m_shapeMatchDiagnostics = lines.join(QLatin1Char('\n'));
    } else {
        lines << QStringLiteral("report save failed=%1").arg(reportError);
        m_shapeMatchDiagnostics = lines.join(QLatin1Char('\n'));
    }

    setStatus(ok ? QStringLiteral("Selected contour ROI OK count=%1, report saved")
                       .arg(static_cast<int>(selectedRectangles.size()))
                       + QStringLiteral(": %1").arg(reportPath)
                 : QStringLiteral("Contour rectangles NG, report saved: %1").arg(reportPath));
    return output;
}

QString IntegratedDemoController::lastShapeMatchDiagnostics() const
{
    return m_shapeMatchDiagnostics;
}

void IntegratedDemoController::clearShapeMatchGraphics()
{
    if (m_display) {
        m_display->clearToolGraphics(QString::fromLatin1(shapeMatchToolId));
    }
    m_shapeMatchDiagnostics.clear();
    setStatus(QStringLiteral("Shape match graphics cleared"));
}

QString IntegratedDemoController::runDependencySelfTest()
{
    const QString diagnostics = VisionTools::Backend::DependencySelfTest::run();
    qDebug().noquote() << diagnostics;
    setStatus(QStringLiteral("Dependency self test completed"));
    return diagnostics;
}

QImage IntegratedDemoController::createSyntheticImage() const
{
    constexpr int width = 800;
    constexpr int height = 600;
    QImage image(width, height, QImage::Format_Grayscale8);

    const double lineAngleRad = lineAngleDeg * pi / 180.0;
    const double nx = -std::sin(lineAngleRad);
    const double ny = std::cos(lineAngleRad);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> noise(-4, 4);

    for (int y = 0; y < height; ++y) {
        uchar* row = image.scanLine(y);
        for (int x = 0; x < width; ++x) {
            const double lineDistance = (x - lineCenterX) * nx + (y - lineCenterY) * ny;
            int value = lineDistance < 0.0 ? 45 : 180;

            const double dx = x - circleCenterX;
            const double dy = y - circleCenterY;
            const double circleDistance = std::sqrt(dx * dx + dy * dy);
            if (circleDistance < circleRadius) {
                value = 55;
            }

            row[x] = static_cast<uchar>(std::clamp(value + noise(rng), 0, 255));
        }
    }

    return image;
}

QImage IntegratedDemoController::createCircleRegressionImage() const
{
    constexpr int width = 800;
    constexpr int height = 600;
    QImage image(width, height, QImage::Format_Grayscale8);

    for (int y = 0; y < height; ++y) {
        uchar* row = image.scanLine(y);
        for (int x = 0; x < width; ++x) {
            const double dx = x - regressionCircleCenterX;
            const double dy = y - regressionCircleCenterY;
            const double distance = std::sqrt(dx * dx + dy * dy);
            row[x] = distance <= regressionCircleRadius ? 200 : 50;
        }
    }

    return image;
}

QImage IntegratedDemoController::createEllipseImage() const
{
    constexpr int width = 800;
    constexpr int height = 600;
    QImage image(width, height, QImage::Format_Grayscale8);

    const double theta = ellipseAngleDeg * pi / 180.0;
    const double c = std::cos(theta);
    const double s = std::sin(theta);

    std::mt19937 rng(31);
    std::uniform_int_distribution<int> noise(-4, 4);

    for (int y = 0; y < height; ++y) {
        uchar* row = image.scanLine(y);
        for (int x = 0; x < width; ++x) {
            const double dx = x - ellipseCenterX;
            const double dy = y - ellipseCenterY;
            const double xLocal = c * dx + s * dy;
            const double yLocal = -s * dx + c * dy;
            const double implicit = xLocal * xLocal / (ellipseRadiusA * ellipseRadiusA)
                                  + yLocal * yLocal / (ellipseRadiusB * ellipseRadiusB);
            int value = implicit <= 1.0 ? 200 : 50;

            const bool gap = implicit > 0.96 && implicit < 1.05 && xLocal > -80.0 && xLocal < -35.0 && yLocal > 55.0;
            if (gap) {
                value = 50;
            }

            const bool distractor = implicit > 1.15 && implicit < 1.22 && xLocal > 60.0 && xLocal < 120.0 && yLocal < -20.0;
            if (distractor) {
                value = 200;
            }

            const bool strongOutlierEdge = std::abs(xLocal - ellipseRadiusA - 22.0) < 2.5 && yLocal > -60.0 && yLocal < 55.0;
            if (strongOutlierEdge) {
                value = 200;
            }

            row[x] = static_cast<uchar>(std::clamp(value + noise(rng), 0, 255));
        }
    }

    return image;
}

QString IntegratedDemoController::localFilePath(const QString& pathOrUrl) const
{
    const QUrl url(pathOrUrl);
    if (url.isLocalFile()) {
        return url.toLocalFile();
    }
    return pathOrUrl;
}

void IntegratedDemoController::createSyntheticCircleCalipers()
{
    if (!m_display) {
        return;
    }

    m_display->createEditableCircleCalipers(QString::fromLatin1(findCircleCalipersToolId),
                                            circleCenterX,
                                            circleCenterY,
                                            circleRadius,
                                            48.0,
                                            120.0,
                                            48);
}

void IntegratedDemoController::createRegressionCircleCalipers()
{
    if (!m_display) {
        return;
    }

    m_display->createEditableCircleCalipers(QString::fromLatin1(findCircleCalipersToolId),
                                            regressionCircleCenterX,
                                            regressionCircleCenterY,
                                            regressionCircleRadius,
                                            8.0,
                                            40.0,
                                            36);
}

void IntegratedDemoController::runFindCircleRegressionInternal(bool robustOff, const QString& label)
{
    if (!m_display) {
        setStatus(QStringLiteral("Display not ready"));
        return;
    }

    m_image = createCircleRegressionImage();
    m_imageKind = DemoImageKind::CircleSynthetic;
    m_display->setKeepViewTransformOnNewImage(false);
    m_display->setAutoFitOnNewImage(true);
    m_display->setImage(m_image);
    m_display->fitToWindow();
    m_display->clearAllToolGraphics();
    createRegressionCircleCalipers();

    VisionTools::CircleSearchRegion region;
    region.centerX = regressionCircleCenterX;
    region.centerY = regressionCircleCenterY;
    region.radius = regressionCircleRadius;
    region.searchLength = 40.0;
    region.caliperWidth = 8.0;
    region.startAngleDeg = 0.0;
    region.spanAngleDeg = 360.0;
    region.caliperCount = 36;
    region.searchDirection = VisionTools::CircleSearchDirection::Outward;

    VisionTools::FindCircleParams params;
    params.caliperParams.sampleCount = 161;
    params.caliperParams.projectionCount = 9;
    params.caliperParams.smoothingSigma = 1.0;
    params.caliperParams.minResponse = 5.0;
    params.caliperParams.polarity = VisionTools::EdgePolarity::Any;
    params.caliperParams.selection = VisionTools::EdgeSelection::NearestToExpected;
    params.caliperParams.expectedPosition1D = 0.0;
    params.caliperParams.maxPositionDeviation = 10.0;
    params.caliperParams.allowFallbackSelection = false;
    params.caliperParams.enableSubpixel = true;
    params.fitParams.maxResidual = 3.0;
    params.fitParams.minInlierCount = 12;
    params.fitParams.maxIterations = 20;
    params.fitParams.damping = 1.0e-3;
    params.fitParams.ransacResidual = 4.0;
    params.fitParams.huberDelta = 2.0;
    if (robustOff) {
        params.fitParams.enableRansac = false;
        params.fitParams.enableHuber = false;
    }
    params.minEdgeResponse = 5.0;

    VisionTools::FindCircleTool tool;
    tool.setParams(params);
    const VisionTools::FindCircleResult result = tool.run(VisionTools::ImageView(m_image), region);

    ToolResultDisplayAdapter::showFindCircle(m_display, QStringLiteral("FindCircle_1"), region, result);

    const double dx = result.fitResult.circle.centerX - regressionCircleCenterX;
    const double dy = result.fitResult.circle.centerY - regressionCircleCenterY;
    const double centerError = std::sqrt(dx * dx + dy * dy);
    const double radiusError = result.fitResult.circle.radius - regressionCircleRadius;

    auto isSamePoint = [](const VisionTools::EdgePoint& a, const VisionTools::EdgePoint& b) {
        return std::abs(a.x - b.x) < 1.0e-6 && std::abs(a.y - b.y) < 1.0e-6;
    };
    auto containsPoint = [&](const std::vector<VisionTools::EdgePoint>& points, const VisionTools::EdgePoint& edge) {
        return std::any_of(points.begin(), points.end(), [&](const VisionTools::EdgePoint& point) {
            return isSamePoint(point, edge);
        });
    };

    QStringList lines;
    lines << QStringLiteral("FindCircle %1").arg(label);
    lines << QStringLiteral("Expected: center=(400.000,300.000), radius=120.000");
    lines << QStringLiteral("Fitted: center=(%1,%2), radius=%3")
                 .arg(result.fitResult.circle.centerX, 0, 'f', 3)
                 .arg(result.fitResult.circle.centerY, 0, 'f', 3)
                 .arg(result.fitResult.circle.radius, 0, 'f', 3);
    lines << QStringLiteral("Error: center=%1 px, dx=%2, dy=%3, radius=%4")
                 .arg(centerError, 0, 'f', 3)
                 .arg(dx, 0, 'f', 3)
                 .arg(dy, 0, 'f', 3)
                 .arg(radiusError, 0, 'f', 3);
    lines << QStringLiteral("Fit: ok=%1, message=%2, rms=%3, max=%4, inliers=%5, outliers=%6, score=%7")
                 .arg(result.ok ? QStringLiteral("true") : QStringLiteral("false"))
                 .arg(result.message)
                 .arg(result.fitResult.rmsError, 0, 'f', 3)
                 .arg(result.fitResult.maxError, 0, 'f', 3)
                 .arg(static_cast<int>(result.fitResult.inlierPoints.size()))
                 .arg(static_cast<int>(result.fitResult.outlierPoints.size()))
                 .arg(result.fitResult.score, 0, 'f', 3);
    lines << QStringLiteral("Params: searchLength=40, projectionWidth=8, polarity=Any, selection=Strongest, searchDirection=Outward, RANSAC=%1, Huber=%2")
                 .arg(params.fitParams.enableRansac ? QStringLiteral("on") : QStringLiteral("off"))
                 .arg(params.fitParams.enableHuber ? QStringLiteral("on") : QStringLiteral("off"));
    lines << QStringLiteral("Calipers:");

    for (size_t i = 0; i < result.calipers.size(); ++i) {
        const VisionTools::CaliperRegion& caliper = result.calipers[i];
        const VisionTools::CaliperResult* caliperResult = i < result.caliperResults.size() ? &result.caliperResults[i] : nullptr;
        const bool valid = caliperResult && caliperResult->ok && !caliperResult->selectedEdges.empty();
        VisionTools::EdgePoint edge;
        if (valid) {
            edge = caliperResult->selectedEdges.front();
        }
        const double residual = valid
            ? std::sqrt((edge.x - result.fitResult.circle.centerX) * (edge.x - result.fitResult.circle.centerX)
                        + (edge.y - result.fitResult.circle.centerY) * (edge.y - result.fitResult.circle.centerY))
                  - result.fitResult.circle.radius
            : 0.0;
        const bool inlier = valid && containsPoint(result.fitResult.inlierPoints, edge);
        const bool outlier = valid && containsPoint(result.fitResult.outlierPoints, edge);
        lines << QStringLiteral("#%1 caliper=(%2,%3) dir=%4 edge=(%5,%6) response=%7 pos1D=%8 residual=%9 valid=%10 inlier=%11 outlier=%12")
                     .arg(static_cast<int>(i), 2)
                     .arg(caliper.centerX, 0, 'f', 3)
                     .arg(caliper.centerY, 0, 'f', 3)
                     .arg(caliper.angleDeg, 0, 'f', 3)
                     .arg(valid ? edge.x : 0.0, 0, 'f', 3)
                     .arg(valid ? edge.y : 0.0, 0, 'f', 3)
                     .arg(valid ? edge.response : 0.0, 0, 'f', 3)
                     .arg(valid ? edge.position1D : 0.0, 0, 'f', 3)
                     .arg(residual, 0, 'f', 3)
                     .arg(valid ? QStringLiteral("true") : QStringLiteral("false"))
                     .arg(inlier ? QStringLiteral("true") : QStringLiteral("false"))
                     .arg(outlier ? QStringLiteral("true") : QStringLiteral("false"));
    }

    m_circleDiagnostics = lines.join(QLatin1Char('\n'));
    qDebug().noquote() << m_circleDiagnostics;

    setStatus(QStringLiteral("%1 %2 centerError=%3 radiusError=%4 rms=%5 in/out=%6/%7")
                  .arg(label)
                  .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                  .arg(centerError, 0, 'f', 3)
                  .arg(radiusError, 0, 'f', 3)
                  .arg(result.fitResult.rmsError, 0, 'f', 3)
                  .arg(static_cast<int>(result.fitResult.inlierPoints.size()))
                  .arg(static_cast<int>(result.fitResult.outlierPoints.size())));
}

QString IntegratedDemoController::saveSingleCaliperDiagnosticsToFile() const
{
    if (m_singleCaliperDiagnostics.isEmpty()) {
        return {};
    }

    QDir outputDir(QCoreApplication::applicationDirPath());
    if (!outputDir.exists(QStringLiteral("single_caliper_debug"))
        && !outputDir.mkpath(QStringLiteral("single_caliper_debug"))) {
        return {};
    }

    if (!outputDir.cd(QStringLiteral("single_caliper_debug"))) {
        return {};
    }

    const QString fileName = QStringLiteral("single_caliper_%1.txt")
                                 .arg(QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss_zzz")));
    const QString filePath = outputDir.filePath(fileName);

    QFile file(filePath);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
        return {};
    }
    if (file.write(m_singleCaliperDiagnostics.toUtf8()) < 0) {
        return {};
    }

    return QDir::toNativeSeparators(filePath);
}

void IntegratedDemoController::setStatus(const QString& status)
{
    if (m_status == status) {
        return;
    }
    m_status = status;
    emit statusChanged();
}

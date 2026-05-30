#include "VisionTools/Matching/ShapeMatchDebugUi.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QDateTime>
#include <QDebug>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QPixmap>
#include <QSaveFile>
#include <QStandardPaths>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr int kMaxOverlayPoints = 2000;
constexpr int kMaxOverlayNormals = 500;

const char* variantTypeName(const QVariant& value)
{
    const char* name = value.metaType().name();
    return name ? name : "<null>";
}

QVariant sanitizeQmlVariant(const QVariant& value);

QVariantList sanitizeQmlList(const QVariantList& list)
{
    QVariantList sanitized;
    sanitized.reserve(list.size());
    for (const QVariant& item : list) {
        sanitized.push_back(sanitizeQmlVariant(item));
    }
    return sanitized;
}

QVariantMap sanitizeQmlMap(const QVariantMap& map)
{
    QVariantMap sanitized;
    for (auto it = map.cbegin(); it != map.cend(); ++it) {
        sanitized.insert(it.key(), sanitizeQmlVariant(it.value()));
    }
    return sanitized;
}

QVariant sanitizeQmlVariant(const QVariant& value)
{
    if (!value.isValid() || value.isNull()) {
        return {};
    }

    const QMetaType type = value.metaType();
    if (type == QMetaType::fromType<QString>() ||
        type == QMetaType::fromType<int>() ||
        type == QMetaType::fromType<uint>() ||
        type == QMetaType::fromType<qlonglong>() ||
        type == QMetaType::fromType<qulonglong>() ||
        type == QMetaType::fromType<double>() ||
        type == QMetaType::fromType<float>() ||
        type == QMetaType::fromType<bool>() ||
        type == QMetaType::fromType<QColor>()) {
        return value;
    }

    if (type == QMetaType::fromType<QVariantMap>()) {
        return sanitizeQmlMap(value.toMap());
    }
    if (type == QMetaType::fromType<QVariantList>()) {
        return sanitizeQmlList(value.toList());
    }
    if (type == QMetaType::fromType<QStringList>()) {
        QVariantList list;
        const QStringList strings = value.toStringList();
        list.reserve(strings.size());
        for (const QString& text : strings) {
            list.push_back(text);
        }
        return list;
    }
    if (type == QMetaType::fromType<QFileInfo>()) {
        const QFileInfo info = value.value<QFileInfo>();
        return QVariantMap{
            {QStringLiteral("filePath"), info.filePath()},
            {QStringLiteral("fileName"), info.fileName()},
            {QStringLiteral("absoluteFilePath"), info.absoluteFilePath()},
            {QStringLiteral("exists"), info.exists()}
        };
    }
    if (type == QMetaType::fromType<QImage>() || type == QMetaType::fromType<QPixmap>()) {
        qWarning() << "ShapeMatchDebugUi blocked image-like QVariant from QML exposure:" << variantTypeName(value);
        return QStringLiteral("<image>");
    }

    qWarning() << "ShapeMatchDebugUi blocked unsupported QVariant from QML exposure:" << variantTypeName(value);
    return QStringLiteral("<unsupported:%1>").arg(QString::fromLatin1(variantTypeName(value)));
}

QVariant logModelData(const char* modelName, int row, int role, const QVariant& value)
{
    qInfo() << modelName << "data row" << row << "role" << role << "type" << variantTypeName(value);
    return value;
}

QVariantMap pointMap(const cv::Point2f& point)
{
    return {
        {QStringLiteral("x"), point.x},
        {QStringLiteral("y"), point.y}
    };
}

QVariantMap rectMap(const cv::Rect& rect)
{
    return {
        {QStringLiteral("x"), rect.x},
        {QStringLiteral("y"), rect.y},
        {QStringLiteral("width"), rect.width},
        {QStringLiteral("height"), rect.height}
    };
}

QVariantMap rectMap(const cv::Rect2f& rect)
{
    return {
        {QStringLiteral("x"), rect.x},
        {QStringLiteral("y"), rect.y},
        {QStringLiteral("width"), rect.width},
        {QStringLiteral("height"), rect.height}
    };
}

QVariantMap rectangle2Map(const Rectangle2f& rect)
{
    return rect.toVariantMap();
}

QVariantMap poseMap(const Pose2D& pose)
{
    return {
        {QStringLiteral("x"), pose.x},
        {QStringLiteral("y"), pose.y},
        {QStringLiteral("angleDeg"), pose.angleDeg},
        {QStringLiteral("score"), pose.score},
        {QStringLiteral("valid"), pose.valid}
    };
}

QVariantList pointsToVariant(const std::vector<cv::Point2f>& points)
{
    QVariantList list;
    list.reserve(static_cast<int>(points.size()));
    for (const cv::Point2f& point : points) {
        list.push_back(pointMap(point));
    }
    return list;
}

QVariantMap candidateMap(const Candidate& candidate, const QString& decision = {})
{
    const Pose2D pose = candidate.refinedPose0.valid ? candidate.refinedPose0 : candidate.initPose0;
    QVariantMap map = {
        {QStringLiteral("id"), candidate.id},
        {QStringLiteral("decision"), decision},
        {QStringLiteral("rect0"), rectMap(candidate.rect0)},
        {QStringLiteral("roi0"), rectMap(candidate.roi0)},
        {QStringLiteral("center0"), pointMap(candidate.center0)},
        {QStringLiteral("rectangle2L2"), rectangle2Map(candidate.rectangle2L2)},
        {QStringLiteral("rectangle2_0"), rectangle2Map(candidate.rectangle2_0)},
        {QStringLiteral("pose0"), poseMap(pose)},
        {QStringLiteral("coarseScore"), candidate.coarseScore},
        {QStringLiteral("responseScore"), candidate.responseScore},
        {QStringLiteral("refineScore"), candidate.refineScore},
        {QStringLiteral("finalScore"), candidate.finalScore},
        {QStringLiteral("rmsError"), candidate.rmsError},
        {QStringLiteral("inlierRatio"), candidate.inlierRatio},
        {QStringLiteral("orientationConsistency"), candidate.orientationConsistency},
        {QStringLiteral("polarityConsistency"), candidate.polarityConsistency},
        {QStringLiteral("contourCoverage"), candidate.contourCoverage},
        {QStringLiteral("rejectReason"), candidate.rejectReason},
        {QStringLiteral("rejected"), candidate.rejected}
    };
    return map;
}

void setError(QString* errorMessage, const QString& text)
{
    if (errorMessage) {
        *errorMessage = text;
    }
}

bool writeJsonFile(const QString& path, const QJsonObject& object, QString* errorMessage)
{
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        setError(errorMessage, QStringLiteral("cannot write file: %1").arg(path));
        return false;
    }
    file.write(QJsonDocument(object).toJson(QJsonDocument::Indented));
    if (!file.commit()) {
        setError(errorMessage, QStringLiteral("cannot commit file: %1").arg(path));
        return false;
    }
    return true;
}

QJsonObject wrappedParamsJson(const ShapeMatchParams& params)
{
    return {
        {QStringLiteral("type"), QStringLiteral("ShapeMatcherParams")},
        {QStringLiteral("version"), 1},
        {QStringLiteral("params"), params.toJson()}
    };
}

bool readParamsJson(const QString& path, ShapeMatchParams* params, QString* errorMessage)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        setError(errorMessage, QStringLiteral("cannot open file: %1").arg(path));
        return false;
    }
    QJsonParseError parseError;
    const QJsonDocument document = QJsonDocument::fromJson(file.readAll(), &parseError);
    if (parseError.error != QJsonParseError::NoError || !document.isObject()) {
        setError(errorMessage, QStringLiteral("preset json invalid: %1").arg(parseError.errorString()));
        return false;
    }
    const QJsonObject root = document.object();
    const QJsonObject paramsObject = root.value(QStringLiteral("params")).isObject()
        ? root.value(QStringLiteral("params")).toObject()
        : root;
    ShapeMatchParams loaded = ShapeMatchParams::fromJson(paramsObject);
    if (!loaded.isValid()) {
        setError(errorMessage, QStringLiteral("parameter validation failed"));
        return false;
    }
    *params = loaded;
    return true;
}

DebugOverlayPrimitive makeRectOverlay(
    const QString& id,
    const cv::Rect2f& rect,
    DebugCoordinateSpace space,
    const QColor& color,
    int candidateId = -1,
    const QString& text = {})
{
    DebugOverlayPrimitive overlay;
    overlay.id = id;
    overlay.name = text;
    overlay.type = DebugOverlayType::Rect;
    overlay.coordinateSpace = space;
    overlay.candidateId = candidateId;
    overlay.rect = rect;
    overlay.color = color;
    overlay.text = text;
    overlay.thickness = 1.5f;
    return overlay;
}

DebugOverlayPrimitive makeRectangle2Overlay(
    const QString& id,
    const Rectangle2f& rect,
    DebugCoordinateSpace space,
    const QColor& color,
    int candidateId = -1,
    const QString& text = {})
{
    DebugOverlayPrimitive overlay;
    overlay.id = id;
    overlay.name = text;
    overlay.type = DebugOverlayType::Polyline;
    overlay.coordinateSpace = space;
    overlay.candidateId = candidateId;
    overlay.points = rectangle2Corners(rect);
    if (!overlay.points.empty()) {
        overlay.points.push_back(overlay.points.front());
    }
    overlay.color = color;
    overlay.text = text;
    overlay.thickness = 1.5f;
    return overlay;
}

QString obbMetricsText(const CandidateGeometryMetrics& metrics)
{
    return QStringLiteral("L=%1 S=%2 A=%3 R=%4")
        .arg(metrics.obbLongSideRatio, 0, 'f', 2)
        .arg(metrics.obbShortSideRatio, 0, 'f', 2)
        .arg(metrics.obbAreaRatio, 0, 'f', 2)
        .arg(metrics.obbAspectRatioFactor, 0, 'f', 2);
}

DebugOverlayPrimitive makeCrossOverlay(
    const QString& id,
    const cv::Point2f& center,
    DebugCoordinateSpace space,
    const QColor& color,
    int candidateId = -1,
    float size = 5.0f)
{
    DebugOverlayPrimitive overlay;
    overlay.id = id;
    overlay.type = DebugOverlayType::Line;
    overlay.coordinateSpace = space;
    overlay.candidateId = candidateId;
    overlay.points = {
        {center.x - size, center.y},
        {center.x + size, center.y},
        {center.x, center.y - size},
        {center.x, center.y + size}
    };
    overlay.color = color;
    overlay.thickness = 1.5f;
    return overlay;
}

DebugOverlayPrimitive makeTextOverlay(
    const QString& id,
    const cv::Point2f& position,
    const QString& text,
    DebugCoordinateSpace space,
    const QColor& color,
    int candidateId = -1)
{
    DebugOverlayPrimitive overlay;
    overlay.id = id;
    overlay.name = text;
    overlay.type = DebugOverlayType::Text;
    overlay.coordinateSpace = space;
    overlay.candidateId = candidateId;
    overlay.points = {position};
    overlay.text = text;
    overlay.color = color;
    return overlay;
}

DebugOverlayPrimitive makePointsOverlay(
    const QString& id,
    const std::vector<cv::Point2f>& points,
    DebugCoordinateSpace space,
    const QColor& color,
    int candidateId = -1)
{
    DebugOverlayPrimitive overlay;
    overlay.id = id;
    overlay.type = DebugOverlayType::Point;
    overlay.coordinateSpace = space;
    overlay.candidateId = candidateId;
    overlay.color = color;
    overlay.pointSize = 2.0f;
    const int step = points.size() > static_cast<size_t>(kMaxOverlayPoints)
        ? static_cast<int>(std::ceil(static_cast<double>(points.size()) / kMaxOverlayPoints))
        : 1;
    for (int i = 0; i < static_cast<int>(points.size()); i += step) {
        overlay.points.push_back(points[static_cast<size_t>(i)]);
    }
    return overlay;
}

DebugOverlayPrimitive makeNormalsOverlay(
    const QString& id,
    const std::vector<ShapePoint>& points,
    DebugCoordinateSpace space,
    const QColor& color,
    int candidateId = -1)
{
    DebugOverlayPrimitive overlay;
    overlay.id = id;
    overlay.type = DebugOverlayType::Line;
    overlay.coordinateSpace = space;
    overlay.candidateId = candidateId;
    overlay.color = color;
    overlay.thickness = 1.0f;
    const int step = points.size() > static_cast<size_t>(kMaxOverlayNormals)
        ? static_cast<int>(std::ceil(static_cast<double>(points.size()) / kMaxOverlayNormals))
        : 1;
    for (int i = 0; i < static_cast<int>(points.size()); i += step) {
        const ShapePoint& point = points[static_cast<size_t>(i)];
        overlay.points.push_back(point.p);
        overlay.points.push_back({point.p.x + 6.0f * point.n.x, point.p.y + 6.0f * point.n.y});
    }
    return overlay;
}

DebugStageFrame makeImageFrame(
    DebugStageId stage,
    DebugCoordinateSpace space,
    const QString& id,
    const QString& name,
    const cv::Mat& mat,
    const QImage& preview = {})
{
    DebugStageFrame frame;
    frame.stage = stage;
    frame.name = name;
    frame.image.id = id;
    frame.image.name = name;
    frame.image.stage = stage;
    frame.image.coordinateSpace = space;
    frame.image.sourceMat = mat.clone();
    frame.image.image = preview.isNull() ? ShapeMatchImagePreview::matToQImageCopy(mat) : preview;
    frame.image.metadata.insert(QStringLiteral("width"), frame.image.image.width());
    frame.image.metadata.insert(QStringLiteral("height"), frame.image.image.height());
    frame.metadata = frame.image.metadata;
    frame.valid = !frame.image.image.isNull();
    return frame;
}

const RoiEdgeData* findRoiEdge(const RoiEdgeExtractionResult& result, int selectedCandidateId)
{
    const RoiEdgeData* firstOk = nullptr;
    for (const RoiEdgeData& data : result.roiEdges) {
        if (!firstOk && data.ok) {
            firstOk = &data;
        }
        if (selectedCandidateId >= 0 && data.candidateId == selectedCandidateId) {
            return &data;
        }
    }
    return firstOk;
}

const ResponseCandidateData* findResponseData(const ResponseSearchResult& result, int selectedCandidateId)
{
    const ResponseCandidateData* firstOk = nullptr;
    for (const ResponseCandidateData& data : result.responseData) {
        if (!firstOk && data.ok) {
            firstOk = &data;
        }
        if (selectedCandidateId >= 0 && data.candidateId == selectedCandidateId) {
            return &data;
        }
    }
    return firstOk;
}

const PoseRefineCandidateData* findRefineData(const PoseRefineResult& result, int selectedCandidateId)
{
    const PoseRefineCandidateData* firstOk = nullptr;
    for (const PoseRefineCandidateData& data : result.refineData) {
        if (!firstOk && data.ok) {
            firstOk = &data;
        }
        if (selectedCandidateId >= 0 && data.candidateId == selectedCandidateId) {
            return &data;
        }
    }
    return firstOk;
}

std::vector<cv::Point2f> templatePointsToImage(const TemplateModel& model)
{
    std::vector<cv::Point2f> points;
    points.reserve(model.points.size());
    for (const ShapePoint& point : model.points) {
        points.push_back({point.p.x + model.center0.x, point.p.y + model.center0.y});
    }
    return points;
}

std::vector<cv::Point2f> transformTemplatePointsToLevel0(const TemplateModel& model, const Pose2D& pose, int maxPoints)
{
    std::vector<cv::Point2f> points;
    if (!pose.valid) {
        return points;
    }
    const int step = maxPoints > 0 && static_cast<int>(model.points.size()) > maxPoints
        ? static_cast<int>(std::ceil(static_cast<double>(model.points.size()) / maxPoints))
        : 1;
    for (int i = 0; i < static_cast<int>(model.points.size()); i += step) {
        points.push_back(Geometry::transformPoint(model.points[static_cast<size_t>(i)].p, pose));
    }
    return points;
}

QJsonArray candidatesToJson(const std::vector<Candidate>& candidates)
{
    QJsonArray array;
    for (const Candidate& candidate : candidates) {
        array.push_back(candidate.toJson());
    }
    return array;
}

} // namespace

QString toString(DebugCoordinateSpace space)
{
    switch (space) {
    case DebugCoordinateSpace::TemplateImage: return QStringLiteral("TemplateImage");
    case DebugCoordinateSpace::Level0: return QStringLiteral("Level0");
    case DebugCoordinateSpace::Level1: return QStringLiteral("Level1");
    case DebugCoordinateSpace::Level2: return QStringLiteral("Level2");
    case DebugCoordinateSpace::RoiLocal: return QStringLiteral("RoiLocal");
    case DebugCoordinateSpace::ResponseMapLocal: return QStringLiteral("ResponseMapLocal");
    case DebugCoordinateSpace::Unknown:
    default:
        return QStringLiteral("Unknown");
    }
}

QString toString(DebugStageId stage)
{
    switch (stage) {
    case DebugStageId::TemplateModel: return QStringLiteral("TemplateModel");
    case DebugStageId::InputLevel0: return QStringLiteral("InputLevel0");
    case DebugStageId::PyramidLevel1: return QStringLiteral("PyramidLevel1");
    case DebugStageId::PyramidLevel2: return QStringLiteral("PyramidLevel2");
    case DebugStageId::Level2ThresholdMask: return QStringLiteral("Level2ThresholdMask");
    case DebugStageId::Level2Edge: return QStringLiteral("Level2Edge");
    case DebugStageId::Level2ConnectedLabels: return QStringLiteral("Level2ConnectedLabels");
    case DebugStageId::RawCandidatesLevel2: return QStringLiteral("RawCandidatesLevel2");
    case DebugStageId::FilteredCandidatesLevel0: return QStringLiteral("FilteredCandidatesLevel0");
    case DebugStageId::CandidateRoiGray: return QStringLiteral("CandidateRoiGray");
    case DebugStageId::CandidateRoiEdge: return QStringLiteral("CandidateRoiEdge");
    case DebugStageId::CandidateRoiDistanceMap: return QStringLiteral("CandidateRoiDistanceMap");
    case DebugStageId::CandidateResponseMap: return QStringLiteral("CandidateResponseMap");
    case DebugStageId::CandidateInitPose: return QStringLiteral("CandidateInitPose");
    case DebugStageId::CandidateRefinedPose: return QStringLiteral("CandidateRefinedPose");
    case DebugStageId::Level2EdgeStrength: return QStringLiteral("Level2EdgeStrength");
    case DebugStageId::Level2EdgeBinary: return QStringLiteral("Level2EdgeBinary");
    case DebugStageId::Level2CandidateMask: return QStringLiteral("Level2CandidateMask");
    case DebugStageId::FinalResult: return QStringLiteral("FinalResult");
    case DebugStageId::None:
    default:
        return QStringLiteral("None");
    }
}

QString displayName(DebugStageId stage)
{
    switch (stage) {
    case DebugStageId::TemplateModel: return QStringLiteral("Template Model");
    case DebugStageId::InputLevel0: return QStringLiteral("Input Level0");
    case DebugStageId::PyramidLevel1: return QStringLiteral("Pyramid Level1");
    case DebugStageId::PyramidLevel2: return QStringLiteral("Pyramid Level2");
    case DebugStageId::Level2ThresholdMask: return QStringLiteral("Level2 Candidate Mask");
    case DebugStageId::Level2Edge: return QStringLiteral("Level2 Edge");
    case DebugStageId::Level2ConnectedLabels: return QStringLiteral("Level2 Connected Labels");
    case DebugStageId::RawCandidatesLevel2: return QStringLiteral("Raw Candidates Level2");
    case DebugStageId::FilteredCandidatesLevel0: return QStringLiteral("Filtered Candidates Level0");
    case DebugStageId::CandidateRoiGray: return QStringLiteral("Candidate ROI Gray");
    case DebugStageId::CandidateRoiEdge: return QStringLiteral("Candidate ROI Edge");
    case DebugStageId::CandidateRoiDistanceMap: return QStringLiteral("Candidate ROI Distance Map");
    case DebugStageId::CandidateResponseMap: return QStringLiteral("Candidate Response Map");
    case DebugStageId::CandidateInitPose: return QStringLiteral("Candidate Init Pose");
    case DebugStageId::CandidateRefinedPose: return QStringLiteral("Candidate Refined Pose");
    case DebugStageId::Level2EdgeStrength: return QStringLiteral("Level2 Edge Strength");
    case DebugStageId::Level2EdgeBinary: return QStringLiteral("Level2 Edge Binary");
    case DebugStageId::Level2CandidateMask: return QStringLiteral("Level2 Candidate Mask");
    case DebugStageId::FinalResult: return QStringLiteral("Final Result");
    case DebugStageId::None:
    default:
        return QStringLiteral("None");
    }
}

QString toString(DebugOverlayType type)
{
    switch (type) {
    case DebugOverlayType::Point: return QStringLiteral("Point");
    case DebugOverlayType::Line: return QStringLiteral("Line");
    case DebugOverlayType::Rect: return QStringLiteral("Rect");
    case DebugOverlayType::Polygon: return QStringLiteral("Polygon");
    case DebugOverlayType::Polyline: return QStringLiteral("Polyline");
    case DebugOverlayType::Text: return QStringLiteral("Text");
    case DebugOverlayType::PoseAxis: return QStringLiteral("PoseAxis");
    default: return QStringLiteral("Point");
    }
}

QImage ShapeMatchImagePreview::matToQImageCopy(const cv::Mat& mat)
{
    if (mat.empty()) {
        return {};
    }

    try {
        if (mat.type() == CV_8UC1) {
            QImage image(mat.data, mat.cols, mat.rows, static_cast<int>(mat.step), QImage::Format_Grayscale8);
            return image.copy();
        }
        if (mat.type() == CV_8UC3) {
            cv::Mat rgb;
            cv::cvtColor(mat, rgb, cv::COLOR_BGR2RGB);
            QImage image(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step), QImage::Format_RGB888);
            return image.copy();
        }
        if (mat.type() == CV_8UC4) {
            cv::Mat rgba;
            cv::cvtColor(mat, rgba, cv::COLOR_BGRA2RGBA);
            QImage image(rgba.data, rgba.cols, rgba.rows, static_cast<int>(rgba.step), QImage::Format_RGBA8888);
            return image.copy();
        }
        if (mat.type() == CV_32FC1) {
            return floatMatToGrayscalePreview(mat);
        }
        if (mat.type() == CV_32SC1) {
            return labelMatToPreview(mat);
        }

        cv::Mat gray8;
        cv::normalize(mat, gray8, 0, 255, cv::NORM_MINMAX, CV_8U);
        return matToQImageCopy(gray8);
    } catch (...) {
        return {};
    }
}

QImage ShapeMatchImagePreview::floatMatToGrayscalePreview(
    const cv::Mat& mat32f,
    double minValue,
    double maxValue,
    bool invert)
{
    if (mat32f.empty() || mat32f.channels() != 1) {
        return {};
    }

    cv::Mat src;
    if (mat32f.type() == CV_32FC1) {
        src = mat32f;
    } else {
        mat32f.convertTo(src, CV_32F);
    }

    double minFinite = std::isfinite(minValue) ? minValue : std::numeric_limits<double>::infinity();
    double maxFinite = std::isfinite(maxValue) ? maxValue : -std::numeric_limits<double>::infinity();
    const bool scanRange = !std::isfinite(minValue) || !std::isfinite(maxValue);

    if (scanRange) {
        for (int y = 0; y < src.rows; ++y) {
            const float* row = src.ptr<float>(y);
            for (int x = 0; x < src.cols; ++x) {
                const float value = row[x];
                if (!std::isfinite(value)) {
                    continue;
                }
                minFinite = std::min(minFinite, static_cast<double>(value));
                maxFinite = std::max(maxFinite, static_cast<double>(value));
            }
        }
    }

    QImage image(src.cols, src.rows, QImage::Format_Grayscale8);
    image.fill(0);
    if (!std::isfinite(minFinite) || !std::isfinite(maxFinite) || maxFinite <= minFinite) {
        return image;
    }

    const double scale = 255.0 / (maxFinite - minFinite);
    for (int y = 0; y < src.rows; ++y) {
        const float* row = src.ptr<float>(y);
        uchar* dst = image.scanLine(y);
        for (int x = 0; x < src.cols; ++x) {
            const float value = row[x];
            if (!std::isfinite(value)) {
                dst[x] = 0;
                continue;
            }
            double normalized = (static_cast<double>(value) - minFinite) * scale;
            normalized = std::clamp(normalized, 0.0, 255.0);
            if (invert) {
                normalized = 255.0 - normalized;
            }
            dst[x] = static_cast<uchar>(std::round(normalized));
        }
    }
    return image;
}

QImage ShapeMatchImagePreview::labelMatToPreview(const cv::Mat& labels32s)
{
    if (labels32s.empty() || labels32s.channels() != 1) {
        return {};
    }

    cv::Mat labels;
    if (labels32s.type() == CV_32SC1) {
        labels = labels32s;
    } else {
        labels32s.convertTo(labels, CV_32S);
    }

    QImage image(labels.cols, labels.rows, QImage::Format_RGB888);
    image.fill(Qt::black);
    for (int y = 0; y < labels.rows; ++y) {
        const int* row = labels.ptr<int>(y);
        uchar* dst = image.scanLine(y);
        for (int x = 0; x < labels.cols; ++x) {
            const int label = row[x];
            if (label <= 0) {
                dst[3 * x + 0] = 0;
                dst[3 * x + 1] = 0;
                dst[3 * x + 2] = 0;
                continue;
            }
            const uchar r = static_cast<uchar>((label * 53) % 255);
            const uchar g = static_cast<uchar>((label * 97) % 255);
            const uchar b = static_cast<uchar>((label * 193) % 255);
            dst[3 * x + 0] = r;
            dst[3 * x + 1] = g;
            dst[3 * x + 2] = b;
        }
    }
    return image;
}

QImage ShapeMatchImagePreview::responseMapToPreview(const cv::Mat& responseMap)
{
    return floatMatToGrayscalePreview(responseMap, 0.0, 1.0, false);
}

QImage ShapeMatchImagePreview::distanceMapToPreview(const cv::Mat& distanceMap)
{
    return floatMatToGrayscalePreview(distanceMap, 0.0, 20.0, true);
}

void ShapeMatchDebugSession::clear()
{
    templateResult_.reset();
    preprocessResult_.reset();
    generationResult_.reset();
    filterResult_.reset();
    roiEdgeResult_.reset();
    responseResult_.reset();
    refineResult_.reset();
    finalResult_.reset();
}

void ShapeMatchDebugSession::setTemplateBuildResult(const TemplateBuildResult& result) { templateResult_ = result; }
void ShapeMatchDebugSession::setPreprocessResult(const ImagePreprocessResult& result) { preprocessResult_ = result; }
void ShapeMatchDebugSession::setCandidateGenerationResult(const CandidateGenerationResult& result) { generationResult_ = result; }
void ShapeMatchDebugSession::setCandidateFilterResult(const CandidateFilterResult& result) { filterResult_ = result; }
void ShapeMatchDebugSession::setRoiEdgeExtractionResult(const RoiEdgeExtractionResult& result) { roiEdgeResult_ = result; }
void ShapeMatchDebugSession::setResponseSearchResult(const ResponseSearchResult& result) { responseResult_ = result; }
void ShapeMatchDebugSession::setPoseRefineResult(const PoseRefineResult& result) { refineResult_ = result; }
void ShapeMatchDebugSession::setFinalSelectionResult(const FinalSelectionResult& result) { finalResult_ = result; }

std::vector<DebugStageFrame> ShapeMatchDebugSession::buildStageFrames(int selectedCandidateId) const
{
    std::vector<DebugStageFrame> frames;

    if (templateResult_) {
        cv::Mat mat = !templateResult_->debug.gray0.empty() ? templateResult_->debug.gray0 : cv::Mat();
        if (!mat.empty()) {
            DebugStageFrame frame = makeImageFrame(DebugStageId::TemplateModel, DebugCoordinateSpace::TemplateImage,
                                                   QStringLiteral("template"), displayName(DebugStageId::TemplateModel), mat);
            frame.overlays.push_back(makeRectOverlay(QStringLiteral("template_bbox"),
                                                     cv::Rect2f(templateResult_->model.bbox0),
                                                     DebugCoordinateSpace::TemplateImage,
                                                     Qt::green));
            frame.overlays.push_back(makeRectangle2Overlay(QStringLiteral("template_rectangle2"),
                                                           templateResult_->model.rectangle2,
                                                           DebugCoordinateSpace::TemplateImage,
                                                           QColor(255, 165, 0),
                                                           -1,
                                                           QStringLiteral("rect2 angle=%1").arg(templateResult_->model.rectangle2.angleDeg, 0, 'f', 1)));
            frame.overlays.push_back(makeCrossOverlay(QStringLiteral("template_center"),
                                                      templateResult_->model.center0,
                                                      DebugCoordinateSpace::TemplateImage,
                                                      Qt::yellow));
            frame.overlays.push_back(makePointsOverlay(QStringLiteral("template_points"),
                                                       templatePointsToImage(templateResult_->model),
                                                       DebugCoordinateSpace::TemplateImage,
                                                       Qt::cyan));
            frames.push_back(std::move(frame));
        }
    }

    if (preprocessResult_) {
        if (!preprocessResult_->pyramid.gray0.empty()) {
            DebugStageFrame frame = makeImageFrame(DebugStageId::InputLevel0, DebugCoordinateSpace::Level0,
                                                   QStringLiteral("gray0"), displayName(DebugStageId::InputLevel0),
                                                   preprocessResult_->pyramid.gray0);
            if (filterResult_) {
                for (const Candidate& c : filterResult_->candidates) {
                    frame.overlays.push_back(makeRectOverlay(QStringLiteral("roi_%1").arg(c.id), cv::Rect2f(c.roi0),
                                                             DebugCoordinateSpace::Level0, Qt::magenta, c.id,
                                                             QStringLiteral("roi %1").arg(c.id)));
                    frame.overlays.push_back(makeRectOverlay(QStringLiteral("rect0_%1").arg(c.id), cv::Rect2f(c.rect0),
                                                             DebugCoordinateSpace::Level0, Qt::yellow, c.id));
                    frame.overlays.push_back(makeRectangle2Overlay(QStringLiteral("rect2_0_%1").arg(c.id), c.rectangle2_0,
                                                                   DebugCoordinateSpace::Level0, QColor(255, 165, 0), c.id,
                                                                   QStringLiteral("rect2 %1 deg").arg(c.rectangle2_0.angleDeg, 0, 'f', 1)));
                }
            }
            frames.push_back(std::move(frame));
        }
        if (!preprocessResult_->pyramid.gray1.empty()) {
            frames.push_back(makeImageFrame(DebugStageId::PyramidLevel1, DebugCoordinateSpace::Level1,
                                            QStringLiteral("gray1"), displayName(DebugStageId::PyramidLevel1),
                                            preprocessResult_->pyramid.gray1));
        }
        if (!preprocessResult_->pyramid.gray2.empty()) {
            DebugStageFrame frame = makeImageFrame(DebugStageId::PyramidLevel2, DebugCoordinateSpace::Level2,
                                                   QStringLiteral("gray2"), displayName(DebugStageId::PyramidLevel2),
                                                   preprocessResult_->pyramid.gray2);
            if (generationResult_) {
                for (const Candidate& c : generationResult_->candidates) {
                    frame.overlays.push_back(makeRectOverlay(QStringLiteral("raw_l2_%1").arg(c.id), cv::Rect2f(c.rectL2),
                                                             DebugCoordinateSpace::Level2, QColor(255, 165, 0), c.id));
                    frame.overlays.push_back(makeRectangle2Overlay(QStringLiteral("raw_rect2_l2_%1").arg(c.id), c.rectangle2L2,
                                                                   DebugCoordinateSpace::Level2, Qt::cyan, c.id,
                                                                   QStringLiteral("rect2 %1 deg").arg(c.rectangle2L2.angleDeg, 0, 'f', 1)));
                    frame.overlays.push_back(makeCrossOverlay(QStringLiteral("raw_center_%1").arg(c.id), c.centerL2,
                                                              DebugCoordinateSpace::Level2, Qt::yellow, c.id, 3.0f));
                }
            }
            frames.push_back(std::move(frame));
        }
        if (!preprocessResult_->level2.thresholdMask2.empty()) {
            frames.push_back(makeImageFrame(DebugStageId::Level2ThresholdMask, DebugCoordinateSpace::Level2,
                                            QStringLiteral("threshold2"), displayName(DebugStageId::Level2ThresholdMask),
                                            preprocessResult_->level2.thresholdMask2));
        }
        if (!preprocessResult_->level2.edgeStrength2.empty()) {
            frames.push_back(makeImageFrame(DebugStageId::Level2EdgeStrength, DebugCoordinateSpace::Level2,
                                            QStringLiteral("edgeStrength2"), displayName(DebugStageId::Level2EdgeStrength),
                                            preprocessResult_->level2.edgeStrength2));
        }
        if (!preprocessResult_->level2.edgeBinary2.empty()) {
            frames.push_back(makeImageFrame(DebugStageId::Level2EdgeBinary, DebugCoordinateSpace::Level2,
                                            QStringLiteral("edgeBinary2"), displayName(DebugStageId::Level2EdgeBinary),
                                            preprocessResult_->level2.edgeBinary2));
        }
        if (!preprocessResult_->level2.candidateMask2.empty()) {
            DebugStageFrame frame = makeImageFrame(DebugStageId::Level2CandidateMask, DebugCoordinateSpace::Level2,
                                                   QStringLiteral("candidateMask2"), displayName(DebugStageId::Level2CandidateMask),
                                                   preprocessResult_->level2.candidateMask2);
            if (generationResult_) {
                for (const Candidate& c : generationResult_->candidates) {
                    frame.overlays.push_back(makeRectangle2Overlay(QStringLiteral("candidate_mask_rect2_%1").arg(c.id),
                                                                   c.rectangle2L2,
                                                                   DebugCoordinateSpace::Level2,
                                                                   Qt::cyan,
                                                                   c.id,
                                                                   QStringLiteral("rect2 %1 deg").arg(c.rectangle2L2.angleDeg, 0, 'f', 1)));
                }
            }
            frames.push_back(std::move(frame));
        }
        if (!preprocessResult_->level2.edge2.empty()) {
            frames.push_back(makeImageFrame(DebugStageId::Level2Edge, DebugCoordinateSpace::Level2,
                                            QStringLiteral("edge2"), displayName(DebugStageId::Level2Edge),
                                            preprocessResult_->level2.edge2));
        }
    }

    if (generationResult_ && !generationResult_->labels2.empty()) {
        frames.push_back(makeImageFrame(DebugStageId::Level2ConnectedLabels, DebugCoordinateSpace::Level2,
                                        QStringLiteral("labels2"), displayName(DebugStageId::Level2ConnectedLabels),
                                        generationResult_->labels2,
                                        ShapeMatchImagePreview::labelMatToPreview(generationResult_->labels2)));
    }

    if (filterResult_ && preprocessResult_ && !preprocessResult_->pyramid.gray0.empty()) {
        DebugStageFrame frame = makeImageFrame(DebugStageId::FilteredCandidatesLevel0, DebugCoordinateSpace::Level0,
                                               QStringLiteral("filtered"), displayName(DebugStageId::FilteredCandidatesLevel0),
                                               preprocessResult_->pyramid.gray0);
        std::unordered_map<int, CandidateGeometryMetrics> metricsByCandidateId;
        const size_t metricCount = std::min(filterResult_->metrics.size(), filterResult_->debug.inputCandidates.size());
        for (size_t i = 0; i < metricCount; ++i) {
            metricsByCandidateId.insert({filterResult_->debug.inputCandidates[i].id, filterResult_->metrics[i]});
        }
        for (const Candidate& c : filterResult_->candidates) {
            frame.overlays.push_back(makeRectOverlay(QStringLiteral("filtered_roi_%1").arg(c.id), cv::Rect2f(c.roi0),
                                                     DebugCoordinateSpace::Level0, Qt::green, c.id,
                                                     QStringLiteral("#%1 coarse=%2").arg(c.id).arg(c.coarseScore, 0, 'f', 2)));
            const auto metricIt = metricsByCandidateId.find(c.id);
            const QString rect2Text = metricIt == metricsByCandidateId.end()
                ? QStringLiteral("rect2 %1 deg").arg(c.rectangle2_0.angleDeg, 0, 'f', 1)
                : QStringLiteral("%1 angle=%2").arg(obbMetricsText(metricIt->second)).arg(c.rectangle2_0.angleDeg, 0, 'f', 1);
            frame.overlays.push_back(makeRectangle2Overlay(QStringLiteral("filtered_rect2_%1").arg(c.id), c.rectangle2_0,
                                                           DebugCoordinateSpace::Level0, Qt::cyan, c.id, rect2Text));
        }
        for (const Candidate& c : filterResult_->rejectedCandidates) {
            frame.overlays.push_back(makeRectOverlay(QStringLiteral("filtered_rej_%1").arg(c.id), cv::Rect2f(c.rect0),
                                                     DebugCoordinateSpace::Level0, Qt::red, c.id, c.rejectReason));
        }
        frames.push_back(std::move(frame));
    }

    if (roiEdgeResult_) {
        if (const RoiEdgeData* edge = findRoiEdge(*roiEdgeResult_, selectedCandidateId)) {
            if (!edge->roiGray.empty()) {
                DebugStageFrame frame = makeImageFrame(DebugStageId::CandidateRoiGray, DebugCoordinateSpace::RoiLocal,
                                                       QStringLiteral("roi_gray_%1").arg(edge->candidateId),
                                                       displayName(DebugStageId::CandidateRoiGray), edge->roiGray);
                frame.image.roi0 = edge->roi0;
                frame.image.candidateId = edge->candidateId;
                std::vector<cv::Point2f> pts;
                pts.reserve(edge->points.size());
                for (const ShapePoint& p : edge->points) {
                    pts.push_back(p.p);
                }
                frame.overlays.push_back(makePointsOverlay(QStringLiteral("roi_points_%1").arg(edge->candidateId), pts,
                                                           DebugCoordinateSpace::RoiLocal, Qt::cyan, edge->candidateId));
                frame.overlays.push_back(makeNormalsOverlay(QStringLiteral("roi_normals_%1").arg(edge->candidateId), edge->points,
                                                            DebugCoordinateSpace::RoiLocal, Qt::blue, edge->candidateId));
                frames.push_back(std::move(frame));
            }
            if (!edge->maps.edgeBinary.empty()) {
                DebugStageFrame frame = makeImageFrame(DebugStageId::CandidateRoiEdge, DebugCoordinateSpace::RoiLocal,
                                                       QStringLiteral("roi_edge_%1").arg(edge->candidateId),
                                                       displayName(DebugStageId::CandidateRoiEdge), edge->maps.edgeBinary);
                frame.image.roi0 = edge->roi0;
                frame.image.candidateId = edge->candidateId;
                frames.push_back(std::move(frame));
            }
            if (!edge->maps.distanceMap.empty()) {
                DebugStageFrame frame = makeImageFrame(DebugStageId::CandidateRoiDistanceMap, DebugCoordinateSpace::RoiLocal,
                                                       QStringLiteral("roi_distance_%1").arg(edge->candidateId),
                                                       displayName(DebugStageId::CandidateRoiDistanceMap), edge->maps.distanceMap,
                                                       ShapeMatchImagePreview::distanceMapToPreview(edge->maps.distanceMap));
                frame.image.roi0 = edge->roi0;
                frame.image.candidateId = edge->candidateId;
                frames.push_back(std::move(frame));
            }
        }
    }

    if (responseResult_) {
        if (const ResponseCandidateData* response = findResponseData(*responseResult_, selectedCandidateId)) {
            if (!response->bestResponseMap.empty()) {
                DebugStageFrame frame = makeImageFrame(DebugStageId::CandidateResponseMap, DebugCoordinateSpace::ResponseMapLocal,
                                                       QStringLiteral("response_%1").arg(response->candidateId),
                                                       displayName(DebugStageId::CandidateResponseMap), response->bestResponseMap,
                                                       ShapeMatchImagePreview::responseMapToPreview(response->bestResponseMap));
                frame.image.roi0 = response->roi0;
                frame.image.candidateId = response->candidateId;
                frame.overlays.push_back(makeCrossOverlay(QStringLiteral("response_center_%1").arg(response->candidateId),
                                                          response->bestCenterLocal, DebugCoordinateSpace::ResponseMapLocal,
                                                          Qt::yellow, response->candidateId));
                frame.overlays.push_back(makeTextOverlay(QStringLiteral("response_text_%1").arg(response->candidateId),
                                                         {response->bestCenterLocal.x + 6.0f, response->bestCenterLocal.y},
                                                         QStringLiteral("angle=%1 score=%2")
                                                             .arg(response->bestAngleDeg, 0, 'f', 1)
                                                             .arg(response->bestScore, 0, 'f', 3),
                                                         DebugCoordinateSpace::ResponseMapLocal, Qt::white, response->candidateId));
                frames.push_back(std::move(frame));
            }
        }
    }

    if (preprocessResult_ && !preprocessResult_->pyramid.gray0.empty()) {
        if (responseResult_) {
            DebugStageFrame frame = makeImageFrame(DebugStageId::CandidateInitPose, DebugCoordinateSpace::Level0,
                                                   QStringLiteral("init_pose"), displayName(DebugStageId::CandidateInitPose),
                                                   preprocessResult_->pyramid.gray0);
            for (const Candidate& c : responseResult_->candidatesWithInitPose) {
                frame.overlays.push_back(makeCrossOverlay(QStringLiteral("init_center_%1").arg(c.id),
                                                          {static_cast<float>(c.initPose0.x), static_cast<float>(c.initPose0.y)},
                                                          DebugCoordinateSpace::Level0, Qt::yellow, c.id));
            }
            frames.push_back(std::move(frame));
        }
        if (refineResult_) {
            DebugStageFrame frame = makeImageFrame(DebugStageId::CandidateRefinedPose, DebugCoordinateSpace::Level0,
                                                   QStringLiteral("refined_pose"), displayName(DebugStageId::CandidateRefinedPose),
                                                   preprocessResult_->pyramid.gray0);
            for (const Candidate& c : refineResult_->refinedCandidates) {
                frame.overlays.push_back(makeCrossOverlay(QStringLiteral("refined_center_%1").arg(c.id),
                                                          {static_cast<float>(c.refinedPose0.x), static_cast<float>(c.refinedPose0.y)},
                                                          DebugCoordinateSpace::Level0, Qt::green, c.id));
                frame.overlays.push_back(makeTextOverlay(QStringLiteral("refined_text_%1").arg(c.id),
                                                         {static_cast<float>(c.refinedPose0.x + 6.0), static_cast<float>(c.refinedPose0.y)},
                                                         QStringLiteral("rms=%1 inlier=%2")
                                                             .arg(c.rmsError, 0, 'f', 2)
                                                             .arg(c.inlierRatio, 0, 'f', 2),
                                                         DebugCoordinateSpace::Level0, Qt::white, c.id));
            }
            frames.push_back(std::move(frame));
        }
        if (finalResult_) {
            DebugStageFrame frame = makeImageFrame(DebugStageId::FinalResult, DebugCoordinateSpace::Level0,
                                                   QStringLiteral("final"), displayName(DebugStageId::FinalResult),
                                                   preprocessResult_->pyramid.gray0);
            for (const Candidate& c : finalResult_->acceptedCandidates) {
                const Pose2D pose = c.refinedPose0.valid ? c.refinedPose0 : c.initPose0;
                frame.overlays.push_back(makeCrossOverlay(QStringLiteral("final_center_%1").arg(c.id),
                                                          {static_cast<float>(pose.x), static_cast<float>(pose.y)},
                                                          DebugCoordinateSpace::Level0, Qt::green, c.id));
                frame.overlays.push_back(makeRectOverlay(QStringLiteral("final_roi_%1").arg(c.id), cv::Rect2f(c.roi0),
                                                         DebugCoordinateSpace::Level0, Qt::magenta, c.id,
                                                         QStringLiteral("#%1 final=%2").arg(c.id).arg(c.finalScore, 0, 'f', 3)));
            }
            for (const Candidate& c : finalResult_->suppressedCandidates) {
                frame.overlays.push_back(makeRectOverlay(QStringLiteral("suppressed_%1").arg(c.id), cv::Rect2f(c.roi0),
                                                         DebugCoordinateSpace::Level0, Qt::cyan, c.id, c.rejectReason));
            }
            for (const Candidate& c : finalResult_->rejectedCandidates) {
                frame.overlays.push_back(makeRectOverlay(QStringLiteral("rejected_%1").arg(c.id), cv::Rect2f(c.roi0),
                                                         DebugCoordinateSpace::Level0, Qt::red, c.id, c.rejectReason));
            }
            frames.push_back(std::move(frame));
        }
    }

    return frames;
}

std::vector<Candidate> ShapeMatchDebugSession::allCandidatesForUi() const
{
    if (finalResult_) {
        std::vector<Candidate> candidates = finalResult_->acceptedCandidates;
        candidates.insert(candidates.end(), finalResult_->rejectedCandidates.begin(), finalResult_->rejectedCandidates.end());
        candidates.insert(candidates.end(), finalResult_->suppressedCandidates.begin(), finalResult_->suppressedCandidates.end());
        return candidates;
    }
    if (refineResult_) {
        return refineResult_->refinedCandidates;
    }
    if (responseResult_) {
        return responseResult_->candidatesWithInitPose;
    }
    if (filterResult_) {
        return filterResult_->candidates;
    }
    if (generationResult_) {
        return generationResult_->candidates;
    }
    return {};
}

std::vector<Candidate> ShapeMatchDebugSession::acceptedCandidatesForUi() const
{
    if (finalResult_) {
        return finalResult_->acceptedCandidates;
    }
    if (refineResult_) {
        return refineResult_->refinedCandidates;
    }
    if (responseResult_) {
        return responseResult_->candidatesWithInitPose;
    }
    if (filterResult_) {
        return filterResult_->candidates;
    }
    if (generationResult_) {
        return generationResult_->candidates;
    }
    return {};
}

std::vector<Candidate> ShapeMatchDebugSession::rejectedCandidatesForUi() const
{
    if (finalResult_) {
        return finalResult_->rejectedCandidates;
    }
    if (refineResult_) {
        return refineResult_->rejectedCandidates;
    }
    if (responseResult_) {
        return responseResult_->rejectedCandidates;
    }
    if (roiEdgeResult_) {
        return roiEdgeResult_->rejectedCandidates;
    }
    if (filterResult_) {
        return filterResult_->rejectedCandidates;
    }
    return {};
}

std::vector<Candidate> ShapeMatchDebugSession::suppressedCandidatesForUi() const
{
    return finalResult_ ? finalResult_->suppressedCandidates : std::vector<Candidate>();
}

QVariantMap ShapeMatchDebugSession::summary() const
{
    QVariantMap map;
    map.insert(QStringLiteral("hasTemplate"), templateResult_.has_value());
    map.insert(QStringLiteral("hasPreprocess"), preprocessResult_.has_value());
    map.insert(QStringLiteral("hasCandidateGeneration"), generationResult_.has_value());
    map.insert(QStringLiteral("hasCandidateFilter"), filterResult_.has_value());
    map.insert(QStringLiteral("hasRoiEdges"), roiEdgeResult_.has_value());
    map.insert(QStringLiteral("hasResponse"), responseResult_.has_value());
    map.insert(QStringLiteral("hasRefine"), refineResult_.has_value());
    map.insert(QStringLiteral("hasFinalResult"), finalResult_.has_value());
    map.insert(QStringLiteral("candidateCount"), static_cast<int>(allCandidatesForUi().size()));
    if (finalResult_) {
        map.insert(QStringLiteral("matchOk"), finalResult_->matchResult.ok);
        map.insert(QStringLiteral("message"), finalResult_->matchResult.message);
    }
    return map;
}

bool ShapeMatchDebugSession::hasFinalResult() const
{
    return finalResult_.has_value();
}

MatchResult ShapeMatchDebugSession::finalMatchResult() const
{
    return finalResult_ ? finalResult_->matchResult : MatchResult();
}

ShapeMatchCandidateListModel::ShapeMatchCandidateListModel(QObject* parent)
    : QAbstractListModel(parent)
{
    qInfo() << "ShapeMatchCandidateListModel constructed" << this << "parent" << parent;
    connect(this, &QObject::destroyed, this, [](QObject* object) {
        qInfo() << "ShapeMatchCandidateListModel destroyed" << object;
    });
}

int ShapeMatchCandidateListModel::rowCount(const QModelIndex& parent) const
{
    const int count = parent.isValid() ? 0 : static_cast<int>(rows_.size());
    qInfo() << "ShapeMatchCandidateListModel rowCount" << count;
    return count;
}

QVariant ShapeMatchCandidateListModel::data(const QModelIndex& index, int role) const
{
    if (!index.isValid() || index.row() < 0 || index.row() >= static_cast<int>(rows_.size())) {
        return {};
    }
    const Row& row = rows_[static_cast<size_t>(index.row())];
    const Candidate& c = row.candidate;
    const Pose2D pose = c.refinedPose0.valid ? c.refinedPose0 : c.initPose0;
    const auto out = [&](const QVariant& value) {
        return logModelData("ShapeMatchCandidateListModel", index.row(), role, sanitizeQmlVariant(value));
    };
    switch (role) {
    case CandidateIdRole: return out(c.id);
    case StatusRole: return out(row.decision);
    case DecisionRole: return out(row.decision);
    case XRole: return out(pose.valid ? pose.x : static_cast<double>(c.center0.x));
    case YRole: return out(pose.valid ? pose.y : static_cast<double>(c.center0.y));
    case AngleDegRole: return out(pose.valid ? pose.angleDeg : 0.0);
    case CoarseScoreRole: return out(c.coarseScore);
    case ResponseScoreRole: return out(c.responseScore);
    case RefineScoreRole: return out(c.refineScore);
    case FinalScoreRole: return out(c.finalScore);
    case RmsErrorRole: return out(c.rmsError);
    case InlierRatioRole: return out(c.inlierRatio);
    case OrientationConsistencyRole: return out(c.orientationConsistency);
    case RoiRole: return out(rectMap(c.roi0));
    case RectRole: return out(rectMap(c.rect0));
    case RejectReasonRole: return out(c.rejectReason);
    case SuppressReasonRole: return out(row.suppressed ? c.rejectReason : QString());
    case IsAcceptedRole: return out(row.accepted);
    case IsRejectedRole: return out(row.rejected);
    case IsSuppressedRole: return out(row.suppressed);
    case IsBestRole: return out(row.best);
    default: return {};
    }
}

QHash<int, QByteArray> ShapeMatchCandidateListModel::roleNames() const
{
    return {
        {CandidateIdRole, "candidateId"},
        {StatusRole, "status"},
        {DecisionRole, "decision"},
        {XRole, "x"},
        {YRole, "y"},
        {AngleDegRole, "angleDeg"},
        {CoarseScoreRole, "coarseScore"},
        {ResponseScoreRole, "responseScore"},
        {RefineScoreRole, "refineScore"},
        {FinalScoreRole, "finalScore"},
        {RmsErrorRole, "rmsError"},
        {InlierRatioRole, "inlierRatio"},
        {OrientationConsistencyRole, "orientationConsistency"},
        {RoiRole, "roi"},
        {RectRole, "rect"},
        {RejectReasonRole, "rejectReason"},
        {SuppressReasonRole, "suppressReason"},
        {IsAcceptedRole, "isAccepted"},
        {IsRejectedRole, "isRejected"},
        {IsSuppressedRole, "isSuppressed"},
        {IsBestRole, "isBest"}
    };
}

void ShapeMatchCandidateListModel::setCandidates(
    const std::vector<Candidate>& accepted,
    const std::vector<Candidate>& rejected,
    const std::vector<Candidate>& suppressed)
{
    beginResetModel();
    rows_.clear();
    bool first = true;
    for (const Candidate& c : accepted) {
        rows_.push_back({c, QStringLiteral("accepted"), true, false, false, first});
        first = false;
    }
    for (const Candidate& c : rejected) {
        rows_.push_back({c, QStringLiteral("rejected"), false, true, false, false});
    }
    for (const Candidate& c : suppressed) {
        rows_.push_back({c, QStringLiteral("suppressed"), false, false, true, false});
    }
    endResetModel();
    qInfo() << "ShapeMatchCandidateListModel setCandidates rows" << static_cast<int>(rows_.size())
            << "accepted" << static_cast<int>(accepted.size())
            << "rejected" << static_cast<int>(rejected.size())
            << "suppressed" << static_cast<int>(suppressed.size());
}

void ShapeMatchCandidateListModel::clear()
{
    beginResetModel();
    rows_.clear();
    endResetModel();
}

ShapeMatchStageImageModel::ShapeMatchStageImageModel(QObject* parent)
    : QAbstractListModel(parent)
{
    qInfo() << "ShapeMatchStageImageModel constructed" << this << "parent" << parent;
    connect(this, &QObject::destroyed, this, [](QObject* object) {
        qInfo() << "ShapeMatchStageImageModel destroyed" << object;
    });
}

int ShapeMatchStageImageModel::rowCount(const QModelIndex& parent) const
{
    const int count = parent.isValid() ? 0 : static_cast<int>(frames_.size());
    qInfo() << "ShapeMatchStageImageModel rowCount" << count;
    return count;
}

QVariant ShapeMatchStageImageModel::data(const QModelIndex& index, int role) const
{
    if (!index.isValid() || index.row() < 0 || index.row() >= static_cast<int>(frames_.size())) {
        return {};
    }
    const DebugStageFrame& frame = frames_[static_cast<size_t>(index.row())];
    const auto out = [&](const QVariant& value) {
        return logModelData("ShapeMatchStageImageModel", index.row(), role, sanitizeQmlVariant(value));
    };
    switch (role) {
    case StageIdRole: return out(toString(frame.stage));
    case NameRole: return out(frame.name);
    case CoordinateSpaceRole: return out(toString(frame.image.coordinateSpace));
    case CandidateIdRole: return out(frame.image.candidateId);
    case WidthRole: return out(frame.image.image.width());
    case HeightRole: return out(frame.image.image.height());
    case HasImageRole: return out(!frame.image.image.isNull());
    case MetadataRole: return out(frame.metadata);
    default: return {};
    }
}

QHash<int, QByteArray> ShapeMatchStageImageModel::roleNames() const
{
    return {
        {StageIdRole, "stageId"},
        {NameRole, "name"},
        {CoordinateSpaceRole, "coordinateSpace"},
        {CandidateIdRole, "candidateId"},
        {WidthRole, "width"},
        {HeightRole, "height"},
        {HasImageRole, "hasImage"},
        {MetadataRole, "metadata"}
    };
}

void ShapeMatchStageImageModel::setFrames(const std::vector<DebugStageFrame>& frames)
{
    beginResetModel();
    frames_ = frames;
    endResetModel();
    qInfo() << "ShapeMatchStageImageModel setFrames" << static_cast<int>(frames_.size());
}

const std::vector<DebugStageFrame>& ShapeMatchStageImageModel::frames() const
{
    return frames_;
}

void ShapeMatchStageImageModel::clear()
{
    beginResetModel();
    frames_.clear();
    endResetModel();
}

ShapeMatchPresetStore::ShapeMatchPresetStore(QString baseDir)
{
    if (baseDir.isEmpty()) {
        const QString base = QStandardPaths::writableLocation(QStandardPaths::AppConfigLocation);
        baseDir_ = QDir(base).filePath(QStringLiteral("shape_matcher_presets"));
    } else {
        baseDir_ = std::move(baseDir);
    }
}

bool ShapeMatchPresetStore::savePreset(const QString& name, const ShapeMatchParams& params, QString* errorMessage) const
{
    if (!isSafePresetName(name)) {
        setError(errorMessage, QStringLiteral("preset name invalid"));
        return false;
    }
    QDir dir(baseDir_);
    if (!dir.exists() && !dir.mkpath(QStringLiteral("."))) {
        setError(errorMessage, QStringLiteral("cannot create preset directory"));
        return false;
    }
    return writeJsonFile(presetPath(name), wrappedParamsJson(params), errorMessage);
}

bool ShapeMatchPresetStore::loadPreset(const QString& name, ShapeMatchParams* params, QString* errorMessage) const
{
    if (!params || !isSafePresetName(name)) {
        setError(errorMessage, QStringLiteral("preset name invalid"));
        return false;
    }
    return readParamsJson(presetPath(name), params, errorMessage);
}

bool ShapeMatchPresetStore::deletePreset(const QString& name, QString* errorMessage) const
{
    if (!isSafePresetName(name)) {
        setError(errorMessage, QStringLiteral("preset name invalid"));
        return false;
    }
    const QString path = presetPath(name);
    if (!QFile::exists(path)) {
        setError(errorMessage, QStringLiteral("preset file not found"));
        return false;
    }
    if (!QFile::remove(path)) {
        setError(errorMessage, QStringLiteral("cannot delete preset file"));
        return false;
    }
    return true;
}

QStringList ShapeMatchPresetStore::presetNames() const
{
    QDir dir(baseDir_);
    QStringList names;
    for (const QString& fileName : dir.entryList({QStringLiteral("*.json")}, QDir::Files, QDir::Name)) {
        names.push_back(fileName.left(fileName.size() - 5));
    }
    qInfo() << "ShapeMatchPresetStore presetNames type QStringList count" << names.size();
    return names;
}

QString ShapeMatchPresetStore::baseDir() const
{
    return baseDir_;
}

QString ShapeMatchPresetStore::presetPath(const QString& name) const
{
    return QDir(baseDir_).filePath(name + QStringLiteral(".json"));
}

bool ShapeMatchPresetStore::isSafePresetName(const QString& name)
{
    if (name.trimmed().isEmpty() || name.contains(QLatin1Char('/')) || name.contains(QLatin1Char('\\')) || name.contains(QStringLiteral(".."))) {
        return false;
    }
    return true;
}

ShapeMatchParameterController::ShapeMatchParameterController(QObject* parent)
    : QObject(parent)
    , params_(ShapeMatchParams::defaultParams())
{
    qInfo() << "ShapeMatchParameterController constructed" << this << "parent" << parent;
    connect(this, &QObject::destroyed, this, [](QObject* object) {
        qInfo() << "ShapeMatchParameterController destroyed" << object;
    });
    updateValidation();
}

const ShapeMatchParams& ShapeMatchParameterController::params() const { return params_; }

void ShapeMatchParameterController::setParams(const ShapeMatchParams& params)
{
    params_ = params;
    updateValidation();
    emit paramsChanged();
    emit validationChanged();
}

QVariantMap ShapeMatchParameterController::paramsVariant() const
{
    return sanitizeQmlMap(params_.toVariantMap());
}

QVariant ShapeMatchParameterController::getParam(const QString& path) const
{
    bool ok = false;
    return sanitizeQmlVariant(getByPath(path, &ok));
}

bool ShapeMatchParameterController::setParam(const QString& path, const QVariant& value)
{
    QString error;
    if (!setByPath(path, value, &error)) {
        emit message(error);
        return false;
    }
    updateValidation();
    setDirty(true);
    emit paramsChanged();
    emit validationChanged();
    emit requestRerun();
    return true;
}

bool ShapeMatchParameterController::setParamsVariant(const QVariantMap& map)
{
    const QJsonObject object = QJsonObject::fromVariantMap(map);
    params_ = ShapeMatchParams::fromJson(object);
    updateValidation();
    setDirty(true);
    emit paramsChanged();
    emit validationChanged();
    emit requestRerun();
    return valid_;
}

QVariantList ShapeMatchParameterController::validationIssuesVariant() const
{
    return sanitizeQmlList(validationIssues_);
}

void ShapeMatchParameterController::resetToDefaults()
{
    params_ = ShapeMatchParams::defaultParams();
    currentPresetName_.clear();
    updateValidation();
    setDirty(true);
    emit paramsChanged();
    emit validationChanged();
    emit currentPresetChanged();
    emit requestRerun();
}

bool ShapeMatchParameterController::validate()
{
    updateValidation();
    emit validationChanged();
    return valid_;
}

bool ShapeMatchParameterController::savePreset(const QString& name)
{
    QString error;
    if (!presetStore_.savePreset(name, params_, &error)) {
        emit message(error);
        return false;
    }
    currentPresetName_ = name;
    emit currentPresetChanged();
    return true;
}

bool ShapeMatchParameterController::loadPreset(const QString& name)
{
    ShapeMatchParams loaded;
    QString error;
    if (!presetStore_.loadPreset(name, &loaded, &error)) {
        emit message(error);
        return false;
    }
    params_ = loaded;
    currentPresetName_ = name;
    updateValidation();
    setDirty(true);
    emit paramsChanged();
    emit validationChanged();
    emit currentPresetChanged();
    emit requestRerun();
    return true;
}

bool ShapeMatchParameterController::deletePreset(const QString& name)
{
    QString error;
    if (!presetStore_.deletePreset(name, &error)) {
        emit message(error);
        return false;
    }
    if (currentPresetName_ == name) {
        currentPresetName_.clear();
        emit currentPresetChanged();
    }
    return true;
}

QStringList ShapeMatchParameterController::presetNames() const
{
    return presetStore_.presetNames();
}

bool ShapeMatchParameterController::saveParamsToFile(const QUrl& fileUrl)
{
    if (!fileUrl.isLocalFile()) {
        emit message(QStringLiteral("parameter file URL must be local"));
        return false;
    }
    QString error;
    if (!writeJsonFile(fileUrl.toLocalFile(), wrappedParamsJson(params_), &error)) {
        emit message(error);
        return false;
    }
    return true;
}

bool ShapeMatchParameterController::loadParamsFromFile(const QUrl& fileUrl)
{
    if (!fileUrl.isLocalFile()) {
        emit message(QStringLiteral("parameter file URL must be local"));
        return false;
    }
    ShapeMatchParams loaded;
    QString error;
    if (!readParamsJson(fileUrl.toLocalFile(), &loaded, &error)) {
        emit message(error);
        return false;
    }
    params_ = loaded;
    updateValidation();
    setDirty(true);
    emit paramsChanged();
    emit validationChanged();
    emit requestRerun();
    return true;
}

bool ShapeMatchParameterController::saveParamsToSettings()
{
    QSettings settings;
    settings.setValue(QStringLiteral("ShapeMatcher/Params/json"), QString::fromUtf8(QJsonDocument(wrappedParamsJson(params_)).toJson(QJsonDocument::Compact)));
    return settings.status() == QSettings::NoError;
}

bool ShapeMatchParameterController::loadParamsFromSettings()
{
    QSettings settings;
    const QString json = settings.value(QStringLiteral("ShapeMatcher/Params/json")).toString();
    if (json.isEmpty()) {
        emit message(QStringLiteral("settings parameter json is empty"));
        return false;
    }
    QJsonParseError error;
    const QJsonDocument document = QJsonDocument::fromJson(json.toUtf8(), &error);
    if (error.error != QJsonParseError::NoError || !document.isObject()) {
        emit message(QStringLiteral("settings parameter json invalid"));
        return false;
    }
    const QJsonObject root = document.object();
    params_ = ShapeMatchParams::fromJson(root.value(QStringLiteral("params")).toObject());
    updateValidation();
    setDirty(true);
    emit paramsChanged();
    emit validationChanged();
    emit requestRerun();
    return true;
}

void ShapeMatchParameterController::markClean()
{
    setDirty(false);
}

bool ShapeMatchParameterController::isValid() const { return valid_; }
bool ShapeMatchParameterController::isDirty() const { return dirty_; }
QString ShapeMatchParameterController::currentPresetName() const { return currentPresetName_; }

bool ShapeMatchParameterController::setByPath(const QString& path, const QVariant& value, QString* errorMessage)
{
    bool ok = true;
    const auto d = [&]() { const double v = value.toDouble(&ok); return v; };
    const auto i = [&]() { const int v = value.toInt(&ok); return v; };
    const auto b = [&]() { return value.toBool(); };

    if (path == QStringLiteral("templateEdge.gaussianSigma")) params_.templateEdge.gaussianSigma = d();
    else if (path == QStringLiteral("templateEdge.cannyLow")) params_.templateEdge.cannyLow = d();
    else if (path == QStringLiteral("templateEdge.cannyHigh")) params_.templateEdge.cannyHigh = d();
    else if (path == QStringLiteral("templateEdge.sobelAperture")) params_.templateEdge.sobelAperture = i();
    else if (path == QStringLiteral("level2Edge.gaussianSigma")) params_.level2Edge.gaussianSigma = d();
    else if (path == QStringLiteral("level2Edge.cannyLow")) params_.level2Edge.cannyLow = d();
    else if (path == QStringLiteral("level2Edge.cannyHigh")) params_.level2Edge.cannyHigh = d();
    else if (path == QStringLiteral("roiEdge.gaussianSigma")) params_.roiEdge.gaussianSigma = d();
    else if (path == QStringLiteral("roiEdge.cannyLow")) params_.roiEdge.cannyLow = d();
    else if (path == QStringLiteral("roiEdge.cannyHigh")) params_.roiEdge.cannyHigh = d();
    else if (path == QStringLiteral("roiEdge.sobelAperture")) params_.roiEdge.sobelAperture = i();
    else if (path == QStringLiteral("segmentation.thresholdLow")) params_.segmentation.thresholdLow = i();
    else if (path == QStringLiteral("segmentation.thresholdHigh")) params_.segmentation.thresholdHigh = i();
    else if (path == QStringLiteral("segmentation.morphOpenSize")) params_.segmentation.morphOpenSize = i();
    else if (path == QStringLiteral("segmentation.morphCloseSize")) params_.segmentation.morphCloseSize = i();
    else if (path == QStringLiteral("segmentation.invert")) params_.segmentation.invert = b();
    else if (path == QStringLiteral("candidateFilter.foregroundAreaRatioMin")) params_.candidateFilter.foregroundAreaRatioMin = d();
    else if (path == QStringLiteral("candidateFilter.foregroundAreaRatioMax")) params_.candidateFilter.foregroundAreaRatioMax = d();
    else if (path == QStringLiteral("candidateFilter.bboxAreaRatioMin")) params_.candidateFilter.bboxAreaRatioMin = d();
    else if (path == QStringLiteral("candidateFilter.bboxAreaRatioMax")) params_.candidateFilter.bboxAreaRatioMax = d();
    else if (path == QStringLiteral("candidateFilter.aspectRatioMinFactor")) params_.candidateFilter.aspectRatioMin = d();
    else if (path == QStringLiteral("candidateFilter.aspectRatioMaxFactor")) params_.candidateFilter.aspectRatioMax = d();
    else if (path == QStringLiteral("candidateFilter.fillRatioMinFactor")) params_.candidateFilter.fillRatioMin = d();
    else if (path == QStringLiteral("candidateFilter.fillRatioMaxFactor")) params_.candidateFilter.fillRatioMax = d();
    else if (path == QStringLiteral("candidateFilter.maxCandidates")) params_.candidateFilter.maxCandidates = i();
    else if (path == QStringLiteral("roi.fixedPadding")) params_.roi.fixedPadding = i();
    else if (path == QStringLiteral("roi.paddingRatio")) params_.roi.paddingRatio = d();
    else if (path == QStringLiteral("roi.useTemplateDiagonal")) params_.roi.useTemplateDiagonal = b();
    else if (path == QStringLiteral("roi.minRoiWidth")) params_.roi.minRoiWidth = i();
    else if (path == QStringLiteral("roi.minRoiHeight")) params_.roi.minRoiHeight = i();
    else if (path == QStringLiteral("roi.maxRoiWidth")) params_.roi.maxRoiWidth = i();
    else if (path == QStringLiteral("roi.maxRoiHeight")) params_.roi.maxRoiHeight = i();
    else if (path == QStringLiteral("response.enabled")) params_.response.enabled = b();
    else if (path == QStringLiteral("response.angleStartDeg")) params_.response.angleStartDeg = d();
    else if (path == QStringLiteral("response.angleEndDeg")) params_.response.angleEndDeg = d();
    else if (path == QStringLiteral("response.coarseAngleStepDeg")) params_.response.coarseAngleStepDeg = i();
    else if (path == QStringLiteral("response.fineAngleStepDeg")) params_.response.fineAngleStepDeg = i();
    else if (path == QStringLiteral("response.fineAngleRangeDeg")) params_.response.fineAngleRangeDeg = i();
    else if (path == QStringLiteral("response.chamferSigma")) params_.response.chamferSigma = d();
    else if (path == QStringLiteral("response.maxDistance")) params_.response.maxDistance = d();
    else if (path == QStringLiteral("response.orientationGamma")) params_.response.orientationGamma = d();
    else if (path == QStringLiteral("response.keepBestResponseMap")) params_.response.keepBestResponseMap = b();
    else if (path == QStringLiteral("response.maxTemplatePointsForResponse")) params_.response.maxTemplatePointsForResponse = i();
    else if (path == QStringLiteral("lm.iterations")) params_.lm.iterations = i();
    else if (path == QStringLiteral("lm.initialLambda")) params_.lm.initialLambda = d();
    else if (path == QStringLiteral("lm.maxDx")) params_.lm.maxDx = d();
    else if (path == QStringLiteral("lm.maxDy")) params_.lm.maxDy = d();
    else if (path == QStringLiteral("lm.maxDthetaDeg")) params_.lm.maxDthetaDeg = d();
    else if (path == QStringLiteral("lm.huberDelta")) params_.lm.huberDelta = d();
    else if (path == QStringLiteral("lm.minInlierRatio")) params_.lm.minInlierRatio = d();
    else if (path == QStringLiteral("lm.maxRmsError")) params_.lm.maxRmsError = d();
    else if (path == QStringLiteral("lm.useRobustLoss")) params_.lm.useRobustLoss = b();
    else if (path == QStringLiteral("lm.useOrientationResidual")) params_.lm.useOrientationResidual = b();
    else if (path == QStringLiteral("maxTemplatePointsForResponse")) params_.response.maxTemplatePointsForResponse = i();
    else if (path == QStringLiteral("maxTemplatePointsForRefine")) params_.lm.maxTemplatePointsForRefine = i();
    else if (path == QStringLiteral("enableDebugData") || path == QStringLiteral("enableDebug")) params_.enableDebug = b();
    else {
        setError(errorMessage, QStringLiteral("unknown parameter path: %1").arg(path));
        return false;
    }

    if (!ok) {
        setError(errorMessage, QStringLiteral("invalid value for parameter: %1").arg(path));
        return false;
    }
    return true;
}

QVariant ShapeMatchParameterController::getByPath(const QString& path, bool* ok) const
{
    *ok = true;
    if (path == QStringLiteral("response.enabled")) return params_.response.enabled;
    if (path == QStringLiteral("response.chamferSigma")) return params_.response.chamferSigma;
    if (path == QStringLiteral("roiEdge.cannyLow")) return params_.roiEdge.cannyLow;
    if (path == QStringLiteral("roiEdge.cannyHigh")) return params_.roiEdge.cannyHigh;
    if (path == QStringLiteral("segmentation.thresholdLow")) return params_.segmentation.thresholdLow;
    if (path == QStringLiteral("segmentation.thresholdHigh")) return params_.segmentation.thresholdHigh;
    if (path == QStringLiteral("lm.maxRmsError")) return params_.lm.maxRmsError;
    if (path == QStringLiteral("lm.minInlierRatio")) return params_.lm.minInlierRatio;
    if (path == QStringLiteral("enableDebugData") || path == QStringLiteral("enableDebug")) return params_.enableDebug;
    *ok = false;
    return {};
}

void ShapeMatchParameterController::updateValidation()
{
    validationIssues_.clear();
    auto add = [this](const QString& path, const QString& text) {
        validationIssues_.push_back(QVariantMap{
            {QStringLiteral("severity"), QStringLiteral("error")},
            {QStringLiteral("path"), path},
            {QStringLiteral("message"), text}
        });
    };

    if (!params_.templateEdge.isValid()) add(QStringLiteral("templateEdge"), QStringLiteral("template edge parameters are invalid"));
    if (!params_.roiEdge.isValid()) add(QStringLiteral("roiEdge"), QStringLiteral("roi edge parameters are invalid"));
    if (!params_.level2Edge.isValid()) add(QStringLiteral("level2Edge"), QStringLiteral("level2 edge parameters are invalid"));
    if (!params_.segmentation.isValid()) add(QStringLiteral("segmentation"), QStringLiteral("segmentation parameters are invalid"));
    if (!params_.candidateFilter.isValid()) add(QStringLiteral("candidateFilter"), QStringLiteral("candidate filter parameters are invalid"));
    if (!params_.roi.isValid()) add(QStringLiteral("roi"), QStringLiteral("roi parameters are invalid"));
    if (!params_.response.isValid()) add(QStringLiteral("response"), QStringLiteral("response parameters are invalid"));
    if (!params_.lm.isValid()) add(QStringLiteral("lm"), QStringLiteral("lm parameters are invalid"));
    valid_ = validationIssues_.isEmpty();
}

void ShapeMatchParameterController::setDirty(bool dirty)
{
    if (dirty_ == dirty) {
        return;
    }
    dirty_ = dirty;
    emit dirtyChanged();
}

ShapeMatchDebugController::ShapeMatchDebugController(QObject* parent)
    : QObject(parent)
    , stageModel_(this)
    , candidateModel_(this)
    , params_(ShapeMatchParams::defaultParams())
{
    qInfo() << "ShapeMatchDebugController constructed" << this << "parent" << parent
            << "stageModel" << &stageModel_ << "candidateModel" << &candidateModel_;
    connect(this, &QObject::destroyed, this, [](QObject* object) {
        qInfo() << "ShapeMatchDebugController destroyed" << object;
    });
}

QObject* ShapeMatchDebugController::stageModel()
{
    qInfo() << "ShapeMatchDebugController stageModel getter" << &stageModel_ << "parent" << stageModel_.parent();
    return &stageModel_;
}

QObject* ShapeMatchDebugController::candidateModel()
{
    qInfo() << "ShapeMatchDebugController candidateModel getter" << &candidateModel_ << "parent" << candidateModel_.parent();
    return &candidateModel_;
}
int ShapeMatchDebugController::selectedStageIndex() const { return selectedStageIndex_; }

void ShapeMatchDebugController::setSelectedStageIndex(int index)
{
    if (index < -1 || index >= static_cast<int>(frames_.size()) || selectedStageIndex_ == index) {
        return;
    }
    selectedStageIndex_ = index;
    emit selectedStageIndexChanged();
    emit currentFrameChanged();
    emit requestDisplayRefresh();
}

int ShapeMatchDebugController::selectedCandidateId() const { return selectedCandidateId_; }

void ShapeMatchDebugController::setSelectedCandidateId(int candidateId)
{
    if (selectedCandidateId_ == candidateId) {
        return;
    }
    selectedCandidateId_ = candidateId;
    rebuildFrames();
    emit selectedCandidateIdChanged();
    emit currentFrameChanged();
    emit requestDisplayRefresh();
}

QString ShapeMatchDebugController::currentImageUrl() const
{
    if (const DebugStageFrame* frame = currentFrame()) {
        qInfo() << "ShapeMatchDebugController currentImageUrl stage" << frame->name
                << "hasImage" << !frame->image.image.isNull()
                << "size" << frame->image.image.width() << frame->image.image.height()
                << "url" << QString();
        return {};
    }
    qInfo() << "ShapeMatchDebugController currentImageUrl no current frame";
    return {};
}

QVariantList ShapeMatchDebugController::currentOverlays() const
{
    if (const DebugStageFrame* frame = currentFrame()) {
        const QVariantList overlays = overlaysToVariantList(frame->overlays);
        qInfo() << "ShapeMatchDebugController currentOverlays count" << overlays.size();
        return overlays;
    }
    qInfo() << "ShapeMatchDebugController currentOverlays count 0";
    return {};
}

QVariantMap ShapeMatchDebugController::summary() const { return sanitizeQmlMap(session_.summary()); }
bool ShapeMatchDebugController::hasSession() const { return hasSession_; }
bool ShapeMatchDebugController::hasFinalResult() const { return session_.hasFinalResult(); }

void ShapeMatchDebugController::clearSession()
{
    session_.clear();
    frames_.clear();
    stageModel_.clear();
    candidateModel_.clear();
    selectedStageIndex_ = -1;
    selectedCandidateId_ = -1;
    hasSession_ = false;
    emit sessionChanged();
    emit selectedStageIndexChanged();
    emit selectedCandidateIdChanged();
    emit currentFrameChanged();
}

void ShapeMatchDebugController::selectStageById(const QString& stageId)
{
    for (int i = 0; i < static_cast<int>(frames_.size()); ++i) {
        if (toString(frames_[static_cast<size_t>(i)].stage) == stageId) {
            setSelectedStageIndex(i);
            return;
        }
    }
}

void ShapeMatchDebugController::selectCandidate(int candidateId)
{
    setSelectedCandidateId(candidateId);
}

QVariantMap ShapeMatchDebugController::currentFrameMetadata() const
{
    if (const DebugStageFrame* frame = currentFrame()) {
        QVariantMap map = frame->metadata;
        map.insert(QStringLiteral("stageId"), toString(frame->stage));
        map.insert(QStringLiteral("name"), frame->name);
        map.insert(QStringLiteral("coordinateSpace"), toString(frame->image.coordinateSpace));
        map.insert(QStringLiteral("candidateId"), frame->image.candidateId);
        return sanitizeQmlMap(map);
    }
    return {};
}

QVariantList ShapeMatchDebugController::currentOverlayList() const
{
    return currentOverlays();
}

bool ShapeMatchDebugController::exportDebugSnapshot(const QUrl& directoryUrl)
{
    if (!directoryUrl.isLocalFile()) {
        emit exportFinished(false, QStringLiteral("debug snapshot directory URL must be local"));
        return false;
    }
    QString error;
    const bool ok = VisionTools::Matching::ShapeMatch::exportDebugSnapshot(session_, params_, directoryUrl.toLocalFile(), &error);
    emit exportFinished(ok, ok ? QStringLiteral("ok") : error);
    return ok;
}

void ShapeMatchDebugController::setTemplateBuildResult(const TemplateBuildResult& result) { session_.setTemplateBuildResult(result); hasSession_ = true; rebuildFrames(); }
void ShapeMatchDebugController::setPreprocessResult(const ImagePreprocessResult& result) { session_.setPreprocessResult(result); hasSession_ = true; rebuildFrames(); }
void ShapeMatchDebugController::setCandidateGenerationResult(const CandidateGenerationResult& result) { session_.setCandidateGenerationResult(result); hasSession_ = true; rebuildFrames(); }
void ShapeMatchDebugController::setCandidateFilterResult(const CandidateFilterResult& result) { session_.setCandidateFilterResult(result); hasSession_ = true; rebuildFrames(); }
void ShapeMatchDebugController::setRoiEdgeExtractionResult(const RoiEdgeExtractionResult& result) { session_.setRoiEdgeExtractionResult(result); hasSession_ = true; rebuildFrames(); }
void ShapeMatchDebugController::setResponseSearchResult(const ResponseSearchResult& result) { session_.setResponseSearchResult(result); hasSession_ = true; rebuildFrames(); }
void ShapeMatchDebugController::setPoseRefineResult(const PoseRefineResult& result) { session_.setPoseRefineResult(result); hasSession_ = true; rebuildFrames(); }
void ShapeMatchDebugController::setFinalSelectionResult(const FinalSelectionResult& result) { session_.setFinalSelectionResult(result); hasSession_ = true; rebuildFrames(); }
void ShapeMatchDebugController::setParams(const ShapeMatchParams& params) { params_ = params; }

void ShapeMatchDebugController::rebuildFrames()
{
    frames_ = session_.buildStageFrames(selectedCandidateId_);
    stageModel_.setFrames(frames_);
    if (selectedStageIndex_ < 0 && !frames_.empty()) {
        selectedStageIndex_ = 0;
        emit selectedStageIndexChanged();
    }
    if (selectedStageIndex_ >= static_cast<int>(frames_.size())) {
        selectedStageIndex_ = frames_.empty() ? -1 : 0;
        emit selectedStageIndexChanged();
    }

    candidateModel_.setCandidates(
        session_.acceptedCandidatesForUi(),
        session_.rejectedCandidatesForUi(),
        session_.suppressedCandidatesForUi());
    emit sessionChanged();
    emit currentFrameChanged();
}

const DebugStageFrame* ShapeMatchDebugController::currentFrame() const
{
    if (selectedStageIndex_ < 0 || selectedStageIndex_ >= static_cast<int>(frames_.size())) {
        return nullptr;
    }
    return &frames_[static_cast<size_t>(selectedStageIndex_)];
}

QVariantList overlaysToVariantList(const std::vector<DebugOverlayPrimitive>& overlays)
{
    QVariantList list;
    list.reserve(static_cast<int>(overlays.size()));
    for (const DebugOverlayPrimitive& overlay : overlays) {
        QVariantMap map;
        map.insert(QStringLiteral("id"), overlay.id);
        map.insert(QStringLiteral("name"), overlay.name);
        map.insert(QStringLiteral("type"), toString(overlay.type));
        map.insert(QStringLiteral("coordinateSpace"), toString(overlay.coordinateSpace));
        map.insert(QStringLiteral("candidateId"), overlay.candidateId);
        map.insert(QStringLiteral("points"), pointsToVariant(overlay.points));
        map.insert(QStringLiteral("rect"), rectMap(overlay.rect));
        map.insert(QStringLiteral("text"), overlay.text);
        map.insert(QStringLiteral("color"), overlay.color.name(QColor::HexArgb));
        map.insert(QStringLiteral("thickness"), overlay.thickness);
        map.insert(QStringLiteral("pointSize"), overlay.pointSize);
        map.insert(QStringLiteral("visible"), overlay.visible);
        map.insert(QStringLiteral("metadata"), sanitizeQmlMap(overlay.metadata));
        list.push_back(map);
    }
    qInfo() << "ShapeMatchDebugUi overlaysToVariantList count" << list.size();
    return list;
}

bool exportDebugSnapshot(
    const ShapeMatchDebugSession& session,
    const ShapeMatchParams& params,
    const QString& directoryPath,
    QString* errorMessage)
{
    QDir dir(directoryPath);
    if (!dir.exists() && !dir.mkpath(QStringLiteral("."))) {
        setError(errorMessage, QStringLiteral("cannot create debug snapshot directory"));
        return false;
    }
    if (!dir.exists(QStringLiteral("images")) && !dir.mkpath(QStringLiteral("images"))) {
        setError(errorMessage, QStringLiteral("cannot create debug image directory"));
        return false;
    }
    if (!dir.exists(QStringLiteral("overlays")) && !dir.mkpath(QStringLiteral("overlays"))) {
        setError(errorMessage, QStringLiteral("cannot create debug overlay directory"));
        return false;
    }

    const std::vector<DebugStageFrame> frames = session.buildStageFrames();
    QJsonArray stages;
    int index = 0;
    for (const DebugStageFrame& frame : frames) {
        const QString baseName = QStringLiteral("%1_%2").arg(index + 1, 3, 10, QLatin1Char('0')).arg(toString(frame.stage));
        const QString imagePath = QStringLiteral("images/%1.png").arg(baseName);
        if (!frame.image.image.isNull() && !frame.image.image.save(dir.filePath(imagePath))) {
            setError(errorMessage, QStringLiteral("cannot save debug image: %1").arg(imagePath));
            return false;
        }

        const QVariantList overlayList = overlaysToVariantList(frame.overlays);
        const QString overlayPath = QStringLiteral("overlays/%1.json").arg(baseName);
        if (!writeJsonFile(dir.filePath(overlayPath), QJsonObject::fromVariantMap({{QStringLiteral("overlays"), overlayList}}), errorMessage)) {
            return false;
        }

        stages.push_back(QJsonObject{
            {QStringLiteral("stageId"), toString(frame.stage)},
            {QStringLiteral("name"), frame.name},
            {QStringLiteral("coordinateSpace"), toString(frame.image.coordinateSpace)},
            {QStringLiteral("candidateId"), frame.image.candidateId},
            {QStringLiteral("image"), imagePath},
            {QStringLiteral("overlays"), overlayPath}
        });
        ++index;
    }

    const QVariantMap summaryMap = session.summary();
    QJsonObject summary = QJsonObject::fromVariantMap(summaryMap);
    summary.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    summary.insert(QStringLiteral("version"), 1);
    summary.insert(QStringLiteral("stageCount"), static_cast<int>(frames.size()));

    if (!writeJsonFile(dir.filePath(QStringLiteral("summary.json")), summary, errorMessage)) {
        return false;
    }
    if (!writeJsonFile(dir.filePath(QStringLiteral("params.json")), wrappedParamsJson(params), errorMessage)) {
        return false;
    }
    if (!writeJsonFile(dir.filePath(QStringLiteral("stages.json")), QJsonObject{{QStringLiteral("stages"), stages}}, errorMessage)) {
        return false;
    }
    if (!writeJsonFile(dir.filePath(QStringLiteral("candidates.json")),
                       QJsonObject{{QStringLiteral("candidates"), candidatesToJson(session.allCandidatesForUi())}},
                       errorMessage)) {
        return false;
    }
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

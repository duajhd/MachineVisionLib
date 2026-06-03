#include "VisionTools/Matching/ShapeMatchTypes.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QJsonArray>
#include <QVariantList>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace VisionTools::Matching::ShapeMatch {
namespace {

bool finite(double value)
{
    return std::isfinite(value);
}

double jsonDouble(const QJsonObject& object, const QString& key, double fallback)
{
    const QJsonValue value = object.value(key);
    return value.isDouble() && finite(value.toDouble()) ? value.toDouble() : fallback;
}

int jsonInt(const QJsonObject& object, const QString& key, int fallback)
{
    const QJsonValue value = object.value(key);
    return value.isDouble() ? value.toInt(fallback) : fallback;
}

bool finitePoint(const cv::Point2f& point)
{
    return std::isfinite(point.x) && std::isfinite(point.y);
}

double visualAngleDegFromVector(const cv::Point2f& v)
{
    return normalizeAngle180Deg(Geometry::radToDeg(std::atan2(-static_cast<double>(v.y), static_cast<double>(v.x))));
}

} // namespace

QJsonObject pointToJson(const cv::Point2f& point)
{
    return {{QStringLiteral("x"), point.x}, {QStringLiteral("y"), point.y}};
}

cv::Point2f pointFromJson(const QJsonObject& object, const cv::Point2f& fallback)
{
    return {
        static_cast<float>(jsonDouble(object, QStringLiteral("x"), fallback.x)),
        static_cast<float>(jsonDouble(object, QStringLiteral("y"), fallback.y))
    };
}

QJsonObject sizeToJson(const cv::Size& size)
{
    return {{QStringLiteral("width"), size.width}, {QStringLiteral("height"), size.height}};
}

cv::Size sizeFromJson(const QJsonObject& object, const cv::Size& fallback)
{
    return {
        jsonInt(object, QStringLiteral("width"), fallback.width),
        jsonInt(object, QStringLiteral("height"), fallback.height)
    };
}

QJsonObject rectToJson(const cv::Rect& rect)
{
    return {
        {QStringLiteral("x"), rect.x},
        {QStringLiteral("y"), rect.y},
        {QStringLiteral("width"), rect.width},
        {QStringLiteral("height"), rect.height}
    };
}

cv::Rect rectFromJson(const QJsonObject& object, const cv::Rect& fallback)
{
    return {
        jsonInt(object, QStringLiteral("x"), fallback.x),
        jsonInt(object, QStringLiteral("y"), fallback.y),
        jsonInt(object, QStringLiteral("width"), fallback.width),
        jsonInt(object, QStringLiteral("height"), fallback.height)
    };
}

bool Pose2D::isFinite() const
{
    return finite(x) && finite(y) && finite(angleDeg) && finite(score);
}

void Pose2D::normalizeAngle()
{
    angleDeg = normalizeAngleDeg(angleDeg);
}

double Pose2D::normalizeAngleDeg(double angle)
{
    return Geometry::normalizeAngleDeg(angle);
}

QJsonObject Pose2D::toJson() const
{
    return {
        {QStringLiteral("x"), x},
        {QStringLiteral("y"), y},
        {QStringLiteral("angleDeg"), angleDeg},
        {QStringLiteral("score"), score},
        {QStringLiteral("valid"), valid}
    };
}

Pose2D Pose2D::fromJson(const QJsonObject& object)
{
    Pose2D pose;
    pose.x = jsonDouble(object, QStringLiteral("x"), pose.x);
    pose.y = jsonDouble(object, QStringLiteral("y"), pose.y);
    pose.angleDeg = jsonDouble(object, QStringLiteral("angleDeg"), pose.angleDeg);
    pose.score = jsonDouble(object, QStringLiteral("score"), pose.score);
    pose.valid = object.value(QStringLiteral("valid")).toBool(pose.valid);
    pose.normalizeAngle();
    return pose;
}

QVariantMap Pose2D::toVariantMap() const
{
    return toJson().toVariantMap();
}

bool Scale2D::isValid() const
{
    return finite(sx) && finite(sy) && sx > 0.0 && sy > 0.0;
}

double Scale2D::areaScale() const
{
    return isValid() ? sx * sy : 0.0;
}

PyramidInfo PyramidInfo::fromSizes(cv::Size level0, cv::Size level1, cv::Size level2)
{
    PyramidInfo info;
    info.level0Size = level0;
    info.level1Size = level1;
    info.level2Size = level2;
    if (level0.width > 0 && level0.height > 0 && level1.width > 0 && level1.height > 0) {
        info.level1ToLevel0 = {static_cast<double>(level0.width) / level1.width,
                               static_cast<double>(level0.height) / level1.height};
        info.level0ToLevel1 = {static_cast<double>(level1.width) / level0.width,
                               static_cast<double>(level1.height) / level0.height};
    }
    if (level0.width > 0 && level0.height > 0 && level2.width > 0 && level2.height > 0) {
        info.level2ToLevel0 = {static_cast<double>(level0.width) / level2.width,
                               static_cast<double>(level0.height) / level2.height};
        info.level0ToLevel2 = {static_cast<double>(level2.width) / level0.width,
                               static_cast<double>(level2.height) / level0.height};
    }
    return info;
}

bool PyramidInfo::isValid() const
{
    return level0Size.width > 0 && level0Size.height > 0
        && level1Size.width > 0 && level1Size.height > 0
        && level2Size.width > 0 && level2Size.height > 0
        && level2ToLevel0.isValid()
        && level0ToLevel2.isValid()
        && level1ToLevel0.isValid()
        && level0ToLevel1.isValid();
}

bool Rectangle2f::isValid() const
{
    return valid
        && finitePoint(center)
        && std::isfinite(angleDeg)
        && std::isfinite(length1)
        && std::isfinite(length2)
        && length1 > 0.0f
        && length2 >= 0.0f
        && length1 >= length2;
}

QJsonObject Rectangle2f::toJson() const
{
    return {
        {QStringLiteral("center"), pointToJson(center)},
        {QStringLiteral("angleDeg"), angleDeg},
        {QStringLiteral("length1"), length1},
        {QStringLiteral("length2"), length2},
        {QStringLiteral("valid"), valid}
    };
}

Rectangle2f Rectangle2f::fromJson(const QJsonObject& object)
{
    Rectangle2f rect;
    rect.center = pointFromJson(object.value(QStringLiteral("center")).toObject(), rect.center);
    rect.angleDeg = static_cast<float>(jsonDouble(object, QStringLiteral("angleDeg"), rect.angleDeg));
    rect.length1 = static_cast<float>(jsonDouble(object, QStringLiteral("length1"), rect.length1));
    rect.length2 = static_cast<float>(jsonDouble(object, QStringLiteral("length2"), rect.length2));
    rect.valid = object.value(QStringLiteral("valid")).toBool(rect.valid);
    if (rect.length2 > rect.length1) {
        std::swap(rect.length1, rect.length2);
        rect.angleDeg = static_cast<float>(Geometry::normalizeAngleDeg(rect.angleDeg + 90.0));
    }
    rect.angleDeg = static_cast<float>(normalizeAngle180Deg(rect.angleDeg));
    rect.valid = rect.isValid();
    return rect;
}

QVariantMap Rectangle2f::toVariantMap() const
{
    return toJson().toVariantMap();
}

bool ShapePoint::isValid() const
{
    return finitePoint(p) && finitePoint(n) && finitePoint(t)
        && Geometry::norm(n) > 1.0e-6
        && Geometry::norm(t) > 1.0e-6
        && std::isfinite(gradMag)
        && std::isfinite(contrast)
        && std::isfinite(curvature)
        && std::isfinite(cornerness)
        && std::isfinite(arcLength)
        && std::isfinite(reliability)
        && std::isfinite(informationScore)
        && std::isfinite(weight);
}

void ShapePoint::normalizeDirections()
{
    const bool nValid = finitePoint(n) && Geometry::norm(n) > 1.0e-6;
    const bool tValid = finitePoint(t) && Geometry::norm(t) > 1.0e-6;
    if (nValid) {
        n = Geometry::normalized(n);
    }
    if (tValid) {
        t = Geometry::normalized(t);
    }
    if (!tValid && nValid) {
        t = normalToTangent(n);
    } else if (!nValid && tValid) {
        n = Geometry::perpendicularCW(t);
        n = Geometry::normalized(n);
    }
}

cv::Point2f ShapePoint::normalToTangent(const cv::Point2f& normal)
{
    return {-normal.y, normal.x};
}

void ContourDescriptor::clear()
{
    *this = ContourDescriptor();
}

QJsonObject ContourDescriptor::toJson() const
{
    return {
        {QStringLiteral("width"), width},
        {QStringLiteral("height"), height},
        {QStringLiteral("bitCount"), bitCount},
        {QStringLiteral("dilatedBitCount"), dilatedBitCount},
        {QStringLiteral("valid"), valid}
    };
}

void TemplateContourModel::clear()
{
    *this = TemplateContourModel();
}

QJsonObject TemplateContourModel::toJson() const
{
    return {
        {QStringLiteral("contourCount"), static_cast<int>(contoursImage0.size())},
        {QStringLiteral("pointCount"), static_cast<int>(allPointsImage0.size())},
        {QStringLiteral("rectangle2"), rectangle2.toJson()},
        {QStringLiteral("descriptor"), descriptor.toJson()},
        {QStringLiteral("totalArcLength"), totalArcLength},
        {QStringLiteral("valid"), valid}
    };
}

QJsonObject RTableEntry::toJson() const
{
    return {
        {QStringLiteral("id"), id},
        {QStringLiteral("q0"), pointToJson(q0)},
        {QStringLiteral("r0"), pointToJson(r0)},
        {QStringLiteral("normal"), pointToJson(normal)},
        {QStringLiteral("tangent"), pointToJson(tangent)},
        {QStringLiteral("orientationDeg"), orientationDeg},
        {QStringLiteral("weight"), weight},
        {QStringLiteral("curvature"), curvature},
        {QStringLiteral("cornerness"), cornerness},
        {QStringLiteral("contourId"), contourId},
        {QStringLiteral("contourIndex"), contourIndex},
        {QStringLiteral("valid"), valid}
    };
}

void RTableModel::clear()
{
    *this = RTableModel();
}

QJsonObject RTableModel::toJson() const
{
    QJsonArray binOccupancy;
    for (const std::vector<int>& bin : bins) {
        binOccupancy.push_back(static_cast<int>(bin.size()));
    }
    return {
        {QStringLiteral("entryCount"), static_cast<int>(entries.size())},
        {QStringLiteral("binCount"), binCount},
        {QStringLiteral("orientationBinSizeDeg"), orientationBinSizeDeg},
        {QStringLiteral("totalWeight"), totalWeight},
        {QStringLiteral("undirectedOrientation"), undirectedOrientation},
        {QStringLiteral("binOccupancy"), binOccupancy},
        {QStringLiteral("valid"), valid}
    };
}

void ChamferTemplateCache::clear()
{
    *this = ChamferTemplateCache();
}

QJsonObject ChamferTemplateCache::toJson() const
{
    QJsonArray angleArray;
    for (const RotatedTemplateLut& rotation : rotations) {
        QJsonObject item;
        item.insert(QStringLiteral("angleDeg"), rotation.angleDeg);
        item.insert(QStringLiteral("pointCount"), static_cast<int>(rotation.points.size()));
        item.insert(QStringLiteral("totalWeight"), rotation.totalWeight);
        item.insert(QStringLiteral("valid"), rotation.valid);
        angleArray.push_back(item);
    }
    return {
        {QStringLiteral("angleStepDeg"), angleStepDeg},
        {QStringLiteral("rotationCount"), static_cast<int>(rotations.size())},
        {QStringLiteral("rotations"), angleArray},
        {QStringLiteral("valid"), valid}
    };
}

void TemplateVoteModel::clear()
{
    *this = TemplateVoteModel();
}

QJsonObject TemplateVoteModel::toJson() const
{
    return {
        {QStringLiteral("featureCount"), static_cast<int>(features.size())},
        {QStringLiteral("orientationBinCount"), orientationBinCount},
        {QStringLiteral("orientationBinSizeDeg"), orientationBinSizeDeg},
        {QStringLiteral("totalWeight"), totalWeight},
        {QStringLiteral("templateRect2"), templateRect2.toJson()},
        {QStringLiteral("valid"), valid}
    };
}

void LineModTemplateCache::clear()
{
    *this = LineModTemplateCache();
}

QJsonObject LineModTemplateCache::toJson() const
{
    QJsonArray angleArray;
    for (const LineModTemplateLut& rotation : rotations) {
        QJsonObject item;
        item.insert(QStringLiteral("angleDeg"), rotation.angleDeg);
        item.insert(QStringLiteral("featureCount"), static_cast<int>(rotation.features.size()));
        item.insert(QStringLiteral("totalWeight"), rotation.totalWeight);
        item.insert(QStringLiteral("valid"), rotation.valid);
        angleArray.push_back(item);
    }
    return {
        {QStringLiteral("angleStepDeg"), angleStepDeg},
        {QStringLiteral("orientationBinCount"), orientationBinCount},
        {QStringLiteral("rotationCount"), static_cast<int>(rotations.size())},
        {QStringLiteral("rotations"), angleArray},
        {QStringLiteral("valid"), valid}
    };
}

void SoftLineMod360TemplateCache::clear()
{
    *this = SoftLineMod360TemplateCache();
}

QJsonObject SoftLineMod360TemplateCache::toJson() const
{
    QJsonArray angleArray;
    for (const SoftLineModAngleTemplate0& angle : angles) {
        QJsonObject item;
        item.insert(QStringLiteral("angleDeg"), angle.angleDeg);
        item.insert(QStringLiteral("featureCount"), static_cast<int>(angle.features.size()));
        item.insert(QStringLiteral("totalWeight"), angle.totalWeight);
        item.insert(QStringLiteral("valid"), angle.valid);
        angleArray.push_back(item);
    }
    return {
        {QStringLiteral("angleCount"), angleCount},
        {QStringLiteral("angleStepDeg"), angleStepDeg},
        {QStringLiteral("templateCount"), static_cast<int>(angles.size())},
        {QStringLiteral("angles"), angleArray},
        {QStringLiteral("valid"), valid}
    };
}

void LayeredRTableTemplateCache::clear()
{
    *this = LayeredRTableTemplateCache();
}

QJsonObject LayeredRTableTemplateCache::toJson() const
{
    QJsonArray layerArray;
    for (const RTableAngleLayer& layer : layers) {
        QJsonArray binOccupancy;
        for (const RTableBinLayer& bin : layer.bins) {
            binOccupancy.push_back(static_cast<int>(bin.offsets.size()));
        }
        QJsonObject item;
        item.insert(QStringLiteral("angleDeg"), layer.angleDeg);
        item.insert(QStringLiteral("binOccupancy"), binOccupancy);
        item.insert(QStringLiteral("totalWeight"), layer.totalWeight);
        item.insert(QStringLiteral("offsetBBox"), rectToJson(layer.offsetBBox));
        item.insert(QStringLiteral("valid"), layer.valid);
        layerArray.push_back(item);
    }
    return {
        {QStringLiteral("angleStepDeg"), angleStepDeg},
        {QStringLiteral("angleLayerCount"), angleLayerCount},
        {QStringLiteral("orientationBinCount"), orientationBinCount},
        {QStringLiteral("layers"), layerArray},
        {QStringLiteral("valid"), valid}
    };
}

QJsonObject ShapePoint::toJson() const
{
    return {
        {QStringLiteral("p"), pointToJson(p)},
        {QStringLiteral("n"), pointToJson(n)},
        {QStringLiteral("t"), pointToJson(t)},
        {QStringLiteral("gradMag"), gradMag},
        {QStringLiteral("contrast"), contrast},
        {QStringLiteral("polarity"), polarity},
        {QStringLiteral("curvature"), curvature},
        {QStringLiteral("cornerness"), cornerness},
        {QStringLiteral("curvatureSign"), curvatureSign},
        {QStringLiteral("contourId"), contourId},
        {QStringLiteral("contourIndex"), contourIndex},
        {QStringLiteral("arcLength"), arcLength},
        {QStringLiteral("reliability"), reliability},
        {QStringLiteral("informationScore"), informationScore},
        {QStringLiteral("weight"), weight}
    };
}

ShapePoint ShapePoint::fromJson(const QJsonObject& object)
{
    ShapePoint point;
    point.p = pointFromJson(object.value(QStringLiteral("p")).toObject(), point.p);
    point.n = pointFromJson(object.value(QStringLiteral("n")).toObject(), point.n);
    point.t = pointFromJson(object.value(QStringLiteral("t")).toObject(), point.t);
    point.gradMag = static_cast<float>(jsonDouble(object, QStringLiteral("gradMag"), point.gradMag));
    point.contrast = static_cast<float>(jsonDouble(object, QStringLiteral("contrast"), point.contrast));
    point.polarity = std::clamp(jsonInt(object, QStringLiteral("polarity"), point.polarity), -1, 1);
    point.curvature = static_cast<float>(jsonDouble(object, QStringLiteral("curvature"), point.curvature));
    point.cornerness = static_cast<float>(jsonDouble(object, QStringLiteral("cornerness"), point.cornerness));
    point.curvatureSign = std::clamp(jsonInt(object, QStringLiteral("curvatureSign"), point.curvatureSign), -1, 1);
    point.contourId = jsonInt(object, QStringLiteral("contourId"), point.contourId);
    point.contourIndex = jsonInt(object, QStringLiteral("contourIndex"), point.contourIndex);
    point.arcLength = static_cast<float>(jsonDouble(object, QStringLiteral("arcLength"), point.arcLength));
    point.reliability = static_cast<float>(std::clamp(jsonDouble(object, QStringLiteral("reliability"), point.reliability), 0.0, 1.0));
    point.informationScore = static_cast<float>(std::clamp(jsonDouble(object, QStringLiteral("informationScore"), point.informationScore), 0.0, 1.0));
    point.weight = static_cast<float>(std::max(0.0, jsonDouble(object, QStringLiteral("weight"), point.weight)));
    point.normalizeDirections();
    return point;
}

void TemplateModel::clear()
{
    *this = TemplateModel();
}

bool TemplateModel::isValid() const
{
    return valid && imageSize.width > 0 && imageSize.height > 0 && bbox0.width > 0 && bbox0.height > 0 && !points.empty();
}

int TemplateModel::pointCount() const
{
    return static_cast<int>(std::min<size_t>(points.size(), static_cast<size_t>(std::numeric_limits<int>::max())));
}

void TemplateModel::updateGeometryFromBBoxAndForegroundArea()
{
    bboxArea0 = bbox0.width > 0 && bbox0.height > 0
        ? static_cast<double>(bbox0.width) * static_cast<double>(bbox0.height)
        : 0.0;
    aspectRatio = bbox0.height > 0 ? static_cast<double>(bbox0.width) / static_cast<double>(bbox0.height) : 0.0;
    fillRatio = bboxArea0 > 0.0 ? foregroundArea0 / bboxArea0 : 0.0;
}

QJsonObject TemplateModel::toJson() const
{
    QJsonArray pointArray;
    for (const ShapePoint& point : points) {
        pointArray.push_back(point.toJson());
    }
    QJsonArray contourArray;
    for (const std::vector<int>& contour : contours) {
        QJsonArray indices;
        for (int index : contour) {
            indices.push_back(index);
        }
        contourArray.push_back(indices);
    }
    return {
        {QStringLiteral("name"), name},
        {QStringLiteral("version"), version},
        {QStringLiteral("imageSize"), sizeToJson(imageSize)},
        {QStringLiteral("bbox0"), rectToJson(bbox0)},
        {QStringLiteral("center0"), pointToJson(center0)},
        {QStringLiteral("bboxArea0"), bboxArea0},
        {QStringLiteral("foregroundArea0"), foregroundArea0},
        {QStringLiteral("aspectRatio"), aspectRatio},
        {QStringLiteral("fillRatio"), fillRatio},
        {QStringLiteral("rectangle2"), rectangle2.toJson()},
        {QStringLiteral("contourModel"), contourModel.toJson()},
        {QStringLiteral("rTable"), rTable.toJson()},
        {QStringLiteral("voteModel"), voteModel.toJson()},
        {QStringLiteral("chamferCache"), chamferCache.toJson()},
        {QStringLiteral("lineModCache"), lineModCache.toJson()},
        {QStringLiteral("softLineMod360Cache"), softLineMod360Cache.toJson()},
        {QStringLiteral("layeredRTable"), layeredRTable.toJson()},
        {QStringLiteral("points"), pointArray},
        {QStringLiteral("contours"), contourArray},
        {QStringLiteral("orientationHist"), QJsonArray::fromVariantList([&]() {
             QVariantList values;
             values.reserve(static_cast<int>(orientationHist.size()));
             for (float value : orientationHist) {
                 values.push_back(value);
             }
             return values;
         }())},
        {QStringLiteral("curvatureHist"), QJsonArray::fromVariantList([&]() {
             QVariantList values;
             values.reserve(static_cast<int>(curvatureHist.size()));
             for (float value : curvatureHist) {
                 values.push_back(value);
             }
             return values;
         }())},
        {QStringLiteral("valid"), valid}
    };
}

TemplateModel TemplateModel::fromJson(const QJsonObject& object)
{
    TemplateModel model;
    model.name = object.value(QStringLiteral("name")).toString(model.name);
    model.version = object.value(QStringLiteral("version")).toString(model.version);
    model.imageSize = sizeFromJson(object.value(QStringLiteral("imageSize")).toObject(), model.imageSize);
    model.bbox0 = rectFromJson(object.value(QStringLiteral("bbox0")).toObject(), model.bbox0);
    model.center0 = pointFromJson(object.value(QStringLiteral("center0")).toObject(), model.center0);
    model.bboxArea0 = jsonDouble(object, QStringLiteral("bboxArea0"), model.bboxArea0);
    model.foregroundArea0 = std::max(0.0, jsonDouble(object, QStringLiteral("foregroundArea0"), model.foregroundArea0));
    model.aspectRatio = jsonDouble(object, QStringLiteral("aspectRatio"), model.aspectRatio);
    model.fillRatio = jsonDouble(object, QStringLiteral("fillRatio"), model.fillRatio);
    model.rectangle2 = Rectangle2f::fromJson(object.value(QStringLiteral("rectangle2")).toObject());
    const QJsonArray pointArray = object.value(QStringLiteral("points")).toArray();
    model.points.reserve(static_cast<size_t>(pointArray.size()));
    for (const QJsonValue& value : pointArray) {
        model.points.push_back(ShapePoint::fromJson(value.toObject()));
    }
    const QJsonArray contourArray = object.value(QStringLiteral("contours")).toArray();
    model.contours.reserve(static_cast<size_t>(contourArray.size()));
    for (const QJsonValue& contourValue : contourArray) {
        std::vector<int> contour;
        const QJsonArray indices = contourValue.toArray();
        contour.reserve(static_cast<size_t>(indices.size()));
        for (const QJsonValue& indexValue : indices) {
            contour.push_back(indexValue.toInt(-1));
        }
        model.contours.push_back(std::move(contour));
    }
    const QJsonArray orientationArray = object.value(QStringLiteral("orientationHist")).toArray();
    model.orientationHist.reserve(static_cast<size_t>(orientationArray.size()));
    for (const QJsonValue& value : orientationArray) {
        model.orientationHist.push_back(static_cast<float>(value.toDouble(0.0)));
    }
    const QJsonArray curvatureArray = object.value(QStringLiteral("curvatureHist")).toArray();
    model.curvatureHist.reserve(static_cast<size_t>(curvatureArray.size()));
    for (const QJsonValue& value : curvatureArray) {
        model.curvatureHist.push_back(static_cast<float>(value.toDouble(0.0)));
    }
    model.valid = object.value(QStringLiteral("valid")).toBool(model.valid);
    if (model.bboxArea0 <= 0.0 || model.aspectRatio <= 0.0) {
        model.updateGeometryFromBBoxAndForegroundArea();
    }
    if (!model.rectangle2.isValid()) {
        model.rectangle2 = makeRectangle2FromAxisAlignedRect(model.bbox0);
    }
    return model;
}

bool Candidate::isValid() const
{
    return id >= 0 && rect0.width > 0 && rect0.height > 0 && roi0.width > 0 && roi0.height > 0;
}

QJsonObject Candidate::toJson() const
{
    return {
        {QStringLiteral("id"), id},
        {QStringLiteral("labelId"), labelId},
        {QStringLiteral("sourceCandidateId"), sourceCandidateId},
        {QStringLiteral("contourId"), contourId},
        {QStringLiteral("rectL2"), rectToJson(rectL2)},
        {QStringLiteral("centerL2"), pointToJson(centerL2)},
        {QStringLiteral("rect0"), rectToJson(rect0)},
        {QStringLiteral("center0"), pointToJson(center0)},
        {QStringLiteral("rectangle2L2"), rectangle2L2.toJson()},
        {QStringLiteral("rectangle2_0"), rectangle2_0.toJson()},
        {QStringLiteral("roi0"), rectToJson(roi0)},
        {QStringLiteral("area0"), area0},
        {QStringLiteral("bboxArea0"), bboxArea0},
        {QStringLiteral("aspectRatio"), aspectRatio},
        {QStringLiteral("fillRatio"), fillRatio},
        {QStringLiteral("coarseScore"), coarseScore},
        {QStringLiteral("responseScore"), responseScore},
        {QStringLiteral("refineScore"), refineScore},
        {QStringLiteral("finalScore"), finalScore},
        {QStringLiteral("rmsError"), rmsError},
        {QStringLiteral("inlierRatio"), inlierRatio},
        {QStringLiteral("orientationConsistency"), orientationConsistency},
        {QStringLiteral("polarityConsistency"), polarityConsistency},
        {QStringLiteral("contourCoverage"), contourCoverage},
        {QStringLiteral("contourGroupId"), contourGroupId},
        {QStringLiteral("initPose0"), initPose0.toJson()},
        {QStringLiteral("rtVotePose0"), rtVotePose0.toJson()},
        {QStringLiteral("hasRtVotePose"), hasRtVotePose},
        {QStringLiteral("rtVoteScore"), rtVoteScore},
        {QStringLiteral("rtTemplateSupportRatio"), rtTemplateSupportRatio},
        {QStringLiteral("rtNormalScore"), rtNormalScore},
        {QStringLiteral("rtMirrorScore"), rtMirrorScore},
        {QStringLiteral("rtMirrorSeparation"), rtMirrorSeparation},
        {QStringLiteral("mirrorRejected"), mirrorRejected},
        {QStringLiteral("hasSequenceMatch"), hasSequenceMatch},
        {QStringLiteral("sequenceNormalScore"), sequenceNormalScore},
        {QStringLiteral("sequenceMirrorScore"), sequenceMirrorScore},
        {QStringLiteral("sequenceMirrorSeparation"), sequenceMirrorSeparation},
        {QStringLiteral("sequenceTemplateCoverage"), sequenceTemplateCoverage},
        {QStringLiteral("sequenceObservedCoverage"), sequenceObservedCoverage},
        {QStringLiteral("sequenceMirrorRejected"), sequenceMirrorRejected},
        {QStringLiteral("chamferL2PoseL2"), chamferL2PoseL2.toJson()},
        {QStringLiteral("chamferL2Pose0"), chamferL2Pose0.toJson()},
        {QStringLiteral("chamferL2Score"), chamferL2Score},
        {QStringLiteral("chamferL2MeanDistance"), chamferL2MeanDistance},
        {QStringLiteral("chamferL2AngleIndex"), chamferL2AngleIndex},
        {QStringLiteral("hasChamferL2Pose"), hasChamferL2Pose},
        {QStringLiteral("lineModPoseL2"), lineModPoseL2.toJson()},
        {QStringLiteral("lineModPose0"), lineModPose0.toJson()},
        {QStringLiteral("lineModScore"), lineModScore},
        {QStringLiteral("lineModNormalScore"), lineModNormalScore},
        {QStringLiteral("lineModMirrorScore"), lineModMirrorScore},
        {QStringLiteral("lineModMirrorSeparation"), lineModMirrorSeparation},
        {QStringLiteral("lineModAngleIndex"), lineModAngleIndex},
        {QStringLiteral("hasLineModPose"), hasLineModPose},
        {QStringLiteral("lineModMirrorRejected"), lineModMirrorRejected},
        {QStringLiteral("softLineModPoseL2"), softLineModPoseL2.toJson()},
        {QStringLiteral("softLineModPose0"), softLineModPose0.toJson()},
        {QStringLiteral("softLineModScore"), softLineModScore},
        {QStringLiteral("softLineModNormalScore"), softLineModNormalScore},
        {QStringLiteral("softLineModMirrorScore"), softLineModMirrorScore},
        {QStringLiteral("softLineModMirrorSeparation"), softLineModMirrorSeparation},
        {QStringLiteral("softLineModNormalToMirrorRatio"), softLineModNormalToMirrorRatio},
        {QStringLiteral("softLineModAngleIndex"), softLineModAngleIndex},
        {QStringLiteral("hasSoftLineModPose"), hasSoftLineModPose},
        {QStringLiteral("softLineModMirrorRejected"), softLineModMirrorRejected},
        {QStringLiteral("contourVotePose0"), contourVotePose0.toJson()},
        {QStringLiteral("hasContourVotePose"), hasContourVotePose},
        {QStringLiteral("contourVoteScore"), contourVoteScore},
        {QStringLiteral("contourVoteSupportRatio"), contourVoteSupportRatio},
        {QStringLiteral("contourVoteDistanceScore"), contourVoteDistanceScore},
        {QStringLiteral("contourVoteNormalScore"), contourVoteNormalScore},
        {QStringLiteral("contourVoteMirrorScore"), contourVoteMirrorScore},
        {QStringLiteral("rtableVotePose0"), rtableVotePose0.toJson()},
        {QStringLiteral("hasRTableVotePose"), hasRTableVotePose},
        {QStringLiteral("rtableVoteScore"), rtableVoteScore},
        {QStringLiteral("rtableVoteSupportRatio"), rtableVoteSupportRatio},
        {QStringLiteral("refinedPose0"), refinedPose0.toJson()},
        {QStringLiteral("edgeIntersectionPose0"), edgeIntersectionPose0.toJson()},
        {QStringLiteral("edgeIntersectionCenterL2"), pointToJson(edgeIntersectionCenterL2)},
        {QStringLiteral("edgeIntersectionAngleDeg"), edgeIntersectionAngleDeg},
        {QStringLiteral("edgeIntersectionRatio"), edgeIntersectionRatio},
        {QStringLiteral("edgeIntersectionOverlapWeight"), edgeIntersectionOverlapWeight},
        {QStringLiteral("edgeIntersectionOverlapPointCount"), edgeIntersectionOverlapPointCount},
        {QStringLiteral("hasEdgeIntersectionPose"), hasEdgeIntersectionPose},
        {QStringLiteral("needsIntersectionPose"), needsIntersectionPose},
        {QStringLiteral("rejectReason"), rejectReason},
        {QStringLiteral("rejected"), rejected}
    };
}

QVariantMap Candidate::toVariantMap() const
{
    return toJson().toVariantMap();
}

void MatchResult::clear()
{
    *this = MatchResult();
}

bool MatchResult::hasCandidate() const
{
    return bestCandidate() != nullptr;
}

const Candidate* MatchResult::bestCandidate() const
{
    const Candidate* best = nullptr;
    for (const Candidate& candidate : candidates) {
        if (candidate.rejected) {
            continue;
        }
        if (!best || candidate.finalScore > best->finalScore) {
            best = &candidate;
        }
    }
    return best;
}

QJsonObject MatchResult::toJson() const
{
    QJsonArray candidateArray;
    for (const Candidate& candidate : candidates) {
        candidateArray.push_back(candidate.toJson());
    }
    return {
        {QStringLiteral("ok"), ok},
        {QStringLiteral("message"), message},
        {QStringLiteral("bestPose0"), bestPose0.toJson()},
        {QStringLiteral("candidates"), candidateArray},
        {QStringLiteral("elapsedMs"), elapsedMs}
    };
}

QVariantMap MatchResult::toVariantMap() const
{
    return toJson().toVariantMap();
}

double normalizeAngle180Deg(double angleDeg)
{
    if (!std::isfinite(angleDeg)) {
        return 0.0;
    }
    double value = std::fmod(angleDeg, 180.0);
    if (value < 0.0) {
        value += 180.0;
    }
    if (value >= 180.0) {
        value -= 180.0;
    }
    return value;
}

std::vector<cv::Point2f> rectangle2Corners(const Rectangle2f& rect)
{
    if (!rect.isValid()) {
        return {};
    }
    const double a = Geometry::degToRad(rect.angleDeg);
    const cv::Point2f u(static_cast<float>(std::cos(a)), static_cast<float>(-std::sin(a)));
    const cv::Point2f v(static_cast<float>(std::sin(a)), static_cast<float>(std::cos(a)));
    const cv::Point2f lu = u * rect.length1;
    const cv::Point2f lv = v * rect.length2;
    return {
        rect.center - lu - lv,
        rect.center + lu - lv,
        rect.center + lu + lv,
        rect.center - lu + lv
    };
}

Rectangle2f makeRectangle2FromMinAreaRect(const cv::RotatedRect& rect)
{
    Rectangle2f out;
    cv::Point2f corners[4];
    rect.points(corners);

    double longest = -1.0;
    double shortest = std::numeric_limits<double>::max();
    cv::Point2f longEdge{};
    for (int i = 0; i < 4; ++i) {
        const cv::Point2f edge = corners[(i + 1) % 4] - corners[i];
        const double length = Geometry::norm(edge);
        if (!std::isfinite(length)) {
            return {};
        }
        if (length > longest) {
            longest = length;
            longEdge = edge;
        }
        shortest = std::min(shortest, length);
    }

    if (!std::isfinite(longest) || !std::isfinite(shortest)
        || longest <= 0.0 || shortest <= 0.0) {
        return out;
    }

    out.center = rect.center;
    out.angleDeg = static_cast<float>(visualAngleDegFromVector(longEdge));
    out.length1 = static_cast<float>(longest * 0.5);
    out.length2 = static_cast<float>(shortest * 0.5);
    out.valid = finitePoint(out.center)
        && std::isfinite(out.angleDeg)
        && std::isfinite(out.length1)
        && std::isfinite(out.length2)
        && out.length1 > 0.0f
        && out.length2 > 0.0f
        && out.length1 >= out.length2;
    return out;
}

Rectangle2f makeRectangle2FromPoints(const std::vector<cv::Point2f>& points)
{
    if (points.size() < 3) {
        return {};
    }
    return makeRectangle2FromMinAreaRect(cv::minAreaRect(points));
}

Rectangle2f makeRectangle2FromAxisAlignedRect(const cv::Rect& rect)
{
    Rectangle2f out;
    if (rect.width <= 0 || rect.height <= 0) {
        return out;
    }
    out.center = {static_cast<float>(rect.x + rect.width * 0.5),
                  static_cast<float>(rect.y + rect.height * 0.5)};
    if (rect.width >= rect.height) {
        out.angleDeg = 0.0f;
        out.length1 = static_cast<float>(rect.width * 0.5);
        out.length2 = static_cast<float>(rect.height * 0.5);
    } else {
        out.angleDeg = 90.0f;
        out.length1 = static_cast<float>(rect.height * 0.5);
        out.length2 = static_cast<float>(rect.width * 0.5);
    }
    out.valid = out.length1 > 0.0f && out.length1 >= out.length2;
    return out;
}

Rectangle2f makeRectangle2FromAxisAlignedRect(const cv::Rect2f& rect)
{
    Rectangle2f out;
    if (rect.width <= 0.0f || rect.height <= 0.0f) {
        return out;
    }
    out.center = {rect.x + rect.width * 0.5f, rect.y + rect.height * 0.5f};
    if (rect.width >= rect.height) {
        out.angleDeg = 0.0f;
        out.length1 = rect.width * 0.5f;
        out.length2 = rect.height * 0.5f;
    } else {
        out.angleDeg = 90.0f;
        out.length1 = rect.height * 0.5f;
        out.length2 = rect.width * 0.5f;
    }
    out.valid = out.length1 > 0.0f && out.length1 >= out.length2;
    return out;
}

Rectangle2f mapRectangle2ByCorners(const Rectangle2f& rect, const Scale2D& scale)
{
    const std::vector<cv::Point2f> corners = rectangle2Corners(rect);
    if (corners.empty() || !scale.isValid()) {
        return {};
    }
    std::vector<cv::Point2f> mapped;
    mapped.reserve(corners.size());
    for (const cv::Point2f& p : corners) {
        mapped.push_back(Geometry::mapPoint(p, scale));
    }
    return makeRectangle2FromPoints(mapped);
}

double rectangle2Area(const Rectangle2f& rect)
{
    return rect.isValid() ? 4.0 * static_cast<double>(rect.length1) * static_cast<double>(rect.length2) : 0.0;
}

double rectangle2LongSide(const Rectangle2f& rect)
{
    return rect.isValid() ? 2.0 * static_cast<double>(rect.length1) : 0.0;
}

double rectangle2ShortSide(const Rectangle2f& rect)
{
    return rect.isValid() ? 2.0 * static_cast<double>(rect.length2) : 0.0;
}

double rectangle2Aspect(const Rectangle2f& rect)
{
    const double shortSide = rectangle2ShortSide(rect);
    return shortSide > 0.0 ? rectangle2LongSide(rect) / shortSide : 0.0;
}

} // namespace VisionTools::Matching::ShapeMatch

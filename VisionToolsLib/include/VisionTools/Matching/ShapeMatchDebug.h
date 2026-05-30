#pragma once

#include "VisionTools/VisionTools_global.h"

#include <QColor>
#include <QJsonObject>
#include <QMap>
#include <QString>

#include <opencv2/core.hpp>

#include <vector>

namespace VisionTools::Matching::ShapeMatch {

enum class DebugOverlayType
{
    Point,
    Line,
    Rect,
    Polygon,
    Polyline,
    Text,
    PoseAxis
};

struct VISIONTOOLS_API DebugOverlayItem
{
    DebugOverlayType type = DebugOverlayType::Point;
    QString name;
    std::vector<cv::Point2f> points;
    cv::Rect2f rect;
    QString text;
    QColor color = Qt::green;
    float thickness = 1.5f;
    bool visible = true;
};

struct VISIONTOOLS_API ShapeMatchDebugSnapshot
{
    QString stageName;
    QMap<QString, cv::Mat> images;
    std::vector<DebugOverlayItem> overlays;
    QJsonObject metadata;

    void clear();
    void addImage(const QString& name, const cv::Mat& mat);
    void addOverlay(const DebugOverlayItem& item);
};

} // namespace VisionTools::Matching::ShapeMatch

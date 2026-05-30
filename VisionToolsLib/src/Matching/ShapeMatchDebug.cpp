#include "VisionTools/Matching/ShapeMatchDebug.h"

namespace VisionTools::Matching::ShapeMatch {

void ShapeMatchDebugSnapshot::clear()
{
    stageName.clear();
    images.clear();
    overlays.clear();
    metadata = QJsonObject();
}

void ShapeMatchDebugSnapshot::addImage(const QString& name, const cv::Mat& mat)
{
    images.insert(name, mat.clone());
}

void ShapeMatchDebugSnapshot::addOverlay(const DebugOverlayItem& item)
{
    overlays.push_back(item);
}

} // namespace VisionTools::Matching::ShapeMatch

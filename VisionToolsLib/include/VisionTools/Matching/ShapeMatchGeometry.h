#pragma once

#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

namespace VisionTools::Matching::ShapeMatch::Geometry {

VISIONTOOLS_API double degToRad(double degrees);
VISIONTOOLS_API double radToDeg(double radians);
VISIONTOOLS_API double normalizeAngleDeg(double angleDeg);
VISIONTOOLS_API double angleDiffDeg(double a, double b);

VISIONTOOLS_API double norm(const cv::Point2f& point);
VISIONTOOLS_API cv::Point2f normalized(const cv::Point2f& point, const cv::Point2f& fallback = {});
VISIONTOOLS_API double dot(const cv::Point2f& a, const cv::Point2f& b);
VISIONTOOLS_API double cross(const cv::Point2f& a, const cv::Point2f& b);
VISIONTOOLS_API cv::Point2f perpendicularCCW(const cv::Point2f& point);
VISIONTOOLS_API cv::Point2f perpendicularCW(const cv::Point2f& point);

// Image-coordinate visual CCW rotation:
// x' =  c * qx + s * qy
// y' = -s * qx + c * qy
VISIONTOOLS_API cv::Point2f rotateImagePointCCW(const cv::Point2f& q, double angleDeg);
VISIONTOOLS_API cv::Point2f inverseRotateImagePointCCW(const cv::Point2f& q, double angleDeg);
VISIONTOOLS_API cv::Point2f transformPoint(const cv::Point2f& q, const Pose2D& pose);
VISIONTOOLS_API cv::Point2f inverseTransformPoint(const cv::Point2f& p, const Pose2D& pose);
VISIONTOOLS_API ShapePoint transformShapePoint(const ShapePoint& point, const Pose2D& pose);

VISIONTOOLS_API cv::Point2f mapPoint(const cv::Point2f& point, const Scale2D& scale);
VISIONTOOLS_API cv::Rect mapRectOutward(const cv::Rect& rect, const Scale2D& scale);
VISIONTOOLS_API cv::Rect2f mapRect(const cv::Rect2f& rect, const Scale2D& scale);
VISIONTOOLS_API double mapArea(double area, const Scale2D& scale);

VISIONTOOLS_API cv::Point2f imageToRoiLocal(const cv::Point2f& point0, const cv::Rect& roi0);
VISIONTOOLS_API cv::Point2f roiLocalToImage(const cv::Point2f& localPoint, const cv::Rect& roi0);
VISIONTOOLS_API cv::Rect clipRect(const cv::Rect& rect, const cv::Size& imageSize);
VISIONTOOLS_API cv::Rect inflateRect(const cv::Rect& rect, int padding);
VISIONTOOLS_API cv::Rect rectFromCenterSize(const cv::Point2f& center, cv::Size2f size);
VISIONTOOLS_API bool containsPoint(const cv::Rect& rect, const cv::Point2f& point);

} // namespace VisionTools::Matching::ShapeMatch::Geometry

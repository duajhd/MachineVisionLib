#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <algorithm>
#include <cmath>

namespace VisionTools::Matching::ShapeMatch::Geometry {
namespace {

constexpr double pi = 3.14159265358979323846;

}

double degToRad(double degrees)
{
    return degrees * pi / 180.0;
}

double radToDeg(double radians)
{
    return radians * 180.0 / pi;
}

double normalizeAngleDeg(double angleDeg)
{
    if (!std::isfinite(angleDeg)) {
        return 0.0;
    }
    double value = std::fmod(angleDeg, 360.0);
    if (value < 0.0) {
        value += 360.0;
    }
    if (value >= 360.0) {
        value -= 360.0;
    }
    return value;
}

double angleDiffDeg(double a, double b)
{
    double diff = normalizeAngleDeg(a) - normalizeAngleDeg(b);
    if (diff > 180.0) {
        diff -= 360.0;
    } else if (diff < -180.0) {
        diff += 360.0;
    }
    return diff;
}

double norm(const cv::Point2f& point)
{
    return std::sqrt(static_cast<double>(point.x) * point.x + static_cast<double>(point.y) * point.y);
}

cv::Point2f normalized(const cv::Point2f& point, const cv::Point2f& fallback)
{
    const double length = norm(point);
    if (!std::isfinite(length) || length <= 1.0e-12) {
        return fallback;
    }
    return {static_cast<float>(point.x / length), static_cast<float>(point.y / length)};
}

double dot(const cv::Point2f& a, const cv::Point2f& b)
{
    return static_cast<double>(a.x) * b.x + static_cast<double>(a.y) * b.y;
}

double cross(const cv::Point2f& a, const cv::Point2f& b)
{
    return static_cast<double>(a.x) * b.y - static_cast<double>(a.y) * b.x;
}

cv::Point2f perpendicularCCW(const cv::Point2f& point)
{
    return {-point.y, point.x};
}

cv::Point2f perpendicularCW(const cv::Point2f& point)
{
    return {point.y, -point.x};
}

cv::Point2f rotateImagePointCCW(const cv::Point2f& q, double angleDeg)
{
    const double angleRad = degToRad(angleDeg);
    const double c = std::cos(angleRad);
    const double s = std::sin(angleRad);
    return {
        static_cast<float>(c * q.x + s * q.y),
        static_cast<float>(-s * q.x + c * q.y)
    };
}

cv::Point2f inverseRotateImagePointCCW(const cv::Point2f& q, double angleDeg)
{
    return rotateImagePointCCW(q, -angleDeg);
}

cv::Point2f transformPoint(const cv::Point2f& q, const Pose2D& pose)
{
    const cv::Point2f rotated = rotateImagePointCCW(q, pose.angleDeg);
    return {static_cast<float>(pose.x + rotated.x), static_cast<float>(pose.y + rotated.y)};
}

cv::Point2f inverseTransformPoint(const cv::Point2f& p, const Pose2D& pose)
{
    const cv::Point2f translated {
        static_cast<float>(p.x - pose.x),
        static_cast<float>(p.y - pose.y)
    };
    return inverseRotateImagePointCCW(translated, pose.angleDeg);
}

ShapePoint transformShapePoint(const ShapePoint& point, const Pose2D& pose)
{
    ShapePoint transformed = point;
    transformed.p = transformPoint(point.p, pose);
    transformed.n = rotateImagePointCCW(point.n, pose.angleDeg);
    transformed.t = rotateImagePointCCW(point.t, pose.angleDeg);
    transformed.normalizeDirections();
    return transformed;
}

cv::Point2f mapPoint(const cv::Point2f& point, const Scale2D& scale)
{
    return {static_cast<float>(point.x * scale.sx), static_cast<float>(point.y * scale.sy)};
}

cv::Rect mapRectOutward(const cv::Rect& rect, const Scale2D& scale)
{
    const double x0 = static_cast<double>(rect.x) * scale.sx;
    const double y0 = static_cast<double>(rect.y) * scale.sy;
    const double x1 = static_cast<double>(rect.x + rect.width) * scale.sx;
    const double y1 = static_cast<double>(rect.y + rect.height) * scale.sy;
    const int left = static_cast<int>(std::floor(std::min(x0, x1)));
    const int top = static_cast<int>(std::floor(std::min(y0, y1)));
    const int right = static_cast<int>(std::ceil(std::max(x0, x1)));
    const int bottom = static_cast<int>(std::ceil(std::max(y0, y1)));
    return {left, top, std::max(0, right - left), std::max(0, bottom - top)};
}

cv::Rect2f mapRect(const cv::Rect2f& rect, const Scale2D& scale)
{
    return {
        static_cast<float>(rect.x * scale.sx),
        static_cast<float>(rect.y * scale.sy),
        static_cast<float>(rect.width * scale.sx),
        static_cast<float>(rect.height * scale.sy)
    };
}

double mapArea(double area, const Scale2D& scale)
{
    return area * scale.areaScale();
}

cv::Point2f imageToRoiLocal(const cv::Point2f& point0, const cv::Rect& roi0)
{
    return {static_cast<float>(point0.x - roi0.x), static_cast<float>(point0.y - roi0.y)};
}

cv::Point2f roiLocalToImage(const cv::Point2f& localPoint, const cv::Rect& roi0)
{
    return {static_cast<float>(roi0.x + localPoint.x), static_cast<float>(roi0.y + localPoint.y)};
}

cv::Rect clipRect(const cv::Rect& rect, const cv::Size& imageSize)
{
    const cv::Rect bounds(0, 0, std::max(0, imageSize.width), std::max(0, imageSize.height));
    return rect & bounds;
}

cv::Rect inflateRect(const cv::Rect& rect, int padding)
{
    const int p = std::max(0, padding);
    return {rect.x - p, rect.y - p, rect.width + 2 * p, rect.height + 2 * p};
}

cv::Rect rectFromCenterSize(const cv::Point2f& center, cv::Size2f size)
{
    const double x0 = static_cast<double>(center.x) - static_cast<double>(size.width) * 0.5;
    const double y0 = static_cast<double>(center.y) - static_cast<double>(size.height) * 0.5;
    const double x1 = static_cast<double>(center.x) + static_cast<double>(size.width) * 0.5;
    const double y1 = static_cast<double>(center.y) + static_cast<double>(size.height) * 0.5;
    const int left = static_cast<int>(std::floor(x0));
    const int top = static_cast<int>(std::floor(y0));
    const int right = static_cast<int>(std::ceil(x1));
    const int bottom = static_cast<int>(std::ceil(y1));
    return {left, top, std::max(0, right - left), std::max(0, bottom - top)};
}

bool containsPoint(const cv::Rect& rect, const cv::Point2f& point)
{
    return point.x >= static_cast<float>(rect.x)
        && point.y >= static_cast<float>(rect.y)
        && point.x < static_cast<float>(rect.x + rect.width)
        && point.y < static_cast<float>(rect.y + rect.height);
}

} // namespace VisionTools::Matching::ShapeMatch::Geometry

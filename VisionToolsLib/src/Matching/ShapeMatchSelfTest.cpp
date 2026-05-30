#include "VisionTools/Matching/ShapeMatchSelfTest.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"
#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"

#include <cmath>

namespace VisionTools::Matching::ShapeMatch {
namespace {

bool near(double a, double b, double eps = 1.0e-5)
{
    return std::abs(a - b) <= eps;
}

bool nearPoint(const cv::Point2f& a, const cv::Point2f& b, double eps = 1.0e-5)
{
    return near(a.x, b.x, eps) && near(a.y, b.y, eps);
}

bool fail(QString* errorMessage, const QString& message)
{
    if (errorMessage) {
        *errorMessage = message;
    }
    return false;
}

}

bool shapeMatchPhase0SelfTest(QString* errorMessage)
{
    if (!near(Geometry::normalizeAngleDeg(-10.0), 350.0)) {
        return fail(errorMessage, QStringLiteral("normalizeAngleDeg(-10) failed"));
    }
    if (!near(Geometry::normalizeAngleDeg(370.0), 10.0)) {
        return fail(errorMessage, QStringLiteral("normalizeAngleDeg(370) failed"));
    }
    if (!near(Geometry::normalizeAngleDeg(720.0), 0.0)) {
        return fail(errorMessage, QStringLiteral("normalizeAngleDeg(720) failed"));
    }
    if (!near(Geometry::angleDiffDeg(10.0, 350.0), 20.0)) {
        return fail(errorMessage, QStringLiteral("angleDiffDeg(10, 350) failed"));
    }
    if (!near(Geometry::angleDiffDeg(350.0, 10.0), -20.0)) {
        return fail(errorMessage, QStringLiteral("angleDiffDeg(350, 10) failed"));
    }

    if (!nearPoint(Geometry::rotateImagePointCCW({1.0f, 0.0f}, 90.0), {0.0f, -1.0f})) {
        return fail(errorMessage, QStringLiteral("rotateImagePointCCW((1,0), 90) failed"));
    }
    if (!nearPoint(Geometry::rotateImagePointCCW({0.0f, -1.0f}, -90.0), {1.0f, 0.0f})) {
        return fail(errorMessage, QStringLiteral("rotateImagePointCCW((0,-1), -90) failed"));
    }

    Pose2D pose;
    pose.x = 23.5;
    pose.y = -8.25;
    pose.angleDeg = 37.0;
    const cv::Point2f q(3.25f, -4.5f);
    const cv::Point2f imagePoint = Geometry::transformPoint(q, pose);
    const cv::Point2f recovered = Geometry::inverseTransformPoint(imagePoint, pose);
    if (!nearPoint(q, recovered)) {
        return fail(errorMessage, QStringLiteral("transform/inverseTransform failed"));
    }

    const cv::Rect mapped = Geometry::mapRectOutward(cv::Rect(2, 3, 5, 7), Scale2D {2.5, 1.5});
    if (mapped.x != 5 || mapped.y != 4 || mapped.width != 13 || mapped.height != 11) {
        return fail(errorMessage, QStringLiteral("mapRectOutward non-integer scale failed"));
    }

    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    params.response.coarseAngleStepDeg = 7;
    const ShapeMatchParams roundTrip = ShapeMatchParams::fromJson(params.toJson());
    if (!roundTrip.isValid() || roundTrip.response.coarseAngleStepDeg != 7 || roundTrip.lm.iterations != 5) {
        return fail(errorMessage,
                    QStringLiteral("ShapeMatchParams JSON round-trip failed: valid=%1 coarse=%2 lm=%3 angleStart=%4 angleEnd=%5 maxDistance=%6 contour=%7 edge=%8")
                        .arg(roundTrip.isValid())
                        .arg(roundTrip.response.coarseAngleStepDeg)
                        .arg(roundTrip.lm.iterations)
                        .arg(roundTrip.response.angleStartDeg)
                        .arg(roundTrip.response.angleEndDeg)
                        .arg(roundTrip.response.maxDistance)
                        .arg(roundTrip.contourCoarse.isValid())
                        .arg(roundTrip.contourCoarse.edge.isValid()));
    }

    TemplateModel model;
    model.bbox0 = cv::Rect(0, 0, 10, 20);
    model.foregroundArea0 = 100.0;
    model.updateGeometryFromBBoxAndForegroundArea();
    if (!near(model.bboxArea0, 200.0) || !near(model.fillRatio, 0.5) || !near(model.aspectRatio, 0.5)) {
        return fail(errorMessage,
                    QStringLiteral("TemplateModel geometry update failed: bboxArea=%1 fillRatio=%2 aspectRatio=%3")
                        .arg(model.bboxArea0)
                        .arg(model.fillRatio)
                        .arg(model.aspectRatio));
    }

    if (errorMessage) {
        errorMessage->clear();
    }
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

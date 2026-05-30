#include "VisionTools/Matching/PoseRefiner.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QString>
#include <iostream>

#include <cmath>

namespace VisionTools::Matching::ShapeMatch {
namespace {

bool fail(QString* errorMessage, const QString& message)
{
    if (errorMessage) {
        *errorMessage = message;
    }
    return false;
}

bool near(double a, double b, double eps)
{
    return std::abs(a - b) <= eps;
}

PoseRefineResult refineOne(
    const ShapeMatchParams& params,
    const TemplateModel& model,
    Candidate candidate,
    RoiEdgeData edge,
    const PoseRefineOptions& options = {})
{
    std::vector<Candidate> candidates;
    candidates.push_back(std::move(candidate));

    std::vector<RoiEdgeData> edges;
    edges.push_back(std::move(edge));

    return PoseRefiner(params).refine(model, candidates, edges, options);
}

TemplateModel makeLTemplate()
{
    TemplateModel model;
    model.name = QStringLiteral("phase7-l-template");
    model.version = QStringLiteral("self-test");
    model.imageSize = {50, 50};
    model.bbox0 = {10, 10, 31, 21};
    model.center0 = {25.0f, 20.0f};
    model.foregroundArea0 = 200.0;
    model.updateGeometryFromBBoxAndForegroundArea();
    model.valid = true;

    int idx = 0;
    for (int x = -15; x <= 15; ++x) {
        ShapePoint p;
        p.p = {static_cast<float>(x), 0.0f};
        p.n = {0.0f, -1.0f};
        p.t = ShapePoint::normalToTangent(p.n);
        p.weight = 1.0f;
        p.gradMag = 100.0f;
        p.contourId = 0;
        p.contourIndex = idx++;
        p.arcLength = static_cast<float>(idx);
        model.points.push_back(p);
    }
    for (int y = -10; y <= 10; ++y) {
        ShapePoint p;
        p.p = {-15.0f, static_cast<float>(y)};
        p.n = {-1.0f, 0.0f};
        p.t = ShapePoint::normalToTangent(p.n);
        p.weight = 1.0f;
        p.gradMag = 100.0f;
        p.contourId = 1;
        p.contourIndex = y + 10;
        p.arcLength = static_cast<float>(y + 10);
        model.points.push_back(p);
    }
    model.contours.resize(2);
    for (int i = 0; i < static_cast<int>(model.points.size()); ++i) {
        model.contours[static_cast<size_t>(model.points[static_cast<size_t>(i)].contourId)].push_back(i);
    }
    return model;
}

Candidate makeCandidate(int id, const cv::Rect& roi0, const cv::Point2f& init0, double angleDeg)
{
    Candidate c;
    c.id = id;
    c.roi0 = roi0;
    c.rect0 = {roi0.x + 20, roi0.y + 20, 40, 25};
    c.center0 = init0;
    c.area0 = 200.0;
    c.bboxArea0 = 800.0;
    c.aspectRatio = 2.0;
    c.fillRatio = 0.25;
    c.coarseScore = 0.8;
    c.responseScore = 0.9;
    c.initPose0.x = init0.x;
    c.initPose0.y = init0.y;
    c.initPose0.angleDeg = angleDeg;
    c.initPose0.score = 0.9;
    c.initPose0.valid = true;
    return c;
}

RoiEdgeData makeSyntheticRoiEdge(int candidateId,
                                 const cv::Rect& roi0,
                                 const TemplateModel& model,
                                 const cv::Point2f& centerLocal,
                                 double angleDeg,
                                 bool nearestMaps = true)
{
    RoiEdgeData data;
    data.candidateId = candidateId;
    data.roi0 = roi0;
    data.roiSize = roi0.size();
    data.ok = true;
    data.message = "ok";
    data.maps.edgeBinary = cv::Mat::zeros(data.roiSize, CV_8UC1);

    for (const ShapePoint& src : model.points) {
        ShapePoint p = src;
        p.p = centerLocal + Geometry::rotateImagePointCCW(src.p, angleDeg);
        p.n = Geometry::normalized(Geometry::rotateImagePointCCW(src.n, angleDeg));
        p.t = ShapePoint::normalToTangent(p.n);
        if (p.p.x < 0.0f || p.p.y < 0.0f || p.p.x >= data.roiSize.width || p.p.y >= data.roiSize.height) {
            continue;
        }
        const int ix = static_cast<int>(std::round(p.p.x));
        const int iy = static_cast<int>(std::round(p.p.y));
        if (ix >= 0 && iy >= 0 && ix < data.roiSize.width && iy < data.roiSize.height) {
            data.maps.edgeBinary.at<uchar>(iy, ix) = 255;
        }
        data.points.push_back(p);
    }

    data.maps.distanceMap = cv::Mat(data.roiSize, CV_32F, cv::Scalar(20.0f));
    if (nearestMaps) {
        data.maps.nearestEdgeX = cv::Mat(data.roiSize, CV_32F, cv::Scalar(0.0f));
        data.maps.nearestEdgeY = cv::Mat(data.roiSize, CV_32F, cv::Scalar(0.0f));
        data.maps.nearestNormalX = cv::Mat(data.roiSize, CV_32F, cv::Scalar(0.0f));
        data.maps.nearestNormalY = cv::Mat(data.roiSize, CV_32F, cv::Scalar(0.0f));
    }
    for (int y = 0; y < data.roiSize.height; ++y) {
        float* drow = data.maps.distanceMap.ptr<float>(y);
        float* ex = nearestMaps ? data.maps.nearestEdgeX.ptr<float>(y) : nullptr;
        float* ey = nearestMaps ? data.maps.nearestEdgeY.ptr<float>(y) : nullptr;
        float* nx = nearestMaps ? data.maps.nearestNormalX.ptr<float>(y) : nullptr;
        float* ny = nearestMaps ? data.maps.nearestNormalY.ptr<float>(y) : nullptr;
        for (int x = 0; x < data.roiSize.width; ++x) {
            float best = 400.0f;
            ShapePoint bestPoint;
            for (const ShapePoint& p : data.points) {
                const float dx = static_cast<float>(x) - p.p.x;
                const float dy = static_cast<float>(y) - p.p.y;
                const float d2 = dx * dx + dy * dy;
                if (d2 < best) {
                    best = d2;
                    bestPoint = p;
                }
            }
            drow[x] = std::sqrt(best);
            if (nearestMaps) {
                ex[x] = bestPoint.p.x;
                ey[x] = bestPoint.p.y;
                nx[x] = bestPoint.n.x;
                ny[x] = bestPoint.n.y;
            }
        }
    }
    cv::Sobel(data.maps.distanceMap, data.maps.distanceGradX, CV_32F, 1, 0, 3, 1.0 / 8.0);
    cv::Sobel(data.maps.distanceMap, data.maps.distanceGradY, CV_32F, 0, 1, 3, 1.0 / 8.0);
    data.quality.edgePointCount = static_cast<int>(data.points.size());
    data.quality.enoughEdges = !data.points.empty();
    return data;
}

ShapeMatchParams refineParams()
{
    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    params.lm.iterations = 5;
    params.lm.initialLambda = 1.0e-2;
    params.lm.maxTranslationStep = 5.0;
    params.lm.maxDx = 5.0;
    params.lm.maxDy = 5.0;
    params.lm.maxAngleStepDeg = 5.0;
    params.lm.maxDthetaDeg = 5.0;
    params.lm.huberDelta = 3.0;
    params.lm.minInlierRatio = 0.2;
    params.lm.maxRmsError = 5.0;
    params.lm.minLmPoints = 8;
    params.response.maxDistance = 20.0;
    params.response.orientationGamma = 1.0;
    params.normalize();
    return params;
}

bool testManualDistanceField(QString* errorMessage)
{
    const TemplateModel model = makeLTemplate();
    const cv::Rect roi0(100, 50, 90, 80);
    const cv::Point2f trueLocal(45.0f, 40.0f);
    Candidate c = makeCandidate(1, roi0, {roi0.x + trueLocal.x + 3.0f, roi0.y + trueLocal.y - 2.0f}, 0.0);
    RoiEdgeData edge = makeSyntheticRoiEdge(c.id, roi0, model, trueLocal, 0.0);

    PoseRefineOptions options;
    options.backend = PoseRefineBackend::ManualLm;
    options.residualType = PoseResidualType::DistanceField;
    options.useOrientationWeight = false;
    PoseRefineResult result = refineOne(refineParams(), model, c, std::move(edge), options);
    if (!result.ok || result.refinedCandidates.size() != 1) {
        return fail(errorMessage, QStringLiteral("Manual distance-field refine failed"));
    }
    const PoseRefineCandidateData& data = result.refineData.front();
    const Candidate& refined = result.refinedCandidates.front();
    const bool poseValid = refined.refinedPose0.valid;
    const bool rmsImproved = data.metrics.finalRms <= data.metrics.initialRms + 1.0e-6;
    const double centerError = std::hypot(refined.refinedPose0.x - (roi0.x + trueLocal.x),
                                          refined.refinedPose0.y - (roi0.y + trueLocal.y));
    if (!poseValid || !rmsImproved || centerError >= 4.0) {
        return fail(errorMessage, QStringLiteral("Manual distance-field result did not improve pose"));
    }
    return true;
}

bool testCeresPointToLineAndCoordinate(QString* errorMessage)
{
    const TemplateModel model = makeLTemplate();
    const cv::Rect roi0(100, 50, 90, 80);
    const cv::Point2f trueLocal(45.0f, 40.0f);
    Candidate c = makeCandidate(2, roi0, {roi0.x + trueLocal.x + 2.0f, roi0.y + trueLocal.y + 2.0f}, 0.0);
    RoiEdgeData edge = makeSyntheticRoiEdge(c.id, roi0, model, trueLocal, 0.0);

    PoseRefineOptions options;
    options.backend = PoseRefineBackend::Ceres;
    options.residualType = PoseResidualType::PointToLine;
    options.useOrientationWeight = true;
    PoseRefineResult result = refineOne(refineParams(), model, c, std::move(edge), options);
    if (!result.ok || result.refinedCandidates.size() != 1) {
        return fail(errorMessage, QStringLiteral("Ceres point-to-line refine failed"));
    }
    const PoseRefineCandidateData& data = result.refineData.front();
    if (!data.refinedPoseLocal.valid || !data.refinedPose0.valid
        || !near(data.refinedPose0.x, roi0.x + data.refinedPoseLocal.x, 1.0e-6)
        || !near(data.refinedPose0.y, roi0.y + data.refinedPoseLocal.y, 1.0e-6)
        || data.metrics.solverType.find("Ceres") == std::string::npos) {
        return fail(errorMessage, QStringLiteral("Ceres coordinate conversion or solver metadata is invalid"));
    }
    return true;
}

bool testFallbackAndRejects(QString* errorMessage)
{
    const TemplateModel model = makeLTemplate();
    const cv::Rect roi0(100, 50, 90, 80);
    Candidate c = makeCandidate(3, roi0, {145.0f, 90.0f}, 0.0);
    RoiEdgeData edge = makeSyntheticRoiEdge(c.id, roi0, model, {45.0f, 40.0f}, 0.0, false);

    PoseRefineOptions options;
    options.backend = PoseRefineBackend::ManualLm;
    options.residualType = PoseResidualType::PointToLine;
    PoseRefineResult fallback = refineOne(refineParams(), model, c, std::move(edge), options);
    if (!fallback.ok || fallback.refinedCandidates.empty() || fallback.validation.warnings.empty()) {
        return fail(errorMessage, QStringLiteral("Point-to-line missing maps fallback failed"));
    }

    Candidate invalidInit = c;
    invalidInit.initPose0.valid = false;
    RoiEdgeData badInitEdge = makeSyntheticRoiEdge(invalidInit.id, roi0, model, {45.0f, 40.0f}, 0.0, false);
    PoseRefineResult badInit = refineOne(refineParams(), model, invalidInit, std::move(badInitEdge));
    if (!badInit.ok || badInit.rejectedCandidates.empty()
        || !badInit.rejectedCandidates.front().rejectReason.contains(QStringLiteral("init pose invalid"))) {
        return fail(errorMessage, QStringLiteral("Invalid init pose reject failed"));
    }

    PoseRefineResult missing = PoseRefiner(refineParams()).refine(model, {c}, {}, {});
    if (!missing.ok || missing.rejectedCandidates.empty()
        || !missing.rejectedCandidates.front().rejectReason.contains(QStringLiteral("missing roi edge data"))) {
        return fail(errorMessage, QStringLiteral("Missing RoiEdgeData reject failed"));
    }

    RoiEdgeData badMap = makeSyntheticRoiEdge(c.id, roi0, model, {45.0f, 40.0f}, 0.0, false);
    badMap.maps.distanceMap.release();
    PoseRefineResult invalidMap = refineOne(refineParams(), model, c, std::move(badMap));
    if (!invalidMap.ok || invalidMap.rejectedCandidates.empty()
        || !invalidMap.rejectedCandidates.front().rejectReason.contains(QStringLiteral("missing roi distance map"))) {
        return fail(errorMessage, QStringLiteral("Invalid distance map reject failed"));
    }
    return true;
}

bool testThresholdRejectsAndEmpty(QString* errorMessage)
{
    const TemplateModel model = makeLTemplate();
    PoseRefiner refiner(refineParams());
    if (refiner.refine(model, {}, {}).message != "no candidates") {
        return fail(errorMessage, QStringLiteral("Empty input behavior is incorrect"));
    }

    const cv::Rect roi0(100, 50, 90, 80);
    Candidate c = makeCandidate(4, roi0, {145.0f, 90.0f}, 0.0);
    RoiEdgeData edge = makeSyntheticRoiEdge(c.id, roi0, model, {45.0f, 40.0f}, 0.0);
    ShapeMatchParams params = refineParams();
    params.lm.minInlierRatio = 0.99;
    params.normalize();
    PoseRefineResult inlier = refineOne(params, model, c, std::move(edge));
    if (!inlier.ok || inlier.refinedCandidates.empty()) {
        return fail(errorMessage, QStringLiteral("High inlier ratio should still accept exact synthetic case"));
    }

    PoseRefineOptions shiftLimited;
    shiftLimited.backend = PoseRefineBackend::ManualLm;
    shiftLimited.maxPoseShiftFromInit = 0.1;
    Candidate shifted = makeCandidate(5, roi0, {roi0.x + 49.0f, roi0.y + 43.0f}, 0.0);
    RoiEdgeData shiftedEdge = makeSyntheticRoiEdge(shifted.id, roi0, model, {45.0f, 40.0f}, 0.0);
    PoseRefineResult shift = refineOne(refineParams(), model, shifted, std::move(shiftedEdge), shiftLimited);
    if (!shift.ok || shift.rejectedCandidates.empty()
        || !shift.rejectedCandidates.front().rejectReason.contains(QStringLiteral("shifted too far"))) {
        return fail(errorMessage, QStringLiteral("Pose shift limit reject failed"));
    }
    return true;
}

bool testInvalidTemplate(QString* errorMessage)
{
    TemplateModel model;
    model.valid = true;
    PoseRefineResult result = PoseRefiner(refineParams()).refine(model, {}, {});
    if (result.ok) {
        return fail(errorMessage, QStringLiteral("Invalid template should fail"));
    }
    return true;
}

} // namespace

bool poseRefinerPhase7SelfTest(QString* errorMessage)
{
    std::cout << "Running PoseRefiner Phase 7 self-test..." << std::endl;
    std::cout << "  manual distance-field" << std::endl;
    if (!testManualDistanceField(errorMessage)) {
        return false;
    }
    std::cout << "  ceres point-to-line and coordinates" << std::endl;
    if (!testCeresPointToLineAndCoordinate(errorMessage)) {
        return false;
    }
    std::cout << "  fallback and rejects" << std::endl;
    if (!testFallbackAndRejects(errorMessage)) {
        return false;
    }
    std::cout << "  thresholds and empty input" << std::endl;
    if (!testThresholdRejectsAndEmpty(errorMessage)) {
        return false;
    }
    std::cout << "  invalid template" << std::endl;
    if (!testInvalidTemplate(errorMessage)) {
        return false;
    }
    std::cout << "PoseRefiner Phase 7 self-test OK" << std::endl;
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

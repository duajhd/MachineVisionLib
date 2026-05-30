#include "VisionTools/Matching/ResponseMatcher.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QCoreApplication>
#include <QString>
#include <iostream>

#include <opencv2/imgproc.hpp>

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

bool angleNear(double a, double b, double eps)
{
    return std::abs(Geometry::angleDiffDeg(a, b)) <= eps;
}

TemplateModel makeLTemplate()
{
    TemplateModel model;
    model.name = QStringLiteral("phase6-l-template");
    model.version = QStringLiteral("self-test");
    model.imageSize = {50, 50};
    model.bbox0 = {10, 10, 31, 21};
    model.center0 = {25.0f, 20.0f};
    model.foregroundArea0 = 200.0;
    model.updateGeometryFromBBoxAndForegroundArea();
    model.valid = true;

    int index = 0;
    for (int x = -15; x <= 15; ++x) {
        ShapePoint p;
        p.p = {static_cast<float>(x), 0.0f};
        p.n = {0.0f, -1.0f};
        p.t = ShapePoint::normalToTangent(p.n);
        p.weight = 1.0f;
        p.gradMag = 100.0f;
        p.contourId = 0;
        p.contourIndex = index++;
        p.arcLength = static_cast<float>(index);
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

Candidate makeCandidate(int id, const cv::Rect& roi0, const cv::Point2f& center0)
{
    Candidate c;
    c.id = id;
    c.rect0 = {static_cast<int>(center0.x) - 20, static_cast<int>(center0.y) - 10, 40, 20};
    c.center0 = center0;
    c.roi0 = roi0;
    c.area0 = 200.0;
    c.bboxArea0 = 800.0;
    c.aspectRatio = 2.0;
    c.fillRatio = 0.25;
    c.coarseScore = 0.8;
    return c;
}

RoiEdgeData makeSyntheticRoiEdge(
    int candidateId,
    const cv::Rect& roi0,
    const TemplateModel& model,
    const cv::Point2f& centerLocal,
    double angleDeg,
    bool includeNearestNormals = true)
{
    RoiEdgeData data;
    data.candidateId = candidateId;
    data.roi0 = roi0;
    data.roiSize = roi0.size();
    data.ok = true;
    data.message = "ok";

    data.maps.edgeBinary = cv::Mat::zeros(data.roiSize, CV_8UC1);
    data.maps.edgeNormalX = cv::Mat::zeros(data.roiSize, CV_32F);
    data.maps.edgeNormalY = cv::Mat::zeros(data.roiSize, CV_32F);

    for (const ShapePoint& src : model.points) {
        ShapePoint p = src;
        p.p = centerLocal + Geometry::rotateImagePointCCW(src.p, angleDeg);
        p.n = Geometry::normalized(Geometry::rotateImagePointCCW(src.n, angleDeg));
        p.t = ShapePoint::normalToTangent(p.n);
        p.weight = 1.0f;
        if (p.p.x < 1.0f || p.p.y < 1.0f || p.p.x >= data.roiSize.width - 1 || p.p.y >= data.roiSize.height - 1) {
            continue;
        }
        const int ix = static_cast<int>(std::round(p.p.x));
        const int iy = static_cast<int>(std::round(p.p.y));
        data.maps.edgeBinary.at<uchar>(iy, ix) = 255;
        data.maps.edgeNormalX.at<float>(iy, ix) = p.n.x;
        data.maps.edgeNormalY.at<float>(iy, ix) = p.n.y;
        data.points.push_back(p);
    }

    std::vector<cv::Point> edgePixels;
    for (int y = 0; y < data.maps.edgeBinary.rows; ++y) {
        const uchar* row = data.maps.edgeBinary.ptr<uchar>(y);
        for (int x = 0; x < data.maps.edgeBinary.cols; ++x) {
            if (row[x] != 0) {
                edgePixels.emplace_back(x, y);
            }
        }
    }
    data.maps.distanceMap = cv::Mat(data.roiSize, CV_32F, cv::Scalar(20.0f));
    for (int y = 0; y < data.maps.distanceMap.rows; ++y) {
        float* row = data.maps.distanceMap.ptr<float>(y);
        for (int x = 0; x < data.maps.distanceMap.cols; ++x) {
            float best = 400.0f;
            for (const cv::Point& p : edgePixels) {
                const float dx = static_cast<float>(x - p.x);
                const float dy = static_cast<float>(y - p.y);
                best = std::min(best, dx * dx + dy * dy);
            }
            row[x] = std::sqrt(best);
        }
    }

    if (includeNearestNormals) {
        data.maps.nearestNormalX = cv::Mat(data.roiSize, CV_32F, cv::Scalar(1.0f));
        data.maps.nearestNormalY = cv::Mat(data.roiSize, CV_32F, cv::Scalar(0.0f));
        data.maps.nearestEdgeX = cv::Mat(data.roiSize, CV_32F, cv::Scalar(centerLocal.x));
        data.maps.nearestEdgeY = cv::Mat(data.roiSize, CV_32F, cv::Scalar(centerLocal.y));
    }

    data.quality.edgePointCount = static_cast<int>(data.points.size());
    data.quality.contourCount = 1;
    data.quality.enoughEdges = !data.points.empty();
    return data;
}

ShapeMatchParams responseParams(double angleStartDeg = 0.0, double angleEndDeg = 360.0)
{
    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    params.response.angleStartDeg = angleStartDeg;
    params.response.angleEndDeg = angleEndDeg;
    params.response.coarseAngleStepDeg = 10;
    params.response.fineAngleStepDeg = 1;
    params.response.fineAngleRangeDeg = 10;
    params.response.chamferSigma = 3.0;
    params.response.maxDistance = 20.0;
    params.response.maxTemplatePointsForResponse = 2000;
    params.response.keepBestResponseMap = true;
    params.response.normalMatchMode = NormalMatchMode::Undirected;
    params.normalize();
    return params;
}

bool testDistanceOnly(QString* errorMessage)
{
    const TemplateModel model = makeLTemplate();
    const cv::Rect roi0(100, 50, 80, 60);
    const cv::Point2f centerLocal(40.0f, 30.0f);
    const Candidate candidate = makeCandidate(1, roi0, {140.0f, 80.0f});
    RoiEdgeData roiEdge = makeSyntheticRoiEdge(candidate.id, roi0, model, centerLocal, 0.0);

    ResponseSearchOptions options;
    options.useOrientation = false;
    options.keepBestResponseMap = true;
    options.useCoarseToFine = false;
    ResponseMatcher matcher(responseParams(0.0, 1.0));
    std::vector<Candidate> candidates;
    candidates.push_back(candidate);
    std::vector<RoiEdgeData> roiEdges;
    roiEdges.emplace_back(std::move(roiEdge));
    const ResponseSearchResult result = matcher.search(model, candidates, roiEdges, options);
    if (!result.ok || result.candidatesWithInitPose.size() != 1) {
        return fail(errorMessage, QStringLiteral("distance-only response failed"));
    }
    const Candidate& out = result.candidatesWithInitPose.front();
    if (!out.initPose0.valid || !near(out.initPose0.x, 140.0, 1.5) || !near(out.initPose0.y, 80.0, 1.5)) {
        return fail(errorMessage, QStringLiteral("distance-only pose center is wrong"));
    }
    if (out.responseScore <= 0.0 || result.responseData.front().bestResponseMap.type() != CV_32F) {
        return fail(errorMessage, QStringLiteral("distance-only score or map is invalid"));
    }
    return true;
}

bool testOrientationBinnedAndAngle(QString* errorMessage)
{
    const TemplateModel model = makeLTemplate();
    const cv::Rect roi0(20, 30, 100, 90);
    const cv::Point2f centerLocal(55.0f, 45.0f);
    const Candidate candidate = makeCandidate(2, roi0, {75.0f, 75.0f});
    RoiEdgeData roiEdge = makeSyntheticRoiEdge(candidate.id, roi0, model, centerLocal, 30.0);

    ResponseSearchOptions options;
    options.useOrientation = true;
    options.orientationMethod = ResponseOrientationMethod::OrientationBinnedDistance;
    options.orientationBinCount = 18;
    options.useCoarseToFine = false;
    ShapeMatchParams params = responseParams(30.0, 31.0);
    params.response.coarseAngleStepDeg = 1;
    params.response.fineAngleRangeDeg = 0;
    params.normalize();
    ResponseMatcher matcher(params);
    std::vector<Candidate> candidates;
    candidates.reserve(1);
    candidates.push_back(candidate);
    std::vector<RoiEdgeData> roiEdges;
    roiEdges.emplace_back(std::move(roiEdge));
    const ResponseSearchResult result = matcher.search(model, candidates, roiEdges, options);
    if (!result.ok || result.candidatesWithInitPose.size() != 1) {
        return fail(errorMessage, QStringLiteral("orientation binned response failed"));
    }
    const Candidate& out = result.candidatesWithInitPose.front();
    if (!out.initPose0.valid || !angleNear(out.initPose0.angleDeg, 30.0, 5.0)) {
        return fail(errorMessage, QStringLiteral("orientation binned angle is wrong"));
    }
    if (!near(out.initPose0.x, 75.0, 2.0) || !near(out.initPose0.y, 75.0, 2.0)) {
        return fail(errorMessage, QStringLiteral("orientation binned center is wrong"));
    }
    return true;
}

bool testRejectPaths(QString* errorMessage)
{
    const TemplateModel model = makeLTemplate();
    const cv::Rect roi0(0, 0, 40, 30);
    const Candidate candidate = makeCandidate(3, roi0, {20.0f, 15.0f});
    ResponseMatcher matcher(responseParams(0.0, 1.0));

    std::vector<Candidate> candidates;
    candidates.push_back(candidate);
    ResponseSearchOptions options;
    options.useOrientation = false;
    options.useCoarseToFine = false;
    ResponseSearchResult missing = matcher.search(model, candidates, {}, options);
    if (!missing.ok || missing.rejectedCandidates.empty()) {
        return fail(errorMessage, QStringLiteral("missing roi edge data reject failed"));
    }

    RoiEdgeData invalid;
    invalid.candidateId = candidate.id;
    invalid.roi0 = roi0;
    invalid.roiSize = roi0.size();
    invalid.ok = true;
    invalid.maps.distanceMap = cv::Mat(roi0.size(), CV_8UC1, cv::Scalar(0));
    std::vector<RoiEdgeData> invalidEdges;
    invalidEdges.emplace_back(std::move(invalid));
    ResponseSearchResult badMap = matcher.search(model, candidates, invalidEdges, options);
    if (!badMap.ok || badMap.rejectedCandidates.empty()) {
        return fail(errorMessage, QStringLiteral("invalid distance map reject failed"));
    }

    const cv::Rect tinyRoi0(0, 0, 20, 15);
    RoiEdgeData tiny = makeSyntheticRoiEdge(candidate.id, tinyRoi0, model, {10.0f, 7.0f}, 0.0);
    std::vector<RoiEdgeData> tinyEdges;
    tinyEdges.emplace_back(std::move(tiny));
    ResponseSearchResult tooSmall = matcher.search(model, candidates, tinyEdges, options);
    if (!tooSmall.ok || tooSmall.rejectedCandidates.empty()) {
        return fail(errorMessage, QStringLiteral("small roi reject failed"));
    }
    return true;
}

bool testThresholdAndFallback(QString* errorMessage)
{
    const TemplateModel model = makeLTemplate();
    const cv::Rect roi0(100, 50, 80, 60);
    const cv::Point2f centerLocal(40.0f, 30.0f);
    const Candidate candidate = makeCandidate(4, roi0, {140.0f, 80.0f});
    RoiEdgeData roiEdgeNoNearest = makeSyntheticRoiEdge(candidate.id, roi0, model, centerLocal, 0.0, false);

    ResponseSearchOptions options;
    options.useOrientation = true;
    options.orientationMethod = ResponseOrientationMethod::NearestNormalRerank;
    options.useCoarseToFine = false;
    ResponseMatcher matcher(responseParams(0.0, 1.0));
    std::vector<Candidate> candidates;
    candidates.push_back(candidate);
    std::vector<RoiEdgeData> roiEdges;
    roiEdges.emplace_back(std::move(roiEdgeNoNearest));
    const ResponseSearchResult fallback = matcher.search(model, candidates, roiEdges, options);
    if (!fallback.ok || fallback.candidatesWithInitPose.size() != 1) {
        return fail(errorMessage, QStringLiteral("nearest-normal fallback failed"));
    }

    options.minResponseScore = 1.1;
    const ResponseSearchResult threshold = matcher.search(model, candidates, roiEdges, options);
    if (!threshold.ok || threshold.rejectedCandidates.empty()) {
        return fail(errorMessage, QStringLiteral("response threshold reject failed"));
    }
    return true;
}

bool testInvalidTemplate(QString* errorMessage)
{
    TemplateModel model;
    model.valid = true;
    ResponseMatcher matcher(responseParams(0.0, 1.0));
    const ResponseSearchResult result = matcher.search(model, {}, {}, {});
    if (result.ok) {
        return fail(errorMessage, QStringLiteral("invalid template should fail"));
    }
    return true;
}

} // namespace

bool responseMatcherPhase6SelfTest(QString* errorMessage)
{
    std::cout << "Running ResponseMatcher Phase 6 self-test..." << std::endl;

    std::cout << "  distance-only response" << std::endl;
    if (!testDistanceOnly(errorMessage)) {
        return false;
    }
    std::cout << "  orientation binned angle search" << std::endl;
    if (!testOrientationBinnedAndAngle(errorMessage)) {
        return false;
    }
    std::cout << "  reject paths" << std::endl;
    if (!testRejectPaths(errorMessage)) {
        return false;
    }
    std::cout << "  threshold and nearest-normal fallback" << std::endl;
    if (!testThresholdAndFallback(errorMessage)) {
        return false;
    }
    std::cout << "  invalid template" << std::endl;
    if (!testInvalidTemplate(errorMessage)) {
        return false;
    }

    std::cout << "ResponseMatcher Phase 6 self-test OK" << std::endl;
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

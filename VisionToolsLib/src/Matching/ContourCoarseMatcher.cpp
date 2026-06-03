#include "VisionTools/Matching/ContourCoarseMatcher.h"

#include "VisionTools/Matching/ChamferLevel2Matcher.h"
#include "VisionTools/Matching/LineModLevel2Matcher.h"
#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QElapsedTimer>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>

namespace VisionTools::Matching::ShapeMatch {
namespace {

bool fail(QString* errorMessage, const QString& message)
{
    if (errorMessage) {
        *errorMessage = message;
    }
    return false;
}

QString chamferDedupeKey(const Candidate& candidate)
{
    return QStringLiteral("%1,%2,%3,%4")
        .arg(candidate.rectL2.x)
        .arg(candidate.rectL2.y)
        .arg(candidate.rectL2.width)
        .arg(candidate.rectL2.height);
}

cv::Mat toGray8(const cv::Mat& input)
{
    if (input.empty()) {
        return {};
    }

    cv::Mat gray;
    if (input.channels() == 1) {
        gray = input;
    } else if (input.channels() == 3) {
        cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
    } else if (input.channels() == 4) {
        cv::cvtColor(input, gray, cv::COLOR_BGRA2GRAY);
    } else {
        return {};
    }

    if (gray.type() == CV_8UC1) {
        return gray.clone();
    }

    cv::Mat gray8;
    gray.convertTo(gray8, CV_8U);
    return gray8;
}

cv::Mat normalizeEdgeBinary(const cv::Mat& edgeBinary)
{
    if (edgeBinary.empty() || edgeBinary.channels() != 1) {
        return {};
    }

    cv::Mat edge8;
    if (edgeBinary.type() == CV_8UC1) {
        edge8 = edgeBinary;
    } else {
        edgeBinary.convertTo(edge8, CV_8U);
    }

    cv::Mat normalized;
    cv::compare(edge8, 0, normalized, cv::CMP_GT);
    return normalized;
}

ContourRectangle makeContourRectangle(int contourId,
                                      const std::vector<cv::Point>& contour,
                                      const ContourCoarseMatcherParam& options)
{
    ContourRectangle item;
    item.contourId = contourId;
    item.points = contour;
    item.pointsF.reserve(contour.size());
    for (const cv::Point& p : contour) {
        item.pointsF.push_back({static_cast<float>(p.x), static_cast<float>(p.y)});
    }
    item.bbox = contour.empty() ? cv::Rect{} : cv::boundingRect(contour);
    item.arcLength = contour.empty() ? 0.0 : cv::arcLength(contour, false);

    if (static_cast<int>(contour.size()) < options.minContourPointCount) {
        item.rejectReason = "point count too small";
        return item;
    }
    if (item.arcLength < options.minContourArcLength) {
        item.rejectReason = "arc length too small";
        return item;
    }

    item.rect2 = makeRectangle2FromPoints(item.pointsF);
    if (!item.rect2.isValid() && !item.bbox.empty()) {
        item.rect2 = makeRectangle2FromAxisAlignedRect(item.bbox);
    }
    if (!item.rect2.isValid()) {
        item.rejectReason = "rectangle2 invalid";
        return item;
    }

    item.accepted = true;
    return item;
}

void drawRotatedRectContour(cv::Mat& mask, const cv::RotatedRect& rect, int value = 255)
{
    cv::Point2f corners[4];
    rect.points(corners);
    std::vector<cv::Point> poly;
    poly.reserve(4);
    for (const cv::Point2f& p : corners) {
        poly.push_back({static_cast<int>(std::round(p.x)), static_cast<int>(std::round(p.y))});
    }
    cv::polylines(mask, poly, true, cv::Scalar(value), 1, cv::LINE_8);
}

bool testSimpleRotatedRectangle(QString* errorMessage)
{
    cv::Mat image(100, 140, CV_8UC1, cv::Scalar(0));
    drawRotatedRectContour(image, {{70.0f, 50.0f}, {60.0f, 28.0f}, -25.0f});

    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    params.contourCoarse.minContourPointCount = 5;
    params.contourCoarse.minContourArcLength = 5.0;
    const ContourRectangleResult result = ContourCoarseMatcher(params).extractRectanglesFromEdgeBinary(image, image);
    if (!result.ok || result.acceptedRectangles.empty()) {
        return fail(errorMessage, QStringLiteral("rotated rectangle contour was not accepted"));
    }

    const auto it = std::max_element(result.acceptedRectangles.begin(),
                                     result.acceptedRectangles.end(),
                                     [](const ContourRectangle& a, const ContourRectangle& b) {
                                         return a.arcLength < b.arcLength;
                                     });
    if (it == result.acceptedRectangles.end() || !it->rect2.isValid()
        || it->rect2.length1 < 20.0f || it->rect2.length2 < 8.0f) {
        return fail(errorMessage, QStringLiteral("rotated rectangle geometry is unreasonable"));
    }
    if (!std::isfinite(it->rect2.angleDeg) || it->rect2.angleDeg < 0.0f || it->rect2.angleDeg >= 180.0f) {
        return fail(errorMessage, QStringLiteral("rotated rectangle angle is invalid"));
    }
    return true;
}

bool testSmallContourRejected(QString* errorMessage)
{
    cv::Mat edge(40, 60, CV_8UC1, cv::Scalar(0));
    cv::line(edge, {5, 5}, {6, 5}, cv::Scalar(255), 1, cv::LINE_8);

    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    params.contourCoarse.minContourPointCount = 5;
    params.contourCoarse.minContourArcLength = 5.0;
    const ContourRectangleResult result = ContourCoarseMatcher(params).extractRectanglesFromEdgeBinary(edge, edge);
    if (!result.ok || result.rejectedRectangles.empty()) {
        return fail(errorMessage, QStringLiteral("small contour was not rejected"));
    }
    const std::string& reason = result.rejectedRectangles.front().rejectReason;
    if (reason != "point count too small" && reason != "arc length too small") {
        return fail(errorMessage, QStringLiteral("small contour reject reason is wrong"));
    }
    return true;
}

bool testNoGrouping(QString* errorMessage)
{
    cv::Mat edge(90, 160, CV_8UC1, cv::Scalar(0));
    cv::rectangle(edge, {18, 30, 36, 24}, cv::Scalar(255), 1, cv::LINE_8);
    cv::rectangle(edge, {78, 30, 36, 24}, cv::Scalar(255), 1, cv::LINE_8);

    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    params.contourCoarse.minContourArcLength = 5.0;
    const ContourRectangleResult result = ContourCoarseMatcher(params).extractRectanglesFromEdgeBinary(edge, edge);
    if (!result.ok || result.acceptedRectangles.size() < 2) {
        return fail(errorMessage, QStringLiteral("two separate contours should remain independent rectangles"));
    }
    for (const ContourRectangle& rectangle : result.acceptedRectangles) {
        if (rectangle.bbox.width > 50) {
            return fail(errorMessage, QStringLiteral("separate contours were merged into a wide rectangle"));
        }
    }
    return true;
}

bool testNoPhase5To8(QString* errorMessage)
{
    cv::Mat image(80, 120, CV_8UC1, cv::Scalar(0));
    cv::rectangle(image, {30, 20, 50, 30}, cv::Scalar(255), 1, cv::LINE_8);

    const ContourRectangleResult result =
        ContourCoarseMatcher(ShapeMatchParams::defaultParams()).extractRectanglesFromEdgeBinary(image, image);
    if (!result.ok || result.edgeBinary.empty() || result.rectangles.empty()) {
        return fail(errorMessage, QStringLiteral("rectangle extraction did not produce contour data"));
    }
    return true;
}

bool testDebugOverlayData(QString* errorMessage)
{
    cv::Mat edge(80, 120, CV_8UC1, cv::Scalar(0));
    cv::rectangle(edge, {20, 15, 50, 30}, cv::Scalar(255), 1, cv::LINE_8);

    const ContourRectangleResult result =
        ContourCoarseMatcher(ShapeMatchParams::defaultParams()).extractRectanglesFromEdgeBinary(edge, edge);
    if (!result.ok || result.acceptedRectangles.empty()) {
        return fail(errorMessage, QStringLiteral("debug rectangle data is missing"));
    }
    const ContourRectangle& item = result.acceptedRectangles.front();
    if (item.contourId < 0 || !item.rect2.isValid()) {
        return fail(errorMessage, QStringLiteral("debug rectangle lacks contourId or Rectangle2"));
    }
    return true;
}

} // namespace

ContourCoarseMatcher::ContourCoarseMatcher()
    : params_(ShapeMatchParams::defaultParams())
{
}

ContourCoarseMatcher::ContourCoarseMatcher(const ShapeMatchParams& params)
    : params_(params)
{
}

void ContourCoarseMatcher::setParams(const ShapeMatchParams& params) { params_ = params; }
const ShapeMatchParams& ContourCoarseMatcher::params() const { return params_; }

ContourRectangleResult ContourCoarseMatcher::extractRectangles(const cv::Mat& inputImage) const
{
    return extractRectanglesFromGray(toGray8(inputImage));
}

ContourRectangleResult ContourCoarseMatcher::extractRectanglesFromGray(const cv::Mat& gray) const
{
    QElapsedTimer timer;
    timer.start();

    ContourRectangleResult result;
    auto finish = [&]() {
        result.elapsedMs = static_cast<double>(timer.elapsed());
        return result;
    };

    ContourCoarseMatcherParam options = params_.contourCoarse;
    options.normalize();
    if (!options.enabled) {
        result.ok = true;
        result.message = "disabled";
        return finish();
    }
    if (!options.isValid()) {
        result.message = "invalid contour rectangle extraction params";
        return finish();
    }

    result.gray = toGray8(gray);
    if (result.gray.empty()) {
        result.message = "input image must be convertible to 8-bit grayscale";
        return finish();
    }

    cv::Mat blurred;
    if (options.gaussianSigma > 0.0) {
        cv::GaussianBlur(result.gray, blurred, cv::Size(3, 3), options.gaussianSigma);
    } else {
        blurred = result.gray;
    }

    cv::Mat edgeBinary;
    cv::Canny(blurred, edgeBinary, options.cannyLow, options.cannyHigh);
    result = extractRectanglesFromEdgeBinary(result.gray, edgeBinary);
    result.elapsedMs = static_cast<double>(timer.elapsed());
    return result;
}

ContourRectangleResult ContourCoarseMatcher::extractRectanglesFromEdgeBinary(const cv::Mat& gray,
                                                                             const cv::Mat& edgeBinary) const
{
    QElapsedTimer timer;
    timer.start();

    ContourRectangleResult result;
    auto finish = [&]() {
        result.elapsedMs = static_cast<double>(timer.elapsed());
        return result;
    };

    ContourCoarseMatcherParam options = params_.contourCoarse;
    options.normalize();
    if (!options.enabled) {
        result.ok = true;
        result.message = "disabled";
        return finish();
    }
    if (!options.isValid()) {
        result.message = "invalid contour rectangle extraction params";
        return finish();
    }

    result.gray = toGray8(gray);
    result.edgeBinary = normalizeEdgeBinary(edgeBinary);
    if (result.edgeBinary.empty()) {
        result.message = "edge binary must be single-channel";
        return finish();
    }

    cv::Mat work = result.edgeBinary.clone();
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(work, contours, options.retrievalMode, options.approximationMode);

    result.rectangles.reserve(contours.size());
    for (int i = 0; i < static_cast<int>(contours.size()); ++i) {
        ContourRectangle item = makeContourRectangle(i, contours[static_cast<size_t>(i)], options);
        if (item.accepted) {
            result.acceptedRectangles.push_back(item);
        } else {
            result.rejectedRectangles.push_back(item);
        }
        result.rectangles.push_back(std::move(item));
    }

    result.ok = true;
    result.message = result.acceptedRectangles.empty() ? "no accepted contour rectangles" : "ok";
    return finish();
}

ContourCoarseResult ContourCoarseMatcher::match(const TemplateModel& templateModel,
                                                const ImagePreprocessResult& preprocessResult,
                                                const ContourCoarseMatcherParam& options) const
{
    ShapeMatchParams params = params_;
    params.contourCoarse = options;
    ContourCoarseMatcher matcher(params);
    if (!preprocessResult.ok) {
        ContourCoarseResult result;
        result.message = "preprocess result is not ok";
        return result;
    }
    const cv::Mat edge = preprocessResult.level2.edgeBinary2.empty()
        ? preprocessResult.level2.edge2
        : preprocessResult.level2.edgeBinary2;
    return matcher.match(templateModel,
                         preprocessResult.pyramid.gray2,
                         edge,
                         preprocessResult.pyramid.geometry,
                         preprocessResult.pyramid.gray0.size(),
                         options);
}

ContourCoarseResult ContourCoarseMatcher::match(const TemplateModel& templateModel,
                                                const cv::Mat& gray2,
                                                const cv::Mat& edgeBinary2,
                                                const PyramidInfo& geometry,
                                                cv::Size imageSize0,
                                                const ContourCoarseMatcherParam& options) const
{
    (void)imageSize0;
    ShapeMatchParams params = params_;
    params.contourCoarse = options;
    ContourCoarseResult result = ContourCoarseMatcher(params).extractRectanglesFromEdgeBinary(gray2, edgeBinary2);
    if (!result.ok || !templateModel.isValid() || !geometry.isValid()) {
        return result;
    }

    std::vector<Candidate> candidates;
    candidates.reserve(result.acceptedRectangles.size());
    std::vector<std::vector<cv::Point>> contours;
    contours.resize(result.rectangles.size());
    for (const ContourRectangle& rectangle : result.rectangles) {
        if (rectangle.contourId >= 0) {
            if (rectangle.contourId >= static_cast<int>(contours.size())) {
                contours.resize(static_cast<size_t>(rectangle.contourId + 1));
            }
            contours[static_cast<size_t>(rectangle.contourId)] = rectangle.points;
        }
    }

    int id = 0;
    const Rectangle2f templateRect = templateModel.contourModel.rectangle2.isValid()
        ? templateModel.contourModel.rectangle2
        : templateModel.rectangle2;
    const double templateAngle = templateRect.isValid() ? templateRect.angleDeg : 0.0;
    const double templateRectArea = rectangle2Area(templateRect);
    constexpr double kChamferRectangle2AreaKeepRatio = 0.8;
    const double chamferAreaThreshold = templateRectArea * kChamferRectangle2AreaKeepRatio;
    std::set<QString> seenChamferRois;
    int skippedSmallForChamfer = 0;
    int skippedDuplicateForChamfer = 0;
    for (const ContourRectangle& rectangle : result.acceptedRectangles) {
        Candidate candidate;
        candidate.id = id++;
        candidate.contourId = rectangle.contourId;
        candidate.labelId = -1;
        candidate.contourGroupId = -1;
        candidate.rectL2 = rectangle.bbox;
        candidate.rect0 = Geometry::mapRectOutward(rectangle.bbox, geometry.level2ToLevel0);
        candidate.roi0 = candidate.rect0;
        candidate.centerL2 = rectangle.rect2.center;
        candidate.center0 = Geometry::mapPoint(candidate.centerL2, geometry.level2ToLevel0);
        candidate.rectangle2L2 = rectangle.rect2;
        candidate.rectangle2_0 = mapRectangle2ByCorners(rectangle.rect2, geometry.level2ToLevel0);
        candidate.area0 = rectangle2Area(candidate.rectangle2_0);
        candidate.bboxArea0 = static_cast<double>(candidate.rect0.width) * candidate.rect0.height;
        candidate.initPose0.x = candidate.center0.x;
        candidate.initPose0.y = candidate.center0.y;
        candidate.initPose0.angleDeg = Geometry::normalizeAngleDeg(candidate.rectangle2_0.angleDeg - templateAngle);
        candidate.initPose0.score = 0.0;
        candidate.initPose0.valid = true;
        if (templateRectArea > 0.0 && candidate.area0 < chamferAreaThreshold) {
            ++skippedSmallForChamfer;
            continue;
        }
        const QString dedupeKey = chamferDedupeKey(candidate);
        if (seenChamferRois.find(dedupeKey) != seenChamferRois.end()) {
            ++skippedDuplicateForChamfer;
            continue;
        }
        seenChamferRois.insert(dedupeKey);
        candidates.push_back(candidate);
    }
    if (candidates.empty()) {
        result.message = "no Rectangle2 candidates passed Chamfer area/dedupe filter";
        return result;
    }

    ImagePreprocessResult preprocess;
    preprocess.ok = true;
    preprocess.pyramid.gray2 = gray2;
    preprocess.pyramid.geometry = geometry;
    preprocess.level2.edgeBinary2 = edgeBinary2;
    if (params.contourCoarse.level2ResponseMode == Level2ResponseMode::LineModOrientationResponse
        || params.contourCoarse.level2ResponseMode == Level2ResponseMode::SoftLineMod360) {
        LineModLevel2Options lineModOptions;
        LineModLevel2Result lineMod = LineModLevel2Matcher(params).match(templateModel, preprocess, candidates, lineModOptions);
        result.candidatesWithLineModPose = std::move(lineMod.candidatesWithLineModPose);
        result.rejectedCandidates = std::move(lineMod.rejectedCandidates);
        result.lineModL2CandidateData = std::move(lineMod.candidateData);
        result.lineModL2Profile = std::move(lineMod.profile);
        if (!result.candidatesWithLineModPose.empty()) {
            result.message = "ok";
        } else if (!result.message.empty()) {
            result.message += "; ";
            result.message += lineMod.message;
        } else {
            result.message = lineMod.message;
        }
        result.message += QStringLiteral("; lineModInput=%1 skippedSmall=%2 skippedDuplicate=%3")
                              .arg(static_cast<int>(candidates.size()))
                              .arg(skippedSmallForChamfer)
                              .arg(skippedDuplicateForChamfer)
                              .toStdString();
    } else {
        ChamferLevel2Options chamferOptions;
        ChamferLevel2Result chamfer = ChamferLevel2Matcher(params).match(templateModel, preprocess, candidates, chamferOptions);
        result.candidatesWithChamferPose = std::move(chamfer.candidatesWithChamferPose);
        result.rejectedCandidates = std::move(chamfer.rejectedCandidates);
        result.chamferL2CandidateData = std::move(chamfer.candidateData);
        result.chamferL2Profile = std::move(chamfer.profile);
        if (!result.candidatesWithChamferPose.empty()) {
            result.message = "ok";
        } else if (!result.message.empty()) {
            result.message += "; ";
            result.message += chamfer.message;
        } else {
            result.message = chamfer.message;
        }
        result.message += QStringLiteral("; chamferInput=%1 skippedSmall=%2 skippedDuplicate=%3")
                              .arg(static_cast<int>(candidates.size()))
                              .arg(skippedSmallForChamfer)
                              .arg(skippedDuplicateForChamfer)
                              .toStdString();
    }
    return result;
}

bool contourCoarseMatcherSelfTest(QString* errorMessage)
{
    std::cout << "  simple rotated rectangle" << std::endl;
    if (!testSimpleRotatedRectangle(errorMessage)) {
        return false;
    }
    std::cout << "  small contour rejected" << std::endl;
    if (!testSmallContourRejected(errorMessage)) {
        return false;
    }
    std::cout << "  no grouping" << std::endl;
    if (!testNoGrouping(errorMessage)) {
        return false;
    }
    std::cout << "  no phase 5 to 8" << std::endl;
    if (!testNoPhase5To8(errorMessage)) {
        return false;
    }
    std::cout << "  debug overlay data" << std::endl;
    if (!testDebugOverlayData(errorMessage)) {
        return false;
    }
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

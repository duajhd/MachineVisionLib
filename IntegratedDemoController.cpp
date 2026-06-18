#include "IntegratedDemoController.h"

#include "ToolResultDisplayAdapter.h"
#include "VisionDisplay/VisionDisplayItem.h"
#include "VisionTools/Backend/DependencySelfTest.h"
#include "VisionTools/CaliperTool.h"
#include "VisionTools/FindCircleTool.h"
#include "VisionTools/FindEllipseTool.h"
#include "VisionTools/FindLineTool.h"
#include "VisionTools/ImageView.h"
#include "VisionTools/CircleFitter.h"
#include "VisionTools/LineFitter.h"
#include "VisionTools/Matching/CandidateGenerationTypes.h"
#include "VisionTools/Matching/ContourCoarseMatcher.h"
#include "VisionTools/Matching/FullResContourRTableVoter.h"
#include "VisionTools/Matching/GrayMatcher.h"
#include "VisionTools/Matching/ImagePreprocessor.h"
#include "VisionTools/Matching/PyramidShapeMatcher.h"
#include "VisionTools/Matching/ShapeMatchGeometry.h"
#include "VisionTools/Matching/ShapeMatchImageUtils.h"
#include "VisionTools/Matching/ShapeMatchV2.h"
#include "VisionTools/Matching/TemplateBuilder.h"

#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QFile>
#include <QFileInfo>
#include <QImageReader>
#include <QDebug>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLineF>
#include <QMap>
#include <QPainter>
#include <QPointF>
#include <QSaveFile>
#include <QStandardPaths>
#include <QUrl>
#include <QVariantList>
#include <QVariantMap>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <QStringList>
#include <utility>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

constexpr double pi = 3.14159265358979323846;
constexpr double lineAngleDeg = 8.0;
constexpr double lineCenterX = 260.0;
constexpr double lineCenterY = 300.0;
constexpr double circleCenterX = 560.0;
constexpr double circleCenterY = 320.0;
constexpr double circleRadius = 96.0;
constexpr double regressionCircleCenterX = 400.0;
constexpr double regressionCircleCenterY = 300.0;
constexpr double regressionCircleRadius = 120.0;
constexpr double ellipseCenterX = 400.0;
constexpr double ellipseCenterY = 300.0;
constexpr double ellipseRadiusA = 180.0;
constexpr double ellipseRadiusB = 90.0;
constexpr double ellipseAngleDeg = 25.0;
constexpr char findLineRegionToolId[] = "FindLineRegion_1";
constexpr char findCircleCalipersToolId[] = "FindCircleCalipers_1";
constexpr char findCircleGroundTruthToolId[] = "FindCircleVisionProGT";
constexpr char singleCaliperToolId[] = "SingleCaliperDebug_1";
constexpr char grayMatchToolId[] = "GrayMatch_1";
constexpr char shapeMatchToolId[] = "ShapeMatch_1";
constexpr char shapeMatchV2ToolId[] = "ShapeMatchV2_1";
constexpr double pyramidLevel3StrongEdgeLowScale = 1.5;
constexpr double pyramidLevel3StrongEdgeHighScale = 1.5;

constexpr double pyramidLevel3SimilarSideRatioMin = 0.75;
constexpr double pyramidLevel3SimilarSideRatioMax = 1.35;

VisionTools::RobustLossType robustLossFromName(const QString& lossType)
{
    if (lossType.compare(QStringLiteral("None"), Qt::CaseInsensitive) == 0) {
        return VisionTools::RobustLossType::None;
    }
    if (lossType.compare(QStringLiteral("Tukey"), Qt::CaseInsensitive) == 0) {
        return VisionTools::RobustLossType::Tukey;
    }
    return VisionTools::RobustLossType::Huber;
}

QString robustLossName(VisionTools::RobustLossType lossType)
{
    switch (lossType) {
    case VisionTools::RobustLossType::None:
        return QStringLiteral("None");
    case VisionTools::RobustLossType::Huber:
        return QStringLiteral("Huber");
    case VisionTools::RobustLossType::Tukey:
        return QStringLiteral("Tukey");
    }
    return QStringLiteral("Huber");
}

VisionTools::EdgePolarity edgePolarityFromName(const QString& name)
{
    if (name.compare(QStringLiteral("DarkToLight"), Qt::CaseInsensitive) == 0) {
        return VisionTools::EdgePolarity::DarkToLight;
    }
    if (name.compare(QStringLiteral("LightToDark"), Qt::CaseInsensitive) == 0) {
        return VisionTools::EdgePolarity::LightToDark;
    }
    return VisionTools::EdgePolarity::Any;
}

int intParam(const QVariantMap& params, const QString& key, int fallback)
{
    bool ok = false;
    const int value = params.value(key, fallback).toInt(&ok);
    return ok ? value : fallback;
}

double doubleParam(const QVariantMap& params, const QString& key, double fallback)
{
    bool ok = false;
    const double value = params.value(key, fallback).toDouble(&ok);
    return ok && std::isfinite(value) ? value : fallback;
}

bool boolParam(const QVariantMap& params, const QString& key, bool fallback)
{
    return params.contains(key) ? params.value(key).toBool() : fallback;
}

VisionTools::Matching::ShapeMatch::ThresholdMode thresholdModeFromUiIndex(int index)
{
    using namespace VisionTools::Matching::ShapeMatch;
    if (index == 1) {
        return ThresholdMode::Otsu;
    }
    if (index == 2) {
        return ThresholdMode::Adaptive;
    }
    return ThresholdMode::Fixed;
}

bool isDirectGray8Image(const QImage& image)
{
    return image.format() == QImage::Format_Grayscale8
        || image.format() == QImage::Format_Indexed8;
}

cv::Mat grayQImageToMat(const QImage& image)
{
    if (image.isNull()) {
        return {};
    }
    if (!isDirectGray8Image(image)) {
        return {};
    }

    cv::Mat mat(image.height(),
                image.width(),
                CV_8UC1,
                const_cast<uchar*>(image.constBits()),
                image.bytesPerLine());
    return mat.clone();
}

cv::Rect axisAlignedRectFromRectangle2(const VisionTools::Matching::ShapeMatch::Rectangle2f& rect)
{
    if (!rect.isValid()) {
        return {};
    }
    const std::vector<cv::Point2f> corners = VisionTools::Matching::ShapeMatch::rectangle2Corners(rect);
    if (corners.size() != 4) {
        return {};
    }
    float left = corners.front().x;
    float top = corners.front().y;
    float right = corners.front().x;
    float bottom = corners.front().y;
    for (const cv::Point2f& p : corners) {
        left = std::min(left, p.x);
        top = std::min(top, p.y);
        right = std::max(right, p.x);
        bottom = std::max(bottom, p.y);
    }
    const int x0 = static_cast<int>(std::floor(left));
    const int y0 = static_cast<int>(std::floor(top));
    const int x1 = static_cast<int>(std::ceil(right));
    const int y1 = static_cast<int>(std::ceil(bottom));
    return {x0, y0, std::max(0, x1 - x0), std::max(0, y1 - y0)};
}

QString shapeMatchReportDir()
{
    QString baseDir = QDir::currentPath();
    QDir dir(baseDir);
    dir.mkpath(QStringLiteral("shape_match/reports"));
    return dir.filePath(QStringLiteral("shape_match/reports"));
}

QString toolReportDir()
{
    QString baseDir = QDir::currentPath();
    QDir dir(baseDir);
    dir.mkpath(QStringLiteral("tool_reports"));
    return dir.filePath(QStringLiteral("tool_reports"));
}

VisionTools::Matching::ShapeMatch::ShapeMatchParams uiShapeMatchParams(const QVariantMap& overrides = QVariantMap())
{
    using namespace VisionTools::Matching::ShapeMatch;

    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    params.normalize();
    params.enableDebug = true;
    params.segmentation.thresholdLow = intParam(overrides, QStringLiteral("thresholdLow"), 20);
    params.segmentation.thresholdHigh = intParam(overrides, QStringLiteral("thresholdHigh"), 255);
    params.segmentation.morphOpenSize = intParam(overrides, QStringLiteral("morphOpenSize"), 0);
    params.segmentation.morphCloseSize = intParam(overrides, QStringLiteral("morphCloseSize"), 0);
    params.segmentation.invert = boolParam(overrides, QStringLiteral("invert"), false);
    params.segmentation.mode = thresholdModeFromUiIndex(intParam(overrides, QStringLiteral("thresholdMode"), 0));
    params.templateEdge.cannyLow = doubleParam(overrides, QStringLiteral("cannyLow"), params.templateEdge.cannyLow);
    params.templateEdge.cannyHigh = doubleParam(overrides, QStringLiteral("cannyHigh"), params.templateEdge.cannyHigh);
    params.templateEdge.gaussianSigma = doubleParam(overrides, QStringLiteral("gaussianSigma"), params.templateEdge.gaussianSigma);
    params.templateEdge.minEdgePointCount = intParam(overrides, QStringLiteral("minEdgePointCount"), params.templateEdge.minEdgePointCount);
    params.level2Edge.cannyLow = params.templateEdge.cannyLow;
    params.level2Edge.cannyHigh = params.templateEdge.cannyHigh;
    params.level2Edge.gaussianSigma = params.templateEdge.gaussianSigma;
    params.level2Edge.minEdgePointCount = params.templateEdge.minEdgePointCount;
    params.candidateFilter.foregroundAreaRatioMin = 0.03;
    params.candidateFilter.foregroundAreaRatioMax = 30.0;
    params.candidateFilter.bboxAreaRatioMin = 0.01;
    params.candidateFilter.bboxAreaRatioMax = 1000.0;
    params.candidateFilter.aspectRatioMin = 0.03;
    params.candidateFilter.aspectRatioMax = 30.0;
    params.candidateFilter.fillRatioMin = 0.01;
    params.candidateFilter.fillRatioMax = 30.0;
    params.candidateFilter.obbLongSideRatioMax = 1000.0;
    params.candidateFilter.obbShortSideRatioMax = 1000.0;
    params.candidateFilter.obbAreaRatioMax = 1000000.0;
    params.candidateFilter.obbLongSideRatioMaxHard = 1000.0;
    params.candidateFilter.obbShortSideRatioMaxHard = 1000.0;
    params.candidateFilter.obbAreaRatioMaxHard = 1000000.0;
    params.candidateFilter.maxCandidates = 1000;
    params.contourCoarse.maxContourCandidates = 1000;
    params.roi.fixedPadding = 20;
    params.roi.paddingRatio = 0.08;
    params.response.coarseAngleStepDeg = 15;
    params.response.fineAngleStepDeg = 2;
    params.response.fineAngleRangeDeg = 6;
    params.response.maxTemplatePointsForResponse = 1000;
    params.response.keepBestResponseMap = true;
    params.normalize();
    return params;
}

VisionTools::Matching::ShapeMatchV2::Options uiShapeMatchV2Options(const QVariantMap& overrides = QVariantMap())
{
    VisionTools::Matching::ShapeMatchV2::Options options;
    options.numFeatures = intParam(overrides, QStringLiteral("v2NumFeatures"), options.numFeatures);
    options.weakThreshold = intParam(overrides, QStringLiteral("v2WeakThreshold"),
                                     intParam(overrides, QStringLiteral("cannyLow"), options.weakThreshold));
    options.strongThreshold = intParam(overrides, QStringLiteral("v2StrongThreshold"),
                                       intParam(overrides, QStringLiteral("cannyHigh"), options.strongThreshold));
    options.nmsKernelSize = intParam(overrides, QStringLiteral("v2NmsKernelSize"), options.nmsKernelSize);
    options.spreadT = intParam(overrides, QStringLiteral("v2SpreadT"), options.spreadT);
    options.minFeatureDistance = intParam(overrides, QStringLiteral("v2MinFeatureDistance"), options.minFeatureDistance);
    options.stride = intParam(overrides, QStringLiteral("v2Stride"), options.stride);
    options.similarityThreshold = doubleParam(overrides, QStringLiteral("v2SimilarityThreshold"), options.similarityThreshold);
    options.enableDebug = boolParam(overrides, QStringLiteral("v2EnableDebug"), true);
    options.normalize();
    return options;
}

cv::Mat buildShapeMatchV2ForegroundMask(const cv::Mat& grayRoi, const QVariantMap& uiParams)
{
    using namespace VisionTools::Matching::ShapeMatch;

    if (grayRoi.empty() || grayRoi.type() != CV_8UC1) {
        return {};
    }
    const ShapeMatchParams params = uiShapeMatchParams(uiParams);
    cv::Mat mask;
    if (params.segmentation.mode == ThresholdMode::Otsu) {
        cv::threshold(grayRoi, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    } else if (params.segmentation.mode == ThresholdMode::Adaptive) {
        cv::adaptiveThreshold(grayRoi, mask, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY, 31, 5);
    } else {
        cv::inRange(grayRoi, cv::Scalar(params.segmentation.thresholdLow), cv::Scalar(params.segmentation.thresholdHigh), mask);
    }
    if (params.segmentation.invert) {
        cv::bitwise_not(mask, mask);
    }
    auto normalizeOddKernel = [](int value) {
        if (value <= 0) {
            return 0;
        }
        return value | 1;
    };
    const int openSize = normalizeOddKernel(params.segmentation.morphOpenSize);
    const int closeSize = normalizeOddKernel(params.segmentation.morphCloseSize);
    if (openSize > 0) {
        const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(openSize, openSize));
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
    }
    if (closeSize > 0) {
        const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(closeSize, closeSize));
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    }
    return mask;
}

struct ShapeMatchV2Region
{
    cv::Mat mask;
    std::vector<cv::Point> contour;
    cv::Rect bbox;
    int area = 0;
    bool valid = false;
};

ShapeMatchV2Region largestShapeMatchV2Region(const cv::Mat& mask)
{
    ShapeMatchV2Region region;
    if (mask.empty() || mask.size().area() <= 0 || mask.channels() != 1) {
        return region;
    }

    cv::Mat binary;
    cv::compare(mask, 0, binary, cv::CMP_GT);

    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int labelCount = cv::connectedComponentsWithStats(binary, labels, stats, centroids, 8, CV_32S);
    int bestLabel = -1;
    int bestArea = 0;
    for (int label = 1; label < labelCount; ++label) {
        const int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if (area > bestArea) {
            bestArea = area;
            bestLabel = label;
        }
    }
    if (bestLabel < 0 || bestArea <= 0) {
        return region;
    }

    cv::Mat bestLabelMask;
    cv::compare(labels, bestLabel, bestLabelMask, cv::CMP_EQ);
    region.mask = cv::Mat::zeros(mask.size(), CV_8UC1);
    region.mask.setTo(255, bestLabelMask);
    region.area = bestArea;
    region.bbox = cv::Rect(stats.at<int>(bestLabel, cv::CC_STAT_LEFT),
                           stats.at<int>(bestLabel, cv::CC_STAT_TOP),
                           stats.at<int>(bestLabel, cv::CC_STAT_WIDTH),
                           stats.at<int>(bestLabel, cv::CC_STAT_HEIGHT));

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(region.mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    auto bestContour = std::max_element(contours.begin(), contours.end(), [](const auto& a, const auto& b) {
        return std::abs(cv::contourArea(a)) < std::abs(cv::contourArea(b));
    });
    if (bestContour == contours.end() || bestContour->size() < 2) {
        return region;
    }

    region.contour = *bestContour;
    region.valid = true;
    return region;
}

void addShapeMatchV2ContourOverlay(VisionDisplay::VisionDisplayItem* display,
                                   const QString& overlayId,
                                   const std::vector<cv::Point>& contour,
                                   const QPointF& imageOffset)
{
    if (!display || contour.size() < 2) {
        return;
    }

    constexpr int kMaxOverlayPoints = 2500;
    const int step = contour.size() > static_cast<size_t>(kMaxOverlayPoints)
        ? static_cast<int>(std::ceil(static_cast<double>(contour.size()) / kMaxOverlayPoints))
        : 1;

    VisionDisplay::VisionDisplayOverlayData overlay;
    VisionDisplay::OverlayPolyline polyline;
    polyline.color = QColor(255, 190, 40);
    polyline.width = 2.0;
    polyline.points.reserve(static_cast<qsizetype>(std::min<int>(kMaxOverlayPoints, static_cast<int>(contour.size())) + 1));
    for (int i = 0; i < static_cast<int>(contour.size()) && polyline.points.size() < kMaxOverlayPoints; i += step) {
        const cv::Point& point = contour[static_cast<size_t>(i)];
        polyline.points.push_back(QPointF(imageOffset.x() + point.x, imageOffset.y() + point.y));
    }
    if (polyline.points.size() >= 2) {
        polyline.points.push_back(polyline.points.front());
        overlay.polylines.push_back(polyline);
    }
    display->setOverlayData(overlayId, overlay);
}

cv::Mat makeShapeMatchGlobalEdgeImage(const cv::Mat& gray0,
                                      const VisionTools::Matching::ShapeMatch::EdgeExtractParam& edgeParams)
{
    if (gray0.empty() || gray0.type() != CV_8UC1) {
        return {};
    }

    cv::Mat input = gray0;
    cv::Mat blurred;
    if (edgeParams.gaussianSigma > 0.0) {
        cv::GaussianBlur(gray0, blurred, cv::Size(), edgeParams.gaussianSigma, edgeParams.gaussianSigma);
        input = blurred;
    }

    const int aperture = edgeParams.sobelAperture == 5 || edgeParams.sobelAperture == 7 ? edgeParams.sobelAperture : 3;
    cv::Mat edge;
    cv::Canny(input,
              edge,
              std::max(0.0, edgeParams.cannyLow),
              std::max(edgeParams.cannyLow + 1.0, edgeParams.cannyHigh),
              aperture,
              edgeParams.useL2Gradient);
    cv::Mat binary;
    cv::threshold(edge, binary, 0, 255, cv::THRESH_BINARY);
    return binary;
}

QImage matToQImageCopy(const cv::Mat& input)
{
    if (input.empty()) {
        return {};
    }

    cv::Mat mat8;
    if (input.depth() == CV_8U) {
        mat8 = input;
    } else {
        double minValue = 0.0;
        double maxValue = 0.0;
        cv::minMaxLoc(input.reshape(1), &minValue, &maxValue);
        if (std::isfinite(minValue) && std::isfinite(maxValue) && maxValue > minValue) {
            input.convertTo(mat8, CV_8U, 255.0 / (maxValue - minValue), -255.0 * minValue / (maxValue - minValue));
        } else {
            input.convertTo(mat8, CV_8U);
        }
    }

    if (mat8.channels() == 1) {
        return QImage(mat8.data,
                      mat8.cols,
                      mat8.rows,
                      static_cast<int>(mat8.step),
                      QImage::Format_Grayscale8)
            .copy();
    }
    if (mat8.channels() == 3) {
        cv::Mat rgb;
        cv::cvtColor(mat8, rgb, cv::COLOR_BGR2RGB);
        return QImage(rgb.data,
                      rgb.cols,
                      rgb.rows,
                      static_cast<int>(rgb.step),
                      QImage::Format_RGB888)
            .copy();
    }
    if (mat8.channels() == 4) {
        cv::Mat rgba;
        cv::cvtColor(mat8, rgba, cv::COLOR_BGRA2RGBA);
        return QImage(rgba.data,
                      rgba.cols,
                      rgba.rows,
                      static_cast<int>(rgba.step),
                      QImage::Format_RGBA8888)
            .copy();
    }
    return {};
}

bool saveMatPng(const QString& path, const cv::Mat& mat, QString* errorMessage)
{
    const QImage image = matToQImageCopy(mat);
    if (image.isNull()) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("empty or unsupported image");
        }
        return false;
    }
    if (!image.save(path, "PNG")) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("QImage::save failed");
        }
        return false;
    }
    return true;
}

bool saveMatBmp(const QString& path, const cv::Mat& mat, QString* errorMessage)
{
    const QImage image = matToQImageCopy(mat);
    if (image.isNull()) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("empty or unsupported image");
        }
        return false;
    }
    if (!image.save(path, "BMP")) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("QImage::save failed");
        }
        return false;
    }
    return true;
}

struct PyramidLevel3DebugImages
{
    cv::Mat gray3;
    cv::Mat edgeBinary3;
    cv::Mat edgeSearchRoi3;
    int searchRoiCount = 0;
};

bool level3RatioInRange(double value, double reference, double minRatio, double maxRatio)
{
    if (!std::isfinite(value) || !std::isfinite(reference) || reference <= 1.0e-9) {
        return false;
    }
    const double ratio = value / reference;
    return ratio >= minRatio && ratio <= maxRatio;
}

bool level3RectangleSizeSimilar(const VisionTools::Matching::ShapeMatch::Rectangle2f& candidate,
                                const VisionTools::Matching::ShapeMatch::Rectangle2f& reference)
{
    using namespace VisionTools::Matching::ShapeMatch;
    return candidate.isValid()
        && reference.isValid()
        && level3RatioInRange(rectangle2LongSide(candidate),
                              rectangle2LongSide(reference),
                              pyramidLevel3SimilarSideRatioMin,
                              pyramidLevel3SimilarSideRatioMax)
        && level3RatioInRange(rectangle2ShortSide(candidate),
                              rectangle2ShortSide(reference),
                              pyramidLevel3SimilarSideRatioMin,
                              pyramidLevel3SimilarSideRatioMax);
}

PyramidLevel3DebugImages makePyramidLevel3DebugImages(
    const cv::Mat& gray0,
    const VisionTools::Matching::ShapeMatch::ShapeMatchParams& params,
    const VisionTools::Matching::ShapeMatch::TemplateModel& templateModel,
    const VisionTools::Matching::ShapeMatch::PyramidShapeMatchOptions& options)
{
    using namespace VisionTools::Matching::ShapeMatch;

    PyramidLevel3DebugImages images;
    if (gray0.empty() || gray0.type() != CV_8UC1) {
        return images;
    }

    cv::Mat current = gray0;
    for (int level = 1; level <= 3; ++level) {
        const cv::Size nextSize(std::max(1, (current.cols + 1) / 2),
                                std::max(1, (current.rows + 1) / 2));
        cv::Mat next;
        cv::resize(current, next, nextSize, 0.0, 0.0, cv::INTER_AREA);
        current = std::move(next);
    }
    images.gray3 = current;

    cv::Mat blurred;
    const cv::Mat edgeInput = [&]() -> cv::Mat {
        if (params.contourCoarse.gaussianSigma > 0.0) {
            cv::GaussianBlur(images.gray3, blurred, cv::Size(3, 3), params.contourCoarse.gaussianSigma);
            return blurred;
        }
        return images.gray3;
    }();

    const double cannyLow = params.contourCoarse.cannyLow * pyramidLevel3StrongEdgeLowScale;
    const double cannyHigh = params.contourCoarse.cannyHigh * pyramidLevel3StrongEdgeHighScale;
    cv::Canny(edgeInput, images.edgeBinary3, cannyLow, cannyHigh);

    cv::Mat gx;
    cv::Mat gy;
    cv::Mat gradMag;
    cv::Sobel(edgeInput, gx, CV_32F, 1, 0, 3);
    cv::Sobel(edgeInput, gy, CV_32F, 0, 1, 3);
    cv::magnitude(gx, gy, gradMag);
    for (int y = 0; y < images.edgeBinary3.rows; ++y) {
        uchar* edgeRow = images.edgeBinary3.ptr<uchar>(y);
        const float* magRow = gradMag.ptr<float>(y);
        for (int x = 0; x < images.edgeBinary3.cols; ++x) {
            if (edgeRow[x] != 0 && magRow[x] < cannyHigh) {
                edgeRow[x] = 0;
            }
        }
    }

    cv::cvtColor(images.edgeBinary3, images.edgeSearchRoi3, cv::COLOR_GRAY2BGR);
    if (!templateModel.isValid()) {
        return images;
    }

    const Rectangle2f templateRect0 = templateModel.rectangle2.isValid()
        ? templateModel.rectangle2
        : makeRectangle2FromAxisAlignedRect(templateModel.bbox0);
    const Scale2D level0ToLevel3{static_cast<double>(images.gray3.cols) / std::max(1, gray0.cols),
                                 static_cast<double>(images.gray3.rows) / std::max(1, gray0.rows)};
    const Rectangle2f templateRect3 = mapRectangle2ByCorners(templateRect0, level0ToLevel3);
    const double templateAreaL3 = rectangle2Area(templateRect0) * level0ToLevel3.areaScale();
    const double minAreaL3 = templateAreaL3 * options.minLevel3RectangleAreaRatio;

    cv::Mat edgeWork = images.edgeBinary3.clone();
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(edgeWork, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (const std::vector<cv::Point>& contour : contours) {
        if (contour.size() < 5) {
            continue;
        }
        const cv::Rect quickBox = cv::boundingRect(contour);
        if (quickBox.area() < minAreaL3 * options.level3FastRejectAreaRatio) {
            continue;
        }
        const Rectangle2f rect = makeRectangle2FromMinAreaRect(cv::minAreaRect(contour));
        if (!rect.isValid() || rectangle2Area(rect) < minAreaL3) {
            continue;
        }
        const std::vector<cv::Point2f> corners = rectangle2Corners(rect);
        const cv::Rect roi = Geometry::clipRect(cv::boundingRect(corners), images.gray3.size());
        if (roi.empty()) {
            continue;
        }
        for (int i = 0; i < static_cast<int>(corners.size()); ++i) {
            const cv::Point2f& a = corners[static_cast<size_t>(i)];
            const cv::Point2f& b = corners[static_cast<size_t>((i + 1) % corners.size())];
            cv::line(images.edgeSearchRoi3,
                     cv::Point(cvRound(a.x), cvRound(a.y)),
                     cv::Point(cvRound(b.x), cvRound(b.y)),
                     cv::Scalar(0, 255, 0),
                     1,
                     cv::LINE_AA);
        }
        if (level3RectangleSizeSimilar(rect, templateRect3)) {
            cv::circle(images.edgeSearchRoi3,
                       cv::Point(cvRound(rect.center.x), cvRound(rect.center.y)),
                       2,
                       cv::Scalar(255, 200, 40),
                       cv::FILLED,
                       cv::LINE_AA);
        }
        ++images.searchRoiCount;
    }
    return images;
}

void drawRectangle2(cv::Mat& canvas,
                    const VisionTools::Matching::ShapeMatch::Rectangle2f& rect,
                    const cv::Scalar& color,
                    int thickness)
{
    if (canvas.empty() || !rect.isValid()) {
        return;
    }
    const std::vector<cv::Point2f> corners = VisionTools::Matching::ShapeMatch::rectangle2Corners(rect);
    if (corners.size() != 4) {
        return;
    }
    for (int i = 0; i < 4; ++i) {
        const cv::Point2f& a = corners[static_cast<size_t>(i)];
        const cv::Point2f& b = corners[static_cast<size_t>((i + 1) % 4)];
        cv::line(canvas,
                 cv::Point(cvRound(a.x), cvRound(a.y)),
                 cv::Point(cvRound(b.x), cvRound(b.y)),
                 color,
                 thickness,
                 cv::LINE_AA);
    }
}

cv::Mat makeRectangle2Visualization(const cv::Mat& gray2,
                                    const VisionTools::Matching::ShapeMatch::ContourCoarseResult& contourCoarse)
{
    if (gray2.empty()) {
        return {};
    }

    cv::Mat gray8;
    if (gray2.type() == CV_8UC1) {
        gray8 = gray2;
    } else {
        gray2.convertTo(gray8, CV_8U);
    }
    cv::Mat canvas;
    cv::cvtColor(gray8, canvas, cv::COLOR_GRAY2BGR);

    for (const auto& rectangle : contourCoarse.rejectedRectangles) {
        drawRectangle2(canvas, rectangle.rect2, cv::Scalar(80, 80, 255), 1);
    }
    for (const auto& rectangle : contourCoarse.acceptedRectangles) {
        drawRectangle2(canvas, rectangle.rect2, cv::Scalar(80, 220, 120), 2);
    }
    for (const auto& rectangle : contourCoarse.rectangles) {
        if (!rectangle.accepted) {
            continue;
        }
        cv::circle(canvas,
                   cv::Point(cvRound(rectangle.rect2.center.x), cvRound(rectangle.rect2.center.y)),
                   2,
                   cv::Scalar(255, 190, 40),
                   cv::FILLED,
                   cv::LINE_AA);
    }
    return canvas;
}

QJsonObject saveShapeMatchV1Visualizations(const cv::Mat& gray0,
                                           const VisionTools::Matching::ShapeMatch::ShapeMatchParams& params,
                                           const VisionTools::Matching::ShapeMatch::ImagePreprocessResult& preprocess,
                                           const VisionTools::Matching::ShapeMatch::ContourCoarseResult& contourCoarse)
{
    Q_UNUSED(gray0)
    Q_UNUSED(params)
    Q_UNUSED(preprocess)
    Q_UNUSED(contourCoarse)
    QJsonObject files;
    files.insert(QStringLiteral("enabled"), false);
    files.insert(QStringLiteral("message"), QStringLiteral("image saving disabled"));
    return files;
}

QRect normalizedImageRect(double x, double y, double width, double height, const QSize& imageSize)
{
    const QRect roi(static_cast<int>(std::round(x)),
                    static_cast<int>(std::round(y)),
                    static_cast<int>(std::round(width)),
                    static_cast<int>(std::round(height)));
    return roi.normalized().intersected(QRect(0, 0, imageSize.width(), imageSize.height()));
}

void addRotatedRectOverlay(VisionDisplay::VisionDisplayItem* display,
                           const QString& toolId,
                           const QString& prefix,
                           const VisionTools::Matching::ShapeMatch::Pose2D& pose,
                           const QSizeF& size,
                           int red,
                           int green,
                           int blue)
{
    if (!display || !pose.valid || size.width() <= 0.0 || size.height() <= 0.0) {
        return;
    }

    using namespace VisionTools::Matching::ShapeMatch;

    const float halfW = static_cast<float>(size.width() * 0.5);
    const float halfH = static_cast<float>(size.height() * 0.5);
    const std::array<cv::Point2f, 4> local = {
        cv::Point2f(-halfW, -halfH),
        cv::Point2f(halfW, -halfH),
        cv::Point2f(halfW, halfH),
        cv::Point2f(-halfW, halfH)
    };

    std::array<cv::Point2f, 4> pts;
    for (int i = 0; i < 4; ++i) {
        pts[static_cast<size_t>(i)] = Geometry::transformPoint(local[static_cast<size_t>(i)], pose);
    }
    for (int i = 0; i < 4; ++i) {
        const auto& a = pts[static_cast<size_t>(i)];
        const auto& b = pts[static_cast<size_t>((i + 1) % 4)];
        display->addToolLine(toolId,
                             QStringLiteral("%1_edge_%2").arg(prefix).arg(i),
                             a.x,
                             a.y,
                             b.x,
                             b.y,
                             red,
                             green,
                             blue);
    }
}

void addTemplateContourOverlay(VisionDisplay::VisionDisplayItem* display,
                               const QString& overlayId,
                               const VisionTools::Matching::ShapeMatch::TemplateModel& model)
{
    if (!display || !model.isValid()) {
        return;
    }

    constexpr int kMaxTemplateOverlayContours = 128;
    constexpr int kMaxTemplateOverlayPoints = 2500;
    VisionDisplay::VisionDisplayOverlayData overlay;
    int contourCount = 0;
    int totalPointCount = 0;
    for (const std::vector<int>& contour : model.contours) {
        if (contour.size() < 2) {
            continue;
        }
        if (contourCount >= kMaxTemplateOverlayContours || totalPointCount >= kMaxTemplateOverlayPoints) {
            break;
        }
        VisionDisplay::OverlayPolyline polyline;
        polyline.color = QColor(80, 220, 120);
        polyline.width = 1.8;
        const int remaining = std::max(1, kMaxTemplateOverlayPoints - totalPointCount);
        const int step = contour.size() > static_cast<size_t>(remaining)
            ? static_cast<int>(std::ceil(static_cast<double>(contour.size()) / remaining))
            : 1;
        polyline.points.reserve(static_cast<qsizetype>(std::min<int>(remaining, static_cast<int>(contour.size()))));
        for (int i = 0; i < static_cast<int>(contour.size()) && totalPointCount < kMaxTemplateOverlayPoints; i += step) {
            const int pointIndex = contour[static_cast<size_t>(i)];
            if (pointIndex < 0 || pointIndex >= static_cast<int>(model.points.size())) {
                continue;
            }
            const cv::Point2f imagePoint = model.points[static_cast<size_t>(pointIndex)].p + model.center0;
            polyline.points.push_back(QPointF(imagePoint.x, imagePoint.y));
            ++totalPointCount;
        }
        if (polyline.points.size() >= 2) {
            polyline.points.push_back(polyline.points.front());
        }
        if (polyline.points.size() >= 2) {
            overlay.polylines.push_back(polyline);
            ++contourCount;
        }
    }
    display->setOverlayData(overlayId, overlay);
}

QJsonObject rectToJson(const QRect& rect)
{
    QJsonObject object;
    object.insert(QStringLiteral("x"), rect.x());
    object.insert(QStringLiteral("y"), rect.y());
    object.insert(QStringLiteral("width"), rect.width());
    object.insert(QStringLiteral("height"), rect.height());
    return object;
}

QJsonObject cvRectToJson(const cv::Rect& rect)
{
    QJsonObject object;
    object.insert(QStringLiteral("x"), rect.x);
    object.insert(QStringLiteral("y"), rect.y);
    object.insert(QStringLiteral("width"), rect.width);
    object.insert(QStringLiteral("height"), rect.height);
    return object;
}

QJsonObject poseToJson(const VisionTools::Matching::ShapeMatch::Pose2D& pose)
{
    QJsonObject object;
    object.insert(QStringLiteral("valid"), pose.valid);
    object.insert(QStringLiteral("x"), pose.x);
    object.insert(QStringLiteral("y"), pose.y);
    object.insert(QStringLiteral("angleDeg"), pose.angleDeg);
    object.insert(QStringLiteral("score"), pose.score);
    return object;
}

QJsonObject pointToJson(const QPointF& point)
{
    QJsonObject object;
    object.insert(QStringLiteral("x"), point.x());
    object.insert(QStringLiteral("y"), point.y());
    return object;
}

QJsonObject rectFToJson(const QRectF& rect)
{
    QJsonObject object;
    object.insert(QStringLiteral("x"), rect.x());
    object.insert(QStringLiteral("y"), rect.y());
    object.insert(QStringLiteral("width"), rect.width());
    object.insert(QStringLiteral("height"), rect.height());
    return object;
}

bool readDoubleField(const QJsonObject& object, const QString& key, double* value)
{
    const QJsonValue jsonValue = object.value(key);
    if (!jsonValue.isDouble()) {
        return false;
    }
    *value = jsonValue.toDouble();
    return std::isfinite(*value);
}

bool parseRectFObject(const QJsonObject& object, QRectF* rect)
{
    double x = 0.0;
    double y = 0.0;
    double width = 0.0;
    double height = 0.0;
    if (!readDoubleField(object, QStringLiteral("x"), &x)
        || !readDoubleField(object, QStringLiteral("y"), &y)
        || !readDoubleField(object, QStringLiteral("width"), &width)
        || !readDoubleField(object, QStringLiteral("height"), &height)) {
        return false;
    }
    *rect = QRectF(x, y, width, height);
    return rect->isValid();
}

bool parsePointFObject(const QJsonObject& object, QPointF* point)
{
    double x = 0.0;
    double y = 0.0;
    if (!readDoubleField(object, QStringLiteral("x"), &x)
        || !readDoubleField(object, QStringLiteral("y"), &y)) {
        return false;
    }
    *point = QPointF(x, y);
    return true;
}

bool parseShapeGroundTruthDocument(const QJsonDocument& document,
                                   const QString& path,
                                   ShapeGroundTruthData* groundTruth,
                                   QString* errorMessage)
{
    if (!document.isObject()) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("root JSON value is not an object");
        }
        return false;
    }

    const QJsonObject root = document.object();
    ShapeGroundTruthData parsed;
    parsed.path = path;
    parsed.schema = root.value(QStringLiteral("schema")).toString();
    parsed.imagePath = root.value(QStringLiteral("image")).toString();
    parsed.templateName = root.value(QStringLiteral("template")).toString();
    parsed.source = root.value(QStringLiteral("source")).toString();

    const QJsonObject training = root.value(QStringLiteral("training")).toObject();
    if (!parseRectFObject(training.value(QStringLiteral("roi")).toObject(), &parsed.trainingRoi)) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("training.roi is missing or invalid");
        }
        return false;
    }
    const QJsonObject origin = training.value(QStringLiteral("origin")).toObject();
    if (!parsePointFObject(origin, &parsed.trainingOrigin)) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("training.origin is missing or invalid");
        }
        return false;
    }
    parsed.trainingOriginKind = origin.value(QStringLiteral("kind")).toString();

    const QJsonArray instances = root.value(QStringLiteral("instances")).toArray();
    if (instances.isEmpty()) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("instances is empty");
        }
        return false;
    }

    parsed.instances.reserve(static_cast<size_t>(instances.size()));
    for (const QJsonValue& value : instances) {
        const QJsonObject item = value.toObject();
        ShapeGroundTruthInstance instance;
        instance.id = item.value(QStringLiteral("id")).toString();
        if (!readDoubleField(item, QStringLiteral("x"), &instance.x)
            || !readDoubleField(item, QStringLiteral("y"), &instance.y)
            || !readDoubleField(item, QStringLiteral("theta_deg"), &instance.thetaDeg)) {
            if (errorMessage) {
                *errorMessage = QStringLiteral("instance %1 is missing x/y/theta_deg")
                                    .arg(instance.id.isEmpty() ? QStringLiteral("<unknown>") : instance.id);
            }
            return false;
        }
        instance.scale = item.value(QStringLiteral("scale")).toDouble(1.0);
        instance.score = item.value(QStringLiteral("score")).toDouble(0.0);
        parsed.instances.push_back(instance);
    }

    parsed.valid = true;
    *groundTruth = std::move(parsed);
    return true;
}

QJsonObject shapeGroundTruthToJson(const ShapeGroundTruthData& groundTruth)
{
    QJsonObject object;
    object.insert(QStringLiteral("valid"), groundTruth.valid);
    object.insert(QStringLiteral("path"), groundTruth.path);
    object.insert(QStringLiteral("schema"), groundTruth.schema);
    object.insert(QStringLiteral("image"), groundTruth.imagePath);
    object.insert(QStringLiteral("template"), groundTruth.templateName);
    object.insert(QStringLiteral("source"), groundTruth.source);
    object.insert(QStringLiteral("trainingRoi"), rectFToJson(groundTruth.trainingRoi));
    object.insert(QStringLiteral("trainingOrigin"), pointToJson(groundTruth.trainingOrigin));
    object.insert(QStringLiteral("trainingOriginKind"), groundTruth.trainingOriginKind);
    object.insert(QStringLiteral("instanceCount"), static_cast<int>(groundTruth.instances.size()));
    return object;
}

QJsonObject groundTruthInstanceToJson(const ShapeGroundTruthInstance& instance)
{
    QJsonObject object;
    object.insert(QStringLiteral("id"), instance.id);
    object.insert(QStringLiteral("x"), instance.x);
    object.insert(QStringLiteral("y"), instance.y);
    object.insert(QStringLiteral("thetaDeg"), instance.thetaDeg);
    object.insert(QStringLiteral("scale"), instance.scale);
    object.insert(QStringLiteral("score"), instance.score);
    return object;
}

QString defaultShapeMatchReportPath()
{
    return QDir(shapeMatchReportDir()).filePath(QStringLiteral("latest_ui_coarse_match_report.json"));
}

QString defaultShapeMatchV2ReportPath()
{
    return QDir(shapeMatchReportDir()).filePath(QStringLiteral("latest_ui_coarse_match_v2_report.json"));
}

bool saveJsonObject(const QString& path, const QJsonObject& object, QString* errorMessage)
{
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        if (errorMessage) {
            *errorMessage = file.errorString();
        }
        return false;
    }
    file.write(QJsonDocument(object).toJson(QJsonDocument::Indented));
    if (!file.commit()) {
        if (errorMessage) {
            *errorMessage = file.errorString();
        }
        return false;
    }
    return true;
}

bool saveCoarseFailureReport(const QString& message,
                             const QImage& image,
                             const QRect& templateRoi,
                             bool hasTemplate,
                             QString* reportPath,
                             QString* errorMessage)
{
    QJsonObject report;
    report.insert(QStringLiteral("type"), QStringLiteral("ShapeMatchUiCoarseRunReport"));
    report.insert(QStringLiteral("version"), 1);
    report.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    report.insert(QStringLiteral("ok"), false);
    report.insert(QStringLiteral("message"), message);
    report.insert(QStringLiteral("imageWidth"), image.isNull() ? 0 : image.width());
    report.insert(QStringLiteral("imageHeight"), image.isNull() ? 0 : image.height());
    report.insert(QStringLiteral("hasTemplate"), hasTemplate);
    report.insert(QStringLiteral("templateRoi0"), rectToJson(templateRoi));
    const QString path = defaultShapeMatchReportPath();
    if (reportPath) {
        *reportPath = path;
    }
    QString error;
    const bool ok = saveJsonObject(path, report, &error);
    if (!ok && errorMessage) {
        *errorMessage = error;
    }
    return ok;
}

QString defaultToolReportPath(const QString& fileName)
{
    return QDir(toolReportDir()).filePath(fileName);
}

bool containsEdgePoint(const std::vector<VisionTools::EdgePoint>& points, const VisionTools::EdgePoint& edge);

double normalizeAngle360(double angleDeg)
{
    double out = std::fmod(angleDeg, 360.0);
    if (out < 0.0) {
        out += 360.0;
    }
    return out;
}

double angleDiff180(double a, double b)
{
    double diff = normalizeAngle360(a - b);
    if (diff > 180.0) {
        diff -= 360.0;
    }
    return diff;
}

constexpr double visionProGtToInternalOffsetX = -0.5;
constexpr double visionProGtToInternalOffsetY = -0.5;
constexpr double internalToVisionProGtOffsetX = 0.5;
constexpr double internalToVisionProGtOffsetY = 0.5;

double visionProGtToInternalX(double x)
{
    return x + visionProGtToInternalOffsetX;
}

double visionProGtToInternalY(double y)
{
    return y + visionProGtToInternalOffsetY;
}

double internalToVisionProGtX(double x)
{
    return x + internalToVisionProGtOffsetX;
}

double internalToVisionProGtY(double y)
{
    return y + internalToVisionProGtOffsetY;
}

QJsonObject findGtCoordinateFrameToJson()
{
    QJsonObject object;
    object.insert(QStringLiteral("gt_source"), QStringLiteral("VisionPro"));
    object.insert(QStringLiteral("algorithm_internal"), QStringLiteral("pixel_center_integer"));
    object.insert(QStringLiteral("gt_to_internal_offset_x"), visionProGtToInternalOffsetX);
    object.insert(QStringLiteral("gt_to_internal_offset_y"), visionProGtToInternalOffsetY);
    object.insert(QStringLiteral("internal_to_gt_offset_x"), internalToVisionProGtOffsetX);
    object.insert(QStringLiteral("internal_to_gt_offset_y"), internalToVisionProGtOffsetY);
    return object;
}

const FindGroundTruthItem* findGtItemByType(const FindGroundTruthData& gt, const QString& type)
{
    if (!gt.valid) {
        return nullptr;
    }
    const auto it = std::find_if(gt.items.begin(), gt.items.end(), [&](const FindGroundTruthItem& item) {
        return item.type.compare(type, Qt::CaseInsensitive) == 0;
    });
    return it == gt.items.end() ? nullptr : &*it;
}

std::vector<const FindGroundTruthItem*> findGtItemsByType(const FindGroundTruthData& gt, const QString& type)
{
    std::vector<const FindGroundTruthItem*> items;
    if (!gt.valid) {
        return items;
    }
    for (const FindGroundTruthItem& item : gt.items) {
        if (item.type.compare(type, Qt::CaseInsensitive) == 0) {
            items.push_back(&item);
        }
    }
    return items;
}

QString findCircleCalipersToolIdAt(int index)
{
    return index <= 0
        ? QString::fromLatin1(findCircleCalipersToolId)
        : QStringLiteral("%1_%2").arg(QString::fromLatin1(findCircleCalipersToolId)).arg(index + 1);
}

QString findCircleResultToolIdAt(int index)
{
    return index <= 0
        ? QStringLiteral("FindCircle_1")
        : QStringLiteral("FindCircle_%1").arg(index + 1);
}

QJsonObject findGtImageToJson(const FindGroundTruthData& gt, const QImage& image)
{
    QJsonObject object;
    object.insert(QStringLiteral("id"), gt.imageId.isEmpty() ? QStringLiteral("current") : gt.imageId);
    object.insert(QStringLiteral("file"), gt.imageFile);
    object.insert(QStringLiteral("width"), image.isNull() ? gt.imageWidth : image.width());
    object.insert(QStringLiteral("height"), image.isNull() ? gt.imageHeight : image.height());
    object.insert(QStringLiteral("coordinate_space"), QStringLiteral("pixel"));
    object.insert(QStringLiteral("origin"), QStringLiteral("top_left"));
    object.insert(QStringLiteral("x_axis"), QStringLiteral("right"));
    object.insert(QStringLiteral("y_axis"), QStringLiteral("down"));
    object.insert(QStringLiteral("unit"), QStringLiteral("px"));
    return object;
}

QJsonObject findGtSchemaToJson()
{
    QJsonObject object;
    object.insert(QStringLiteral("name"), QStringLiteral("VisionGeometryGT"));
    object.insert(QStringLiteral("version"), QStringLiteral("1.0.0"));
    return object;
}

QJsonObject findGtQualityToJson(double rmsError, double maxError, int found, int used, int rejected)
{
    QJsonObject object;
    object.insert(QStringLiteral("rms_error_px"), rmsError);
    object.insert(QStringLiteral("max_error_px"), maxError);
    object.insert(QStringLiteral("num_points_found"), found);
    object.insert(QStringLiteral("num_points_used"), used);
    object.insert(QStringLiteral("num_points_rejected"), rejected);
    return object;
}

QJsonObject gtEdgePointToJson(const VisionTools::EdgePoint& point, int index, bool used)
{
    QJsonObject object;
    object.insert(QStringLiteral("index"), index);
    object.insert(QStringLiteral("x"), internalToVisionProGtX(point.x));
    object.insert(QStringLiteral("y"), internalToVisionProGtY(point.y));
    object.insert(QStringLiteral("score"), point.response);
    object.insert(QStringLiteral("contrast"), std::abs(point.response));
    object.insert(QStringLiteral("used"), used);
    return object;
}

QJsonArray gtEdgePointsToJson(const std::vector<VisionTools::EdgePoint>& points,
                              const std::vector<VisionTools::EdgePoint>& inliers)
{
    QJsonArray array;
    for (int i = 0; i < static_cast<int>(points.size()); ++i) {
        const VisionTools::EdgePoint& point = points[static_cast<size_t>(i)];
        array.append(gtEdgePointToJson(point, i, containsEdgePoint(inliers, point)));
    }
    return array;
}

QJsonObject lineGtGeometryToJson(const VisionTools::LineModel& line)
{
    const double dx = line.x2 - line.x1;
    const double dy = line.y2 - line.y1;
    const double length = std::sqrt(dx * dx + dy * dy);
    const double angleDeg = std::atan2(dy, dx) * 180.0 / pi;
    const double nx = length > 1.0e-9 ? -dy / length : line.nx;
    const double ny = length > 1.0e-9 ? dx / length : line.ny;
    const double x1 = internalToVisionProGtX(line.x1);
    const double y1 = internalToVisionProGtY(line.y1);
    const double x2 = internalToVisionProGtX(line.x2);
    const double y2 = internalToVisionProGtY(line.y2);
    QJsonObject object;
    object.insert(QStringLiteral("x1"), x1);
    object.insert(QStringLiteral("y1"), y1);
    object.insert(QStringLiteral("x2"), x2);
    object.insert(QStringLiteral("y2"), y2);
    object.insert(QStringLiteral("mid_x"), (x1 + x2) * 0.5);
    object.insert(QStringLiteral("mid_y"), (y1 + y2) * 0.5);
    object.insert(QStringLiteral("angle_rad"), angleDeg * pi / 180.0);
    object.insert(QStringLiteral("angle_deg"), angleDeg);
    object.insert(QStringLiteral("nx"), nx);
    object.insert(QStringLiteral("ny"), ny);
    object.insert(QStringLiteral("c"), -(nx * x1 + ny * y1));
    object.insert(QStringLiteral("length"), length);
    return object;
}

QJsonObject circleGtGeometryToJson(const VisionTools::CircleModel& circle)
{
    QJsonObject object;
    object.insert(QStringLiteral("center_x"), internalToVisionProGtX(circle.centerX));
    object.insert(QStringLiteral("center_y"), internalToVisionProGtY(circle.centerY));
    object.insert(QStringLiteral("radius"), circle.radius);
    object.insert(QStringLiteral("diameter"), circle.radius * 2.0);
    return object;
}

QJsonObject ellipseGtGeometryToJson(const VisionTools::EllipseModel& ellipse)
{
    QJsonObject object;
    object.insert(QStringLiteral("center_x"), internalToVisionProGtX(ellipse.centerX));
    object.insert(QStringLiteral("center_y"), internalToVisionProGtY(ellipse.centerY));
    object.insert(QStringLiteral("radius_a"), ellipse.radiusA);
    object.insert(QStringLiteral("radius_b"), ellipse.radiusB);
    object.insert(QStringLiteral("angle_deg"), ellipse.angleDeg);
    object.insert(QStringLiteral("angle_rad"), ellipse.angleDeg * pi / 180.0);
    object.insert(QStringLiteral("start_angle_deg"), 0.0);
    object.insert(QStringLiteral("span_angle_deg"), 360.0);
    return object;
}

QJsonObject lineComparisonToJson(const FindGroundTruthItem& gt, const VisionTools::LineModel& line)
{
    const double gtCx = (gt.x1 + gt.x2) * 0.5;
    const double gtCy = (gt.y1 + gt.y2) * 0.5;
    const double outCx = (line.x1 + line.x2) * 0.5;
    const double outCy = (line.y1 + line.y2) * 0.5;
    const double gtC = std::isfinite(gt.c) ? gt.c : -(gt.nx * gt.x1 + gt.ny * gt.y1);
    QJsonObject object;
    object.insert(QStringLiteral("gt_id"), gt.id);
    object.insert(QStringLiteral("mid_dx_px"), outCx - gtCx);
    object.insert(QStringLiteral("mid_dy_px"), outCy - gtCy);
    object.insert(QStringLiteral("mid_distance_px"), std::hypot(outCx - gtCx, outCy - gtCy));
    object.insert(QStringLiteral("angle_error_deg"), angleDiff180(std::atan2(line.y2 - line.y1, line.x2 - line.x1) * 180.0 / pi, gt.angleDeg));
    object.insert(QStringLiteral("signed_normal_distance_px"), gt.nx * outCx + gt.ny * outCy + gtC);
    return object;
}

QJsonObject circleComparisonToJson(const FindGroundTruthItem& gt, const VisionTools::CircleModel& circle);

std::vector<VisionTools::EdgePoint> gtEdgePointsAsVisionToolsPoints(const FindGroundTruthItem& item)
{
    std::vector<VisionTools::EdgePoint> points;
    points.reserve(item.edgePoints.size());
    for (const FindGroundTruthPoint& gtPoint : item.edgePoints) {
        if (!gtPoint.used || !std::isfinite(gtPoint.x) || !std::isfinite(gtPoint.y)) {
            continue;
        }
        VisionTools::EdgePoint point;
        point.x = gtPoint.x;
        point.y = gtPoint.y;
        point.response = std::abs(gtPoint.score) > 1.0e-9 ? gtPoint.score : 1.0;
        point.valid = true;
        points.push_back(point);
    }
    return points;
}

QJsonObject gtLineGeometryToJson(const FindGroundTruthItem& gt)
{
    QJsonObject object;
    const double x1 = internalToVisionProGtX(gt.x1);
    const double y1 = internalToVisionProGtY(gt.y1);
    const double x2 = internalToVisionProGtX(gt.x2);
    const double y2 = internalToVisionProGtY(gt.y2);
    object.insert(QStringLiteral("x1"), x1);
    object.insert(QStringLiteral("y1"), y1);
    object.insert(QStringLiteral("x2"), x2);
    object.insert(QStringLiteral("y2"), y2);
    object.insert(QStringLiteral("mid_x"), internalToVisionProGtX(gt.midX));
    object.insert(QStringLiteral("mid_y"), internalToVisionProGtY(gt.midY));
    object.insert(QStringLiteral("angle_rad"), gt.angleDeg * pi / 180.0);
    object.insert(QStringLiteral("angle_deg"), gt.angleDeg);
    object.insert(QStringLiteral("nx"), gt.nx);
    object.insert(QStringLiteral("ny"), gt.ny);
    object.insert(QStringLiteral("c"), -(gt.nx * x1 + gt.ny * y1));
    object.insert(QStringLiteral("length"), gt.length);
    return object;
}

QJsonObject gtCircleGeometryToJson(const FindGroundTruthItem& gt)
{
    QJsonObject object;
    object.insert(QStringLiteral("center_x"), internalToVisionProGtX(gt.centerX));
    object.insert(QStringLiteral("center_y"), internalToVisionProGtY(gt.centerY));
    object.insert(QStringLiteral("radius"), gt.radius);
    object.insert(QStringLiteral("diameter"), gt.diameter);
    return object;
}

QJsonObject gtEllipseGeometryToJson(const FindGroundTruthItem& gt)
{
    QJsonObject object;
    object.insert(QStringLiteral("center_x"), internalToVisionProGtX(gt.centerX));
    object.insert(QStringLiteral("center_y"), internalToVisionProGtY(gt.centerY));
    object.insert(QStringLiteral("radius_a"), gt.radiusA);
    object.insert(QStringLiteral("radius_b"), gt.radiusB);
    object.insert(QStringLiteral("angle_deg"), gt.angleDeg);
    object.insert(QStringLiteral("angle_rad"), gt.angleDeg * pi / 180.0);
    object.insert(QStringLiteral("start_angle_deg"), gt.startAngleDeg);
    object.insert(QStringLiteral("span_angle_deg"), gt.spanAngleDeg);
    return object;
}

QJsonObject directGtLineFitToJson(const FindGroundTruthItem& gt)
{
    QJsonObject object;
    const std::vector<VisionTools::EdgePoint> points = gtEdgePointsAsVisionToolsPoints(gt);
    object.insert(QStringLiteral("input_point_count"), static_cast<int>(points.size()));
    object.insert(QStringLiteral("reference_geometry"), gtLineGeometryToJson(gt));
    if (points.size() < 2) {
        object.insert(QStringLiteral("ok"), false);
        object.insert(QStringLiteral("message"), QStringLiteral("not enough GT edge points"));
        return object;
    }
    VisionTools::LineFitParams params;
    params.enableRansac = false;
    params.enableHuber = false;
    params.minInlierCount = 2;
    params.maxResidual = 1000000.0;
    VisionTools::LineFitter fitter;
    fitter.setParams(params);
    const VisionTools::LineFitResult fit = fitter.fit(points);
    object.insert(QStringLiteral("ok"), fit.ok);
    object.insert(QStringLiteral("message"), fit.message);
    object.insert(QStringLiteral("geometry"), lineGtGeometryToJson(fit.line));
    object.insert(QStringLiteral("quality"),
                  findGtQualityToJson(fit.rmsError,
                                      fit.maxError,
                                      static_cast<int>(points.size()),
                                      static_cast<int>(fit.inlierPoints.size()),
                                      static_cast<int>(fit.outlierPoints.size())));
    object.insert(QStringLiteral("comparison_to_gt"), lineComparisonToJson(gt, fit.line));
    return object;
}

QJsonObject directGtCircleFitToJson(const FindGroundTruthItem& gt)
{
    QJsonObject object;
    const std::vector<VisionTools::EdgePoint> points = gtEdgePointsAsVisionToolsPoints(gt);
    object.insert(QStringLiteral("input_point_count"), static_cast<int>(points.size()));
    object.insert(QStringLiteral("reference_geometry"), gtCircleGeometryToJson(gt));
    if (points.size() < 3) {
        object.insert(QStringLiteral("ok"), false);
        object.insert(QStringLiteral("message"), QStringLiteral("not enough GT edge points"));
        return object;
    }
    VisionTools::CircleFitParams params;
    params.enableRansac = false;
    params.enableHuber = false;
    params.minInlierCount = 3;
    params.maxResidual = 1000000.0;
    params.maxIterations = 50;
    VisionTools::CircleFitter fitter;
    fitter.setParams(params);
    const VisionTools::CircleFitResult fit = fitter.fit(points);
    object.insert(QStringLiteral("ok"), fit.ok);
    object.insert(QStringLiteral("message"), fit.message);
    object.insert(QStringLiteral("geometry"), circleGtGeometryToJson(fit.circle));
    object.insert(QStringLiteral("quality"),
                  findGtQualityToJson(fit.rmsError,
                                      fit.maxError,
                                      static_cast<int>(points.size()),
                                      static_cast<int>(fit.inlierPoints.size()),
                                      static_cast<int>(fit.outlierPoints.size())));
    object.insert(QStringLiteral("comparison_to_gt"), circleComparisonToJson(gt, fit.circle));
    return object;
}

QJsonObject circleComparisonToJson(const FindGroundTruthItem& gt, const VisionTools::CircleModel& circle)
{
    QJsonObject object;
    object.insert(QStringLiteral("gt_id"), gt.id);
    object.insert(QStringLiteral("center_dx_px"), circle.centerX - gt.centerX);
    object.insert(QStringLiteral("center_dy_px"), circle.centerY - gt.centerY);
    object.insert(QStringLiteral("center_distance_px"), std::hypot(circle.centerX - gt.centerX, circle.centerY - gt.centerY));
    object.insert(QStringLiteral("radius_error_px"), circle.radius - gt.radius);
    object.insert(QStringLiteral("diameter_error_px"), circle.radius * 2.0 - gt.diameter);
    return object;
}

double gtCircleStartAngleDeg(const FindGroundTruthItem& gt)
{
    const auto it = std::find_if(gt.edgePoints.begin(), gt.edgePoints.end(), [](const FindGroundTruthPoint& point) {
        return point.used && std::isfinite(point.x) && std::isfinite(point.y);
    });
    if (it == gt.edgePoints.end()) {
        return gt.startAngleDeg;
    }
    return normalizeAngle360(std::atan2(it->y - gt.centerY, it->x - gt.centerX) * 180.0 / pi);
}

std::vector<VisionTools::CaliperRegion> gtLineCalipers(const FindGroundTruthItem& gt,
                                                       const VisionTools::LineSearchRegion& region,
                                                       double centerOffset1D = 0.0)
{
    std::vector<VisionTools::CaliperRegion> calipers;
    calipers.reserve(gt.edgePoints.size());
    const double angleRad = region.searchDirectionAngleDeg * pi / 180.0;
    const double dirX = std::cos(angleRad);
    const double dirY = std::sin(angleRad);
    for (const FindGroundTruthPoint& point : gt.edgePoints) {
        if (!point.used || !std::isfinite(point.x) || !std::isfinite(point.y)) {
            continue;
        }
        VisionTools::CaliperRegion caliper;
        caliper.centerX = point.x + centerOffset1D * dirX;
        caliper.centerY = point.y + centerOffset1D * dirY;
        caliper.length = region.searchLength;
        caliper.width = region.caliperWidth;
        caliper.angleDeg = region.searchDirectionAngleDeg;
        calipers.push_back(caliper);
    }
    return calipers;
}

std::vector<VisionTools::CaliperRegion> gtCircleCalipers(const FindGroundTruthItem& gt,
                                                         const VisionTools::CircleSearchRegion& region,
                                                         double centerOffset1D = 0.0)
{
    std::vector<VisionTools::CaliperRegion> calipers;
    calipers.reserve(gt.edgePoints.size());
    for (const FindGroundTruthPoint& point : gt.edgePoints) {
        if (!point.used || !std::isfinite(point.x) || !std::isfinite(point.y)) {
            continue;
        }
        const double radialAngleDeg = std::atan2(point.y - gt.centerY, point.x - gt.centerX) * 180.0 / pi;
        VisionTools::CaliperRegion caliper;
        caliper.centerX = point.x;
        caliper.centerY = point.y;
        caliper.length = region.searchLength;
        caliper.width = region.caliperWidth;
        caliper.angleDeg = region.searchDirection == VisionTools::CircleSearchDirection::Outward
            ? radialAngleDeg
            : radialAngleDeg + 180.0;
        const double angleRad = caliper.angleDeg * pi / 180.0;
        caliper.centerX += centerOffset1D * std::cos(angleRad);
        caliper.centerY += centerOffset1D * std::sin(angleRad);
        calipers.push_back(caliper);
    }
    return calipers;
}

VisionTools::FindLineResult runFindLineFromGtCalipers(const QImage& image,
                                                      const FindGroundTruthItem& gt,
                                                      const VisionTools::LineSearchRegion& region,
                                                      const VisionTools::FindLineParams& params,
                                                      double centerOffset1D = 0.0)
{
    VisionTools::FindLineResult result;
    result.searchRegion = region;
    if (image.isNull()) {
        result.message = QStringLiteral("Invalid image");
        return result;
    }

    result.calipers = gtLineCalipers(gt, region, centerOffset1D);
    if (result.calipers.size() < 2) {
        result.message = QStringLiteral("Not enough GT edge points for FindLine calipers");
        return result;
    }

    VisionTools::CaliperParams caliperParams = params.caliperParams;
    caliperParams.selection = VisionTools::EdgeSelection::NearestToExpected;
    caliperParams.expectedPosition1D = -centerOffset1D;
    caliperParams.maxPositionDeviation = std::max(0.0, region.searchLength * 0.5);
    caliperParams.allowFallbackSelection = false;

    VisionTools::CaliperTool caliperTool;
    caliperTool.setParams(caliperParams);
    const VisionTools::ImageView imageView(image);

    result.caliperResults.reserve(result.calipers.size());
    result.edgePoints.reserve(result.calipers.size());
    for (const VisionTools::CaliperRegion& caliper : result.calipers) {
        VisionTools::CaliperResult caliperResult = caliperTool.run(imageView, caliper);
        if (caliperResult.ok && !caliperResult.selectedEdges.empty()) {
            const VisionTools::EdgePoint& edge = caliperResult.selectedEdges.front();
            if (edge.valid && std::abs(edge.response) >= params.minEdgeResponse) {
                result.edgePoints.push_back(edge);
            }
        }
        result.caliperResults.push_back(std::move(caliperResult));
    }

    if (result.edgePoints.size() < 2) {
        result.message = QStringLiteral("Not enough accepted GT-driven edge points for line fitting. fitInputPointsCount=%1")
                             .arg(static_cast<int>(result.edgePoints.size()));
        return result;
    }

    VisionTools::LineFitParams fitParams = params.fitParams;
    fitParams.enableRansac = false;
    fitParams.enableHuber = false;
    fitParams.minInlierCount = std::min(std::max(2, fitParams.minInlierCount), static_cast<int>(result.edgePoints.size()));

    VisionTools::LineFitter fitter;
    fitter.setParams(fitParams);
    result.fitResult = fitter.fit(result.edgePoints);
    result.inputPoints = result.fitResult.inputPoints;
    result.inlierPoints = result.fitResult.inlierPoints;
    result.outlierPoints = result.fitResult.outlierPoints;
    result.rmsError = result.fitResult.rmsError;
    result.maxError = result.fitResult.maxError;
    result.score = result.fitResult.score;
    result.ok = result.fitResult.ok;
    result.message = result.ok ? QStringLiteral("OK") : result.fitResult.message;
    return result;
}

VisionTools::FindCircleResult runFindCircleFromGtCalipers(const QImage& image,
                                                          const FindGroundTruthItem& gt,
                                                          const VisionTools::CircleSearchRegion& region,
                                                          const VisionTools::FindCircleParams& params,
                                                          double centerOffset1D = 0.0)
{
    VisionTools::FindCircleResult result;
    result.searchRegion = region;
    if (image.isNull()) {
        result.message = QStringLiteral("Invalid image");
        return result;
    }

    result.calipers = gtCircleCalipers(gt, region, centerOffset1D);
    result.diagnostics.caliperCount = static_cast<int>(result.calipers.size());
    if (result.calipers.size() < 3) {
        result.message = QStringLiteral("Not enough GT edge points for FindCircle calipers");
        return result;
    }

    VisionTools::CaliperParams caliperParams = params.caliperParams;
    caliperParams.selection = VisionTools::EdgeSelection::NearestToExpected;
    caliperParams.expectedPosition1D = -centerOffset1D;
    caliperParams.maxPositionDeviation = params.circleExpectedPositionTolerance > 0.0
        ? params.circleExpectedPositionTolerance
        : std::max(0.0, region.searchLength * 0.5);
    caliperParams.allowFallbackSelection = false;

    VisionTools::CaliperTool caliperTool;
    caliperTool.setParams(caliperParams);
    const VisionTools::ImageView imageView(image);

    result.caliperResults.reserve(result.calipers.size());
    result.candidateEdgePoints.reserve(result.calipers.size());
    result.edgePoints.reserve(result.calipers.size());
    result.rejectedEdgePoints.reserve(result.calipers.size());
    for (const VisionTools::CaliperRegion& caliper : result.calipers) {
        VisionTools::CaliperResult caliperResult = caliperTool.run(imageView, caliper);
        for (const VisionTools::EdgePoint& candidate : caliperResult.candidates) {
            if (candidate.valid) {
                result.candidateEdgePoints.push_back(candidate);
            }
        }
        if (caliperResult.ok && !caliperResult.selectedEdges.empty()) {
            const VisionTools::EdgePoint edge = caliperResult.selectedEdges.front();
            ++result.diagnostics.caliperHitCount;
            ++result.diagnostics.selectedEdgeCount;
            const bool withinExpected = std::abs(edge.position1D - caliperParams.expectedPosition1D)
                <= caliperParams.maxPositionDeviation;
            if (withinExpected) {
                ++result.diagnostics.withinExpectedCount;
            }
            if (edge.valid && withinExpected && std::abs(edge.response) >= params.minEdgeResponse) {
                result.edgePoints.push_back(edge);
            } else if (edge.valid) {
                if (!withinExpected) {
                    ++result.diagnostics.rejectedByExpectedWindowCount;
                }
                result.rejectedEdgePoints.push_back(edge);
            }
        } else {
            for (const VisionTools::EdgePoint& candidate : caliperResult.candidates) {
                if (candidate.valid) {
                    result.rejectedEdgePoints.push_back(candidate);
                }
            }
        }
        result.caliperResults.push_back(std::move(caliperResult));
    }

    result.diagnostics.fitInputPointsCount = static_cast<int>(result.edgePoints.size());
    result.diagnostics.initialFitPointCount = result.diagnostics.fitInputPointsCount;
    if (result.edgePoints.size() < 3) {
        result.message = QStringLiteral("Not enough accepted GT-driven edge points for circle fitting. fitInputPointsCount=%1")
                             .arg(static_cast<int>(result.edgePoints.size()));
        result.diagnostics.ok = false;
        return result;
    }

    VisionTools::CircleFitParams fitParams = params.fitParams;
    fitParams.enableRansac = false;
    fitParams.enableHuber = false;
    fitParams.minInlierCount = std::min(std::max(3, fitParams.minInlierCount), static_cast<int>(result.edgePoints.size()));

    VisionTools::CircleFitter fitter;
    fitter.setParams(fitParams);
    result.fitResult = fitter.fit(result.edgePoints);
    result.inputPoints = result.fitResult.inputPoints;
    result.inlierPoints = result.fitResult.inlierPoints;
    result.outlierPoints = result.fitResult.outlierPoints;
    result.rmsError = result.fitResult.rmsError;
    result.maxError = result.fitResult.maxError;
    result.score = result.fitResult.score;
    result.ok = result.fitResult.ok;
    result.message = result.ok ? QStringLiteral("OK") : result.fitResult.message;
    result.diagnostics.inlierCount = static_cast<int>(result.inlierPoints.size());
    result.diagnostics.outlierCount = static_cast<int>(result.outlierPoints.size());
    result.diagnostics.finalFitPointCount = result.diagnostics.inlierCount;
    result.diagnostics.ok = result.ok;
    return result;
}

QJsonArray pointComparisonToGtJson(const std::vector<VisionTools::EdgePoint>& actual,
                                   const std::vector<FindGroundTruthPoint>& expected)
{
    QJsonArray array;
    const int count = std::min(static_cast<int>(actual.size()), static_cast<int>(expected.size()));
    for (int i = 0; i < count; ++i) {
        const VisionTools::EdgePoint& a = actual[static_cast<size_t>(i)];
        const FindGroundTruthPoint& e = expected[static_cast<size_t>(i)];
        const double actualX = internalToVisionProGtX(a.x);
        const double actualY = internalToVisionProGtY(a.y);
        const double gtX = internalToVisionProGtX(e.x);
        const double gtY = internalToVisionProGtY(e.y);
        QJsonObject object;
        object.insert(QStringLiteral("index"), i);
        object.insert(QStringLiteral("actual_x"), actualX);
        object.insert(QStringLiteral("actual_y"), actualY);
        object.insert(QStringLiteral("gt_x"), gtX);
        object.insert(QStringLiteral("gt_y"), gtY);
        object.insert(QStringLiteral("dx_px"), a.x - e.x);
        object.insert(QStringLiteral("dy_px"), a.y - e.y);
        object.insert(QStringLiteral("distance_px"), std::hypot(a.x - e.x, a.y - e.y));
        object.insert(QStringLiteral("actual_response"), a.response);
        object.insert(QStringLiteral("gt_score"), e.score);
        object.insert(QStringLiteral("gt_used"), e.used);
        array.append(object);
    }
    return array;
}

QJsonObject pointComparisonSummaryToGtJson(const std::vector<VisionTools::EdgePoint>& actual,
                                           const std::vector<FindGroundTruthPoint>& expected)
{
    QJsonObject object;
    const int count = std::min(static_cast<int>(actual.size()), static_cast<int>(expected.size()));
    object.insert(QStringLiteral("paired_count"), count);
    object.insert(QStringLiteral("actual_count"), static_cast<int>(actual.size()));
    object.insert(QStringLiteral("gt_count"), static_cast<int>(expected.size()));
    if (count <= 0) {
        return object;
    }
    double sumSq = 0.0;
    double maxDistance = 0.0;
    double sumDistance = 0.0;
    for (int i = 0; i < count; ++i) {
        const VisionTools::EdgePoint& a = actual[static_cast<size_t>(i)];
        const FindGroundTruthPoint& e = expected[static_cast<size_t>(i)];
        const double d = std::hypot(a.x - e.x, a.y - e.y);
        sumSq += d * d;
        sumDistance += d;
        maxDistance = std::max(maxDistance, d);
    }
    object.insert(QStringLiteral("mean_distance_px"), sumDistance / static_cast<double>(count));
    object.insert(QStringLiteral("rms_distance_px"), std::sqrt(sumSq / static_cast<double>(count)));
    object.insert(QStringLiteral("max_distance_px"), maxDistance);
    return object;
}

QJsonObject ellipseComparisonToJson(const FindGroundTruthItem& gt, const VisionTools::EllipseModel& ellipse)
{
    QJsonObject object;
    object.insert(QStringLiteral("gt_id"), gt.id);
    object.insert(QStringLiteral("center_dx_px"), ellipse.centerX - gt.centerX);
    object.insert(QStringLiteral("center_dy_px"), ellipse.centerY - gt.centerY);
    object.insert(QStringLiteral("center_distance_px"), std::hypot(ellipse.centerX - gt.centerX, ellipse.centerY - gt.centerY));
    object.insert(QStringLiteral("radius_a_error_px"), ellipse.radiusA - gt.radiusA);
    object.insert(QStringLiteral("radius_b_error_px"), ellipse.radiusB - gt.radiusB);
    object.insert(QStringLiteral("angle_error_deg"), angleDiff180(ellipse.angleDeg, gt.angleDeg));
    return object;
}

QString edgePolarityName(VisionTools::EdgePolarity polarity);
QString edgePositionModeName(VisionTools::EdgePositionMode mode);
QJsonObject lineSearchRegionToJson(const VisionTools::LineSearchRegion& region);
QJsonObject circleSearchRegionToJson(const VisionTools::CircleSearchRegion& region);
QJsonObject lineModelToJson(const VisionTools::LineModel& line);
QJsonObject circleModelToJson(const VisionTools::CircleModel& circle);

QJsonObject selectedPositionSummaryToJson(const std::vector<VisionTools::CaliperResult>& caliperResults,
                                          double expectedPosition1D)
{
    QJsonObject object;
    int count = 0;
    double sum = 0.0;
    double sumAbs = 0.0;
    double sumSq = 0.0;
    double maxAbs = 0.0;
    for (const VisionTools::CaliperResult& result : caliperResults) {
        if (!result.ok || result.selectedEdges.empty()) {
            continue;
        }
        const VisionTools::EdgePoint& edge = result.selectedEdges.front();
        if (!edge.valid || !std::isfinite(edge.position1D)) {
            continue;
        }
        const double error = edge.position1D - expectedPosition1D;
        const double absError = std::abs(error);
        ++count;
        sum += error;
        sumAbs += absError;
        sumSq += error * error;
        maxAbs = std::max(maxAbs, absError);
    }
    object.insert(QStringLiteral("count"), count);
    if (count <= 0) {
        return object;
    }
    object.insert(QStringLiteral("mean_error_px"), sum / static_cast<double>(count));
    object.insert(QStringLiteral("mean_abs_error_px"), sumAbs / static_cast<double>(count));
    object.insert(QStringLiteral("rms_error_px"), std::sqrt(sumSq / static_cast<double>(count)));
    object.insert(QStringLiteral("max_abs_error_px"), maxAbs);
    return object;
}

QJsonArray perturbationOffsetsToJson(const std::vector<double>& offsets)
{
    QJsonArray array;
    for (double offset : offsets) {
        array.append(offset);
    }
    return array;
}

QJsonObject linePerturbationItemToJson(double centerOffset1D,
                                       const FindGroundTruthItem& gt,
                                       const VisionTools::FindLineResult& result)
{
    QJsonObject item;
    item.insert(QStringLiteral("center_offset_1d_px"), centerOffset1D);
    item.insert(QStringLiteral("expected_position_1d_px"), -centerOffset1D);
    item.insert(QStringLiteral("ok"), result.ok);
    item.insert(QStringLiteral("message"), result.message);
    item.insert(QStringLiteral("geometry"), lineGtGeometryToJson(result.fitResult.line));
    item.insert(QStringLiteral("comparison_to_gt"), lineComparisonToJson(gt, result.fitResult.line));
    item.insert(QStringLiteral("quality"),
                findGtQualityToJson(result.fitResult.rmsError,
                                    result.fitResult.maxError,
                                    static_cast<int>(result.edgePoints.size()),
                                    static_cast<int>(result.inlierPoints.size()),
                                    static_cast<int>(result.outlierPoints.size())));
    item.insert(QStringLiteral("point_comparison_summary"), pointComparisonSummaryToGtJson(result.edgePoints, gt.edgePoints));
    item.insert(QStringLiteral("selected_position_summary"),
                selectedPositionSummaryToJson(result.caliperResults, -centerOffset1D));
    item.insert(QStringLiteral("num_points_found"), static_cast<int>(result.edgePoints.size()));
    item.insert(QStringLiteral("num_calipers"), static_cast<int>(result.calipers.size()));
    return item;
}

QJsonObject circlePerturbationItemToJson(double centerOffset1D,
                                         const FindGroundTruthItem& gt,
                                         const VisionTools::FindCircleResult& result)
{
    QJsonObject item;
    item.insert(QStringLiteral("center_offset_1d_px"), centerOffset1D);
    item.insert(QStringLiteral("expected_position_1d_px"), -centerOffset1D);
    item.insert(QStringLiteral("ok"), result.ok);
    item.insert(QStringLiteral("message"), result.message);
    item.insert(QStringLiteral("geometry"), circleGtGeometryToJson(result.fitResult.circle));
    item.insert(QStringLiteral("comparison_to_gt"), circleComparisonToJson(gt, result.fitResult.circle));
    item.insert(QStringLiteral("quality"),
                findGtQualityToJson(result.fitResult.rmsError,
                                    result.fitResult.maxError,
                                    static_cast<int>(result.edgePoints.size()),
                                    static_cast<int>(result.inlierPoints.size()),
                                    static_cast<int>(result.outlierPoints.size())));
    item.insert(QStringLiteral("point_comparison_summary"), pointComparisonSummaryToGtJson(result.edgePoints, gt.edgePoints));
    item.insert(QStringLiteral("selected_position_summary"),
                selectedPositionSummaryToJson(result.caliperResults, -centerOffset1D));
    item.insert(QStringLiteral("num_points_found"), static_cast<int>(result.edgePoints.size()));
    item.insert(QStringLiteral("num_calipers"), static_cast<int>(result.calipers.size()));
    return item;
}

bool saveFindLinePerturbationReport(const QImage& image,
                                    const FindGroundTruthItem& gt,
                                    const VisionTools::LineSearchRegion& region,
                                    const VisionTools::FindLineParams& params,
                                    QString* reportPath,
                                    QString* errorMessage)
{
    const std::vector<double> offsets = {-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0};
    QJsonObject report;
    report.insert(QStringLiteral("type"), QStringLiteral("FindLineGtCaliperPerturbationReport"));
    report.insert(QStringLiteral("version"), 1);
    report.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    report.insert(QStringLiteral("toolName"), QStringLiteral("FindLine"));
    report.insert(QStringLiteral("executionMode"), QStringLiteral("gt_driven_perturbation"));
    report.insert(QStringLiteral("gt_id"), gt.id);
    report.insert(QStringLiteral("coordinate_frame"), findGtCoordinateFrameToJson());
    report.insert(QStringLiteral("imageWidth"), image.isNull() ? 0 : image.width());
    report.insert(QStringLiteral("imageHeight"), image.isNull() ? 0 : image.height());
    report.insert(QStringLiteral("searchRegion"), lineSearchRegionToJson(region));
    report.insert(QStringLiteral("positionMode"), edgePositionModeName(params.caliperParams.positionMode));
    report.insert(QStringLiteral("polarity"), edgePolarityName(params.caliperParams.polarity));
    report.insert(QStringLiteral("minResponse"), params.caliperParams.minResponse);
    report.insert(QStringLiteral("offsets_px"), perturbationOffsetsToJson(offsets));

    QJsonArray items;
    for (double offset : offsets) {
        const VisionTools::FindLineResult result = runFindLineFromGtCalipers(image, gt, region, params, offset);
        items.append(linePerturbationItemToJson(offset, gt, result));
    }
    report.insert(QStringLiteral("items"), items);

    const QString path = defaultToolReportPath(QStringLiteral("latest_find_line_perturbation_report.json"));
    if (reportPath) {
        *reportPath = path;
    }
    QString error;
    const bool ok = saveJsonObject(path, report, &error);
    if (!ok && errorMessage) {
        *errorMessage = error;
    }
    return ok;
}

bool saveFindCirclePerturbationReport(const QImage& image,
                                      const FindGroundTruthItem& gt,
                                      const VisionTools::CircleSearchRegion& region,
                                      const VisionTools::FindCircleParams& params,
                                      QString* reportPath,
                                      QString* errorMessage)
{
    const std::vector<double> offsets = {-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0};
    QJsonObject report;
    report.insert(QStringLiteral("type"), QStringLiteral("FindCircleGtCaliperPerturbationReport"));
    report.insert(QStringLiteral("version"), 1);
    report.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    report.insert(QStringLiteral("toolName"), QStringLiteral("FindCircle"));
    report.insert(QStringLiteral("executionMode"), QStringLiteral("gt_driven_perturbation"));
    report.insert(QStringLiteral("gt_id"), gt.id);
    report.insert(QStringLiteral("coordinate_frame"), findGtCoordinateFrameToJson());
    report.insert(QStringLiteral("imageWidth"), image.isNull() ? 0 : image.width());
    report.insert(QStringLiteral("imageHeight"), image.isNull() ? 0 : image.height());
    report.insert(QStringLiteral("searchRegion"), circleSearchRegionToJson(region));
    report.insert(QStringLiteral("positionMode"), edgePositionModeName(params.caliperParams.positionMode));
    report.insert(QStringLiteral("polarity"), edgePolarityName(params.caliperParams.polarity));
    report.insert(QStringLiteral("minResponse"), params.caliperParams.minResponse);
    report.insert(QStringLiteral("offsets_px"), perturbationOffsetsToJson(offsets));

    QJsonArray items;
    for (double offset : offsets) {
        const VisionTools::FindCircleResult result = runFindCircleFromGtCalipers(image, gt, region, params, offset);
        items.append(circlePerturbationItemToJson(offset, gt, result));
    }
    report.insert(QStringLiteral("items"), items);

    const QString path = defaultToolReportPath(QStringLiteral("latest_find_circle_perturbation_report.json"));
    if (reportPath) {
        *reportPath = path;
    }
    QString error;
    const bool ok = saveJsonObject(path, report, &error);
    if (!ok && errorMessage) {
        *errorMessage = error;
    }
    return ok;
}

bool saveFindLineGtCompareReport(const FindGroundTruthData& gt,
                                 const VisionTools::FindLineResult& result,
                                 const QImage& image,
                                 QString* reportPath,
                                 QString* errorMessage)
{
    const FindGroundTruthItem* gtLine = findGtItemByType(gt, QStringLiteral("line"));
    if (!gtLine) {
        return false;
    }
    QJsonObject item;
    item.insert(QStringLiteral("id"), gtLine->id.isEmpty() ? QStringLiteral("line_001") : gtLine->id);
    item.insert(QStringLiteral("type"), QStringLiteral("line"));
    item.insert(QStringLiteral("tool_name"), QStringLiteral("VisionTools::FindLineTool"));
    item.insert(QStringLiteral("ok"), result.ok);
    item.insert(QStringLiteral("geometry"), lineGtGeometryToJson(result.fitResult.line));
    item.insert(QStringLiteral("quality"),
                findGtQualityToJson(result.fitResult.rmsError,
                                    result.fitResult.maxError,
                                    static_cast<int>(result.edgePoints.size()),
                                    static_cast<int>(result.inlierPoints.size()),
                                    static_cast<int>(result.outlierPoints.size())));
    item.insert(QStringLiteral("edge_points"), gtEdgePointsToJson(result.edgePoints, result.inlierPoints));
    item.insert(QStringLiteral("comparison_to_gt"), lineComparisonToJson(*gtLine, result.fitResult.line));
    item.insert(QStringLiteral("point_comparison_to_gt"), pointComparisonToGtJson(result.edgePoints, gtLine->edgePoints));
    item.insert(QStringLiteral("point_comparison_summary"), pointComparisonSummaryToGtJson(result.edgePoints, gtLine->edgePoints));
    item.insert(QStringLiteral("fit_gt_points"), directGtLineFitToJson(*gtLine));

    QJsonObject report;
    report.insert(QStringLiteral("schema"), findGtSchemaToJson());
    report.insert(QStringLiteral("gt_level"), 2);
    report.insert(QStringLiteral("source"), QStringLiteral("VisionTools"));
    report.insert(QStringLiteral("coordinate_frame"), findGtCoordinateFrameToJson());
    report.insert(QStringLiteral("reference_gt_path"), gt.path);
    report.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    report.insert(QStringLiteral("image"), findGtImageToJson(gt, image));
    report.insert(QStringLiteral("items"), QJsonArray{item});

    const QString path = defaultToolReportPath(QStringLiteral("latest_find_line_gt_compare.json"));
    if (reportPath) {
        *reportPath = path;
    }
    QString error;
    const bool ok = saveJsonObject(path, report, &error);
    if (!ok && errorMessage) {
        *errorMessage = error;
    }
    return ok;
}

bool saveFindCircleGtCompareReport(const FindGroundTruthData& gt,
                                   const std::vector<std::pair<const FindGroundTruthItem*, VisionTools::FindCircleResult>>& results,
                                   const QImage& image,
                                   QString* reportPath,
                                   QString* errorMessage);

bool saveFindCircleGtCompareReport(const FindGroundTruthData& gt,
                                   const VisionTools::FindCircleResult& result,
                                   const QImage& image,
                                   QString* reportPath,
                                   QString* errorMessage)
{
    const FindGroundTruthItem* gtCircle = findGtItemByType(gt, QStringLiteral("circle"));
    if (!gtCircle) {
        return false;
    }
    return saveFindCircleGtCompareReport(gt, std::vector<std::pair<const FindGroundTruthItem*, VisionTools::FindCircleResult>>{{gtCircle, result}}, image, reportPath, errorMessage);
}

QJsonObject findCircleGtCompareItemToJson(const FindGroundTruthItem& gtCircle,
                                          const VisionTools::FindCircleResult& result)
{
    QJsonObject item;
    item.insert(QStringLiteral("id"), gtCircle.id.isEmpty() ? QStringLiteral("circle_001") : gtCircle.id);
    item.insert(QStringLiteral("type"), QStringLiteral("circle"));
    item.insert(QStringLiteral("tool_name"), QStringLiteral("VisionTools::FindCircleTool"));
    item.insert(QStringLiteral("ok"), result.ok);
    item.insert(QStringLiteral("geometry"), circleGtGeometryToJson(result.fitResult.circle));
    item.insert(QStringLiteral("quality"),
                findGtQualityToJson(result.fitResult.rmsError,
                                    result.fitResult.maxError,
                                    static_cast<int>(result.candidateEdgePoints.size()),
                                    static_cast<int>(result.inlierPoints.size()),
                                    static_cast<int>(result.outlierPoints.size())));
    item.insert(QStringLiteral("edge_points"), gtEdgePointsToJson(result.edgePoints, result.inlierPoints));
    item.insert(QStringLiteral("comparison_to_gt"), circleComparisonToJson(gtCircle, result.fitResult.circle));
    item.insert(QStringLiteral("point_comparison_to_gt"), pointComparisonToGtJson(result.edgePoints, gtCircle.edgePoints));
    item.insert(QStringLiteral("point_comparison_summary"), pointComparisonSummaryToGtJson(result.edgePoints, gtCircle.edgePoints));
    item.insert(QStringLiteral("fit_gt_points"), directGtCircleFitToJson(gtCircle));
    return item;
}

bool saveFindCircleGtCompareReport(const FindGroundTruthData& gt,
                                   const std::vector<std::pair<const FindGroundTruthItem*, VisionTools::FindCircleResult>>& results,
                                   const QImage& image,
                                   QString* reportPath,
                                   QString* errorMessage)
{
    QJsonArray items;
    for (const auto& entry : results) {
        if (entry.first) {
            items.append(findCircleGtCompareItemToJson(*entry.first, entry.second));
        }
    }
    if (items.isEmpty()) {
        return false;
    }
    QJsonObject report;
    report.insert(QStringLiteral("schema"), findGtSchemaToJson());
    report.insert(QStringLiteral("gt_level"), 2);
    report.insert(QStringLiteral("source"), QStringLiteral("VisionTools"));
    report.insert(QStringLiteral("coordinate_frame"), findGtCoordinateFrameToJson());
    report.insert(QStringLiteral("reference_gt_path"), gt.path);
    report.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    report.insert(QStringLiteral("image"), findGtImageToJson(gt, image));
    report.insert(QStringLiteral("items"), items);

    const QString path = defaultToolReportPath(QStringLiteral("latest_find_circle_gt_compare.json"));
    if (reportPath) {
        *reportPath = path;
    }
    QString error;
    const bool ok = saveJsonObject(path, report, &error);
    if (!ok && errorMessage) {
        *errorMessage = error;
    }
    return ok;
}

bool saveFindEllipseGtCompareReport(const FindGroundTruthData& gt,
                                    const VisionTools::FindEllipseResult& result,
                                    const QImage& image,
                                    QString* reportPath,
                                    QString* errorMessage)
{
    const FindGroundTruthItem* gtEllipse = findGtItemByType(gt, QStringLiteral("ellipse"));
    if (!gtEllipse) {
        return false;
    }
    QJsonObject item;
    item.insert(QStringLiteral("id"), gtEllipse->id.isEmpty() ? QStringLiteral("ellipse_001") : gtEllipse->id);
    item.insert(QStringLiteral("type"), QStringLiteral("ellipse"));
    item.insert(QStringLiteral("tool_name"), QStringLiteral("VisionTools::FindEllipseTool"));
    item.insert(QStringLiteral("ok"), result.ok);
    item.insert(QStringLiteral("geometry"), ellipseGtGeometryToJson(result.fittedEllipse));
    item.insert(QStringLiteral("quality"),
                findGtQualityToJson(result.diagnostics.rmsError,
                                    result.diagnostics.maxError,
                                    static_cast<int>(result.caliperHitPoints.size()),
                                    static_cast<int>(result.inlierPoints.size()),
                                    static_cast<int>(result.outlierPoints.size())));
    item.insert(QStringLiteral("edge_points"), gtEdgePointsToJson(result.caliperHitPoints, result.inlierPoints));
    item.insert(QStringLiteral("comparison_to_gt"), ellipseComparisonToJson(*gtEllipse, result.fittedEllipse));
    item.insert(QStringLiteral("point_comparison_to_gt"), pointComparisonToGtJson(result.caliperHitPoints, gtEllipse->edgePoints));
    item.insert(QStringLiteral("point_comparison_summary"), pointComparisonSummaryToGtJson(result.caliperHitPoints, gtEllipse->edgePoints));

    QJsonObject report;
    report.insert(QStringLiteral("schema"), findGtSchemaToJson());
    report.insert(QStringLiteral("gt_level"), 2);
    report.insert(QStringLiteral("source"), QStringLiteral("VisionTools"));
    report.insert(QStringLiteral("coordinate_frame"), findGtCoordinateFrameToJson());
    report.insert(QStringLiteral("reference_gt_path"), gt.path);
    report.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    report.insert(QStringLiteral("image"), findGtImageToJson(gt, image));
    report.insert(QStringLiteral("items"), QJsonArray{item});

    const QString path = defaultToolReportPath(QStringLiteral("latest_find_ellipse_gt_compare.json"));
    if (reportPath) {
        *reportPath = path;
    }
    QString error;
    const bool ok = saveJsonObject(path, report, &error);
    if (!ok && errorMessage) {
        *errorMessage = error;
    }
    return ok;
}

QString edgePolarityName(VisionTools::EdgePolarity polarity);
QString edgeSelectionName(VisionTools::EdgeSelection selection);
QString edgePositionModeName(VisionTools::EdgePositionMode mode);

QJsonObject edgePointToJson(const VisionTools::EdgePoint& point)
{
    QJsonObject object;
    object.insert(QStringLiteral("x"), point.x);
    object.insert(QStringLiteral("y"), point.y);
    object.insert(QStringLiteral("nx"), point.nx);
    object.insert(QStringLiteral("ny"), point.ny);
    object.insert(QStringLiteral("response"), point.response);
    object.insert(QStringLiteral("position1D"), point.position1D);
    object.insert(QStringLiteral("subIndex"), point.subIndex);
    object.insert(QStringLiteral("valid"), point.valid);
    return object;
}

bool sameEdgePoint(const VisionTools::EdgePoint& a, const VisionTools::EdgePoint& b)
{
    return std::abs(a.x - b.x) < 1.0e-6
        && std::abs(a.y - b.y) < 1.0e-6
        && std::abs(a.position1D - b.position1D) < 1.0e-6;
}

bool containsEdgePoint(const std::vector<VisionTools::EdgePoint>& points, const VisionTools::EdgePoint& edge)
{
    return std::any_of(points.begin(), points.end(), [&](const VisionTools::EdgePoint& point) {
        return sameEdgePoint(point, edge);
    });
}

QJsonArray edgePointsToJson(const std::vector<VisionTools::EdgePoint>& points,
                            const std::vector<VisionTools::EdgePoint>& inliers = {},
                            const std::vector<VisionTools::EdgePoint>& outliers = {})
{
    QJsonArray array;
    for (const VisionTools::EdgePoint& point : points) {
        QJsonObject object = edgePointToJson(point);
        object.insert(QStringLiteral("inlier"), containsEdgePoint(inliers, point));
        object.insert(QStringLiteral("outlier"), containsEdgePoint(outliers, point));
        array.append(object);
    }
    return array;
}

QJsonArray doubleVectorToJson(const std::vector<double>& values)
{
    QJsonArray array;
    for (double value : values) {
        array.append(value);
    }
    return array;
}

double interpolateVectorAt(const std::vector<double>& values, double index)
{
    if (values.empty() || !std::isfinite(index)) {
        return 0.0;
    }
    if (index <= 0.0) {
        return values.front();
    }
    const double last = static_cast<double>(values.size() - 1);
    if (index >= last) {
        return values.back();
    }
    const int i0 = static_cast<int>(std::floor(index));
    const int i1 = i0 + 1;
    const double t = index - static_cast<double>(i0);
    return values[static_cast<size_t>(i0)] * (1.0 - t) + values[static_cast<size_t>(i1)] * t;
}

double diagnosticResponse(double gradient, VisionTools::EdgePolarity polarity)
{
    switch (polarity) {
    case VisionTools::EdgePolarity::DarkToLight:
        return gradient;
    case VisionTools::EdgePolarity::LightToDark:
        return -gradient;
    case VisionTools::EdgePolarity::Any:
        return std::abs(gradient);
    }
    return 0.0;
}

int dominantGradientPeakIndex(const std::vector<double>& gradient, VisionTools::EdgePolarity polarity)
{
    if (gradient.size() < 3) {
        return -1;
    }
    int bestIndex = -1;
    double bestResponse = -std::numeric_limits<double>::max();
    for (int i = 1; i + 1 < static_cast<int>(gradient.size()); ++i) {
        const double response = diagnosticResponse(gradient[static_cast<size_t>(i)], polarity);
        if (response > bestResponse) {
            bestResponse = response;
            bestIndex = i;
        }
    }
    return bestIndex;
}

double gradientPeakQuadraticSubIndex(const std::vector<double>& gradient,
                                     int peakIndex,
                                     VisionTools::EdgePolarity polarity)
{
    if (peakIndex <= 0 || peakIndex + 1 >= static_cast<int>(gradient.size())) {
        return static_cast<double>(peakIndex);
    }
    const double r0 = diagnosticResponse(gradient[static_cast<size_t>(peakIndex - 1)], polarity);
    const double r1 = diagnosticResponse(gradient[static_cast<size_t>(peakIndex)], polarity);
    const double r2 = diagnosticResponse(gradient[static_cast<size_t>(peakIndex + 1)], polarity);
    const double denominator = r0 - 2.0 * r1 + r2;
    double delta = 0.0;
    if (std::abs(denominator) > std::numeric_limits<double>::epsilon()) {
        delta = std::clamp(0.5 * (r0 - r2) / denominator, -1.0, 1.0);
    }
    return static_cast<double>(peakIndex) + delta;
}

double midpointCrossingSubIndex(const std::vector<double>& profile,
                                const std::vector<double>& gradient,
                                int peakIndex,
                                VisionTools::EdgePolarity polarity,
                                int radius)
{
    const int count = static_cast<int>(profile.size());
    if (count < 3 || peakIndex <= 0 || peakIndex + 1 >= count) {
        return static_cast<double>(peakIndex);
    }

    double sign = 0.0;
    switch (polarity) {
    case VisionTools::EdgePolarity::DarkToLight:
        sign = 1.0;
        break;
    case VisionTools::EdgePolarity::LightToDark:
        sign = -1.0;
        break;
    case VisionTools::EdgePolarity::Any:
        sign = gradient[static_cast<size_t>(peakIndex)] >= 0.0 ? 1.0 : -1.0;
        break;
    }

    const int left = std::max(0, peakIndex - std::max(1, radius));
    const int right = std::min(count - 1, peakIndex + std::max(1, radius));
    double low = sign * profile[static_cast<size_t>(left)];
    double high = sign * profile[static_cast<size_t>(right)];
    for (int i = left; i <= right; ++i) {
        const double value = sign * profile[static_cast<size_t>(i)];
        low = std::min(low, value);
        high = std::max(high, value);
    }
    if (high - low <= std::numeric_limits<double>::epsilon()) {
        return static_cast<double>(peakIndex);
    }

    const double threshold = sign * ((low + high) * 0.5);
    int bestIndex = -1;
    double bestDistance = std::numeric_limits<double>::max();
    for (int i = left; i < right; ++i) {
        const double a = profile[static_cast<size_t>(i)];
        const double b = profile[static_cast<size_t>(i + 1)];
        const double va = sign * (a - threshold);
        const double vb = sign * (b - threshold);
        if (!(va <= 0.0 && vb >= 0.0) || std::abs(b - a) <= std::numeric_limits<double>::epsilon()) {
            continue;
        }
        const double distance = std::abs((static_cast<double>(i) + 0.5) - static_cast<double>(peakIndex));
        if (distance < bestDistance) {
            bestDistance = distance;
            bestIndex = i;
        }
    }
    if (bestIndex < 0) {
        return static_cast<double>(peakIndex);
    }
    const double a = profile[static_cast<size_t>(bestIndex)];
    const double b = profile[static_cast<size_t>(bestIndex + 1)];
    const double fraction = std::clamp((threshold - a) / (b - a), 0.0, 1.0);
    return static_cast<double>(bestIndex) + fraction;
}

double postEdgeSampleSubIndex(const std::vector<double>& rawProfile,
                              const std::vector<double>& smoothedProfile,
                              const std::vector<double>& gradient,
                              int peakIndex,
                              VisionTools::EdgePolarity polarity,
                              double postEdgeFraction,
                              double fallbackSubIndex)
{
    const int count = static_cast<int>(smoothedProfile.size());
    if (count < 3 || peakIndex < 0 || peakIndex >= count
        || rawProfile.size() != smoothedProfile.size()
        || smoothedProfile.size() != gradient.size()) {
        return fallbackSubIndex;
    }

    double signedGradient = gradient[static_cast<size_t>(peakIndex)];
    if (polarity == VisionTools::EdgePolarity::DarkToLight) {
        signedGradient = std::abs(signedGradient);
    } else if (polarity == VisionTools::EdgePolarity::LightToDark) {
        signedGradient = -std::abs(signedGradient);
    }

    const double sign = signedGradient >= 0.0 ? 1.0 : -1.0;
    constexpr int searchRadius = 6;
    const int left = std::max(0, peakIndex - searchRadius);
    const int right = std::min(count - 1, peakIndex + searchRadius);
    if (left >= right) {
        return fallbackSubIndex;
    }

    double low = sign * smoothedProfile[static_cast<size_t>(left)];
    double high = sign * smoothedProfile[static_cast<size_t>(left)];
    for (int i = left; i <= right; ++i) {
        const double value = sign * smoothedProfile[static_cast<size_t>(i)];
        low = std::min(low, value);
        high = std::max(high, value);
    }
    const double contrast = high - low;
    if (contrast <= std::numeric_limits<double>::epsilon()) {
        return fallbackSubIndex;
    }

    constexpr double midpointToVisionProPostEdgeOffset = 0.625;
    const double rawMidpointR2 = midpointCrossingSubIndex(rawProfile, gradient, peakIndex, polarity, 2);
    if (std::isfinite(rawMidpointR2)) {
        return std::clamp(rawMidpointR2 + midpointToVisionProPostEdgeOffset,
                          static_cast<double>(left),
                          static_cast<double>(right));
    }

    const double threshold = low + contrast * postEdgeFraction;
    const int searchStart = std::max(left, peakIndex - 2);
    for (int i = searchStart; i < right; ++i) {
        const double a = sign * rawProfile[static_cast<size_t>(i)];
        const double b = sign * rawProfile[static_cast<size_t>(i + 1)];
        if (a <= threshold && b >= threshold && std::abs(b - a) > std::numeric_limits<double>::epsilon()) {
            const double fraction = std::clamp((threshold - a) / (b - a), 0.0, 1.0);
            return static_cast<double>(i) + fraction;
        }
    }

    const double peakResponse = std::abs(gradient[static_cast<size_t>(peakIndex)]);
    if (peakResponse <= std::numeric_limits<double>::epsilon()) {
        return fallbackSubIndex;
    }
    constexpr double gradientTailFraction = 0.25;
    const double thresholdResponse = peakResponse * gradientTailFraction;
    for (int i = peakIndex; i < right; ++i) {
        const double a = std::abs(gradient[static_cast<size_t>(i)]);
        const double b = std::abs(gradient[static_cast<size_t>(i + 1)]);
        if (a >= thresholdResponse && b <= thresholdResponse && std::abs(a - b) > std::numeric_limits<double>::epsilon()) {
            const double fraction = std::clamp((a - thresholdResponse) / (a - b), 0.0, 1.0);
            return static_cast<double>(i) + fraction;
        }
    }

    return fallbackSubIndex;
}

QJsonObject localizationCandidateToJson(const QString& name,
                                         double subIndex,
                                         const VisionTools::CaliperRegion& region,
                                         const VisionTools::CaliperResult& result,
                                         const VisionTools::CaliperParams* params)
{
    QJsonObject object;
    const int count = static_cast<int>(std::max({result.profile.size(),
                                                 result.smoothedProfile.size(),
                                                 result.gradient.size()}));
    const double step = count > 1 ? region.length / static_cast<double>(count - 1) : 0.0;
    const double position1D = -region.length * 0.5 + subIndex * step;
    object.insert(QStringLiteral("name"), name);
    object.insert(QStringLiteral("subIndex"), subIndex);
    object.insert(QStringLiteral("position1D"), position1D);
    object.insert(QStringLiteral("rawProfileValue"), interpolateVectorAt(result.profile, subIndex));
    object.insert(QStringLiteral("smoothedProfileValue"), interpolateVectorAt(result.smoothedProfile, subIndex));
    object.insert(QStringLiteral("gradientValue"), interpolateVectorAt(result.gradient, subIndex));
    if (params) {
        object.insert(QStringLiteral("minusExpectedPosition1D"), position1D - params->expectedPosition1D);
    }
    return object;
}

QJsonArray localizationCandidatesToJson(const VisionTools::CaliperRegion& region,
                                        const VisionTools::CaliperResult& result,
                                        const VisionTools::CaliperParams* params)
{
    QJsonArray array;
    if (!params || result.gradient.size() < 3) {
        return array;
    }
    const int peakIndex = dominantGradientPeakIndex(result.gradient, params->polarity);
    if (peakIndex < 0) {
        return array;
    }
    const int count = static_cast<int>(result.gradient.size());
    const double step = count > 1 ? region.length / static_cast<double>(count - 1) : 0.0;
    const double peakGradient = result.gradient[static_cast<size_t>(peakIndex)];
    const int postEdgeIndex = peakGradient >= 0.0
        ? std::min(peakIndex + 1, static_cast<int>(result.gradient.size()) - 1)
        : peakIndex;
    const int preEdgeIndex = peakGradient >= 0.0
        ? peakIndex
        : std::max(peakIndex - 1, 0);

    array.append(localizationCandidateToJson(QStringLiteral("gradient_peak_quadratic"),
                                             gradientPeakQuadraticSubIndex(result.gradient, peakIndex, params->polarity),
                                             region,
                                             result,
                                             params));
    array.append(localizationCandidateToJson(QStringLiteral("gradient_peak_index"),
                                             static_cast<double>(peakIndex),
                                             region,
                                             result,
                                             params));
    array.append(localizationCandidateToJson(QStringLiteral("post_edge_sample"),
                                             static_cast<double>(postEdgeIndex),
                                             region,
                                             result,
                                             params));
    array.append(localizationCandidateToJson(QStringLiteral("post_edge_subpixel"),
                                             postEdgeSampleSubIndex(result.profile,
                                                                    result.smoothedProfile,
                                                                    result.gradient,
                                                                    peakIndex,
                                                                    params->polarity,
                                                                    std::clamp(params->postEdgeFraction, 0.5, 0.95),
                                                                    static_cast<double>(postEdgeIndex)),
                                             region,
                                             result,
                                             params));
    array.append(localizationCandidateToJson(QStringLiteral("pre_edge_sample"),
                                             static_cast<double>(preEdgeIndex),
                                             region,
                                             result,
                                             params));
    for (int radius : {2, 4, 8, 12}) {
        array.append(localizationCandidateToJson(QStringLiteral("raw_midpoint_r%1").arg(radius),
                                                 midpointCrossingSubIndex(result.profile,
                                                                         result.gradient,
                                                                         peakIndex,
                                                                         params->polarity,
                                                                         radius),
                                                 region,
                                                 result,
                                                 params));
        if (radius == 2) {
            array.append(localizationCandidateToJson(QStringLiteral("raw_midpoint_r2_plus_0.625"),
                                                     midpointCrossingSubIndex(result.profile,
                                                                             result.gradient,
                                                                             peakIndex,
                                                                             params->polarity,
                                                                             radius) + 0.625,
                                                     region,
                                                     result,
                                                     params));
        }
        array.append(localizationCandidateToJson(QStringLiteral("smoothed_midpoint_r%1").arg(radius),
                                                 midpointCrossingSubIndex(result.smoothedProfile,
                                                                         result.gradient,
                                                                         peakIndex,
                                                                         params->polarity,
                                                                         radius),
                                                 region,
                                                 result,
                                                 params));
    }
    return array;
}

QJsonArray profileSamplesToJson(const VisionTools::CaliperRegion& region,
                                const VisionTools::CaliperResult& result)
{
    QJsonArray array;
    const int count = static_cast<int>(std::max({result.profile.size(),
                                                 result.smoothedProfile.size(),
                                                 result.gradient.size()}));
    if (count <= 0) {
        return array;
    }
    const double step = count > 1 ? region.length / static_cast<double>(count - 1) : 0.0;
    for (int i = 0; i < count; ++i) {
        QJsonObject sample;
        sample.insert(QStringLiteral("index"), i);
        sample.insert(QStringLiteral("position1D"), -region.length * 0.5 + static_cast<double>(i) * step);
        if (i < static_cast<int>(result.profile.size())) {
            sample.insert(QStringLiteral("raw"), result.profile[static_cast<size_t>(i)]);
        }
        if (i < static_cast<int>(result.smoothedProfile.size())) {
            sample.insert(QStringLiteral("smoothed"), result.smoothedProfile[static_cast<size_t>(i)]);
        }
        if (i < static_cast<int>(result.gradient.size())) {
            sample.insert(QStringLiteral("gradient"), result.gradient[static_cast<size_t>(i)]);
        }
        array.append(sample);
    }
    return array;
}

QJsonObject caliperProfileDiagnosticsToJson(const VisionTools::CaliperRegion& region,
                                            const VisionTools::CaliperResult& result,
                                            const VisionTools::CaliperParams* params)
{
    QJsonObject object;
    const int count = static_cast<int>(std::max({result.profile.size(),
                                                 result.smoothedProfile.size(),
                                                 result.gradient.size()}));
    object.insert(QStringLiteral("sampleCount"), count);
    object.insert(QStringLiteral("step"), count > 1 ? region.length / static_cast<double>(count - 1) : 0.0);
    object.insert(QStringLiteral("length"), region.length);
    object.insert(QStringLiteral("rawProfile"), doubleVectorToJson(result.profile));
    object.insert(QStringLiteral("smoothedProfile"), doubleVectorToJson(result.smoothedProfile));
    object.insert(QStringLiteral("gradient"), doubleVectorToJson(result.gradient));
    object.insert(QStringLiteral("samples"), profileSamplesToJson(region, result));
    if (params) {
        object.insert(QStringLiteral("positionMode"), edgePositionModeName(params->positionMode));
        object.insert(QStringLiteral("postEdgeFraction"), std::clamp(params->postEdgeFraction, 0.5, 0.95));
        object.insert(QStringLiteral("polarity"), edgePolarityName(params->polarity));
        object.insert(QStringLiteral("selection"), edgeSelectionName(params->selection));
        object.insert(QStringLiteral("expectedPosition1D"), params->expectedPosition1D);
        object.insert(QStringLiteral("maxPositionDeviation"), params->maxPositionDeviation);
        object.insert(QStringLiteral("minResponse"), params->minResponse);
        object.insert(QStringLiteral("localizationCandidates"), localizationCandidatesToJson(region, result, params));
    }
    if (!result.selectedEdges.empty()) {
        const VisionTools::EdgePoint& selected = result.selectedEdges.front();
        object.insert(QStringLiteral("selectedSubIndex"), selected.subIndex);
        object.insert(QStringLiteral("selectedPosition1D"), selected.position1D);
        object.insert(QStringLiteral("selectedRawProfileValue"), interpolateVectorAt(result.profile, selected.subIndex));
        object.insert(QStringLiteral("selectedSmoothedProfileValue"), interpolateVectorAt(result.smoothedProfile, selected.subIndex));
        object.insert(QStringLiteral("selectedGradientValue"), interpolateVectorAt(result.gradient, selected.subIndex));
        if (params) {
            object.insert(QStringLiteral("selectedMinusExpectedPosition1D"), selected.position1D - params->expectedPosition1D);
        }
    }
    return object;
}

double jsonDouble(const QJsonObject& object, const QString& key, double fallback = 0.0)
{
    const QJsonValue value = object.value(key);
    return value.isDouble() ? value.toDouble() : fallback;
}

int jsonInt(const QJsonObject& object, const QString& key, int fallback = 0)
{
    const QJsonValue value = object.value(key);
    return value.isDouble() ? value.toInt() : fallback;
}

bool parseFindGroundTruthDocument(const QJsonDocument& document,
                                  const QString& path,
                                  FindGroundTruthData* groundTruth,
                                  QString* errorMessage)
{
    if (!groundTruth) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("internal error: output pointer is null");
        }
        return false;
    }
    if (!document.isObject()) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("root must be a JSON object");
        }
        return false;
    }

    const QJsonObject root = document.object();
    const QJsonObject schema = root.value(QStringLiteral("schema")).toObject();
    if (schema.value(QStringLiteral("name")).toString() != QStringLiteral("VisionGeometryGT")) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("schema.name is not VisionGeometryGT");
        }
        return false;
    }

    FindGroundTruthData parsed;
    parsed.valid = true;
    parsed.path = path;
    parsed.schemaName = schema.value(QStringLiteral("name")).toString();
    parsed.schemaVersion = schema.value(QStringLiteral("version")).toString();
    parsed.gtLevel = root.value(QStringLiteral("gt_level")).toInt();

    const QJsonObject image = root.value(QStringLiteral("image")).toObject();
    parsed.imageId = image.value(QStringLiteral("id")).toString();
    parsed.imageFile = image.value(QStringLiteral("file")).toString();
    parsed.imageWidth = image.value(QStringLiteral("width")).toInt();
    parsed.imageHeight = image.value(QStringLiteral("height")).toInt();

    const QJsonArray items = root.value(QStringLiteral("items")).toArray();
    for (const QJsonValue& itemValue : items) {
        if (!itemValue.isObject()) {
            continue;
        }
        const QJsonObject itemObject = itemValue.toObject();
        const QJsonObject geometry = itemObject.value(QStringLiteral("geometry")).toObject();
        const QJsonObject quality = itemObject.value(QStringLiteral("quality")).toObject();
        const auto internalX = [](const QJsonObject& object, const QString& key, double fallback = 0.0) {
            const QJsonValue value = object.value(key);
            return value.isDouble() ? visionProGtToInternalX(value.toDouble()) : fallback;
        };
        const auto internalY = [](const QJsonObject& object, const QString& key, double fallback = 0.0) {
            const QJsonValue value = object.value(key);
            return value.isDouble() ? visionProGtToInternalY(value.toDouble()) : fallback;
        };

        FindGroundTruthItem item;
        item.id = itemObject.value(QStringLiteral("id")).toString();
        item.type = itemObject.value(QStringLiteral("type")).toString();
        item.toolName = itemObject.value(QStringLiteral("tool_name")).toString();
        item.ok = itemObject.value(QStringLiteral("ok")).toBool(true);

        item.x1 = internalX(geometry, QStringLiteral("x1"));
        item.y1 = internalY(geometry, QStringLiteral("y1"));
        item.x2 = internalX(geometry, QStringLiteral("x2"));
        item.y2 = internalY(geometry, QStringLiteral("y2"));
        item.midX = internalX(geometry, QStringLiteral("mid_x"), (item.x1 + item.x2) * 0.5);
        item.midY = internalY(geometry, QStringLiteral("mid_y"), (item.y1 + item.y2) * 0.5);
        item.angleDeg = jsonDouble(geometry, QStringLiteral("angle_deg"));
        item.nx = jsonDouble(geometry, QStringLiteral("nx"));
        item.ny = jsonDouble(geometry, QStringLiteral("ny"));
        const double sourceC = jsonDouble(geometry, QStringLiteral("c"), std::numeric_limits<double>::quiet_NaN());
        item.c = std::isfinite(sourceC)
            ? sourceC - item.nx * visionProGtToInternalOffsetX - item.ny * visionProGtToInternalOffsetY
            : -(item.nx * item.x1 + item.ny * item.y1);
        item.length = jsonDouble(geometry,
                                 QStringLiteral("length"),
                                 std::hypot(item.x2 - item.x1, item.y2 - item.y1));

        item.centerX = internalX(geometry, QStringLiteral("center_x"));
        item.centerY = internalY(geometry, QStringLiteral("center_y"));
        item.radius = jsonDouble(geometry, QStringLiteral("radius"));
        item.diameter = jsonDouble(geometry, QStringLiteral("diameter"), item.radius * 2.0);
        item.radiusA = jsonDouble(geometry,
                                  QStringLiteral("radius_a"),
                                  jsonDouble(geometry, QStringLiteral("radiusA"), jsonDouble(geometry, QStringLiteral("major_radius"))));
        item.radiusB = jsonDouble(geometry,
                                  QStringLiteral("radius_b"),
                                  jsonDouble(geometry, QStringLiteral("radiusB"), jsonDouble(geometry, QStringLiteral("minor_radius"))));
        item.startAngleDeg = jsonDouble(geometry, QStringLiteral("start_angle_deg"), 0.0);
        item.spanAngleDeg = jsonDouble(geometry, QStringLiteral("span_angle_deg"), 360.0);

        item.rmsErrorPx = jsonDouble(quality, QStringLiteral("rms_error_px"));
        item.numPointsFound = jsonInt(quality, QStringLiteral("num_points_found"));
        item.numPointsUsed = jsonInt(quality, QStringLiteral("num_points_used"));
        item.numPointsRejected = jsonInt(quality, QStringLiteral("num_points_rejected"));

        const QJsonArray edgePoints = itemObject.value(QStringLiteral("edge_points")).toArray();
        for (const QJsonValue& pointValue : edgePoints) {
            if (!pointValue.isObject()) {
                continue;
            }
            const QJsonObject pointObject = pointValue.toObject();
            FindGroundTruthPoint point;
            point.index = jsonInt(pointObject, QStringLiteral("index"), static_cast<int>(item.edgePoints.size()));
            point.x = internalX(pointObject, QStringLiteral("x"));
            point.y = internalY(pointObject, QStringLiteral("y"));
            point.score = jsonDouble(pointObject, QStringLiteral("score"));
            point.contrast = jsonDouble(pointObject, QStringLiteral("contrast"));
            point.used = pointObject.value(QStringLiteral("used")).toBool(true);
            item.edgePoints.push_back(point);
        }

        if (item.numPointsFound <= 0 && !item.edgePoints.empty()) {
            item.numPointsFound = static_cast<int>(item.edgePoints.size());
        }
        if (item.numPointsUsed <= 0 && !item.edgePoints.empty()) {
            item.numPointsUsed = static_cast<int>(std::count_if(item.edgePoints.begin(), item.edgePoints.end(), [](const FindGroundTruthPoint& point) {
                return point.used;
            }));
        }
        parsed.items.push_back(std::move(item));
    }

    if (parsed.items.empty()) {
        if (errorMessage) {
            *errorMessage = QStringLiteral("items is empty");
        }
        return false;
    }

    *groundTruth = std::move(parsed);
    return true;
}

QJsonObject caliperRegionToJson(const VisionTools::CaliperRegion& region)
{
    QJsonObject object;
    object.insert(QStringLiteral("centerX"), region.centerX);
    object.insert(QStringLiteral("centerY"), region.centerY);
    object.insert(QStringLiteral("length"), region.length);
    object.insert(QStringLiteral("width"), region.width);
    object.insert(QStringLiteral("angleDeg"), region.angleDeg);
    return object;
}

QJsonObject caliperParamsToJson(const VisionTools::CaliperParams& params)
{
    QJsonObject object;
    object.insert(QStringLiteral("sampleCount"), params.sampleCount);
    object.insert(QStringLiteral("projectionCount"), params.projectionCount);
    object.insert(QStringLiteral("smoothingSigma"), params.smoothingSigma);
    object.insert(QStringLiteral("minResponse"), params.minResponse);
    object.insert(QStringLiteral("polarity"), edgePolarityName(params.polarity));
    object.insert(QStringLiteral("selection"), edgeSelectionName(params.selection));
    object.insert(QStringLiteral("fallbackSelection"), edgeSelectionName(params.fallbackSelection));
    object.insert(QStringLiteral("positionMode"), edgePositionModeName(params.positionMode));
    object.insert(QStringLiteral("postEdgeFraction"), std::clamp(params.postEdgeFraction, 0.5, 0.95));
    object.insert(QStringLiteral("expectedPosition1D"), params.expectedPosition1D);
    object.insert(QStringLiteral("maxPositionDeviation"), params.maxPositionDeviation);
    object.insert(QStringLiteral("allowFallbackSelection"), params.allowFallbackSelection);
    object.insert(QStringLiteral("enableSubpixel"), params.enableSubpixel);
    return object;
}

QJsonObject inputImageToJson(const QImage& image, const QString& imageKind)
{
    QJsonObject object;
    object.insert(QStringLiteral("valid"), !image.isNull());
    object.insert(QStringLiteral("width"), image.isNull() ? 0 : image.width());
    object.insert(QStringLiteral("height"), image.isNull() ? 0 : image.height());
    object.insert(QStringLiteral("kind"), imageKind);
    object.insert(QStringLiteral("format"), image.isNull() ? QString() : QString::number(static_cast<int>(image.format())));
    return object;
}

QJsonObject runStatusToJson(bool ok, const QString& message)
{
    QJsonObject object;
    object.insert(QStringLiteral("state"), ok ? QStringLiteral("Accept") : QStringLiteral("Error"));
    object.insert(QStringLiteral("ok"), ok);
    object.insert(QStringLiteral("code"), ok ? 0 : 1);
    object.insert(QStringLiteral("message"), message);
    return object;
}

QJsonObject lineFitParamsToJson(const VisionTools::LineFitParams& params)
{
    QJsonObject object;
    object.insert(QStringLiteral("maxResidual"), params.maxResidual);
    object.insert(QStringLiteral("minInlierCount"), params.minInlierCount);
    object.insert(QStringLiteral("enableRansac"), params.enableRansac);
    object.insert(QStringLiteral("ransacIterations"), params.ransacIterations);
    object.insert(QStringLiteral("ransacResidual"), params.ransacResidual);
    object.insert(QStringLiteral("enableHuber"), params.enableHuber);
    object.insert(QStringLiteral("huberDelta"), params.huberDelta);
    object.insert(QStringLiteral("robustIterations"), params.robustIterations);
    return object;
}

QJsonObject circleFitParamsToJson(const VisionTools::CircleFitParams& params)
{
    QJsonObject object;
    object.insert(QStringLiteral("maxResidual"), params.maxResidual);
    object.insert(QStringLiteral("minInlierCount"), params.minInlierCount);
    object.insert(QStringLiteral("maxIterations"), params.maxIterations);
    object.insert(QStringLiteral("damping"), params.damping);
    object.insert(QStringLiteral("enableRansac"), params.enableRansac);
    object.insert(QStringLiteral("ransacIterations"), params.ransacIterations);
    object.insert(QStringLiteral("ransacResidual"), params.ransacResidual);
    object.insert(QStringLiteral("enableHuber"), params.enableHuber);
    object.insert(QStringLiteral("huberDelta"), params.huberDelta);
    return object;
}

QJsonObject ellipseRobustOptionsToJson(const VisionTools::EllipseRobustOptions& robust, const QString& robustName)
{
    QJsonObject object;
    object.insert(QStringLiteral("lossType"), robustName);
    object.insert(QStringLiteral("huberDelta"), robust.huberDelta);
    object.insert(QStringLiteral("tukeyC"), robust.tukeyC);
    object.insert(QStringLiteral("irlsIterations"), robust.irlsIterations);
    object.insert(QStringLiteral("minWeight"), robust.minWeight);
    return object;
}

QJsonArray caliperResultsToJson(const std::vector<VisionTools::CaliperRegion>& regions,
                                const std::vector<VisionTools::CaliperResult>& results,
                                const std::vector<VisionTools::EdgePoint>& inliers,
                                const std::vector<VisionTools::EdgePoint>& outliers,
                                const VisionTools::CaliperParams* params = nullptr)
{
    QJsonArray array;
    const int count = std::max(static_cast<int>(regions.size()), static_cast<int>(results.size()));
    for (int i = 0; i < count; ++i) {
        QJsonObject object;
        object.insert(QStringLiteral("index"), i);
        if (i < static_cast<int>(regions.size())) {
            object.insert(QStringLiteral("region"), caliperRegionToJson(regions[static_cast<size_t>(i)]));
        }
        if (i < static_cast<int>(results.size())) {
            const VisionTools::CaliperResult& result = results[static_cast<size_t>(i)];
            object.insert(QStringLiteral("ok"), result.ok);
            object.insert(QStringLiteral("message"), result.message);
            object.insert(QStringLiteral("candidateCount"), static_cast<int>(result.candidates.size()));
            object.insert(QStringLiteral("selectedCount"), static_cast<int>(result.selectedEdges.size()));
            object.insert(QStringLiteral("selectedByFallback"), result.selectedByFallback);
            object.insert(QStringLiteral("candidates"), edgePointsToJson(result.candidates, inliers, outliers));
            object.insert(QStringLiteral("selectedEdges"), edgePointsToJson(result.selectedEdges, inliers, outliers));
            if (i < static_cast<int>(regions.size())) {
                object.insert(QStringLiteral("profileDiagnostics"),
                              caliperProfileDiagnosticsToJson(regions[static_cast<size_t>(i)], result, params));
            }
        }
        array.append(object);
    }
    return array;
}

QJsonArray lineResidualsToJson(const VisionTools::LineModel& line,
                               const std::vector<VisionTools::EdgePoint>& points,
                               const std::vector<VisionTools::EdgePoint>& inliers,
                               const std::vector<VisionTools::EdgePoint>& outliers)
{
    QJsonArray array;
    for (const VisionTools::EdgePoint& point : points) {
        QJsonObject object = edgePointToJson(point);
        const double residual = std::abs(line.nx * point.x + line.ny * point.y - line.rho);
        object.insert(QStringLiteral("residual"), residual);
        object.insert(QStringLiteral("inlier"), containsEdgePoint(inliers, point));
        object.insert(QStringLiteral("outlier"), containsEdgePoint(outliers, point));
        array.append(object);
    }
    return array;
}

QJsonArray circleResidualsToJson(const VisionTools::CircleModel& circle,
                                 const std::vector<VisionTools::EdgePoint>& points,
                                 const std::vector<VisionTools::EdgePoint>& inliers,
                                 const std::vector<VisionTools::EdgePoint>& outliers)
{
    QJsonArray array;
    for (const VisionTools::EdgePoint& point : points) {
        QJsonObject object = edgePointToJson(point);
        const double dx = point.x - circle.centerX;
        const double dy = point.y - circle.centerY;
        object.insert(QStringLiteral("radiusFromCenter"), std::sqrt(dx * dx + dy * dy));
        object.insert(QStringLiteral("residual"), std::sqrt(dx * dx + dy * dy) - circle.radius);
        object.insert(QStringLiteral("inlier"), containsEdgePoint(inliers, point));
        object.insert(QStringLiteral("outlier"), containsEdgePoint(outliers, point));
        array.append(object);
    }
    return array;
}

QJsonArray circleAngularResidualsToJson(const VisionTools::CircleModel& circle,
                                        const std::vector<VisionTools::EdgePoint>& points,
                                        const std::vector<VisionTools::EdgePoint>& inliers,
                                        const std::vector<VisionTools::EdgePoint>& outliers)
{
    QJsonArray array;
    for (const VisionTools::EdgePoint& point : points) {
        const double dx = point.x - circle.centerX;
        const double dy = point.y - circle.centerY;
        const double radius = std::sqrt(dx * dx + dy * dy);
        const double angleDeg = normalizeAngle360(std::atan2(dy, dx) * 180.0 / pi);
        QJsonObject object = edgePointToJson(point);
        object.insert(QStringLiteral("angleDegImageClockwise"), angleDeg);
        object.insert(QStringLiteral("angleDegVisualCcw"), normalizeAngle360(360.0 - angleDeg));
        object.insert(QStringLiteral("quadrantImageClockwise"), static_cast<int>(std::floor(angleDeg / 90.0)));
        object.insert(QStringLiteral("radiusFromCenter"), radius);
        object.insert(QStringLiteral("radialResidual"), radius - circle.radius);
        object.insert(QStringLiteral("inlier"), containsEdgePoint(inliers, point));
        object.insert(QStringLiteral("outlier"), containsEdgePoint(outliers, point));
        array.append(object);
    }
    return array;
}

QJsonObject lineSearchRegionToJson(const VisionTools::LineSearchRegion& region)
{
    QJsonObject object;
    object.insert(QStringLiteral("centerX"), region.centerX);
    object.insert(QStringLiteral("centerY"), region.centerY);
    object.insert(QStringLiteral("length"), region.length);
    object.insert(QStringLiteral("searchLength"), region.searchLength);
    object.insert(QStringLiteral("angleDeg"), region.angleDeg);
    object.insert(QStringLiteral("searchDirectionAngleDeg"), region.searchDirectionAngleDeg);
    object.insert(QStringLiteral("caliperCount"), region.caliperCount);
    object.insert(QStringLiteral("caliperWidth"), region.caliperWidth);
    return object;
}

QJsonObject circleSearchRegionToJson(const VisionTools::CircleSearchRegion& region)
{
    QJsonObject object;
    object.insert(QStringLiteral("centerX"), region.centerX);
    object.insert(QStringLiteral("centerY"), region.centerY);
    object.insert(QStringLiteral("radius"), region.radius);
    object.insert(QStringLiteral("searchLength"), region.searchLength);
    object.insert(QStringLiteral("caliperWidth"), region.caliperWidth);
    object.insert(QStringLiteral("startAngleDeg"), region.startAngleDeg);
    object.insert(QStringLiteral("spanAngleDeg"), region.spanAngleDeg);
    object.insert(QStringLiteral("caliperCount"), region.caliperCount);
    object.insert(QStringLiteral("searchDirection"), region.searchDirection == VisionTools::CircleSearchDirection::Inward
                      ? QStringLiteral("Inward")
                      : QStringLiteral("Outward"));
    return object;
}

QJsonObject lineModelToJson(const VisionTools::LineModel& line)
{
    QJsonObject object;
    object.insert(QStringLiteral("theta"), line.theta);
    object.insert(QStringLiteral("rho"), line.rho);
    object.insert(QStringLiteral("x1"), line.x1);
    object.insert(QStringLiteral("y1"), line.y1);
    object.insert(QStringLiteral("x2"), line.x2);
    object.insert(QStringLiteral("y2"), line.y2);
    object.insert(QStringLiteral("nx"), line.nx);
    object.insert(QStringLiteral("ny"), line.ny);
    return object;
}

QJsonObject circleModelToJson(const VisionTools::CircleModel& circle)
{
    QJsonObject object;
    object.insert(QStringLiteral("centerX"), circle.centerX);
    object.insert(QStringLiteral("centerY"), circle.centerY);
    object.insert(QStringLiteral("radius"), circle.radius);
    return object;
}

QJsonObject ellipseModelToJson(const VisionTools::EllipseModel& ellipse)
{
    QJsonObject object;
    object.insert(QStringLiteral("centerX"), ellipse.centerX);
    object.insert(QStringLiteral("centerY"), ellipse.centerY);
    object.insert(QStringLiteral("radiusA"), ellipse.radiusA);
    object.insert(QStringLiteral("radiusB"), ellipse.radiusB);
    object.insert(QStringLiteral("angleDeg"), ellipse.angleDeg);
    return object;
}

QJsonArray ellipsePointEvaluationsToJson(const VisionTools::FindEllipseResult& result)
{
    QJsonArray array;
    for (int i = 0; i < static_cast<int>(result.inputPoints.size()); ++i) {
        const VisionTools::EdgePoint& point = result.inputPoints[static_cast<size_t>(i)];
        QJsonObject object = edgePointToJson(point);
        object.insert(QStringLiteral("residual"),
                      i < static_cast<int>(result.pointResiduals.size()) ? result.pointResiduals[static_cast<size_t>(i)] : 0.0);
        object.insert(QStringLiteral("weight"),
                      i < static_cast<int>(result.pointWeights.size()) ? result.pointWeights[static_cast<size_t>(i)] : 1.0);
        object.insert(QStringLiteral("inlier"), containsEdgePoint(result.inlierPoints, point));
        object.insert(QStringLiteral("outlier"), containsEdgePoint(result.outlierPoints, point));
        array.append(object);
    }
    return array;
}

bool saveFindLineReport(const VisionTools::FindLineResult& result,
                        const VisionTools::FindLineParams& params,
                        const QImage& image,
                        const QString& imageKind,
                        QString* reportPath,
                        QString* errorMessage)
{
    QJsonObject report;
    report.insert(QStringLiteral("type"), QStringLiteral("FindLineRunReport"));
    report.insert(QStringLiteral("version"), 1);
    report.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    report.insert(QStringLiteral("toolName"), QStringLiteral("FindLine"));
    report.insert(QStringLiteral("executionMode"), QStringLiteral("ordinary"));
    report.insert(QStringLiteral("imageWidth"), image.isNull() ? 0 : image.width());
    report.insert(QStringLiteral("imageHeight"), image.isNull() ? 0 : image.height());
    report.insert(QStringLiteral("imageKind"), imageKind);
    report.insert(QStringLiteral("ok"), result.ok);
    report.insert(QStringLiteral("message"), result.message);
    report.insert(QStringLiteral("inputImage"), inputImageToJson(image, imageKind));
    report.insert(QStringLiteral("runStatus"), runStatusToJson(result.ok, result.message));
    report.insert(QStringLiteral("searchRegion"), lineSearchRegionToJson(result.searchRegion));
    QJsonObject paramsJson;
    paramsJson.insert(QStringLiteral("caliper"), caliperParamsToJson(params.caliperParams));
    paramsJson.insert(QStringLiteral("minEdgeResponse"), params.minEdgeResponse);
    const QJsonObject fitParams = lineFitParamsToJson(params.fitParams);
    paramsJson.insert(QStringLiteral("fit"), fitParams);
    report.insert(QStringLiteral("params"), paramsJson);
    QJsonObject runParams;
    QJsonObject expectedLineSegment;
    const double angleRad = result.searchRegion.angleDeg * pi / 180.0;
    const double dx = std::cos(angleRad) * result.searchRegion.length * 0.5;
    const double dy = std::sin(angleRad) * result.searchRegion.length * 0.5;
    expectedLineSegment.insert(QStringLiteral("x1"), result.searchRegion.centerX - dx);
    expectedLineSegment.insert(QStringLiteral("y1"), result.searchRegion.centerY - dy);
    expectedLineSegment.insert(QStringLiteral("x2"), result.searchRegion.centerX + dx);
    expectedLineSegment.insert(QStringLiteral("y2"), result.searchRegion.centerY + dy);
    runParams.insert(QStringLiteral("expectedLineSegment"), expectedLineSegment);
    runParams.insert(QStringLiteral("numCalipers"), result.searchRegion.caliperCount);
    runParams.insert(QStringLiteral("numToIgnore"), 0);
    runParams.insert(QStringLiteral("caliperSearchLength"), result.searchRegion.searchLength);
    runParams.insert(QStringLiteral("caliperProjectionLength"), result.searchRegion.caliperWidth);
    runParams.insert(QStringLiteral("searchDirectionAngleDeg"), result.searchRegion.searchDirectionAngleDeg);
    runParams.insert(QStringLiteral("caliperRunParams"), caliperParamsToJson(params.caliperParams));
    runParams.insert(QStringLiteral("fitParams"), fitParams);
    runParams.insert(QStringLiteral("minEdgeResponse"), params.minEdgeResponse);
    report.insert(QStringLiteral("runParams"), runParams);
    report.insert(QStringLiteral("calipers"),
                  caliperResultsToJson(result.calipers,
                                       result.caliperResults,
                                       result.inlierPoints,
                                       result.outlierPoints,
                                       &params.caliperParams));
    QJsonObject fit;
    fit.insert(QStringLiteral("ok"), result.fitResult.ok);
    fit.insert(QStringLiteral("message"), result.fitResult.message);
    fit.insert(QStringLiteral("line"), lineModelToJson(result.fitResult.line));
    fit.insert(QStringLiteral("rmsError"), result.fitResult.rmsError);
    fit.insert(QStringLiteral("maxError"), result.fitResult.maxError);
    fit.insert(QStringLiteral("score"), result.fitResult.score);
    fit.insert(QStringLiteral("inputCount"), static_cast<int>(result.inputPoints.size()));
    fit.insert(QStringLiteral("inlierCount"), static_cast<int>(result.inlierPoints.size()));
    fit.insert(QStringLiteral("outlierCount"), static_cast<int>(result.outlierPoints.size()));
    fit.insert(QStringLiteral("pointResiduals"), lineResidualsToJson(result.fitResult.line, result.inputPoints, result.inlierPoints, result.outlierPoints));
    report.insert(QStringLiteral("fit"), fit);
    report.insert(QStringLiteral("selectedEdges"), edgePointsToJson(result.edgePoints, result.inlierPoints, result.outlierPoints));
    report.insert(QStringLiteral("inliers"), edgePointsToJson(result.inlierPoints, result.inlierPoints, result.outlierPoints));
    report.insert(QStringLiteral("outliers"), edgePointsToJson(result.outlierPoints, result.inlierPoints, result.outlierPoints));
    QJsonObject results;
    results.insert(QStringLiteral("fittedLine"), lineModelToJson(result.fitResult.line));
    results.insert(QStringLiteral("searchRegion"), lineSearchRegionToJson(result.searchRegion));
    results.insert(QStringLiteral("calipers"), report.value(QStringLiteral("calipers")));
    results.insert(QStringLiteral("candidatePoints"), edgePointsToJson(result.edgePoints, result.inlierPoints, result.outlierPoints));
    results.insert(QStringLiteral("usedPoints"), edgePointsToJson(result.inlierPoints, result.inlierPoints, result.outlierPoints));
    results.insert(QStringLiteral("ignoredPoints"), edgePointsToJson(result.outlierPoints, result.inlierPoints, result.outlierPoints));
    results.insert(QStringLiteral("outlierPoints"), edgePointsToJson(result.outlierPoints, result.inlierPoints, result.outlierPoints));
    results.insert(QStringLiteral("rmsError"), result.rmsError);
    results.insert(QStringLiteral("maxError"), result.maxError);
    results.insert(QStringLiteral("score"), result.score);
    results.insert(QStringLiteral("fit"), fit);
    report.insert(QStringLiteral("results"), results);

    const QString path = defaultToolReportPath(QStringLiteral("latest_find_line_report.json"));
    if (reportPath) {
        *reportPath = path;
    }
    QString error;
    const bool ok = saveJsonObject(path, report, &error);
    if (!ok && errorMessage) {
        *errorMessage = error;
    }
    return ok;
}

bool saveFindCircleReport(const VisionTools::FindCircleResult& result,
                          const VisionTools::FindCircleParams& params,
                          const QImage& image,
                          const QString& imageKind,
                          QString* reportPath,
                          QString* errorMessage)
{
    QJsonObject report;
    report.insert(QStringLiteral("type"), QStringLiteral("FindCircleRunReport"));
    report.insert(QStringLiteral("version"), 1);
    report.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    report.insert(QStringLiteral("toolName"), QStringLiteral("FindCircle"));
    report.insert(QStringLiteral("executionMode"), QStringLiteral("ordinary"));
    report.insert(QStringLiteral("imageWidth"), image.isNull() ? 0 : image.width());
    report.insert(QStringLiteral("imageHeight"), image.isNull() ? 0 : image.height());
    report.insert(QStringLiteral("imageKind"), imageKind);
    report.insert(QStringLiteral("ok"), result.ok);
    report.insert(QStringLiteral("message"), result.message);
    report.insert(QStringLiteral("inputImage"), inputImageToJson(image, imageKind));
    report.insert(QStringLiteral("runStatus"), runStatusToJson(result.ok, result.message));
    report.insert(QStringLiteral("searchRegion"), circleSearchRegionToJson(result.searchRegion));
    QJsonObject overlayGeometry;
    overlayGeometry.insert(QStringLiteral("baseCenterX"), result.searchRegion.centerX);
    overlayGeometry.insert(QStringLiteral("baseCenterY"), result.searchRegion.centerY);
    overlayGeometry.insert(QStringLiteral("baseRadius"), result.searchRegion.radius);
    overlayGeometry.insert(QStringLiteral("innerRadius"), std::max(0.0, result.searchRegion.radius - result.searchRegion.searchLength * 0.5));
    overlayGeometry.insert(QStringLiteral("outerRadius"), result.searchRegion.radius + result.searchRegion.searchLength * 0.5);
    overlayGeometry.insert(QStringLiteral("searchLength"), result.searchRegion.searchLength);
    overlayGeometry.insert(QStringLiteral("fittedCenterX"), result.fitResult.circle.centerX);
    overlayGeometry.insert(QStringLiteral("fittedCenterY"), result.fitResult.circle.centerY);
    overlayGeometry.insert(QStringLiteral("fittedRadius"), result.fitResult.circle.radius);
    overlayGeometry.insert(QStringLiteral("fittedMinusBaseCenterDx"), result.fitResult.circle.centerX - result.searchRegion.centerX);
    overlayGeometry.insert(QStringLiteral("fittedMinusBaseCenterDy"), result.fitResult.circle.centerY - result.searchRegion.centerY);
    overlayGeometry.insert(QStringLiteral("fittedMinusBaseRadius"), result.fitResult.circle.radius - result.searchRegion.radius);
    report.insert(QStringLiteral("editableCircleOverlay"), overlayGeometry);
    QJsonObject paramsJson;
    paramsJson.insert(QStringLiteral("caliper"), caliperParamsToJson(params.caliperParams));
    paramsJson.insert(QStringLiteral("minEdgeResponse"), params.minEdgeResponse);
    paramsJson.insert(QStringLiteral("circleExpectedPositionTolerance"), params.circleExpectedPositionTolerance);
    const QJsonObject fitParams = circleFitParamsToJson(params.fitParams);
    paramsJson.insert(QStringLiteral("fit"), fitParams);
    report.insert(QStringLiteral("params"), paramsJson);
    QJsonObject runParams;
    QJsonObject expectedCircularArc;
    expectedCircularArc.insert(QStringLiteral("centerX"), result.searchRegion.centerX);
    expectedCircularArc.insert(QStringLiteral("centerY"), result.searchRegion.centerY);
    expectedCircularArc.insert(QStringLiteral("radius"), result.searchRegion.radius);
    expectedCircularArc.insert(QStringLiteral("startAngleDeg"), result.searchRegion.startAngleDeg);
    expectedCircularArc.insert(QStringLiteral("spanAngleDeg"), result.searchRegion.spanAngleDeg);
    runParams.insert(QStringLiteral("expectedCircularArc"), expectedCircularArc);
    runParams.insert(QStringLiteral("numCalipers"), result.searchRegion.caliperCount);
    runParams.insert(QStringLiteral("numToIgnore"), 0);
    runParams.insert(QStringLiteral("caliperSearchLength"), result.searchRegion.searchLength);
    runParams.insert(QStringLiteral("caliperProjectionLength"), result.searchRegion.caliperWidth);
    runParams.insert(QStringLiteral("searchDirection"), result.searchRegion.searchDirection == VisionTools::CircleSearchDirection::Inward
                         ? QStringLiteral("Inward")
                         : QStringLiteral("Outward"));
    runParams.insert(QStringLiteral("caliperRunParams"), caliperParamsToJson(params.caliperParams));
    runParams.insert(QStringLiteral("fitParams"), fitParams);
    runParams.insert(QStringLiteral("minEdgeResponse"), params.minEdgeResponse);
    runParams.insert(QStringLiteral("expectedPositionTolerance"), params.circleExpectedPositionTolerance);
    report.insert(QStringLiteral("runParams"), runParams);
    report.insert(QStringLiteral("calipers"),
                  caliperResultsToJson(result.calipers,
                                       result.caliperResults,
                                       result.inlierPoints,
                                       result.outlierPoints,
                                       &params.caliperParams));
    QJsonObject diagnostics;
    diagnostics.insert(QStringLiteral("caliperCount"), result.diagnostics.caliperCount);
    diagnostics.insert(QStringLiteral("caliperHitCount"), result.diagnostics.caliperHitCount);
    diagnostics.insert(QStringLiteral("selectedEdgeCount"), result.diagnostics.selectedEdgeCount);
    diagnostics.insert(QStringLiteral("withinExpectedCount"), result.diagnostics.withinExpectedCount);
    diagnostics.insert(QStringLiteral("rejectedByExpectedWindowCount"), result.diagnostics.rejectedByExpectedWindowCount);
    diagnostics.insert(QStringLiteral("fitInputPointsCount"), result.diagnostics.fitInputPointsCount);
    diagnostics.insert(QStringLiteral("initialFitPointCount"), result.diagnostics.initialFitPointCount);
    diagnostics.insert(QStringLiteral("inlierCount"), result.diagnostics.inlierCount);
    diagnostics.insert(QStringLiteral("outlierCount"), result.diagnostics.outlierCount);
    diagnostics.insert(QStringLiteral("finalFitPointCount"), result.diagnostics.finalFitPointCount);
    diagnostics.insert(QStringLiteral("geometryRefinementUsed"), result.diagnostics.geometryRefinementUsed);
    diagnostics.insert(QStringLiteral("ok"), result.diagnostics.ok);
    report.insert(QStringLiteral("diagnostics"), diagnostics);
    QJsonObject initialFit;
    initialFit.insert(QStringLiteral("ok"), result.initialFitResult.ok);
    initialFit.insert(QStringLiteral("message"), result.initialFitResult.message);
    initialFit.insert(QStringLiteral("circle"), circleModelToJson(result.initialFitResult.circle));
    initialFit.insert(QStringLiteral("rmsError"), result.initialFitResult.rmsError);
    initialFit.insert(QStringLiteral("maxError"), result.initialFitResult.maxError);
    initialFit.insert(QStringLiteral("score"), result.initialFitResult.score);
    initialFit.insert(QStringLiteral("inputCount"), static_cast<int>(result.initialFitResult.inputPoints.size()));
    initialFit.insert(QStringLiteral("inlierCount"), static_cast<int>(result.initialFitResult.inlierPoints.size()));
    initialFit.insert(QStringLiteral("outlierCount"), static_cast<int>(result.initialFitResult.outlierPoints.size()));
    report.insert(QStringLiteral("initialFit"), initialFit);
    QJsonObject fit;
    fit.insert(QStringLiteral("ok"), result.fitResult.ok);
    fit.insert(QStringLiteral("message"), result.fitResult.message);
    fit.insert(QStringLiteral("circle"), circleModelToJson(result.fitResult.circle));
    fit.insert(QStringLiteral("centerDxFromInitial"), result.fitResult.circle.centerX - result.initialFitResult.circle.centerX);
    fit.insert(QStringLiteral("centerDyFromInitial"), result.fitResult.circle.centerY - result.initialFitResult.circle.centerY);
    fit.insert(QStringLiteral("radiusDiffFromInitial"), result.fitResult.circle.radius - result.initialFitResult.circle.radius);
    fit.insert(QStringLiteral("rmsError"), result.fitResult.rmsError);
    fit.insert(QStringLiteral("maxError"), result.fitResult.maxError);
    fit.insert(QStringLiteral("score"), result.fitResult.score);
    fit.insert(QStringLiteral("inputCount"), static_cast<int>(result.inputPoints.size()));
    fit.insert(QStringLiteral("inlierCount"), static_cast<int>(result.inlierPoints.size()));
    fit.insert(QStringLiteral("outlierCount"), static_cast<int>(result.outlierPoints.size()));
    fit.insert(QStringLiteral("pointResiduals"), circleResidualsToJson(result.fitResult.circle, result.inputPoints, result.inlierPoints, result.outlierPoints));
    fit.insert(QStringLiteral("angularResiduals"), circleAngularResidualsToJson(result.fitResult.circle, result.inputPoints, result.inlierPoints, result.outlierPoints));
    report.insert(QStringLiteral("fit"), fit);
    report.insert(QStringLiteral("candidateEdgePoints"), edgePointsToJson(result.candidateEdgePoints, result.inlierPoints, result.outlierPoints));
    report.insert(QStringLiteral("selectedEdges"), edgePointsToJson(result.edgePoints, result.inlierPoints, result.outlierPoints));
    report.insert(QStringLiteral("rejectedEdges"), edgePointsToJson(result.rejectedEdgePoints));
    report.insert(QStringLiteral("inliers"), edgePointsToJson(result.inlierPoints, result.inlierPoints, result.outlierPoints));
    report.insert(QStringLiteral("outliers"), edgePointsToJson(result.outlierPoints, result.inlierPoints, result.outlierPoints));
    QJsonObject fittedCircularArc;
    fittedCircularArc.insert(QStringLiteral("centerX"), result.fitResult.circle.centerX);
    fittedCircularArc.insert(QStringLiteral("centerY"), result.fitResult.circle.centerY);
    fittedCircularArc.insert(QStringLiteral("radius"), result.fitResult.circle.radius);
    fittedCircularArc.insert(QStringLiteral("startAngleDeg"), result.searchRegion.startAngleDeg);
    fittedCircularArc.insert(QStringLiteral("spanAngleDeg"), result.searchRegion.spanAngleDeg);
    QJsonObject results;
    results.insert(QStringLiteral("expectedCircularArc"), expectedCircularArc);
    results.insert(QStringLiteral("fittedCircularArc"), fittedCircularArc);
    results.insert(QStringLiteral("fittedCircle"), circleModelToJson(result.fitResult.circle));
    results.insert(QStringLiteral("initialFit"), initialFit);
    results.insert(QStringLiteral("calipers"), report.value(QStringLiteral("calipers")));
    results.insert(QStringLiteral("candidatePoints"), edgePointsToJson(result.candidateEdgePoints, result.inlierPoints, result.outlierPoints));
    results.insert(QStringLiteral("usedPoints"), edgePointsToJson(result.inlierPoints, result.inlierPoints, result.outlierPoints));
    results.insert(QStringLiteral("ignoredPoints"), edgePointsToJson(result.rejectedEdgePoints));
    results.insert(QStringLiteral("outlierPoints"), edgePointsToJson(result.outlierPoints, result.inlierPoints, result.outlierPoints));
    results.insert(QStringLiteral("diagnostics"), diagnostics);
    results.insert(QStringLiteral("rmsError"), result.rmsError);
    results.insert(QStringLiteral("maxError"), result.maxError);
    results.insert(QStringLiteral("score"), result.score);
    results.insert(QStringLiteral("fit"), fit);
    report.insert(QStringLiteral("results"), results);

    const QString path = defaultToolReportPath(QStringLiteral("latest_find_circle_report.json"));
    if (reportPath) {
        *reportPath = path;
    }
    QString error;
    const bool ok = saveJsonObject(path, report, &error);
    if (!ok && errorMessage) {
        *errorMessage = error;
    }
    return ok;
}

QJsonObject findCircleRawRunItemToJson(int index,
                                       const FindGroundTruthItem* gtCircle,
                                       const VisionTools::FindCircleResult& result,
                                       const VisionTools::FindCircleParams& params)
{
    QJsonObject item;
    item.insert(QStringLiteral("index"), index);
    item.insert(QStringLiteral("id"), gtCircle && !gtCircle->id.isEmpty() ? gtCircle->id : QStringLiteral("circle_%1").arg(index + 1, 3, 10, QLatin1Char('0')));
    item.insert(QStringLiteral("type"), QStringLiteral("circle"));
    item.insert(QStringLiteral("ok"), result.ok);
    item.insert(QStringLiteral("message"), result.message);
    item.insert(QStringLiteral("searchRegion"), circleSearchRegionToJson(result.searchRegion));
    if (gtCircle) {
        item.insert(QStringLiteral("gtGeometry"), gtCircleGeometryToJson(*gtCircle));
    }

    QJsonObject diagnostics;
    diagnostics.insert(QStringLiteral("caliperCount"), result.diagnostics.caliperCount);
    diagnostics.insert(QStringLiteral("caliperHitCount"), result.diagnostics.caliperHitCount);
    diagnostics.insert(QStringLiteral("selectedEdgeCount"), result.diagnostics.selectedEdgeCount);
    diagnostics.insert(QStringLiteral("withinExpectedCount"), result.diagnostics.withinExpectedCount);
    diagnostics.insert(QStringLiteral("rejectedByExpectedWindowCount"), result.diagnostics.rejectedByExpectedWindowCount);
    diagnostics.insert(QStringLiteral("fitInputPointsCount"), result.diagnostics.fitInputPointsCount);
    diagnostics.insert(QStringLiteral("initialFitPointCount"), result.diagnostics.initialFitPointCount);
    diagnostics.insert(QStringLiteral("inlierCount"), result.diagnostics.inlierCount);
    diagnostics.insert(QStringLiteral("outlierCount"), result.diagnostics.outlierCount);
    diagnostics.insert(QStringLiteral("finalFitPointCount"), result.diagnostics.finalFitPointCount);
    diagnostics.insert(QStringLiteral("geometryRefinementUsed"), result.diagnostics.geometryRefinementUsed);
    diagnostics.insert(QStringLiteral("ok"), result.diagnostics.ok);
    item.insert(QStringLiteral("diagnostics"), diagnostics);

    item.insert(QStringLiteral("calipers"),
                caliperResultsToJson(result.calipers,
                                     result.caliperResults,
                                     result.inlierPoints,
                                     result.outlierPoints,
                                     &params.caliperParams));

    QJsonObject fit;
    fit.insert(QStringLiteral("ok"), result.fitResult.ok);
    fit.insert(QStringLiteral("message"), result.fitResult.message);
    fit.insert(QStringLiteral("circle"), circleModelToJson(result.fitResult.circle));
    fit.insert(QStringLiteral("rmsError"), result.fitResult.rmsError);
    fit.insert(QStringLiteral("maxError"), result.fitResult.maxError);
    fit.insert(QStringLiteral("score"), result.fitResult.score);
    fit.insert(QStringLiteral("inputCount"), static_cast<int>(result.inputPoints.size()));
    fit.insert(QStringLiteral("inlierCount"), static_cast<int>(result.inlierPoints.size()));
    fit.insert(QStringLiteral("outlierCount"), static_cast<int>(result.outlierPoints.size()));
    fit.insert(QStringLiteral("pointResiduals"), circleResidualsToJson(result.fitResult.circle, result.inputPoints, result.inlierPoints, result.outlierPoints));
    fit.insert(QStringLiteral("angularResiduals"), circleAngularResidualsToJson(result.fitResult.circle, result.inputPoints, result.inlierPoints, result.outlierPoints));
    item.insert(QStringLiteral("fit"), fit);

    item.insert(QStringLiteral("candidateEdgePoints"), edgePointsToJson(result.candidateEdgePoints, result.inlierPoints, result.outlierPoints));
    item.insert(QStringLiteral("selectedEdges"), edgePointsToJson(result.edgePoints, result.inlierPoints, result.outlierPoints));
    item.insert(QStringLiteral("rejectedEdges"), edgePointsToJson(result.rejectedEdgePoints));
    item.insert(QStringLiteral("inliers"), edgePointsToJson(result.inlierPoints, result.inlierPoints, result.outlierPoints));
    item.insert(QStringLiteral("outliers"), edgePointsToJson(result.outlierPoints, result.inlierPoints, result.outlierPoints));
    if (gtCircle) {
        item.insert(QStringLiteral("comparison_to_gt"), circleComparisonToJson(*gtCircle, result.fitResult.circle));
        item.insert(QStringLiteral("point_comparison_to_gt"), pointComparisonToGtJson(result.edgePoints, gtCircle->edgePoints));
        item.insert(QStringLiteral("point_comparison_summary"), pointComparisonSummaryToGtJson(result.edgePoints, gtCircle->edgePoints));
    }
    return item;
}

bool saveFindCircleMultiRunReport(const FindGroundTruthData& gt,
                                  const std::vector<std::pair<const FindGroundTruthItem*, VisionTools::FindCircleResult>>& results,
                                  const VisionTools::FindCircleParams& params,
                                  const QImage& image,
                                  const QString& imageKind,
                                  QString* reportPath,
                                  QString* errorMessage)
{
    QJsonObject report;
    report.insert(QStringLiteral("type"), QStringLiteral("FindCircleMultiRunReport"));
    report.insert(QStringLiteral("version"), 1);
    report.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    report.insert(QStringLiteral("toolName"), QStringLiteral("FindCircle"));
    report.insert(QStringLiteral("executionMode"), QStringLiteral("ordinary"));
    report.insert(QStringLiteral("imageWidth"), image.isNull() ? 0 : image.width());
    report.insert(QStringLiteral("imageHeight"), image.isNull() ? 0 : image.height());
    report.insert(QStringLiteral("imageKind"), imageKind);
    report.insert(QStringLiteral("inputImage"), inputImageToJson(image, imageKind));
    report.insert(QStringLiteral("coordinate_frame"), findGtCoordinateFrameToJson());
    report.insert(QStringLiteral("reference_gt_path"), gt.path);

    QJsonObject paramsJson;
    paramsJson.insert(QStringLiteral("caliper"), caliperParamsToJson(params.caliperParams));
    paramsJson.insert(QStringLiteral("minEdgeResponse"), params.minEdgeResponse);
    paramsJson.insert(QStringLiteral("circleExpectedPositionTolerance"), params.circleExpectedPositionTolerance);
    paramsJson.insert(QStringLiteral("fit"), circleFitParamsToJson(params.fitParams));
    report.insert(QStringLiteral("params"), paramsJson);

    QJsonArray items;
    int okCount = 0;
    for (int i = 0; i < static_cast<int>(results.size()); ++i) {
        const auto& entry = results[static_cast<size_t>(i)];
        if (entry.second.ok) {
            ++okCount;
        }
        items.append(findCircleRawRunItemToJson(i, entry.first, entry.second, params));
    }
    report.insert(QStringLiteral("ok"), okCount == static_cast<int>(results.size()) && !results.empty());
    report.insert(QStringLiteral("circleCount"), static_cast<int>(results.size()));
    report.insert(QStringLiteral("okCount"), okCount);
    report.insert(QStringLiteral("items"), items);

    const QString path = defaultToolReportPath(QStringLiteral("latest_find_circle_report.json"));
    if (reportPath) {
        *reportPath = path;
    }
    QString error;
    const bool ok = saveJsonObject(path, report, &error);
    if (!ok && errorMessage) {
        *errorMessage = error;
    }
    return ok;
}

bool saveFindEllipseReport(const VisionTools::FindEllipseResult& result,
                           const VisionTools::FindEllipseParams& params,
                           const QImage& image,
                           const QString& imageKind,
                           const QString& robustName,
                           QString* reportPath,
                           QString* errorMessage)
{
    QJsonObject report;
    report.insert(QStringLiteral("type"), QStringLiteral("FindEllipseRunReport"));
    report.insert(QStringLiteral("version"), 1);
    report.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    report.insert(QStringLiteral("toolName"), QStringLiteral("FindEllipse"));
    report.insert(QStringLiteral("imageWidth"), image.isNull() ? 0 : image.width());
    report.insert(QStringLiteral("imageHeight"), image.isNull() ? 0 : image.height());
    report.insert(QStringLiteral("imageKind"), imageKind);
    report.insert(QStringLiteral("ok"), result.ok);
    report.insert(QStringLiteral("message"), result.message);
    report.insert(QStringLiteral("inputImage"), inputImageToJson(image, imageKind));
    report.insert(QStringLiteral("runStatus"), runStatusToJson(result.ok, result.message));
    QJsonObject paramsJson;
    paramsJson.insert(QStringLiteral("centerX"), params.centerX);
    paramsJson.insert(QStringLiteral("centerY"), params.centerY);
    paramsJson.insert(QStringLiteral("radiusA"), params.radiusA);
    paramsJson.insert(QStringLiteral("radiusB"), params.radiusB);
    paramsJson.insert(QStringLiteral("angleDeg"), params.angleDeg);
    paramsJson.insert(QStringLiteral("startAngleDeg"), params.startAngleDeg);
    paramsJson.insert(QStringLiteral("spanAngleDeg"), params.spanAngleDeg);
    paramsJson.insert(QStringLiteral("caliperCount"), params.caliperCount);
    paramsJson.insert(QStringLiteral("searchLength"), params.searchLength);
    paramsJson.insert(QStringLiteral("projectionWidth"), params.projectionWidth);
    paramsJson.insert(QStringLiteral("polarity"), edgePolarityName(params.polarity));
    paramsJson.insert(QStringLiteral("selection"), edgeSelectionName(params.selection));
    paramsJson.insert(QStringLiteral("minResponse"), params.minResponse);
    paramsJson.insert(QStringLiteral("maxResidual"), params.maxResidual);
    paramsJson.insert(QStringLiteral("maxIterations"), params.maxIterations);
    paramsJson.insert(QStringLiteral("searchDirection"), params.searchDirection == VisionTools::EllipseSearchDirection::FromOutsideToInside
                          ? QStringLiteral("FromOutsideToInside")
                          : QStringLiteral("FromInsideToOutside"));
    paramsJson.insert(QStringLiteral("useExpectedAsInitial"), params.useExpectedAsInitial);
    paramsJson.insert(QStringLiteral("enableRobustFiltering"), params.enableRobustFiltering);
    paramsJson.insert(QStringLiteral("enableNonlinearRefine"), params.enableNonlinearRefine);
    const QJsonObject robust = ellipseRobustOptionsToJson(params.robust, robustName);
    paramsJson.insert(QStringLiteral("robust"), robust);
    report.insert(QStringLiteral("params"), paramsJson);
    QJsonObject expectedEllipticalArc;
    expectedEllipticalArc.insert(QStringLiteral("centerX"), params.centerX);
    expectedEllipticalArc.insert(QStringLiteral("centerY"), params.centerY);
    expectedEllipticalArc.insert(QStringLiteral("radiusA"), params.radiusA);
    expectedEllipticalArc.insert(QStringLiteral("radiusB"), params.radiusB);
    expectedEllipticalArc.insert(QStringLiteral("angleDeg"), params.angleDeg);
    expectedEllipticalArc.insert(QStringLiteral("startAngleDeg"), params.startAngleDeg);
    expectedEllipticalArc.insert(QStringLiteral("spanAngleDeg"), params.spanAngleDeg);
    QJsonObject fitParams;
    fitParams.insert(QStringLiteral("maxResidual"), params.maxResidual);
    fitParams.insert(QStringLiteral("minInlierCount"), 5);
    fitParams.insert(QStringLiteral("maxIterations"), params.maxIterations);
    fitParams.insert(QStringLiteral("initialLambda"), 1.0e-3);
    fitParams.insert(QStringLiteral("minRadius"), 1.0);
    fitParams.insert(QStringLiteral("robust"), robust);
    QJsonObject runParams;
    runParams.insert(QStringLiteral("expectedEllipticalArc"), expectedEllipticalArc);
    runParams.insert(QStringLiteral("numCalipers"), params.caliperCount);
    runParams.insert(QStringLiteral("numToIgnore"), 0);
    runParams.insert(QStringLiteral("caliperSearchLength"), params.searchLength);
    runParams.insert(QStringLiteral("caliperProjectionLength"), params.projectionWidth);
    runParams.insert(QStringLiteral("searchDirection"), params.searchDirection == VisionTools::EllipseSearchDirection::FromOutsideToInside
                         ? QStringLiteral("FromOutsideToInside")
                         : QStringLiteral("FromInsideToOutside"));
    QJsonObject caliperRunParams;
    caliperRunParams.insert(QStringLiteral("polarity"), edgePolarityName(params.polarity));
    caliperRunParams.insert(QStringLiteral("selection"), edgeSelectionName(params.selection));
    caliperRunParams.insert(QStringLiteral("minResponse"), params.minResponse);
    caliperRunParams.insert(QStringLiteral("enableSubpixel"), true);
    runParams.insert(QStringLiteral("caliperRunParams"), caliperRunParams);
    runParams.insert(QStringLiteral("fitParams"), fitParams);
    runParams.insert(QStringLiteral("minEdgeResponse"), params.minResponse);
    runParams.insert(QStringLiteral("edgeSelection"), edgeSelectionName(params.selection));
    runParams.insert(QStringLiteral("useExpectedAsInitial"), params.useExpectedAsInitial);
    runParams.insert(QStringLiteral("enableRobustFiltering"), params.enableRobustFiltering);
    runParams.insert(QStringLiteral("enableNonlinearRefine"), params.enableNonlinearRefine);
    report.insert(QStringLiteral("runParams"), runParams);
    report.insert(QStringLiteral("expectedEllipse"), ellipseModelToJson(result.expectedEllipse));
    report.insert(QStringLiteral("fittedEllipse"), ellipseModelToJson(result.fittedEllipse));
    report.insert(QStringLiteral("calipers"), [&]() {
        QJsonArray array;
        for (int i = 0; i < static_cast<int>(result.calipers.size()); ++i) {
            QJsonObject object;
            object.insert(QStringLiteral("index"), i);
            object.insert(QStringLiteral("region"), caliperRegionToJson(result.calipers[static_cast<size_t>(i)]));
            if (i < static_cast<int>(result.caliperHitPoints.size())) {
                object.insert(QStringLiteral("selectedEdge"), edgePointToJson(result.caliperHitPoints[static_cast<size_t>(i)]));
                object.insert(QStringLiteral("selectedInlier"), containsEdgePoint(result.inlierPoints, result.caliperHitPoints[static_cast<size_t>(i)]));
                object.insert(QStringLiteral("selectedOutlier"), containsEdgePoint(result.outlierPoints, result.caliperHitPoints[static_cast<size_t>(i)]));
            }
            array.append(object);
        }
        return array;
    }());
    QJsonObject diagnostics;
    diagnostics.insert(QStringLiteral("inputCount"), result.diagnostics.inputCount);
    diagnostics.insert(QStringLiteral("candidateCount"), result.diagnostics.candidateCount);
    diagnostics.insert(QStringLiteral("inlierCount"), result.diagnostics.inlierCount);
    diagnostics.insert(QStringLiteral("outlierCount"), result.diagnostics.outlierCount);
    diagnostics.insert(QStringLiteral("inlierRatio"), result.diagnostics.inlierRatio);
    diagnostics.insert(QStringLiteral("rmsError"), result.diagnostics.rmsError);
    diagnostics.insert(QStringLiteral("maxError"), result.diagnostics.maxError);
    diagnostics.insert(QStringLiteral("medianError"), result.diagnostics.medianError);
    diagnostics.insert(QStringLiteral("meanAbsError"), result.diagnostics.meanAbsError);
    diagnostics.insert(QStringLiteral("centerShiftFromExpected"), result.diagnostics.centerShiftFromExpected);
    diagnostics.insert(QStringLiteral("radiusAErrorRatio"), result.diagnostics.radiusAErrorRatio);
    diagnostics.insert(QStringLiteral("radiusBErrorRatio"), result.diagnostics.radiusBErrorRatio);
    diagnostics.insert(QStringLiteral("angleErrorDeg"), result.diagnostics.angleErrorDeg);
    diagnostics.insert(QStringLiteral("conditionHint"), result.diagnostics.conditionHint);
    diagnostics.insert(QStringLiteral("failureReason"), result.diagnostics.failureReason);
    report.insert(QStringLiteral("diagnostics"), diagnostics);
    report.insert(QStringLiteral("pointEvaluations"), ellipsePointEvaluationsToJson(result));
    report.insert(QStringLiteral("inputPoints"), edgePointsToJson(result.inputPoints, result.inlierPoints, result.outlierPoints));
    report.insert(QStringLiteral("inliers"), edgePointsToJson(result.inlierPoints, result.inlierPoints, result.outlierPoints));
    report.insert(QStringLiteral("outliers"), edgePointsToJson(result.outlierPoints, result.inlierPoints, result.outlierPoints));
    report.insert(QStringLiteral("pointResiduals"), doubleVectorToJson(result.pointResiduals));
    report.insert(QStringLiteral("pointWeights"), doubleVectorToJson(result.pointWeights));
    QJsonObject results;
    results.insert(QStringLiteral("expectedEllipticalArc"), expectedEllipticalArc);
    results.insert(QStringLiteral("expectedEllipse"), ellipseModelToJson(result.expectedEllipse));
    results.insert(QStringLiteral("fittedEllipse"), ellipseModelToJson(result.fittedEllipse));
    results.insert(QStringLiteral("calipers"), report.value(QStringLiteral("calipers")));
    results.insert(QStringLiteral("candidatePoints"), edgePointsToJson(result.caliperHitPoints, result.inlierPoints, result.outlierPoints));
    results.insert(QStringLiteral("usedPoints"), edgePointsToJson(result.inlierPoints, result.inlierPoints, result.outlierPoints));
    results.insert(QStringLiteral("ignoredPoints"), edgePointsToJson(result.outlierPoints, result.inlierPoints, result.outlierPoints));
    results.insert(QStringLiteral("outlierPoints"), edgePointsToJson(result.outlierPoints, result.inlierPoints, result.outlierPoints));
    results.insert(QStringLiteral("pointResiduals"), doubleVectorToJson(result.pointResiduals));
    results.insert(QStringLiteral("pointWeights"), doubleVectorToJson(result.pointWeights));
    results.insert(QStringLiteral("diagnostics"), diagnostics);
    results.insert(QStringLiteral("rmsError"), result.rmsError);
    results.insert(QStringLiteral("maxError"), result.maxError);
    results.insert(QStringLiteral("score"), result.score);
    report.insert(QStringLiteral("results"), results);

    const QString path = defaultToolReportPath(QStringLiteral("latest_find_ellipse_report.json"));
    if (reportPath) {
        *reportPath = path;
    }
    QString error;
    const bool ok = saveJsonObject(path, report, &error);
    if (!ok && errorMessage) {
        *errorMessage = error;
    }
    return ok;
}

VisionTools::Matching::ShapeMatch::Pose2D expectedModelCenterPose(
    const ShapeGroundTruthData& groundTruth,
    const ShapeGroundTruthInstance& instance,
    const VisionTools::Matching::ShapeMatch::TemplateModel& model)
{
    using namespace VisionTools::Matching::ShapeMatch;

    Pose2D pose;
    if (!groundTruth.valid || !model.isValid()) {
        return pose;
    }

    const cv::Point2f origin0(static_cast<float>(groundTruth.trainingOrigin.x()),
                              static_cast<float>(groundTruth.trainingOrigin.y()));
    const cv::Point2f modelCenter0 = model.center0;
    const cv::Point2f originToModelCenter = modelCenter0 - origin0;
    const cv::Point2f rotated = Geometry::rotateImagePointCCW(originToModelCenter, instance.thetaDeg);
    pose.x = instance.x + rotated.x;
    pose.y = instance.y + rotated.y;
    pose.angleDeg = Geometry::normalizeAngleDeg(instance.thetaDeg);
    pose.valid = true;
    return pose;
}

QJsonObject fullResPoseToJson(const VisionTools::Matching::ShapeMatch::FullResContourVotePose& pose)
{
    QJsonObject object;
    object.insert(QStringLiteral("x"), pose.pose0.x);
    object.insert(QStringLiteral("y"), pose.pose0.y);
    object.insert(QStringLiteral("angleDeg"), pose.pose0.angleDeg);
    object.insert(QStringLiteral("finalScore"), pose.finalScore);
    object.insert(QStringLiteral("voteScore"), pose.voteScore);
    object.insert(QStringLiteral("distanceScore"), pose.distanceScore);
    object.insert(QStringLiteral("templateSupportRatio"), pose.templateSupportRatio);
    object.insert(QStringLiteral("voteCount"), pose.voteCount);
    object.insert(QStringLiteral("supportedTemplateFeatureCount"), pose.supportedTemplateFeatureCount);
    object.insert(QStringLiteral("supportingObservedPointCount"), pose.supportingObservedPointCount);
    object.insert(QStringLiteral("normalScore"), pose.normalScore);
    object.insert(QStringLiteral("mirrorScore"), pose.mirrorScore);
    object.insert(QStringLiteral("mirrorRejected"), pose.mirrorRejected);
    object.insert(QStringLiteral("contourId"), pose.contourId);
    object.insert(QStringLiteral("valid"), pose.valid);
    object.insert(QStringLiteral("rejectReason"), QString::fromStdString(pose.rejectReason));
    return object;
}

QJsonObject fullResContourToJson(const VisionTools::Matching::ShapeMatch::ContourRectangle& contour)
{
    QJsonObject object;
    object.insert(QStringLiteral("contourId"), contour.contourId);
    object.insert(QStringLiteral("centerX"), contour.rect2.center.x);
    object.insert(QStringLiteral("centerY"), contour.rect2.center.y);
    object.insert(QStringLiteral("angleDeg"), contour.rect2.angleDeg);
    object.insert(QStringLiteral("length1"), contour.rect2.length1);
    object.insert(QStringLiteral("length2"), contour.rect2.length2);
    object.insert(QStringLiteral("area"), VisionTools::Matching::ShapeMatch::rectangle2Area(contour.rect2));
    object.insert(QStringLiteral("bbox"), cvRectToJson(contour.bbox));
    object.insert(QStringLiteral("arcLength"), contour.arcLength);
    object.insert(QStringLiteral("accepted"), contour.accepted);
    object.insert(QStringLiteral("rejectReason"), QString::fromStdString(contour.rejectReason));
    return object;
}

QJsonObject nearestFullResPoseJson(
    const std::vector<VisionTools::Matching::ShapeMatch::FullResContourVotePose>& poses,
    const VisionTools::Matching::ShapeMatch::Pose2D& expectedPose)
{
    using namespace VisionTools::Matching::ShapeMatch;

    QJsonObject object;
    object.insert(QStringLiteral("found"), false);
    if (!expectedPose.valid || poses.empty()) {
        return object;
    }

    const FullResContourVotePose* nearest = nullptr;
    double bestDistance = std::numeric_limits<double>::max();
    for (const FullResContourVotePose& pose : poses) {
        const double dx = pose.pose0.x - expectedPose.x;
        const double dy = pose.pose0.y - expectedPose.y;
        const double distance = std::hypot(dx, dy);
        if (distance < bestDistance) {
            bestDistance = distance;
            nearest = &pose;
        }
    }

    if (!nearest) {
        return object;
    }

    const double angleError = std::abs(Geometry::angleDiffDeg(nearest->pose0.angleDeg, expectedPose.angleDeg));
    const double angleError180 = std::min(angleError,
                                          std::abs(Geometry::angleDiffDeg(nearest->pose0.angleDeg,
                                                                         Geometry::normalizeAngleDeg(expectedPose.angleDeg + 180.0))));
    object = fullResPoseToJson(*nearest);
    object.insert(QStringLiteral("found"), true);
    object.insert(QStringLiteral("centerErrorPx"), bestDistance);
    object.insert(QStringLiteral("angleErrorDeg"), angleError);
    object.insert(QStringLiteral("angleErrorWith180SymmetryDeg"), angleError180);
    return object;
}

QJsonObject nearestFullResContourJson(
    const std::vector<VisionTools::Matching::ShapeMatch::ContourRectangle>& contours,
    const VisionTools::Matching::ShapeMatch::Pose2D& expectedPose)
{
    using namespace VisionTools::Matching::ShapeMatch;

    QJsonObject object;
    object.insert(QStringLiteral("found"), false);
    if (!expectedPose.valid || contours.empty()) {
        return object;
    }

    const ContourRectangle* nearest = nullptr;
    double bestDistance = std::numeric_limits<double>::max();
    for (const ContourRectangle& contour : contours) {
        const double dx = contour.rect2.center.x - expectedPose.x;
        const double dy = contour.rect2.center.y - expectedPose.y;
        const double distance = std::hypot(dx, dy);
        if (distance < bestDistance) {
            bestDistance = distance;
            nearest = &contour;
        }
    }

    if (!nearest) {
        return object;
    }

    object = fullResContourToJson(*nearest);
    object.insert(QStringLiteral("found"), true);
    object.insert(QStringLiteral("centerErrorPx"), bestDistance);
    return object;
}

QJsonObject rejectedPoseReasonCountsJson(
    const std::vector<VisionTools::Matching::ShapeMatch::FullResContourVotePose>& rejectedPoses)
{
    QMap<QString, int> counts;
    for (const VisionTools::Matching::ShapeMatch::FullResContourVotePose& pose : rejectedPoses) {
        const QString reason = QString::fromStdString(pose.rejectReason).isEmpty()
            ? QStringLiteral("<empty>")
            : QString::fromStdString(pose.rejectReason);
        counts[reason] += 1;
    }

    QJsonObject object;
    for (auto it = counts.cbegin(); it != counts.cend(); ++it) {
        object.insert(it.key(), it.value());
    }
    return object;
}

QJsonObject buildGroundTruthTraceReport(
    const ShapeGroundTruthData& groundTruth,
    const VisionTools::Matching::ShapeMatch::TemplateModel& model,
    const VisionTools::Matching::ShapeMatch::FullResContourVoteResult& voteResult)
{
    using namespace VisionTools::Matching::ShapeMatch;

    QJsonObject report;
    report.insert(QStringLiteral("enabled"), groundTruth.valid);
    if (!groundTruth.valid) {
        report.insert(QStringLiteral("message"), QStringLiteral("no ground truth loaded"));
        return report;
    }

    constexpr double kAcceptedCenterThresholdPx = 40.0;
    constexpr double kAcceptedAngleThresholdDeg = 20.0;
    constexpr double kPoseCenterThresholdPx = 60.0;
    constexpr double kPoseAngleThresholdDeg = 20.0;
    constexpr double kContourCenterThresholdPx = 160.0;

    QJsonObject thresholds;
    thresholds.insert(QStringLiteral("acceptedCenterPx"), kAcceptedCenterThresholdPx);
    thresholds.insert(QStringLiteral("acceptedAngleDeg"), kAcceptedAngleThresholdDeg);
    thresholds.insert(QStringLiteral("poseCenterPx"), kPoseCenterThresholdPx);
    thresholds.insert(QStringLiteral("poseAngleDeg"), kPoseAngleThresholdDeg);
    thresholds.insert(QStringLiteral("contourCenterPx"), kContourCenterThresholdPx);
    report.insert(QStringLiteral("thresholds"), thresholds);

    const QPointF originToModelCenter(model.center0.x - groundTruth.trainingOrigin.x(),
                                      model.center0.y - groundTruth.trainingOrigin.y());
    report.insert(QStringLiteral("originToModelCenter0"), pointToJson(originToModelCenter));
    report.insert(QStringLiteral("groundTruth"), shapeGroundTruthToJson(groundTruth));
    report.insert(QStringLiteral("rejectedPoseReasonCounts"), rejectedPoseReasonCountsJson(voteResult.rejectedPoses));

    QJsonArray traces;
    int acceptedNearCount = 0;
    int distanceRejectedNearCount = 0;
    int supportPassedTruncatedNearCount = 0;
    int supportFailedNearCount = 0;
    int accumulatorOnlyNearCount = 0;
    int contourOnlyCount = 0;
    int missedBeforeContourCount = 0;
    for (const ShapeGroundTruthInstance& instance : groundTruth.instances) {
        const Pose2D expectedPose = expectedModelCenterPose(groundTruth, instance, model);
        QJsonObject accumulatorPeak = nearestFullResPoseJson(voteResult.debug.accumulatorPeakPoses, expectedPose);
        QJsonObject supportPassed = nearestFullResPoseJson(voteResult.debug.supportPassedHypotheses, expectedPose);
        QJsonObject distanceScored = nearestFullResPoseJson(voteResult.debug.distanceScoredHypotheses, expectedPose);
        QJsonObject accepted = nearestFullResPoseJson(voteResult.poses, expectedPose);
        QJsonObject rejected = nearestFullResPoseJson(voteResult.rejectedPoses, expectedPose);
        QJsonObject contour = nearestFullResContourJson(voteResult.contourRectangles, expectedPose);

        auto poseNear = [&](const QJsonObject& pose, double centerThresholdPx) {
            if (!pose.value(QStringLiteral("found")).toBool()) {
                return false;
            }
            const double centerError = pose.value(QStringLiteral("centerErrorPx")).toDouble(std::numeric_limits<double>::max());
            const double angleError = pose.value(QStringLiteral("angleErrorWith180SymmetryDeg")).toDouble(std::numeric_limits<double>::max());
            return centerError <= centerThresholdPx && angleError <= kPoseAngleThresholdDeg;
        };

        const double acceptedCenterError = accepted.value(QStringLiteral("centerErrorPx")).toDouble(std::numeric_limits<double>::max());
        const double acceptedAngleError = accepted.value(QStringLiteral("angleErrorWith180SymmetryDeg")).toDouble(std::numeric_limits<double>::max());
        const double contourCenterError = contour.value(QStringLiteral("centerErrorPx")).toDouble(std::numeric_limits<double>::max());

        QString stage = QStringLiteral("missed_before_contour_rect_filter");
        if (accepted.value(QStringLiteral("found")).toBool()
            && acceptedCenterError <= kAcceptedCenterThresholdPx
            && acceptedAngleError <= kAcceptedAngleThresholdDeg) {
            stage = QStringLiteral("accepted_pose_near_gt");
            ++acceptedNearCount;
        } else if (poseNear(distanceScored, kPoseCenterThresholdPx)) {
            stage = QStringLiteral("distance_scored_pose_near_gt_but_rejected");
            ++distanceRejectedNearCount;
        } else if (poseNear(supportPassed, kPoseCenterThresholdPx)) {
            stage = QStringLiteral("support_passed_pose_near_gt_but_top50_truncated");
            ++supportPassedTruncatedNearCount;
        } else if (poseNear(rejected, kPoseCenterThresholdPx) && rejected.value(QStringLiteral("rejectReason")).toString() == QStringLiteral("insufficient support")) {
            stage = QStringLiteral("accumulator_peak_near_gt_but_support_failed");
            ++supportFailedNearCount;
        } else if (poseNear(accumulatorPeak, kPoseCenterThresholdPx)) {
            stage = QStringLiteral("accumulator_peak_near_gt_but_support_failed");
            ++supportFailedNearCount;
        } else if (accumulatorPeak.value(QStringLiteral("found")).toBool()
                   && accumulatorPeak.value(QStringLiteral("centerErrorPx")).toDouble(std::numeric_limits<double>::max()) <= kContourCenterThresholdPx) {
            stage = QStringLiteral("accumulator_peak_near_contour_but_pose_inaccurate");
            ++accumulatorOnlyNearCount;
        } else if (contour.value(QStringLiteral("found")).toBool()
                   && contourCenterError <= kContourCenterThresholdPx) {
            stage = QStringLiteral("contour_near_gt_but_no_accumulator_peak");
            ++contourOnlyCount;
        } else {
            ++missedBeforeContourCount;
        }

        QJsonObject item;
        item.insert(QStringLiteral("gt"), groundTruthInstanceToJson(instance));
        item.insert(QStringLiteral("expectedModelCenterPose0"), poseToJson(expectedPose));
        item.insert(QStringLiteral("nearestAccumulatorPeakPose"), accumulatorPeak);
        item.insert(QStringLiteral("nearestSupportPassedHypothesis"), supportPassed);
        item.insert(QStringLiteral("nearestDistanceScoredHypothesis"), distanceScored);
        item.insert(QStringLiteral("nearestAcceptedPose"), accepted);
        item.insert(QStringLiteral("nearestRejectedPose"), rejected);
        item.insert(QStringLiteral("nearestContourRectangle"), contour);
        item.insert(QStringLiteral("stage"), stage);
        traces.append(item);
    }

    QJsonObject summary;
    summary.insert(QStringLiteral("instanceCount"), static_cast<int>(groundTruth.instances.size()));
    summary.insert(QStringLiteral("acceptedNearCount"), acceptedNearCount);
    summary.insert(QStringLiteral("distanceRejectedNearCount"), distanceRejectedNearCount);
    summary.insert(QStringLiteral("supportPassedTruncatedNearCount"), supportPassedTruncatedNearCount);
    summary.insert(QStringLiteral("supportFailedNearCount"), supportFailedNearCount);
    summary.insert(QStringLiteral("accumulatorOnlyNearCount"), accumulatorOnlyNearCount);
    summary.insert(QStringLiteral("contourOnlyCount"), contourOnlyCount);
    summary.insert(QStringLiteral("missedBeforeContourCount"), missedBeforeContourCount);
    report.insert(QStringLiteral("summary"), summary);
    report.insert(QStringLiteral("instances"), traces);
    return report;
}

VisionTools::EdgePolarity edgePolarityFromIndex(int index)
{
    switch (index) {
    case 0:
        return VisionTools::EdgePolarity::DarkToLight;
    case 1:
        return VisionTools::EdgePolarity::LightToDark;
    case 2:
        return VisionTools::EdgePolarity::Any;
    default:
        return VisionTools::EdgePolarity::Any;
    }
}

QString edgePolarityName(VisionTools::EdgePolarity polarity)
{
    switch (polarity) {
    case VisionTools::EdgePolarity::DarkToLight:
        return QStringLiteral("DarkToLight");
    case VisionTools::EdgePolarity::LightToDark:
        return QStringLiteral("LightToDark");
    case VisionTools::EdgePolarity::Any:
        return QStringLiteral("Any");
    }
    return QStringLiteral("Any");
}

double findLineSearchDirectionAngleDeg(int index)
{
    switch (index) {
    case 0:
        return 90.0;
    case 1:
        return -90.0;
    case 2:
        return 0.0;
    case 3:
        return 180.0;
    default:
        return 90.0;
    }
}

QString findLineSearchDirectionName(int index)
{
    switch (index) {
    case 0:
        return QStringLiteral("TopToBottom");
    case 1:
        return QStringLiteral("BottomToTop");
    case 2:
        return QStringLiteral("LeftToRight");
    case 3:
        return QStringLiteral("RightToLeft");
    default:
        return QStringLiteral("TopToBottom");
    }
}

VisionTools::EdgeSelection edgeSelectionFromName(const QString& name)
{
    if (name.compare(QStringLiteral("First"), Qt::CaseInsensitive) == 0) {
        return VisionTools::EdgeSelection::First;
    }
    if (name.compare(QStringLiteral("Last"), Qt::CaseInsensitive) == 0) {
        return VisionTools::EdgeSelection::Last;
    }
    if (name.compare(QStringLiteral("NearestToCenter"), Qt::CaseInsensitive) == 0) {
        return VisionTools::EdgeSelection::NearestToCenter;
    }
    if (name.compare(QStringLiteral("NearestToExpected"), Qt::CaseInsensitive) == 0) {
        return VisionTools::EdgeSelection::NearestToExpected;
    }
    if (name.compare(QStringLiteral("All"), Qt::CaseInsensitive) == 0) {
        return VisionTools::EdgeSelection::All;
    }
    return VisionTools::EdgeSelection::Strongest;
}

VisionTools::EdgeSelection edgeSelectionFromIndex(int index)
{
    switch (index) {
    case 0:
        return VisionTools::EdgeSelection::Strongest;
    case 1:
        return VisionTools::EdgeSelection::First;
    case 2:
        return VisionTools::EdgeSelection::Last;
    case 3:
        return VisionTools::EdgeSelection::NearestToCenter;
    case 4:
        return VisionTools::EdgeSelection::NearestToExpected;
    case 5:
        return VisionTools::EdgeSelection::All;
    default:
        return VisionTools::EdgeSelection::Strongest;
    }
}

QString edgeSelectionName(VisionTools::EdgeSelection selection)
{
    switch (selection) {
    case VisionTools::EdgeSelection::First:
        return QStringLiteral("First");
    case VisionTools::EdgeSelection::Last:
        return QStringLiteral("Last");
    case VisionTools::EdgeSelection::Strongest:
        return QStringLiteral("Strongest");
    case VisionTools::EdgeSelection::NearestToCenter:
        return QStringLiteral("NearestToCenter");
    case VisionTools::EdgeSelection::NearestToExpected:
        return QStringLiteral("NearestToExpected");
    case VisionTools::EdgeSelection::All:
        return QStringLiteral("All");
    }
    return QStringLiteral("Strongest");
}

QString edgePositionModeName(VisionTools::EdgePositionMode mode)
{
    switch (mode) {
    case VisionTools::EdgePositionMode::GradientPeak:
        return QStringLiteral("GradientPeak");
    case VisionTools::EdgePositionMode::TransitionMidpoint:
        return QStringLiteral("TransitionMidpoint");
    case VisionTools::EdgePositionMode::PostEdgeSample:
        return QStringLiteral("PostEdgeSample");
    }
    return QStringLiteral("GradientPeak");
}

double polarityResponse(double gradient, VisionTools::EdgePolarity polarity)
{
    switch (polarity) {
    case VisionTools::EdgePolarity::DarkToLight:
        return gradient;
    case VisionTools::EdgePolarity::LightToDark:
        return -gradient;
    case VisionTools::EdgePolarity::Any:
        return std::abs(gradient);
    }
    return 0.0;
}

QString formatDoubleArray(const std::vector<double>& values, int precision = 3)
{
    QStringList items;
    items.reserve(static_cast<int>(values.size()));
    for (double value : values) {
        items << QString::number(value, 'f', precision);
    }
    return QStringLiteral("[%1]").arg(items.join(QStringLiteral(", ")));
}

QString formatFindCircleDiagnostics(const VisionTools::FindCircleResult& result)
{
    QStringList lines;
    lines << QStringLiteral("FindCircle Diagnostics");
    lines << QStringLiteral("caliperCount=%1").arg(result.diagnostics.caliperCount);
    lines << QStringLiteral("selectedEdgeCount=%1").arg(result.diagnostics.selectedEdgeCount);
    lines << QStringLiteral("acceptedFitPointsCount=%1").arg(result.diagnostics.fitInputPointsCount);
    lines << QStringLiteral("rejectedByExpectedWindowCount=%1").arg(result.diagnostics.rejectedByExpectedWindowCount);
    lines << QStringLiteral("rejectedPointCount=%1").arg(static_cast<int>(result.rejectedEdgePoints.size()));
    lines << QStringLiteral("inlierCount=%1").arg(result.diagnostics.inlierCount);
    lines << QStringLiteral("outlierCount=%1").arg(result.diagnostics.outlierCount);
    lines << QStringLiteral("centerX=%1").arg(result.fitResult.circle.centerX, 0, 'f', 3);
    lines << QStringLiteral("centerY=%1").arg(result.fitResult.circle.centerY, 0, 'f', 3);
    lines << QStringLiteral("radius=%1").arg(result.fitResult.circle.radius, 0, 'f', 3);
    lines << QStringLiteral("rmsError=%1").arg(result.fitResult.rmsError, 0, 'f', 6);
    lines << QStringLiteral("score=%1").arg(result.fitResult.score, 0, 'f', 6);
    lines << QStringLiteral("message=%1").arg(result.message.isEmpty() && result.ok ? QStringLiteral("OK") : result.message);
    return lines.join(QLatin1Char('\n'));
}

QString formatFindLineDiagnostics(const VisionTools::FindLineResult& result)
{
    QStringList lines;
    lines << QStringLiteral("FindLine Diagnostics");
    lines << QStringLiteral("caliperCount=%1").arg(static_cast<int>(result.calipers.size()));
    lines << QStringLiteral("lineAngleDeg=%1").arg(result.searchRegion.angleDeg, 0, 'f', 3);
    lines << QStringLiteral("searchDirectionAngleDeg=%1").arg(result.searchRegion.searchDirectionAngleDeg, 0, 'f', 3);
    lines << QStringLiteral("selectedEdgeCount=%1").arg(static_cast<int>(result.edgePoints.size()));
    lines << QStringLiteral("inputPointCount=%1").arg(static_cast<int>(result.inputPoints.size()));
    lines << QStringLiteral("inlierCount=%1").arg(static_cast<int>(result.inlierPoints.size()));
    lines << QStringLiteral("outlierCount=%1").arg(static_cast<int>(result.outlierPoints.size()));
    lines << QStringLiteral("x1=%1").arg(result.fitResult.line.x1, 0, 'f', 3);
    lines << QStringLiteral("y1=%1").arg(result.fitResult.line.y1, 0, 'f', 3);
    lines << QStringLiteral("x2=%1").arg(result.fitResult.line.x2, 0, 'f', 3);
    lines << QStringLiteral("y2=%1").arg(result.fitResult.line.y2, 0, 'f', 3);
    lines << QStringLiteral("rmsError=%1").arg(result.rmsError, 0, 'f', 6);
    lines << QStringLiteral("maxError=%1").arg(result.maxError, 0, 'f', 6);
    lines << QStringLiteral("score=%1").arg(result.score, 0, 'f', 6);
    lines << QStringLiteral("message=%1").arg(result.message.isEmpty() && result.ok ? QStringLiteral("OK") : result.message);
    return lines.join(QLatin1Char('\n'));
}

bool isFiniteEdgePoint(const VisionTools::EdgePoint& edge);

int selectedEdgeIndex(const std::vector<VisionTools::EdgePoint>& candidates,
                      const std::vector<VisionTools::EdgePoint>& selectedEdges)
{
    if (candidates.empty() || selectedEdges.empty()) {
        return -1;
    }

    const VisionTools::EdgePoint selected = selectedEdges.front();
    if (!isFiniteEdgePoint(selected)) {
        return -1;
    }
    int bestIndex = -1;
    double bestDistance = std::numeric_limits<double>::max();
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (!isFiniteEdgePoint(candidates[i])) {
            continue;
        }
        const double dx = candidates[i].x - selected.x;
        const double dy = candidates[i].y - selected.y;
        const double distance = dx * dx + dy * dy;
        if (distance < bestDistance) {
            bestDistance = distance;
            bestIndex = static_cast<int>(i);
        }
    }
    return bestIndex;
}

QVariantMap edgePointMap(const VisionTools::EdgePoint& edge,
                         int index,
                         bool selected,
                         const QString& polarity,
                         bool withinExpected)
{
    QVariantMap point;
    point.insert(QStringLiteral("id"), QStringLiteral("candidate_%1").arg(index));
    point.insert(QStringLiteral("index"), index);
    point.insert(QStringLiteral("x"), edge.x);
    point.insert(QStringLiteral("y"), edge.y);
    point.insert(QStringLiteral("nx"), edge.nx);
    point.insert(QStringLiteral("ny"), edge.ny);
    point.insert(QStringLiteral("response"), edge.response);
    point.insert(QStringLiteral("position1D"), edge.position1D);
    point.insert(QStringLiteral("subIndex"), edge.subIndex);
    point.insert(QStringLiteral("valid"), edge.valid);
    point.insert(QStringLiteral("selected"), selected);
    point.insert(QStringLiteral("polarity"), polarity);
    point.insert(QStringLiteral("withinExpected"), withinExpected);
    return point;
}

QJsonObject edgePointJson(const VisionTools::EdgePoint& edge,
                          int index,
                          bool selected,
                          const QString& polarity,
                          bool withinExpected)
{
    QJsonObject point;
    point.insert(QStringLiteral("id"), QStringLiteral("candidate_%1").arg(index));
    point.insert(QStringLiteral("index"), index);
    point.insert(QStringLiteral("x"), edge.x);
    point.insert(QStringLiteral("y"), edge.y);
    point.insert(QStringLiteral("nx"), edge.nx);
    point.insert(QStringLiteral("ny"), edge.ny);
    point.insert(QStringLiteral("response"), edge.response);
    point.insert(QStringLiteral("position1D"), edge.position1D);
    point.insert(QStringLiteral("subIndex"), edge.subIndex);
    point.insert(QStringLiteral("valid"), edge.valid);
    point.insert(QStringLiteral("selected"), selected);
    point.insert(QStringLiteral("polarity"), polarity);
    point.insert(QStringLiteral("withinExpected"), withinExpected);
    return point;
}

QVariantMap profilePeakMap(int index,
                           double subIndex,
                           double position1D,
                           double response,
                           double gradient,
                           bool aboveMinResponse)
{
    QVariantMap peak;
    peak.insert(QStringLiteral("index"), index);
    peak.insert(QStringLiteral("subIndex"), subIndex);
    peak.insert(QStringLiteral("position1D"), position1D);
    peak.insert(QStringLiteral("response"), response);
    peak.insert(QStringLiteral("gradient"), gradient);
    peak.insert(QStringLiteral("aboveMinResponse"), aboveMinResponse);
    return peak;
}

QJsonObject profilePeakJson(int index,
                            double subIndex,
                            double position1D,
                            double response,
                            double gradient,
                            bool aboveMinResponse)
{
    QJsonObject peak;
    peak.insert(QStringLiteral("index"), index);
    peak.insert(QStringLiteral("subIndex"), subIndex);
    peak.insert(QStringLiteral("position1D"), position1D);
    peak.insert(QStringLiteral("response"), response);
    peak.insert(QStringLiteral("gradient"), gradient);
    peak.insert(QStringLiteral("aboveMinResponse"), aboveMinResponse);
    return peak;
}

bool isFiniteEdgePoint(const VisionTools::EdgePoint& edge)
{
    return std::isfinite(edge.x)
        && std::isfinite(edge.y)
        && std::isfinite(edge.nx)
        && std::isfinite(edge.ny)
        && std::isfinite(edge.response)
        && std::isfinite(edge.position1D)
        && std::isfinite(edge.subIndex);
}

QString displayNameFromPath(const QString& path)
{
    const int slashIndex = std::max(path.lastIndexOf(QLatin1Char('/')),
                                    path.lastIndexOf(QLatin1Char('\\')));
    if (slashIndex >= 0 && slashIndex + 1 < path.size()) {
        return path.mid(slashIndex + 1);
    }
    return path;
}

} // namespace

IntegratedDemoController::IntegratedDemoController(QObject* parent)
    : QObject(parent)
    , m_status(QStringLiteral("Ready"))
{
}

QString IntegratedDemoController::status() const
{
    return m_status;
}

bool IntegratedDemoController::hasCurrentImage() const
{
    return !m_grayImage.empty();
}

int IntegratedDemoController::currentImageWidth() const
{
    return m_grayImage.cols;
}

int IntegratedDemoController::currentImageHeight() const
{
    return m_grayImage.rows;
}

QSize IntegratedDemoController::currentImageSize() const
{
    return QSize(currentImageWidth(), currentImageHeight());
}

QImage IntegratedDemoController::currentImageView() const
{
    if (m_grayImage.empty() || m_grayImage.type() != CV_8UC1) {
        return {};
    }
    return QImage(m_grayImage.data,
                  m_grayImage.cols,
                  m_grayImage.rows,
                  static_cast<int>(m_grayImage.step),
                  QImage::Format_Grayscale8);
}

void IntegratedDemoController::setCurrentImage(const QImage& image)
{
    copyToReusableGrayImage(grayQImageToMat(image));
}

void IntegratedDemoController::setCurrentImage(const cv::Mat& gray)
{
    if (gray.empty()) {
        m_grayImage.release();
        return;
    }
    copyToReusableGrayImage(gray);
}

bool IntegratedDemoController::ensureGrayImageStorage(int width, int height)
{
    if (width <= 0 || height <= 0) {
        return false;
    }

    const bool hasEnoughStorage = !m_grayImageStorage.empty()
        && m_grayImageStorage.type() == CV_8UC1
        && m_grayImageStorage.cols >= width
        && m_grayImageStorage.rows >= height
        && m_grayImageStorage.step >= static_cast<size_t>(width);
    if (hasEnoughStorage) {
        return true;
    }

    m_grayImageStorage.create(height, width, CV_8UC1);
    return !m_grayImageStorage.empty()
        && m_grayImageStorage.cols >= width
        && m_grayImageStorage.rows >= height;
}

void IntegratedDemoController::assignGrayImageFromStorage(int width, int height)
{
    if (m_grayImageStorage.empty() || width <= 0 || height <= 0) {
        m_grayImage.release();
        return;
    }
    m_grayImage = cv::Mat(height,
                          width,
                          CV_8UC1,
                          m_grayImageStorage.data,
                          m_grayImageStorage.step);
}

bool IntegratedDemoController::copyToReusableGrayImage(const cv::Mat& gray)
{
    if (gray.empty()) {
        m_grayImage.release();
        return false;
    }
    if (!ensureGrayImageStorage(gray.cols, gray.rows)) {
        m_grayImage.release();
        return false;
    }

    assignGrayImageFromStorage(gray.cols, gray.rows);
    if (gray.type() == CV_8UC1) {
        gray.copyTo(m_grayImage);
    } else {
        gray.convertTo(m_grayImage, CV_8U);
    }
    return true;
}

void IntegratedDemoController::updateDisplayImage()
{
    if (!m_display || m_grayImage.empty()) {
        return;
    }
    auto owner = std::make_shared<cv::Mat>(m_grayImage);
    m_display->setSharedGray8ImageData(m_grayImage.data,
                                       m_grayImage.cols,
                                       m_grayImage.rows,
                                       static_cast<int>(m_grayImage.step),
                                       std::static_pointer_cast<const void>(owner));
}

void IntegratedDemoController::bindDisplay(QObject* displayObject)
{
    m_display = qobject_cast<VisionDisplay::VisionDisplayItem*>(displayObject);
    setStatus(QStringLiteral("Ready. Load an image or reset a synthetic image."));
}

void IntegratedDemoController::resetImage()
{
    setCurrentImage(createSyntheticImage());
    m_imageKind = DemoImageKind::CircleSynthetic;
    m_shapeTemplateModel.clear();
    m_shapeTemplateRoi = QRect();
    m_shapeGroundTruth.clear();
    m_findGroundTruth.clear();
    m_shapeMatchDiagnostics.clear();
    if (m_display) {
        m_display->setKeepViewTransformOnNewImage(false);
        m_display->setAutoFitOnNewImage(true);
        updateDisplayImage();
        m_display->fitToWindow();
        m_display->clearAllToolGraphics();
        m_display->resetModelRoi();
        m_display->setModelRoiVisible(true);
        m_display->setModelRoiEditable(true);
    }
    setStatus(QStringLiteral("Synthetic circle image generated. Expected C=(%1,%2), R=%3")
                  .arg(circleCenterX, 0, 'f', 1)
                  .arg(circleCenterY, 0, 'f', 1)
                  .arg(circleRadius, 0, 'f', 1));
}

void IntegratedDemoController::resetEllipseImage()
{
    if (!m_display) {
        setStatus(QStringLiteral("Display not ready"));
        return;
    }

    setCurrentImage(createEllipseImage());
    m_imageKind = DemoImageKind::EllipseSynthetic;
    m_findGroundTruth.clear();
    m_display->setKeepViewTransformOnNewImage(false);
    m_display->setAutoFitOnNewImage(true);
    updateDisplayImage();
    m_display->fitToWindow();
    m_display->clearAllToolGraphics();
    setStatus(QStringLiteral("Synthetic ellipse image generated"));
}

void IntegratedDemoController::generateCircleTestImage()
{
    if (!m_display) {
        setStatus(QStringLiteral("Display not ready"));
        return;
    }

    setCurrentImage(createCircleRegressionImage());
    m_imageKind = DemoImageKind::CircleSynthetic;
    m_findGroundTruth.clear();
    m_display->setKeepViewTransformOnNewImage(false);
    m_display->setAutoFitOnNewImage(true);
    updateDisplayImage();
    m_display->fitToWindow();
    m_display->clearAllToolGraphics();
    m_circleDiagnostics.clear();
    setStatus(QStringLiteral("Circle regression image generated. Expected C=(400.0,300.0), R=120.0"));
}

bool IntegratedDemoController::loadImage(const QString& pathOrUrl)
{
    const QString path = localFilePath(pathOrUrl);

    uchar* previousData = m_grayImage.data;
    const int previousRows = m_grayImage.rows;
    const int previousCols = m_grayImage.cols;

    const QSize incomingImageSize = QImageReader(path).size();
    const bool sizeWillChange = incomingImageSize.isValid()
        && previousData
        && incomingImageSize != QSize(previousCols, previousRows);
    if (sizeWillChange) {
        if (m_display) {
            m_display->clearImage();
            QCoreApplication::processEvents(QEventLoop::ExcludeUserInputEvents, 20);
        }
        m_grayImage.release();
        QCoreApplication::processEvents(QEventLoop::ExcludeUserInputEvents, 20);
    }

    cv::Mat decoded;
    {
        QFile file(path);
        if (!file.open(QFile::ReadOnly)) {
            setStatus(QStringLiteral("Load image failed: %1").arg(file.errorString()));
            return false;
        }

        QByteArray encoded = file.readAll();
        file.close();
        if (encoded.isEmpty()) {
            setStatus(QStringLiteral("Load image failed: empty file"));
            return false;
        }

        const cv::Mat encodedView(1,
                                  static_cast<int>(encoded.size()),
                                  CV_8UC1,
                                  const_cast<char*>(encoded.constData()));
        decoded = cv::imdecode(encodedView, cv::IMREAD_UNCHANGED);
        encoded.clear();
        encoded.squeeze();
    }

    if (decoded.empty()) {
        setStatus(QStringLiteral("Load image failed: unsupported or corrupted image"));
        return false;
    }

    if (decoded.type() != CV_8UC1) {
        m_grayImage.release();
        setStatus(QStringLiteral("Load image failed: image must be 8-bit grayscale"));
        return false;
    }
    if (!copyToReusableGrayImage(decoded)) {
        setStatus(QStringLiteral("Load image failed: unable to allocate reusable image buffer"));
        return false;
    }

    m_imageKind = DemoImageKind::External;
    const bool keepLoadedGroundTruth = m_shapeGroundTruth.valid
        && QFileInfo(m_shapeGroundTruth.imagePath).fileName().compare(QFileInfo(path).fileName(), Qt::CaseInsensitive) == 0;
    if (!keepLoadedGroundTruth) {
        m_shapeGroundTruth.clear();
    }
    const bool keepLoadedFindGroundTruth = m_findGroundTruth.valid
        && (m_findGroundTruth.imageFile.isEmpty()
            || QFileInfo(m_findGroundTruth.imageFile).fileName().compare(QFileInfo(path).fileName(), Qt::CaseInsensitive) == 0);
    if (!keepLoadedFindGroundTruth) {
        m_findGroundTruth.clear();
    }
    m_shapeTemplateModel.clear();
    m_shapeTemplateRoi = QRect();
    m_shapeMatchDiagnostics.clear();
    m_grayTemplate = VisionTools::Matching::GrayTemplate();
    m_grayTemplateRoi = QRect();
    m_grayMatchDiagnostics.clear();
    if (m_display) {
        m_display->setKeepViewTransformOnNewImage(false);
        m_display->setAutoFitOnNewImage(true);
        updateDisplayImage();
        m_display->fitToWindow();
        m_display->clearAllToolGraphics();
        m_display->resetModelRoi();
        if (m_shapeGroundTruth.valid) {
            const QRect roi = normalizedImageRect(m_shapeGroundTruth.trainingRoi.x(),
                                                  m_shapeGroundTruth.trainingRoi.y(),
                                                  m_shapeGroundTruth.trainingRoi.width(),
                                                  m_shapeGroundTruth.trainingRoi.height(),
                                                  currentImageSize());
            if (roi.width() >= 16 && roi.height() >= 16) {
                m_display->setModelRoi(QRectF(roi));
            }
        }
        m_display->setModelRoiVisible(true);
        m_display->setModelRoiEditable(true);
        applyFindGroundTruthToCalipers();
    }
    setStatus(QStringLiteral("Loaded %1 (%2x%3)")
                  .arg(displayNameFromPath(path))
                  .arg(currentImageWidth())
                  .arg(currentImageHeight()));
    return true;
}

void IntegratedDemoController::createFindCircleCalipers()
{
    if (!m_display || !hasCurrentImage()) {
        setStatus(QStringLiteral("Load an image first"));
        return;
    }

    if (m_imageKind == DemoImageKind::CircleSynthetic) {
        createSyntheticCircleCalipers();
        setStatus(QStringLiteral("Circle calipers aligned to synthetic circle. Drag handles for manual regression checks."));
        return;
    }

    m_display->createEditableCircleCalipers(QString::fromLatin1(findCircleCalipersToolId),
                                            currentImageWidth() * 0.5,
                                            currentImageHeight() * 0.5,
                                            std::min(currentImageWidth(), currentImageHeight()) * 0.25,
                                            48.0,
                                            220.0,
                                            48);
    setStatus(QStringLiteral("Circle calipers created. Drag center to move; drag red handle to resize."));
}

void IntegratedDemoController::runCaliper()
{
    if (!m_display || !hasCurrentImage()) {
        setStatus(QStringLiteral("Display or image not ready"));
        return;
    }

    VisionTools::CaliperRegion region;
    region.centerX = lineCenterX;
    region.centerY = lineCenterY;
    region.length = 130.0;
    region.width = 42.0;
    region.angleDeg = lineAngleDeg + 90.0;

    VisionTools::CaliperParams params;
    params.sampleCount = 121;
    params.projectionCount = 9;
    params.smoothingSigma = 1.0;
    params.minResponse = 5.0;
    params.polarity = VisionTools::EdgePolarity::DarkToLight;
    params.selection = VisionTools::EdgeSelection::Strongest;
    params.enableSubpixel = true;

    VisionTools::CaliperTool tool;
    tool.setParams(params);
    const VisionTools::CaliperResult result = tool.run(VisionTools::ImageView(currentImageView()), region);

    ToolResultDisplayAdapter::showCaliper(m_display, QStringLiteral("Caliper_1"), region, result);
    setStatus(QStringLiteral("Caliper_1 %1 candidates=%2")
                  .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                  .arg(static_cast<int>(result.candidates.size())));
}

void IntegratedDemoController::runFindLine()
{
    runFindLineWithParams(0, 5.0, 0, 15, 20.0, 120.0);
}

void IntegratedDemoController::runFindLineWithParams(int polarity,
                                                     double minResponse,
                                                     int searchDirection,
                                                     int caliperCount,
                                                     double projectionWidth,
                                                     double searchLength)
{
    if (!m_display || !hasCurrentImage()) {
        setStatus(QStringLiteral("Display or image not ready"));
        return;
    }

    VisionTools::LineSearchRegion region;
    QVariantMap editableRegion = m_display->editableCaliperGeometry(QString::fromLatin1(findLineRegionToolId));
    if (!editableRegion.value(QStringLiteral("valid")).toBool()
        || editableRegion.value(QStringLiteral("type")).toString() != QStringLiteral("line")) {
        m_display->createEditableLineCalipers(QString::fromLatin1(findLineRegionToolId),
                                              lineCenterX - 180.0,
                                              lineCenterY - std::tan(lineAngleDeg * pi / 180.0) * 180.0,
                                              lineCenterX + 180.0,
                                              lineCenterY + std::tan(lineAngleDeg * pi / 180.0) * 180.0,
                                              20.0,
                                              120.0,
                                              15);
        editableRegion = m_display->editableCaliperGeometry(QString::fromLatin1(findLineRegionToolId));
    }

    const QPointF p1(editableRegion.value(QStringLiteral("x1")).toDouble(),
                     editableRegion.value(QStringLiteral("y1")).toDouble());
    const QPointF p2(editableRegion.value(QStringLiteral("x2")).toDouble(),
                     editableRegion.value(QStringLiteral("y2")).toDouble());
    const QLineF editableLine(p1, p2);
    if (editableLine.length() < 1.0) {
        setStatus(QStringLiteral("FindLine region is too short"));
        return;
    }

    const QPointF center = (p1 + p2) * 0.5;
    region.centerX = center.x();
    region.centerY = center.y();
    region.length = editableLine.length();
    region.searchLength = std::max(1.0, searchLength);
    region.angleDeg = std::atan2(p2.y() - p1.y(), p2.x() - p1.x()) * 180.0 / pi;
    region.searchDirectionAngleDeg = findLineSearchDirectionAngleDeg(searchDirection);
    const FindGroundTruthItem* gtLine = findGtItemByType(m_findGroundTruth, QStringLiteral("line"));
    const int gtLinePointCount = gtLine ? static_cast<int>(gtLine->edgePoints.size()) : 0;
    region.caliperCount = std::max(2, gtLinePointCount > 0 ? gtLinePointCount : caliperCount);
    region.caliperWidth = std::max(1.0, projectionWidth);

    VisionTools::FindLineParams params;
    params.caliperParams.sampleCount = 101;
    params.caliperParams.projectionCount = 7;
    params.caliperParams.smoothingSigma = 1.0;
    params.caliperParams.minResponse = std::max(0.0, minResponse);
    params.caliperParams.polarity = edgePolarityFromIndex(polarity);
    params.caliperParams.selection = VisionTools::EdgeSelection::NearestToExpected;
    params.caliperParams.expectedPosition1D = 0.0;
    params.caliperParams.maxPositionDeviation = region.searchLength * 0.5;
    params.caliperParams.allowFallbackSelection = false;
    params.caliperParams.enableSubpixel = true;
    params.fitParams.maxResidual = 2.5;
    params.fitParams.minInlierCount = 6;
    params.minEdgeResponse = params.caliperParams.minResponse;

    VisionTools::FindLineTool tool;
    tool.setParams(params);
    const VisionTools::FindLineResult result = tool.run(VisionTools::ImageView(currentImageView()), region);
    const QString imageKind = m_imageKind == DemoImageKind::CircleSynthetic
        ? QStringLiteral("CircleSynthetic")
        : (m_imageKind == DemoImageKind::EllipseSynthetic ? QStringLiteral("EllipseSynthetic") : QStringLiteral("External"));
    QString reportPath;
    QString reportError;
    const QImage imageView = currentImageView();
    const bool reportSaved = saveFindLineReport(result, params, imageView, imageKind, &reportPath, &reportError);
    QString gtReportPath;
    QString gtReportError;
    const bool gtReportSaved = m_findGroundTruth.valid
        && saveFindLineGtCompareReport(m_findGroundTruth, result, imageView, &gtReportPath, &gtReportError);
    m_findLineDiagnostics = formatFindLineDiagnostics(result);
    m_findLineDiagnostics += QStringLiteral("\npolarity=%1\nsearchDirection=%2")
                                 .arg(edgePolarityName(params.caliperParams.polarity),
                                      findLineSearchDirectionName(searchDirection));
    m_findLineDiagnostics += QStringLiteral("\nexecutionMode=ordinary");
    m_findLineDiagnostics += reportSaved
        ? QStringLiteral("\nreport=%1").arg(reportPath)
        : QStringLiteral("\nreport save failed=%1").arg(reportError);
    if (m_findGroundTruth.valid) {
        m_findLineDiagnostics += gtReportSaved
            ? QStringLiteral("\ngtCompareReport=%1").arg(gtReportPath)
            : QStringLiteral("\ngtCompareReport skipped or failed=%1").arg(gtReportError);
        m_findLineDiagnostics += QStringLiteral("\nperturbationReport skipped=ordinary mode does not run GT-driven calipers");
    }
    qDebug().noquote() << m_findLineDiagnostics;

    ToolResultDisplayAdapter::showFindLine(m_display, QStringLiteral("FindLine_1"), region, result);
    setStatus(QStringLiteral("FindLine_1 %1 points=%2 rms=%3")
                  .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                  .arg(static_cast<int>(result.edgePoints.size()))
                  .arg(result.fitResult.rmsError, 0, 'f', 3)
              + (reportSaved ? QStringLiteral(" report=%1").arg(reportPath) : QStringLiteral(" report save failed"))
              + (gtReportSaved ? QStringLiteral(" gt=%1").arg(gtReportPath) : QString())
              + (m_findGroundTruth.valid ? QStringLiteral(" mode=ordinary") : QString()));
}

QString IntegratedDemoController::runFindLineStabilityTest(int polarity,
                                                           double minResponse,
                                                           int searchDirection,
                                                           int caliperCount,
                                                           double projectionWidth,
                                                           double searchLength)
{
    if (!m_display || !hasCurrentImage()) {
        m_findLineDiagnostics = QStringLiteral("Display or image not ready");
        setStatus(m_findLineDiagnostics);
        return m_findLineDiagnostics;
    }

    QVariantMap editableRegion = m_display->editableCaliperGeometry(QString::fromLatin1(findLineRegionToolId));
    if (!editableRegion.value(QStringLiteral("valid")).toBool()
        || editableRegion.value(QStringLiteral("type")).toString() != QStringLiteral("line")) {
        m_display->createEditableLineCalipers(QString::fromLatin1(findLineRegionToolId),
                                              lineCenterX - 180.0,
                                              lineCenterY - std::tan(lineAngleDeg * pi / 180.0) * 180.0,
                                              lineCenterX + 180.0,
                                              lineCenterY + std::tan(lineAngleDeg * pi / 180.0) * 180.0,
                                              20.0,
                                              120.0,
                                              15);
        editableRegion = m_display->editableCaliperGeometry(QString::fromLatin1(findLineRegionToolId));
    }

    const QPointF p1(editableRegion.value(QStringLiteral("x1")).toDouble(),
                     editableRegion.value(QStringLiteral("y1")).toDouble());
    const QPointF p2(editableRegion.value(QStringLiteral("x2")).toDouble(),
                     editableRegion.value(QStringLiteral("y2")).toDouble());
    const QLineF editableLine(p1, p2);
    if (editableLine.length() < 1.0) {
        m_findLineDiagnostics = QStringLiteral("FindLine region is too short");
        setStatus(m_findLineDiagnostics);
        return m_findLineDiagnostics;
    }

    VisionTools::LineSearchRegion region;
    const QPointF center = (p1 + p2) * 0.5;
    region.centerX = center.x();
    region.centerY = center.y();
    region.length = editableLine.length();
    region.searchLength = std::max(1.0, searchLength);
    region.angleDeg = std::atan2(p2.y() - p1.y(), p2.x() - p1.x()) * 180.0 / pi;
    region.searchDirectionAngleDeg = findLineSearchDirectionAngleDeg(searchDirection);
    region.caliperCount = std::max(2, caliperCount);
    region.caliperWidth = std::max(1.0, projectionWidth);

    VisionTools::FindLineParams params;
    params.caliperParams.sampleCount = 101;
    params.caliperParams.projectionCount = 7;
    params.caliperParams.smoothingSigma = 1.0;
    params.caliperParams.minResponse = std::max(0.0, minResponse);
    params.caliperParams.polarity = edgePolarityFromIndex(polarity);
    params.caliperParams.selection = VisionTools::EdgeSelection::NearestToExpected;
    params.caliperParams.expectedPosition1D = 0.0;
    params.caliperParams.maxPositionDeviation = region.searchLength * 0.5;
    params.caliperParams.allowFallbackSelection = false;
    params.caliperParams.enableSubpixel = true;
    params.fitParams.maxResidual = 2.5;
    params.fitParams.minInlierCount = 6;
    params.minEdgeResponse = params.caliperParams.minResponse;

    VisionTools::FindLineTool tool;
    tool.setParams(params);

    QStringList lines;
    int okCount = 0;
    VisionTools::FindLineResult lastResult;
    lines << QStringLiteral("FindLine Stability Test");
    for (int i = 0; i < 20; ++i) {
        lastResult = tool.run(VisionTools::ImageView(currentImageView()), region);
        if (lastResult.ok) {
            ++okCount;
        }
        QString line = QStringLiteral("#%1 ok=%2 points=%3 rms=%4 score=%5")
                           .arg(i + 1, 2, 10, QLatin1Char('0'))
                           .arg(lastResult.ok ? QStringLiteral("true") : QStringLiteral("false"))
                           .arg(static_cast<int>(lastResult.edgePoints.size()))
                           .arg(lastResult.rmsError, 0, 'f', 6)
                           .arg(lastResult.score, 0, 'f', 6);
        if (!lastResult.ok) {
            line += QStringLiteral(" message=%1").arg(lastResult.message);
        }
        lines << line;
    }
    lines << QStringLiteral("summary okCount=%1/20 finalMessage=%2")
                 .arg(okCount)
                 .arg(lastResult.message.isEmpty() && lastResult.ok ? QStringLiteral("OK") : lastResult.message);
    lines << QStringLiteral("polarity=%1").arg(edgePolarityName(params.caliperParams.polarity));
    lines << QStringLiteral("searchDirection=%1").arg(findLineSearchDirectionName(searchDirection));
    lines << formatFindLineDiagnostics(lastResult);

    m_findLineDiagnostics = lines.join(QLatin1Char('\n'));
    qDebug().noquote() << m_findLineDiagnostics;
    ToolResultDisplayAdapter::showFindLine(m_display, QStringLiteral("FindLine_1"), region, lastResult);
    setStatus(QStringLiteral("FindLine stability %1/20 OK").arg(okCount));
    return m_findLineDiagnostics;
}

void IntegratedDemoController::runFindCircle()
{
    runFindCircleWithParams(0, 5.0, 1, 48, 48.0, 120.0);
}

void IntegratedDemoController::runFindCircleWithParams(int polarity,
                                                       double minResponse,
                                                       int searchDirection,
                                                       int caliperCount,
                                                       double projectionWidth,
                                                       double searchLength)
{
    if (!m_display || !hasCurrentImage()) {
        setStatus(QStringLiteral("Display or image not ready"));
        return;
    }

    if (m_imageKind == DemoImageKind::EllipseSynthetic) {
        setStatus(QStringLiteral("Current image is the ellipse regression image. Click Reset Circle Image before Run FindCircle."));
        return;
    }

    QVariantMap calipers = m_display->editableCaliperGeometry(QString::fromLatin1(findCircleCalipersToolId));
    if (!calipers.value(QStringLiteral("valid")).toBool() || calipers.value(QStringLiteral("type")).toString() != QStringLiteral("circle")) {
        createFindCircleCalipers();
        calipers = m_display->editableCaliperGeometry(QString::fromLatin1(findCircleCalipersToolId));
    }

    VisionTools::CircleSearchRegion region;
    region.centerX = calipers.value(QStringLiteral("centerX")).toDouble();
    region.centerY = calipers.value(QStringLiteral("centerY")).toDouble();
    region.radius = calipers.value(QStringLiteral("radius")).toDouble();
    region.searchLength = std::max(1.0, searchLength);
    region.caliperWidth = std::max(1.0, projectionWidth);
    const std::vector<const FindGroundTruthItem*> gtCircles = findGtItemsByType(m_findGroundTruth, QStringLiteral("circle"));
    const FindGroundTruthItem* gtCircle = gtCircles.empty() ? nullptr : gtCircles.front();
    region.startAngleDeg = gtCircle ? gtCircleStartAngleDeg(*gtCircle) : 0.0;
    region.spanAngleDeg = 360.0;
    const int gtCirclePointCount = gtCircle ? static_cast<int>(gtCircle->edgePoints.size()) : 0;
    region.caliperCount = std::max(3, gtCirclePointCount > 0 ? gtCirclePointCount : caliperCount);
    region.searchDirection = searchDirection == 0
        ? VisionTools::CircleSearchDirection::Inward
        : VisionTools::CircleSearchDirection::Outward;

    VisionTools::FindCircleParams params;
    params.caliperParams.sampleCount = 161;
    params.caliperParams.projectionCount = 9;
    params.caliperParams.smoothingSigma = 1.0;
    params.caliperParams.minResponse = std::max(0.0, minResponse);
    params.caliperParams.polarity = edgePolarityFromIndex(polarity);
    params.caliperParams.selection = VisionTools::EdgeSelection::First;
    params.caliperParams.enableSubpixel = true;
    params.fitParams.maxResidual = 3.0;
    params.fitParams.minInlierCount = 12;
    params.fitParams.maxIterations = 20;
    params.fitParams.damping = 1.0e-3;
    params.fitParams.ransacResidual = 4.0;
    params.fitParams.huberDelta = 2.0;
    params.minEdgeResponse = params.caliperParams.minResponse;
    params.circleExpectedPositionTolerance = region.searchLength * 0.5;

    if (!gtCircles.empty()) {
        std::vector<std::pair<const FindGroundTruthItem*, VisionTools::FindCircleResult>> gtResults;
        gtResults.reserve(gtCircles.size());
        QStringList diagnosticBlocks;
        int okCount = 0;
        QString reportPath;
        QString reportError;
        const QString imageKind = m_imageKind == DemoImageKind::CircleSynthetic
            ? QStringLiteral("CircleSynthetic")
            : (m_imageKind == DemoImageKind::EllipseSynthetic ? QStringLiteral("EllipseSynthetic") : QStringLiteral("External"));

        m_display->clearToolGraphics(QStringLiteral("FindEllipse_1"));
        for (int i = 0; i < static_cast<int>(gtCircles.size()); ++i) {
            const FindGroundTruthItem* circle = gtCircles[static_cast<size_t>(i)];
            if (!circle || circle->edgePoints.empty()) {
                continue;
            }

            const QString caliperToolId = findCircleCalipersToolIdAt(i);
            QVariantMap circleCalipers = m_display->editableCaliperGeometry(caliperToolId);
            if (!circleCalipers.value(QStringLiteral("valid")).toBool()
                || circleCalipers.value(QStringLiteral("type")).toString() != QStringLiteral("circle")) {
                const int count = std::max(3, circle->numPointsFound > 0 ? circle->numPointsFound : static_cast<int>(circle->edgePoints.size()));
                m_display->createEditableCircleCalipers(caliperToolId,
                                                        circle->centerX,
                                                        circle->centerY,
                                                        circle->radius,
                                                        std::max(1.0, projectionWidth),
                                                        std::max(1.0, searchLength),
                                                        count);
                circleCalipers = m_display->editableCaliperGeometry(caliperToolId);
            }

            VisionTools::CircleSearchRegion circleRegion;
            circleRegion.centerX = circleCalipers.value(QStringLiteral("centerX"), circle->centerX).toDouble();
            circleRegion.centerY = circleCalipers.value(QStringLiteral("centerY"), circle->centerY).toDouble();
            circleRegion.radius = circleCalipers.value(QStringLiteral("radius"), circle->radius).toDouble();
            circleRegion.searchLength = std::max(1.0, searchLength);
            circleRegion.caliperWidth = std::max(1.0, projectionWidth);
            circleRegion.startAngleDeg = gtCircleStartAngleDeg(*circle);
            circleRegion.spanAngleDeg = 360.0;
            circleRegion.caliperCount = std::max(3, static_cast<int>(circle->edgePoints.size()));
            circleRegion.searchDirection = searchDirection == 0
                ? VisionTools::CircleSearchDirection::Inward
                : VisionTools::CircleSearchDirection::Outward;

            VisionTools::FindCircleTool tool;
            tool.setParams(params);
            VisionTools::FindCircleResult circleResult = tool.run(VisionTools::ImageView(currentImageView()), circleRegion);
            if (circleResult.ok) {
                ++okCount;
            }
            ToolResultDisplayAdapter::showFindCircle(m_display, findCircleResultToolIdAt(i), circleRegion, circleResult);
            diagnosticBlocks << QStringLiteral("[%1] %2 points=%3 C=(%4,%5) R=%6 RMS=%7")
                                    .arg(circle->id.isEmpty() ? QStringLiteral("circle_%1").arg(i + 1) : circle->id)
                                    .arg(circleResult.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                                    .arg(circleResult.diagnostics.fitInputPointsCount)
                                    .arg(circleResult.fitResult.circle.centerX, 0, 'f', 3)
                                    .arg(circleResult.fitResult.circle.centerY, 0, 'f', 3)
                                    .arg(circleResult.fitResult.circle.radius, 0, 'f', 3)
                                    .arg(circleResult.fitResult.rmsError, 0, 'f', 4);
            gtResults.push_back({circle, std::move(circleResult)});
        }

        const QImage imageView = currentImageView();
        const bool reportSaved = saveFindCircleMultiRunReport(m_findGroundTruth, gtResults, params, imageView, imageKind, &reportPath, &reportError);
        QString gtReportPath;
        QString gtReportError;
        const bool gtReportSaved = saveFindCircleGtCompareReport(m_findGroundTruth, gtResults, imageView, &gtReportPath, &gtReportError);
        showFindCircleGroundTruth();

        m_findCircleDiagnostics = QStringLiteral("FindCircle ordinary multi-run circles=%1 ok=%2\n%3")
                                      .arg(static_cast<int>(gtResults.size()))
                                      .arg(okCount)
                                      .arg(diagnosticBlocks.join(QLatin1Char('\n')));
        m_findCircleDiagnostics += QStringLiteral("\nexecutionMode=ordinary");
        m_findCircleDiagnostics += reportSaved
            ? QStringLiteral("\nreport=%1").arg(reportPath)
            : QStringLiteral("\nreport save failed=%1").arg(reportError);
        m_findCircleDiagnostics += gtReportSaved
            ? QStringLiteral("\ngtCompareReport=%1").arg(gtReportPath)
            : QStringLiteral("\ngtCompareReport skipped or failed=%1").arg(gtReportError);
        qDebug().noquote() << m_findCircleDiagnostics;
        setStatus(QStringLiteral("FindCircle ordinary multi-run %1/%2 OK%3")
                      .arg(okCount)
                      .arg(static_cast<int>(gtResults.size()))
                      .arg(gtReportSaved ? QStringLiteral(" gt=%1").arg(gtReportPath) : QString()));
        return;
    }

    VisionTools::FindCircleTool tool;
    tool.setParams(params);
    const VisionTools::FindCircleResult result = tool.run(VisionTools::ImageView(currentImageView()), region);
    const QString imageKind = m_imageKind == DemoImageKind::CircleSynthetic
        ? QStringLiteral("CircleSynthetic")
        : (m_imageKind == DemoImageKind::EllipseSynthetic ? QStringLiteral("EllipseSynthetic") : QStringLiteral("External"));
    QString reportPath;
    QString reportError;
    const QImage imageView = currentImageView();
    const bool reportSaved = saveFindCircleReport(result, params, imageView, imageKind, &reportPath, &reportError);
    QString gtReportPath;
    QString gtReportError;
    const bool gtReportSaved = m_findGroundTruth.valid
        && saveFindCircleGtCompareReport(m_findGroundTruth, result, imageView, &gtReportPath, &gtReportError);
    m_findCircleDiagnostics = formatFindCircleDiagnostics(result);
    m_findCircleDiagnostics += QStringLiteral("\nexecutionMode=ordinary");
    m_findCircleDiagnostics += reportSaved
        ? QStringLiteral("\nreport=%1").arg(reportPath)
        : QStringLiteral("\nreport save failed=%1").arg(reportError);
    if (m_findGroundTruth.valid) {
        m_findCircleDiagnostics += gtReportSaved
            ? QStringLiteral("\ngtCompareReport=%1").arg(gtReportPath)
            : QStringLiteral("\ngtCompareReport skipped or failed=%1").arg(gtReportError);
        m_findCircleDiagnostics += QStringLiteral("\nperturbationReport skipped=ordinary mode does not run GT-driven calipers");
    }
    qDebug().noquote() << m_findCircleDiagnostics;

    m_display->clearToolGraphics(QStringLiteral("FindEllipse_1"));
    ToolResultDisplayAdapter::showFindCircle(m_display, QStringLiteral("FindCircle_1"), region, result);
    showFindCircleGroundTruth();
    QString status = QStringLiteral("FindCircle_1 %1 points=%2 C=(%3,%4) R=%5 RMS=%6")
                  .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                  .arg(result.diagnostics.fitInputPointsCount)
                  .arg(result.fitResult.circle.centerX, 0, 'f', 2)
                  .arg(result.fitResult.circle.centerY, 0, 'f', 2)
                  .arg(result.fitResult.circle.radius, 0, 'f', 2)
                  .arg(result.fitResult.rmsError, 0, 'f', 3);
    if (!result.ok && !result.message.isEmpty()) {
        status += QStringLiteral(" message=%1").arg(result.message);
    }
    if (m_imageKind == DemoImageKind::CircleSynthetic && result.fitResult.ok) {
        status += QStringLiteral(" dC=(%1,%2) dR=%3")
                      .arg(result.fitResult.circle.centerX - circleCenterX, 0, 'f', 2)
                      .arg(result.fitResult.circle.centerY - circleCenterY, 0, 'f', 2)
                      .arg(result.fitResult.circle.radius - circleRadius, 0, 'f', 2);
    }
    status += reportSaved ? QStringLiteral(" report=%1").arg(reportPath) : QStringLiteral(" report save failed");
    status += gtReportSaved ? QStringLiteral(" gt=%1").arg(gtReportPath) : QString();
    status += m_findGroundTruth.valid ? QStringLiteral(" mode=ordinary") : QString();
    setStatus(status);
}

QString IntegratedDemoController::runFindCircleStabilityTest(int polarity,
                                                             double minResponse,
                                                             int searchDirection,
                                                             int caliperCount,
                                                             double projectionWidth,
                                                             double searchLength)
{
    if (!m_display || !hasCurrentImage()) {
        m_findCircleDiagnostics = QStringLiteral("Display or image not ready");
        setStatus(m_findCircleDiagnostics);
        return m_findCircleDiagnostics;
    }

    if (m_imageKind == DemoImageKind::EllipseSynthetic) {
        m_findCircleDiagnostics = QStringLiteral("Current image is the ellipse regression image. Click Reset Circle Image before Run FindCircle.");
        setStatus(m_findCircleDiagnostics);
        return m_findCircleDiagnostics;
    }

    QVariantMap calipers = m_display->editableCaliperGeometry(QString::fromLatin1(findCircleCalipersToolId));
    if (!calipers.value(QStringLiteral("valid")).toBool() || calipers.value(QStringLiteral("type")).toString() != QStringLiteral("circle")) {
        createFindCircleCalipers();
        calipers = m_display->editableCaliperGeometry(QString::fromLatin1(findCircleCalipersToolId));
    }

    VisionTools::CircleSearchRegion region;
    region.centerX = calipers.value(QStringLiteral("centerX")).toDouble();
    region.centerY = calipers.value(QStringLiteral("centerY")).toDouble();
    region.radius = calipers.value(QStringLiteral("radius")).toDouble();
    region.searchLength = std::max(1.0, searchLength);
    region.caliperWidth = std::max(1.0, projectionWidth);
    region.startAngleDeg = 0.0;
    region.spanAngleDeg = 360.0;
    region.caliperCount = std::max(3, caliperCount);
    region.searchDirection = searchDirection == 0
        ? VisionTools::CircleSearchDirection::Inward
        : VisionTools::CircleSearchDirection::Outward;

    VisionTools::FindCircleParams params;
    params.caliperParams.sampleCount = 161;
    params.caliperParams.projectionCount = 9;
    params.caliperParams.smoothingSigma = 1.0;
    params.caliperParams.minResponse = std::max(0.0, minResponse);
    params.caliperParams.polarity = edgePolarityFromIndex(polarity);
    params.caliperParams.selection = VisionTools::EdgeSelection::First;
    params.caliperParams.enableSubpixel = true;
    params.fitParams.maxResidual = 3.0;
    params.fitParams.minInlierCount = 12;
    params.fitParams.maxIterations = 20;
    params.fitParams.damping = 1.0e-3;
    params.fitParams.ransacResidual = 4.0;
    params.fitParams.huberDelta = 2.0;
    params.minEdgeResponse = params.caliperParams.minResponse;
    params.circleExpectedPositionTolerance = region.searchLength * 0.5;

    VisionTools::FindCircleTool tool;
    tool.setParams(params);

    QStringList lines;
    int okCount = 0;
    VisionTools::FindCircleResult lastResult;
    lines << QStringLiteral("FindCircle Stability Test");
    for (int i = 0; i < 20; ++i) {
        lastResult = tool.run(VisionTools::ImageView(currentImageView()), region);
        if (lastResult.ok) {
            ++okCount;
        }
        QString line = QStringLiteral("#%1 ok=%2 center=(%3,%4) radius=%5 RMS=%6 score=%7 accepted=%8")
                           .arg(i + 1, 2, 10, QLatin1Char('0'))
                           .arg(lastResult.ok ? QStringLiteral("true") : QStringLiteral("false"))
                           .arg(lastResult.fitResult.circle.centerX, 0, 'f', 3)
                           .arg(lastResult.fitResult.circle.centerY, 0, 'f', 3)
                           .arg(lastResult.fitResult.circle.radius, 0, 'f', 3)
                           .arg(lastResult.fitResult.rmsError, 0, 'f', 6)
                           .arg(lastResult.fitResult.score, 0, 'f', 6)
                           .arg(lastResult.diagnostics.fitInputPointsCount);
        if (!lastResult.ok) {
            line += QStringLiteral(" message=%1").arg(lastResult.message);
        }
        lines << line;
    }
    lines << QStringLiteral("summary okCount=%1/20 finalMessage=%2")
                 .arg(okCount)
                 .arg(lastResult.message.isEmpty() && lastResult.ok ? QStringLiteral("OK") : lastResult.message);
    lines << formatFindCircleDiagnostics(lastResult);

    m_findCircleDiagnostics = lines.join(QLatin1Char('\n'));
    qDebug().noquote() << m_findCircleDiagnostics;

    ToolResultDisplayAdapter::showFindCircle(m_display, QStringLiteral("FindCircle_1"), region, lastResult);
    setStatus(QStringLiteral("FindCircle stability %1/20 OK").arg(okCount));
    return m_findCircleDiagnostics;
}

void IntegratedDemoController::runFindCircleRegression()
{
    runFindCircleRegressionInternal(false, QStringLiteral("Regression"));
}

void IntegratedDemoController::runFindCircleRegressionRobustOff()
{
    runFindCircleRegressionInternal(true, QStringLiteral("Robust Off"));
}

void IntegratedDemoController::runFindCircleRegressionCurrentSettings()
{
    runFindCircleRegressionInternal(false, QStringLiteral("Current Settings"));
}

QVariantMap IntegratedDemoController::runSingleCaliperDebug(double centerX,
                                                            double centerY,
                                                            double searchLength,
                                                            double projectionWidth,
                                                            double searchDirectionAngleDeg,
                                                            int polarity,
                                                            int edgeSelection,
                                                            double minResponse,
                                                            int projectionCount,
                                                            double smoothingSigma,
                                                            double expectedPosition1D,
                                                            double maxPositionDeviation,
                                                            int fallbackEdgeSelection)
{
    QVariantMap output;
    output.insert(QStringLiteral("ok"), false);
    output.insert(QStringLiteral("message"), QString());
    output.insert(QStringLiteral("status"), QString());
    output.insert(QStringLiteral("candidates"), QVariantList());
    output.insert(QStringLiteral("candidatesJson"), QStringLiteral("[]"));
    output.insert(QStringLiteral("profilePeaks"), QVariantList());
    output.insert(QStringLiteral("profilePeaksJson"), QStringLiteral("[]"));
    output.insert(QStringLiteral("selectedIndex"), -1);
    output.insert(QStringLiteral("hasSelected"), false);
    output.insert(QStringLiteral("centerX"), centerX);
    output.insert(QStringLiteral("centerY"), centerY);
    output.insert(QStringLiteral("searchLength"), searchLength);
    output.insert(QStringLiteral("projectionWidth"), projectionWidth);
    output.insert(QStringLiteral("caliperAngleDeg"), searchDirectionAngleDeg - 90.0);
    output.insert(QStringLiteral("searchDirectionAngleDeg"), searchDirectionAngleDeg);

    if (!hasCurrentImage()) {
        const QString status = QStringLiteral("Image not ready");
        output.insert(QStringLiteral("message"), status);
        output.insert(QStringLiteral("status"), status);
        m_singleCaliperDiagnostics = status;
        output.insert(QStringLiteral("diagnosticsPath"), saveSingleCaliperDiagnosticsToFile());
        setStatus(status);
        return output;
    }

    if (!std::isfinite(centerX) || !std::isfinite(centerY) || !std::isfinite(searchLength)
        || !std::isfinite(projectionWidth) || !std::isfinite(searchDirectionAngleDeg)
        || !std::isfinite(minResponse) || !std::isfinite(smoothingSigma)
        || !std::isfinite(expectedPosition1D) || !std::isfinite(maxPositionDeviation)) {
        const QString status = QStringLiteral("SingleCaliper input contains an invalid number");
        output.insert(QStringLiteral("message"), status);
        output.insert(QStringLiteral("status"), status);
        m_singleCaliperDiagnostics = status;
        output.insert(QStringLiteral("diagnosticsPath"), saveSingleCaliperDiagnosticsToFile());
        setStatus(status);
        return output;
    }

    VisionTools::CaliperRegion region;
    region.centerX = centerX;
    region.centerY = centerY;
    region.length = std::max(1.0, searchLength);
    region.width = std::max(0.0, projectionWidth);
    region.angleDeg = searchDirectionAngleDeg;

    VisionTools::CaliperParams params;
    params.sampleCount = 161;
    params.projectionCount = std::max(1, projectionCount);
    params.smoothingSigma = std::max(0.0, smoothingSigma);
    params.minResponse = std::max(0.0, minResponse);
    params.polarity = edgePolarityFromIndex(polarity);
    params.selection = edgeSelectionFromIndex(edgeSelection);
    params.fallbackSelection = edgeSelectionFromIndex(fallbackEdgeSelection);
    params.expectedPosition1D = expectedPosition1D;
    params.maxPositionDeviation = std::max(0.0, maxPositionDeviation);
    params.allowFallbackSelection = false;
    params.enableSubpixel = true;

    VisionTools::CaliperTool tool;
    tool.setParams(params);
    const VisionTools::CaliperResult result = tool.run(VisionTools::ImageView(currentImageView()), region);

    const double angleRad = region.angleDeg * pi / 180.0;
    const double dirX = std::cos(angleRad);
    const double dirY = std::sin(angleRad);
    const double tanX = -dirY;
    const double tanY = dirX;
    const bool hasSelected = !result.selectedEdges.empty() && isFiniteEdgePoint(result.selectedEdges.front());
    const VisionTools::EdgePoint selected = hasSelected ? result.selectedEdges.front() : VisionTools::EdgePoint {};
    const int bestIndex = selectedEdgeIndex(result.candidates, result.selectedEdges);
    const bool selectedWithinExpected = hasSelected
        && std::abs(selected.position1D - params.expectedPosition1D) <= params.maxPositionDeviation;
    const QPointF expectedEdge(region.centerX + params.expectedPosition1D * dirX,
                               region.centerY + params.expectedPosition1D * dirY);

    const QString polarityText = edgePolarityName(params.polarity);
    const QString edgeSelectionText = edgeSelectionName(params.selection);
    const QString fallbackEdgeSelectionText = edgeSelectionName(params.fallbackSelection);

    QJsonArray candidatePointsJson;
    QVariantList candidatePoints;
    int filteredSelectedIndex = -1;
    for (size_t i = 0; i < result.candidates.size(); ++i) {
        if (!isFiniteEdgePoint(result.candidates[i])) {
            continue;
        }
        const bool selectedCandidate = hasSelected && static_cast<int>(i) == bestIndex;
        if (selectedCandidate) {
            filteredSelectedIndex = candidatePoints.size();
        }
        const bool withinExpected = std::abs(result.candidates[i].position1D - params.expectedPosition1D)
            <= params.maxPositionDeviation;
        const int filteredIndex = candidatePoints.size();
        candidatePoints.append(edgePointMap(result.candidates[i],
                                            filteredIndex,
                                            selectedCandidate,
                                            polarityText,
                                            withinExpected));
        candidatePointsJson.append(edgePointJson(result.candidates[i],
                                                 filteredIndex,
                                                 selectedCandidate,
                                                 polarityText,
                                                 withinExpected));
    }

    std::vector<double> responseArray;
    responseArray.reserve(result.gradient.size());
    for (double gradient : result.gradient) {
        responseArray.push_back(polarityResponse(gradient, params.polarity));
    }

    QJsonArray profilePeaksJson;
    QVariantList profilePeaks;
    const double step = result.smoothedProfile.size() > 1
        ? region.length / static_cast<double>(result.smoothedProfile.size() - 1)
        : 0.0;
    for (int i = 1; i + 1 < static_cast<int>(responseArray.size()); ++i) {
        const double response = responseArray[static_cast<size_t>(i)];
        if (response < responseArray[static_cast<size_t>(i - 1)]
            || response < responseArray[static_cast<size_t>(i + 1)]) {
            continue;
        }

        const double y0 = responseArray[static_cast<size_t>(i - 1)];
        const double y1 = response;
        const double y2 = responseArray[static_cast<size_t>(i + 1)];
        double delta = 0.0;
        const double denominator = y0 - 2.0 * y1 + y2;
        if (std::abs(denominator) > 1e-9) {
            delta = 0.5 * (y0 - y2) / denominator;
            delta = std::clamp(delta, -0.5, 0.5);
        }
        const double subIndex = static_cast<double>(i) + delta;
        const double position1D = -region.length * 0.5 + subIndex * step;
        const bool aboveMinResponse = response >= params.minResponse;
        profilePeaks.append(profilePeakMap(i,
                                           subIndex,
                                           position1D,
                                           response,
                                           result.gradient[static_cast<size_t>(i)],
                                           aboveMinResponse));
        profilePeaksJson.append(profilePeakJson(i,
                                                subIndex,
                                                position1D,
                                                response,
                                                result.gradient[static_cast<size_t>(i)],
                                                aboveMinResponse));
    }

    const int peakIndex = hasSelected ? static_cast<int>(std::round(selected.subIndex)) : -1;
    const double subpixelDelta = hasSelected ? selected.subIndex - static_cast<double>(peakIndex) : 0.0;

    QStringList lines;
    lines << QStringLiteral("Single Caliper Debug");
    lines << QStringLiteral("centerX=%1").arg(region.centerX, 0, 'f', 3);
    lines << QStringLiteral("centerY=%1").arg(region.centerY, 0, 'f', 3);
    lines << QStringLiteral("searchLength=%1").arg(region.length, 0, 'f', 3);
    lines << QStringLiteral("projectionWidth=%1").arg(region.width, 0, 'f', 3);
    lines << QStringLiteral("searchDirectionAngleDeg=%1").arg(region.angleDeg, 0, 'f', 3);
    lines << QStringLiteral("dirX=%1").arg(dirX, 0, 'f', 6);
    lines << QStringLiteral("dirY=%1").arg(dirY, 0, 'f', 6);
    lines << QStringLiteral("tanX=%1").arg(tanX, 0, 'f', 6);
    lines << QStringLiteral("tanY=%1").arg(tanY, 0, 'f', 6);
    lines << QStringLiteral("polarity=%1").arg(polarityText);
    lines << QStringLiteral("edgeSelection=%1").arg(edgeSelectionText);
    lines << QStringLiteral("fallbackEdgeSelection=%1").arg(fallbackEdgeSelectionText);
    lines << QStringLiteral("allowFallbackSelection=%1").arg(params.allowFallbackSelection ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("minResponse=%1").arg(params.minResponse, 0, 'f', 3);
    lines << QStringLiteral("projectionCount=%1").arg(params.projectionCount);
    lines << QStringLiteral("smoothingSigma=%1").arg(params.smoothingSigma, 0, 'f', 3);
    lines << QStringLiteral("expectedPosition1D=%1").arg(params.expectedPosition1D, 0, 'f', 3);
    lines << QStringLiteral("maxPositionDeviation=%1").arg(params.maxPositionDeviation, 0, 'f', 3);
    lines << QStringLiteral("ok=%1").arg(result.ok ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("message=%1").arg(result.message);
    lines << QStringLiteral("candidateCount=%1").arg(static_cast<int>(candidatePoints.size()));
    lines << QStringLiteral("selectedIndex=%1").arg(filteredSelectedIndex);
    lines << QStringLiteral("selectedWithinExpected=%1").arg(selectedWithinExpected ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("selectedByFallback=%1").arg(result.selectedByFallback ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("expected edge x=%1").arg(expectedEdge.x(), 0, 'f', 6);
    lines << QStringLiteral("expected edge y=%1").arg(expectedEdge.y(), 0, 'f', 6);
    lines << QStringLiteral("selected edge x=%1").arg(hasSelected ? selected.x : 0.0, 0, 'f', 6);
    lines << QStringLiteral("selected edge y=%1").arg(hasSelected ? selected.y : 0.0, 0, 'f', 6);
    lines << QStringLiteral("response=%1").arg(hasSelected ? selected.response : 0.0, 0, 'f', 6);
    lines << QStringLiteral("position1D=%1").arg(hasSelected ? selected.position1D : 0.0, 0, 'f', 6);
    lines << QStringLiteral("subIndex=%1").arg(hasSelected ? selected.subIndex : 0.0, 0, 'f', 6);
    lines << QStringLiteral("peakIndex=%1").arg(peakIndex);
    lines << QStringLiteral("subpixelDelta=%1").arg(subpixelDelta, 0, 'f', 6);
    lines << QStringLiteral("profile=%1").arg(formatDoubleArray(result.profile));
    lines << QStringLiteral("smoothedProfile=%1").arg(formatDoubleArray(result.smoothedProfile));
    lines << QStringLiteral("gradient=%1").arg(formatDoubleArray(result.gradient));
    lines << QStringLiteral("response array=%1").arg(formatDoubleArray(responseArray));
    lines << QStringLiteral("profile peaks:");
    for (const QVariant& value : profilePeaks) {
        const QVariantMap peak = value.toMap();
        lines << QStringLiteral("#%1 subIndex=%2 position1D=%3 response=%4 gradient=%5 aboveMinResponse=%6")
                     .arg(peak.value(QStringLiteral("index")).toInt())
                     .arg(peak.value(QStringLiteral("subIndex")).toDouble(), 0, 'f', 6)
                     .arg(peak.value(QStringLiteral("position1D")).toDouble(), 0, 'f', 6)
                     .arg(peak.value(QStringLiteral("response")).toDouble(), 0, 'f', 6)
                     .arg(peak.value(QStringLiteral("gradient")).toDouble(), 0, 'f', 6)
                     .arg(peak.value(QStringLiteral("aboveMinResponse")).toBool() ? QStringLiteral("true") : QStringLiteral("false"));
    }
    lines << QStringLiteral("candidates:");

    for (size_t i = 0; i < result.candidates.size(); ++i) {
        const VisionTools::EdgePoint& edge = result.candidates[i];
        if (!isFiniteEdgePoint(edge)) {
            lines << QStringLiteral("#%1 invalid non-finite candidate skipped").arg(static_cast<int>(i));
            continue;
        }
        const int candidatePeakIndex = static_cast<int>(std::round(edge.subIndex));
        const bool selectedCandidate = hasSelected && static_cast<int>(i) == bestIndex;
        const bool withinExpected = std::abs(edge.position1D - params.expectedPosition1D) <= params.maxPositionDeviation;
        lines << QStringLiteral("#%1 x=%2 y=%3 position1D=%4 subIndex=%5 response=%6 polarity=%7 selected=%8 withinExpected=%9 peakIndex=%10 subpixelDelta=%11")
                     .arg(static_cast<int>(i))
                     .arg(edge.x, 0, 'f', 6)
                     .arg(edge.y, 0, 'f', 6)
                     .arg(edge.position1D, 0, 'f', 6)
                     .arg(edge.subIndex, 0, 'f', 6)
                     .arg(edge.response, 0, 'f', 6)
                     .arg(polarityText)
                     .arg(selectedCandidate ? QStringLiteral("true") : QStringLiteral("false"))
                     .arg(withinExpected ? QStringLiteral("true") : QStringLiteral("false"))
                     .arg(candidatePeakIndex)
                     .arg(edge.subIndex - static_cast<double>(candidatePeakIndex), 0, 'f', 6);
    }

    m_singleCaliperDiagnostics = lines.join(QLatin1Char('\n'));
    qDebug().noquote() << m_singleCaliperDiagnostics;
    const QString diagnosticsPath = saveSingleCaliperDiagnosticsToFile();
    if (!diagnosticsPath.isEmpty()) {
        m_singleCaliperDiagnostics.append(QStringLiteral("\nSavedTo=%1").arg(diagnosticsPath));
    }

    const QString status = QStringLiteral("SingleCaliper %1 candidates=%2 selected=(%3,%4) response=%5 pos1D=%6")
                               .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                               .arg(static_cast<int>(result.candidates.size()))
                               .arg(hasSelected ? selected.x : 0.0, 0, 'f', 3)
                               .arg(hasSelected ? selected.y : 0.0, 0, 'f', 3)
                               .arg(hasSelected ? selected.response : 0.0, 0, 'f', 3)
                               .arg(hasSelected ? selected.position1D : 0.0, 0, 'f', 3);
    setStatus(status);

    output.insert(QStringLiteral("ok"), result.ok);
    output.insert(QStringLiteral("message"), result.message);
    output.insert(QStringLiteral("status"), status);
    output.insert(QStringLiteral("diagnosticsPath"), diagnosticsPath);
    output.insert(QStringLiteral("centerX"), region.centerX);
    output.insert(QStringLiteral("centerY"), region.centerY);
    output.insert(QStringLiteral("searchLength"), region.length);
    output.insert(QStringLiteral("projectionWidth"), region.width);
    output.insert(QStringLiteral("caliperAngleDeg"), region.angleDeg - 90.0);
    output.insert(QStringLiteral("searchDirectionAngleDeg"), region.angleDeg);
    output.insert(QStringLiteral("polarity"), polarityText);
    output.insert(QStringLiteral("edgeSelection"), edgeSelectionText);
    output.insert(QStringLiteral("fallbackEdgeSelection"), fallbackEdgeSelectionText);
    output.insert(QStringLiteral("allowFallbackSelection"), params.allowFallbackSelection);
    output.insert(QStringLiteral("selectedByFallback"), result.selectedByFallback);
    output.insert(QStringLiteral("selectedWithinExpected"), selectedWithinExpected);
    output.insert(QStringLiteral("minResponse"), params.minResponse);
    output.insert(QStringLiteral("projectionCount"), params.projectionCount);
    output.insert(QStringLiteral("smoothingSigma"), params.smoothingSigma);
    output.insert(QStringLiteral("expectedPosition1D"), params.expectedPosition1D);
    output.insert(QStringLiteral("maxPositionDeviation"), params.maxPositionDeviation);
    output.insert(QStringLiteral("candidateCount"), static_cast<int>(candidatePoints.size()));
    output.insert(QStringLiteral("selectedIndex"), filteredSelectedIndex);
    output.insert(QStringLiteral("hasSelected"), hasSelected && filteredSelectedIndex >= 0);
    output.insert(QStringLiteral("selectedX"), hasSelected ? selected.x : 0.0);
    output.insert(QStringLiteral("selectedY"), hasSelected ? selected.y : 0.0);
    output.insert(QStringLiteral("expectedX"), expectedEdge.x());
    output.insert(QStringLiteral("expectedY"), expectedEdge.y());
    output.insert(QStringLiteral("selectedResponse"), hasSelected ? selected.response : 0.0);
    output.insert(QStringLiteral("selectedPosition1D"), hasSelected ? selected.position1D : 0.0);
    output.insert(QStringLiteral("candidates"), candidatePoints);
    output.insert(QStringLiteral("candidatesJson"), QString::fromUtf8(QJsonDocument(candidatePointsJson).toJson(QJsonDocument::Compact)));
    output.insert(QStringLiteral("profilePeaks"), profilePeaks);
    output.insert(QStringLiteral("profilePeaksJson"), QString::fromUtf8(QJsonDocument(profilePeaksJson).toJson(QJsonDocument::Compact)));
    return output;
}

void IntegratedDemoController::clearSingleCaliperDebugGraphics()
{
    if (!m_display) {
        return;
    }
    m_display->clearToolGraphics(QString::fromLatin1(singleCaliperToolId));
    m_singleCaliperDiagnostics.clear();
    setStatus(QStringLiteral("Single Caliper debug graphics cleared"));
}

QString IntegratedDemoController::lastSingleCaliperDiagnostics() const
{
    return m_singleCaliperDiagnostics;
}

QString IntegratedDemoController::lastFindLineDiagnostics() const
{
    return m_findLineDiagnostics;
}

QString IntegratedDemoController::lastFindCircleDiagnostics() const
{
    return m_findCircleDiagnostics;
}

void IntegratedDemoController::runFindEllipse()
{
    runFindEllipseWithParams(0, 5.0, 0, 48, 12.0, 75.0, QStringLiteral("Huber"));
}

void IntegratedDemoController::runFindEllipseWithLoss(const QString& lossType)
{
    runFindEllipseWithParams(0, 5.0, 0, 48, 12.0, 75.0, lossType);
}

void IntegratedDemoController::runFindEllipseWithParams(int polarity,
                                                        double minResponse,
                                                        int searchDirection,
                                                        int caliperCount,
                                                        double projectionWidth,
                                                        double searchLength,
                                                        const QString& lossType)
{
    if (!m_display) {
        setStatus(QStringLiteral("Display not ready"));
        return;
    }

    const VisionTools::RobustLossType robustLoss = robustLossFromName(lossType);
    const QString robustName = robustLossName(robustLoss);
    const FindGroundTruthItem* ellipseGt = findGtItemByType(m_findGroundTruth, QStringLiteral("ellipse"));

    if (!ellipseGt) {
        setCurrentImage(createEllipseImage());
        m_imageKind = DemoImageKind::EllipseSynthetic;
        m_display->setKeepViewTransformOnNewImage(false);
        m_display->setAutoFitOnNewImage(true);
        updateDisplayImage();
        m_display->fitToWindow();
        m_display->clearAllToolGraphics();
    } else if (!hasCurrentImage()) {
        setStatus(QStringLiteral("Load the GT image before running FindEllipse with GT"));
        return;
    }

    VisionTools::FindEllipseParams params;
    params.centerX = ellipseGt ? ellipseGt->centerX : ellipseCenterX - 2.0;
    params.centerY = ellipseGt ? ellipseGt->centerY : ellipseCenterY + 2.0;
    params.radiusA = ellipseGt ? ellipseGt->radiusA : ellipseRadiusA - 4.0;
    params.radiusB = ellipseGt ? ellipseGt->radiusB : ellipseRadiusB + 2.0;
    params.angleDeg = ellipseGt ? ellipseGt->angleDeg : ellipseAngleDeg - 2.0;
    params.startAngleDeg = 0.0;
    params.spanAngleDeg = 360.0;
    params.caliperCount = std::max(5, ellipseGt && ellipseGt->numPointsFound > 0 ? ellipseGt->numPointsFound : caliperCount);
    params.searchLength = std::max(1.0, searchLength);
    params.projectionWidth = std::max(1.0, projectionWidth);
    params.polarity = edgePolarityFromIndex(polarity);
    params.selection = VisionTools::EdgeSelection::Strongest;
    params.minResponse = std::max(0.0, minResponse);
    params.maxResidual = 3.0;
    params.maxIterations = 35;
    params.searchDirection = searchDirection == 1
        ? VisionTools::EllipseSearchDirection::FromInsideToOutside
        : VisionTools::EllipseSearchDirection::FromOutsideToInside;
    params.enableRobustFiltering = false;
    params.robust.lossType = robustLoss;
    params.robust.huberDelta = 2.0;
    params.robust.tukeyC = 4.685;
    params.robust.irlsIterations = 12;
    params.robust.minWeight = 1.0e-6;

    VisionTools::FindEllipseTool tool;
    tool.setParams(params);
    const VisionTools::FindEllipseResult result = tool.run(VisionTools::ImageView(currentImageView()));
    const QString imageKind = m_imageKind == DemoImageKind::CircleSynthetic
        ? QStringLiteral("CircleSynthetic")
        : (m_imageKind == DemoImageKind::EllipseSynthetic ? QStringLiteral("EllipseSynthetic") : QStringLiteral("External"));
    QString reportPath;
    QString reportError;
    const QImage imageView = currentImageView();
    const bool reportSaved = saveFindEllipseReport(result, params, imageView, imageKind, robustName, &reportPath, &reportError);
    QString gtReportPath;
    QString gtReportError;
    const bool gtReportSaved = m_findGroundTruth.valid
        && saveFindEllipseGtCompareReport(m_findGroundTruth, result, imageView, &gtReportPath, &gtReportError);

    ToolResultDisplayAdapter::showFindEllipse(m_display, QStringLiteral("FindEllipse_1"), result);
    double minWeight = 1.0;
    for (double weight : result.pointWeights) {
        minWeight = std::min(minWeight, weight);
    }
    setStatus(QStringLiteral("FindEllipse_1 %1 loss=%2 A=%3 B=%4 angle=%5 RMS=%6 Max=%7 InlierRatio=%8 In=%9 Out=%10 minW=%11")
                  .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                  .arg(robustName)
                  .arg(result.fittedEllipse.radiusA, 0, 'f', 2)
                  .arg(result.fittedEllipse.radiusB, 0, 'f', 2)
                  .arg(result.fittedEllipse.angleDeg, 0, 'f', 2)
                  .arg(result.diagnostics.rmsError, 0, 'f', 3)
                  .arg(result.diagnostics.maxError, 0, 'f', 3)
                  .arg(result.diagnostics.inlierRatio, 0, 'f', 2)
                  .arg(result.diagnostics.inlierCount)
                  .arg(result.diagnostics.outlierCount)
                  .arg(minWeight, 0, 'g', 3)
              + (reportSaved ? QStringLiteral(" report=%1").arg(reportPath) : QStringLiteral(" report save failed"))
              + (gtReportSaved ? QStringLiteral(" gt=%1").arg(gtReportPath) : QString()));
}

void IntegratedDemoController::clearToolGraphics()
{
    if (!m_display) {
        return;
    }
    m_display->clearAllToolGraphics();
    setStatus(QStringLiteral("Tool graphics cleared"));
}

void IntegratedDemoController::clearCaliperGraphics()
{
    if (!m_display) {
        return;
    }
    m_display->clearToolGraphics(QStringLiteral("Caliper_1"));
    setStatus(QStringLiteral("Caliper_1 graphics cleared"));
}

void IntegratedDemoController::clearFindLineGraphics()
{
    if (!m_display) {
        return;
    }
    m_display->clearToolGraphics(QStringLiteral("FindLine_1"));
    setStatus(QStringLiteral("FindLine_1 graphics cleared"));
}

void IntegratedDemoController::clearFindCircleGraphics()
{
    if (!m_display) {
        return;
    }
    m_display->clearToolGraphics(QStringLiteral("FindCircle_1"));
    m_display->clearToolGraphics(QString::fromLatin1(findCircleGroundTruthToolId));
    for (int i = 0; i < 64; ++i) {
        m_display->clearToolGraphics(findCircleResultToolIdAt(i));
        m_display->clearToolGraphics(QStringLiteral("%1_%2").arg(QString::fromLatin1(findCircleGroundTruthToolId)).arg(i + 1));
    }
    setStatus(QStringLiteral("FindCircle_1 graphics cleared"));
}

void IntegratedDemoController::clearFindEllipseGraphics()
{
    if (!m_display) {
        return;
    }
    m_display->clearToolGraphics(QStringLiteral("FindEllipse_1"));
    setStatus(QStringLiteral("FindEllipse_1 graphics cleared"));
}

bool IntegratedDemoController::buildGrayTemplateFromCurrentImage(double x, double y, double width, double height)
{
    if (!hasCurrentImage()) {
        m_grayMatchDiagnostics = QStringLiteral("GrayTemplate build failed: image not ready");
        setStatus(m_grayMatchDiagnostics);
        return false;
    }

    const QRect roi(static_cast<int>(std::round(x)),
                    static_cast<int>(std::round(y)),
                    static_cast<int>(std::round(width)),
                    static_cast<int>(std::round(height)));
    VisionTools::Matching::GrayMatcher matcher;
    m_grayTemplate = matcher.buildTemplate(currentImageView(), roi);
    m_grayTemplateRoi = roi.normalized().intersected(QRect(0, 0, currentImageWidth(), currentImageHeight()));

    const bool ok = m_grayTemplate.isValid();
    QStringList lines;
    lines << QStringLiteral("GrayTemplate");
    lines << QStringLiteral("ok=%1").arg(ok ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("roi=(%1,%2,%3,%4)")
                 .arg(m_grayTemplateRoi.x())
                 .arg(m_grayTemplateRoi.y())
                 .arg(m_grayTemplateRoi.width())
                 .arg(m_grayTemplateRoi.height());
    lines << QStringLiteral("width=%1").arg(m_grayTemplate.width);
    lines << QStringLiteral("height=%1").arg(m_grayTemplate.height);
    lines << QStringLiteral("origin=(%1,%2)").arg(m_grayTemplate.originX, 0, 'f', 3).arg(m_grayTemplate.originY, 0, 'f', 3);
    lines << QStringLiteral("mean=%1").arg(m_grayTemplate.mean, 0, 'f', 6);
    lines << QStringLiteral("norm=%1").arg(m_grayTemplate.norm, 0, 'f', 6);
    lines << QStringLiteral("message=%1").arg(m_grayTemplate.message);
    m_grayMatchDiagnostics = lines.join(QLatin1Char('\n'));

    if (m_display) {
        m_display->clearToolGraphics(QString::fromLatin1(grayMatchToolId));
        m_display->addToolRect(QString::fromLatin1(grayMatchToolId),
                               QStringLiteral("template_roi"),
                               m_grayTemplateRoi.x(),
                               m_grayTemplateRoi.y(),
                               m_grayTemplateRoi.width(),
                               m_grayTemplateRoi.height(),
                               80,
                               220,
                               120);
        m_display->addToolStatusText(QString::fromLatin1(grayMatchToolId),
                                     m_grayTemplateRoi.x(),
                                     m_grayTemplateRoi.y() - 20.0,
                                     ok ? QStringLiteral("GrayTemplate OK") : m_grayTemplate.message,
                                     ok);
    }

    setStatus(ok ? QStringLiteral("Gray template built") : m_grayTemplate.message);
    return ok;
}

bool IntegratedDemoController::buildGrayTemplateFromCurrentModelRoi()
{
    if (!m_display) {
        setStatus(QStringLiteral("Display not ready"));
        return false;
    }
    const QRectF roi = m_display->modelRoi();
    return buildGrayTemplateFromCurrentImage(roi.x(), roi.y(), roi.width(), roi.height());
}

QVariantMap IntegratedDemoController::runGrayMatch(double searchX,
                                                   double searchY,
                                                   double searchWidth,
                                                   double searchHeight,
                                                   double minScore,
                                                   int stepX,
                                                   int stepY,
                                                   int topK,
                                                   bool enableSubpixelRefine)
{
    QVariantMap output;
    if (!hasCurrentImage()) {
        m_grayMatchDiagnostics = QStringLiteral("GrayMatch failed: image not ready");
        setStatus(m_grayMatchDiagnostics);
        output.insert(QStringLiteral("ok"), false);
        output.insert(QStringLiteral("message"), m_grayMatchDiagnostics);
        return output;
    }
    if (!m_grayTemplate.isValid()) {
        m_grayMatchDiagnostics = QStringLiteral("GrayMatch failed: build a valid template first");
        setStatus(m_grayMatchDiagnostics);
        output.insert(QStringLiteral("ok"), false);
        output.insert(QStringLiteral("message"), m_grayMatchDiagnostics);
        return output;
    }

    VisionTools::Matching::GrayMatchParams params;
    params.searchRoi = QRect(static_cast<int>(std::round(searchX)),
                             static_cast<int>(std::round(searchY)),
                             static_cast<int>(std::round(searchWidth)),
                             static_cast<int>(std::round(searchHeight)));
    params.minScore = std::clamp(minScore, -1.0, 1.0);
    params.pyramidLevels = 1;
    params.stepX = std::max(1, stepX);
    params.stepY = std::max(1, stepY);
    params.topK = std::max(1, topK);
    params.enableSubpixelRefine = enableSubpixelRefine;

    VisionTools::Matching::GrayMatcher matcher;
    const VisionTools::Matching::GrayMatchResult result = matcher.match(currentImageView(), m_grayTemplate, params);

    QStringList lines;
    lines << QStringLiteral("GrayMatch");
    lines << QStringLiteral("ok=%1").arg(result.ok ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("x=%1").arg(result.x, 0, 'f', 3);
    lines << QStringLiteral("y=%1").arg(result.y, 0, 'f', 3);
    lines << QStringLiteral("centerX=%1").arg(result.x + m_grayTemplate.originX, 0, 'f', 3);
    lines << QStringLiteral("centerY=%1").arg(result.y + m_grayTemplate.originY, 0, 'f', 3);
    lines << QStringLiteral("score=%1").arg(result.score, 0, 'f', 6);
    lines << QStringLiteral("candidateCount=%1").arg(static_cast<int>(result.candidates.size()));
    lines << QStringLiteral("message=%1").arg(result.message);
    for (size_t i = 0; i < result.candidates.size(); ++i) {
        const auto& candidate = result.candidates[i];
        lines << QStringLiteral("candidate[%1] x=%2 y=%3 score=%4")
                     .arg(static_cast<int>(i))
                     .arg(candidate.x, 0, 'f', 3)
                     .arg(candidate.y, 0, 'f', 3)
                     .arg(candidate.score, 0, 'f', 6);
    }
    m_grayMatchDiagnostics = lines.join(QLatin1Char('\n'));

    if (m_display) {
        const QRect searchRoi = params.searchRoi.normalized().intersected(QRect(0, 0, currentImageWidth(), currentImageHeight()));
        m_display->clearToolGraphics(QString::fromLatin1(grayMatchToolId));
        m_display->addToolRect(QString::fromLatin1(grayMatchToolId),
                               QStringLiteral("template_roi"),
                               m_grayTemplateRoi.x(),
                               m_grayTemplateRoi.y(),
                               m_grayTemplateRoi.width(),
                               m_grayTemplateRoi.height(),
                               80,
                               220,
                               120);
        m_display->addToolRect(QString::fromLatin1(grayMatchToolId),
                               QStringLiteral("search_roi"),
                               searchRoi.x(),
                               searchRoi.y(),
                               searchRoi.width(),
                               searchRoi.height(),
                               80,
                               160,
                               255);
        if (!result.candidates.empty()) {
            m_display->addToolRect(QString::fromLatin1(grayMatchToolId),
                                   QStringLiteral("result_rect"),
                                   result.x,
                                   result.y,
                                   m_grayTemplate.width,
                                   m_grayTemplate.height,
                                   255,
                                   210,
                                   80);
            m_display->addToolPointMarker(QString::fromLatin1(grayMatchToolId),
                                          QStringLiteral("center"),
                                          result.x + m_grayTemplate.originX,
                                          result.y + m_grayTemplate.originY,
                                          40,
                                          255,
                                          120,
                                          15.0);
        }
        m_display->addToolStatusText(QString::fromLatin1(grayMatchToolId),
                                     result.x,
                                     result.y - 24.0,
                                     QStringLiteral("GrayMatch %1 Score=%2")
                                         .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                                         .arg(result.score, 0, 'f', 3),
                                     result.ok);
    }

    output.insert(QStringLiteral("ok"), result.ok);
    output.insert(QStringLiteral("x"), result.x);
    output.insert(QStringLiteral("y"), result.y);
    output.insert(QStringLiteral("score"), result.score);
    output.insert(QStringLiteral("message"), result.message);
    setStatus(QStringLiteral("GrayMatch %1 score=%2")
                  .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                  .arg(result.score, 0, 'f', 3));
    return output;
}

QVariantMap IntegratedDemoController::runGrayTemplateMatch(double minScore,
                                                           int stepX,
                                                           int stepY,
                                                           int topK,
                                                           bool enableSubpixelRefine)
{
    return runGrayMatch(0.0,
                        0.0,
                        static_cast<double>(currentImageWidth()),
                        static_cast<double>(currentImageHeight()),
                        minScore,
                        stepX,
                        stepY,
                        topK,
                        enableSubpixelRefine);
}

QString IntegratedDemoController::lastGrayMatchDiagnostics() const
{
    return m_grayMatchDiagnostics;
}

void IntegratedDemoController::clearGrayMatchGraphics()
{
    if (m_display) {
        m_display->clearToolGraphics(QString::fromLatin1(grayMatchToolId));
    }
    m_grayMatchDiagnostics.clear();
    setStatus(QStringLiteral("GrayMatch graphics cleared"));
}

void IntegratedDemoController::showEditableShapeTemplateRoi()
{
    if (!m_display) {
        setStatus(QStringLiteral("Display not ready"));
        return;
    }
    if (!hasCurrentImage()) {
        setStatus(QStringLiteral("Image not ready"));
        return;
    }
    m_display->resetModelRoi();
    m_display->setModelRoiVisible(true);
    m_display->setModelRoiEditable(true);
    setStatus(QStringLiteral("Edit the yellow model ROI, then click Build Shape Template"));
}

bool IntegratedDemoController::buildShapeTemplateFromCurrentModelRoi()
{
    return buildShapeTemplateFromCurrentModelRoiWithParams(QVariantMap());
}

bool IntegratedDemoController::buildShapeTemplateFromCurrentModelRoiWithParams(const QVariantMap& params)
{
    if (!m_display) {
        setStatus(QStringLiteral("Display not ready"));
        return false;
    }
    const QRectF roi = m_display->modelRoi();
    return buildShapeTemplateFromCurrentImageWithParams(roi.x(), roi.y(), roi.width(), roi.height(), params);
}

bool IntegratedDemoController::buildShapeTemplateFromCurrentImage(double x, double y, double width, double height)
{
    return buildShapeTemplateFromCurrentImageWithParams(x, y, width, height, QVariantMap());
}

bool IntegratedDemoController::buildShapeTemplateFromCurrentImageWithParams(double x,
                                                                            double y,
                                                                            double width,
                                                                            double height,
                                                                            const QVariantMap& uiParams)
{
    using namespace VisionTools::Matching::ShapeMatch;

    if (!hasCurrentImage()) {
        m_shapeMatchDiagnostics = QStringLiteral("Shape template build failed: image not ready");
        setStatus(m_shapeMatchDiagnostics);
        return false;
    }

    const QRect roi = normalizedImageRect(x, y, width, height, currentImageSize());
    if (roi.width() < 16 || roi.height() < 16) {
        m_shapeMatchDiagnostics = QStringLiteral("Shape template build failed: ROI is too small");
        setStatus(m_shapeMatchDiagnostics);
        return false;
    }

    const cv::Mat gray0 = m_grayImage;
    if (gray0.empty()) {
        m_shapeMatchDiagnostics = QStringLiteral("Shape template build failed: input image must already be 8-bit grayscale");
        setStatus(m_shapeMatchDiagnostics);
        return false;
    }

    ShapeMatchParams params = uiShapeMatchParams(uiParams);
    TemplateBuildOptions options;
    options.name = "ui_shape_template";
    options.roi0 = cv::Rect(roi.x(), roi.y(), roi.width(), roi.height());
    options.useSegmentationWhenMaskEmpty = true;
    options.keepLargestForegroundRegion = boolParam(uiParams, QStringLiteral("keepLargestForegroundRegion"), true);
    options.minContourLength = intParam(uiParams, QStringLiteral("minContourLength"), options.minContourLength);
    options.enableDebug = true;

    QElapsedTimer buildTimer;
    buildTimer.start();
    const TemplateBuildResult result = TemplateBuilder(params).build(gray0, options);
    const qint64 buildElapsedMs = buildTimer.elapsed();
    m_shapeTemplateModel = result.model;
    m_shapeTemplateRoi = roi;
    qInfo() << "[ShapeMatch] template build elapsedMs" << buildElapsedMs
            << "ok" << result.ok
            << "points" << m_shapeTemplateModel.points.size()
            << "contours" << m_shapeTemplateModel.contours.size()
            << "contourModelValid" << m_shapeTemplateModel.contourModel.valid;

    QStringList lines;
    lines << QStringLiteral("Shape Template");
    lines << QStringLiteral("ok=%1").arg(result.ok ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("message=%1").arg(QString::fromStdString(result.message));
    lines << QStringLiteral("roi=(%1,%2,%3,%4)").arg(roi.x()).arg(roi.y()).arg(roi.width()).arg(roi.height());
    lines << QStringLiteral("thresholdMode=%1 threshold=[%2,%3] invert=%4 largestRegion=%5")
                 .arg(intParam(uiParams, QStringLiteral("thresholdMode"), 0))
                 .arg(params.segmentation.thresholdLow)
                 .arg(params.segmentation.thresholdHigh)
                 .arg(params.segmentation.invert ? QStringLiteral("true") : QStringLiteral("false"))
                 .arg(options.keepLargestForegroundRegion ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("canny=[%1,%2] sigma=%3 minContourLength=%4")
                 .arg(params.templateEdge.cannyLow, 0, 'f', 1)
                 .arg(params.templateEdge.cannyHigh, 0, 'f', 1)
                 .arg(params.templateEdge.gaussianSigma, 0, 'f', 2)
                 .arg(options.minContourLength);
    lines << QStringLiteral("pointCount=%1").arg(m_shapeTemplateModel.pointCount());
    lines << QStringLiteral("bbox=(%1,%2,%3,%4)")
                 .arg(m_shapeTemplateModel.bbox0.x)
                 .arg(m_shapeTemplateModel.bbox0.y)
                 .arg(m_shapeTemplateModel.bbox0.width)
                 .arg(m_shapeTemplateModel.bbox0.height);
    lines << QStringLiteral("center=(%1,%2)")
                 .arg(m_shapeTemplateModel.center0.x, 0, 'f', 2)
                 .arg(m_shapeTemplateModel.center0.y, 0, 'f', 2);
    m_shapeMatchDiagnostics = lines.join(QLatin1Char('\n'));

    if (m_display) {
        QElapsedTimer overlayTimer;
        overlayTimer.start();
        m_display->clearToolGraphics(QString::fromLatin1(shapeMatchToolId));
        addTemplateContourOverlay(m_display, QString::fromLatin1(shapeMatchToolId), m_shapeTemplateModel);
        m_display->addToolRect(QString::fromLatin1(shapeMatchToolId),
                               QStringLiteral("shape_template_roi"),
                               roi.x(),
                               roi.y(),
                               roi.width(),
                               roi.height(),
                               255,
                               190,
                               40);
        if (m_shapeTemplateModel.bbox0.width > 0 && m_shapeTemplateModel.bbox0.height > 0) {
            m_display->addToolRect(QString::fromLatin1(shapeMatchToolId),
                                   QStringLiteral("shape_template_bbox"),
                                   m_shapeTemplateModel.bbox0.x,
                                   m_shapeTemplateModel.bbox0.y,
                                   m_shapeTemplateModel.bbox0.width,
                                   m_shapeTemplateModel.bbox0.height,
                                   80,
                                   220,
                                   120);
        }
        m_display->addToolStatusText(QString::fromLatin1(shapeMatchToolId),
                                     roi.x(),
                                     roi.y() - 24.0,
                                     result.ok ? QStringLiteral("Shape Template OK points=%1").arg(m_shapeTemplateModel.pointCount())
                                               : QString::fromStdString(result.message),
                                     result.ok);
        qInfo() << "[ShapeMatch] template overlay elapsedMs" << overlayTimer.elapsed()
                << "points" << m_shapeTemplateModel.points.size()
                << "contours" << m_shapeTemplateModel.contours.size();
    }

    setStatus(result.ok ? QStringLiteral("Shape template built: %1 points").arg(m_shapeTemplateModel.pointCount())
                        : QString::fromStdString(result.message));
    return result.ok;
}

bool IntegratedDemoController::loadShapeGroundTruth(const QString& pathOrUrl)
{
    const QString path = localFilePath(pathOrUrl);
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        setStatus(QStringLiteral("Load ground truth failed: %1").arg(file.errorString()));
        return false;
    }

    QJsonParseError parseError;
    const QJsonDocument document = QJsonDocument::fromJson(file.readAll(), &parseError);
    if (parseError.error != QJsonParseError::NoError) {
        setStatus(QStringLiteral("Load ground truth failed: JSON parse error at %1: %2")
                      .arg(parseError.offset)
                      .arg(parseError.errorString()));
        return false;
    }

    ShapeGroundTruthData groundTruth;
    QString error;
    if (!parseShapeGroundTruthDocument(document, path, &groundTruth, &error)) {
        setStatus(QStringLiteral("Load ground truth failed: %1").arg(error));
        return false;
    }

    if (!hasCurrentImage()) {
        m_shapeGroundTruth = std::move(groundTruth);
        setStatus(QStringLiteral("Ground truth loaded: %1 instances. Load the matching image before setting ROI.")
                      .arg(static_cast<int>(m_shapeGroundTruth.instances.size())));
        return true;
    }

    const QRect roi = normalizedImageRect(groundTruth.trainingRoi.x(),
                                          groundTruth.trainingRoi.y(),
                                          groundTruth.trainingRoi.width(),
                                          groundTruth.trainingRoi.height(),
                                          currentImageSize());
    if (roi.width() < 16 || roi.height() < 16) {
        setStatus(QStringLiteral("Load ground truth failed: training ROI is outside image or too small"));
        return false;
    }

    m_shapeGroundTruth = std::move(groundTruth);
    if (m_display) {
        m_display->setModelRoi(QRectF(roi));
        m_display->setModelRoiVisible(true);
        m_display->setModelRoiEditable(true);
        m_display->clearToolGraphics(QString::fromLatin1(shapeMatchToolId));
        m_display->addToolRect(QString::fromLatin1(shapeMatchToolId),
                               QStringLiteral("ground_truth_training_roi"),
                               roi.x(),
                               roi.y(),
                               roi.width(),
                               roi.height(),
                               255,
                               220,
                               40);
        int markerIndex = 0;
        for (const ShapeGroundTruthInstance& instance : m_shapeGroundTruth.instances) {
            m_display->addToolPointMarker(QString::fromLatin1(shapeMatchToolId),
                                          QStringLiteral("ground_truth_origin_%1").arg(markerIndex),
                                          instance.x,
                                          instance.y,
                                          80,
                                          180,
                                          255,
                                          8.0);
            ++markerIndex;
        }
    }

    m_shapeMatchDiagnostics = QStringLiteral("Ground Truth\nfile=%1\nimage=%2\ninstances=%3\ntrainingRoi=(%4,%5,%6,%7)\norigin=(%8,%9)")
                                  .arg(path)
                                  .arg(m_shapeGroundTruth.imagePath)
                                  .arg(static_cast<int>(m_shapeGroundTruth.instances.size()))
                                  .arg(roi.x())
                                  .arg(roi.y())
                                  .arg(roi.width())
                                  .arg(roi.height())
                                  .arg(m_shapeGroundTruth.trainingOrigin.x(), 0, 'f', 3)
                                  .arg(m_shapeGroundTruth.trainingOrigin.y(), 0, 'f', 3);
    setStatus(QStringLiteral("Ground truth loaded: %1 instances, ROI set from training.roi")
                  .arg(static_cast<int>(m_shapeGroundTruth.instances.size())));
    return true;
}

bool IntegratedDemoController::loadFindGroundTruth(const QString& pathOrUrl)
{
    const QString path = localFilePath(pathOrUrl);
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        setStatus(QStringLiteral("Load find GT failed: %1").arg(file.errorString()));
        return false;
    }

    QJsonParseError parseError;
    const QJsonDocument document = QJsonDocument::fromJson(file.readAll(), &parseError);
    if (parseError.error != QJsonParseError::NoError) {
        setStatus(QStringLiteral("Load find GT failed: JSON parse error at %1: %2")
                      .arg(parseError.offset)
                      .arg(parseError.errorString()));
        return false;
    }

    FindGroundTruthData groundTruth;
    QString error;
    if (!parseFindGroundTruthDocument(document, path, &groundTruth, &error)) {
        setStatus(QStringLiteral("Load find GT failed: %1").arg(error));
        return false;
    }

    m_findGroundTruth = std::move(groundTruth);
    const bool applied = applyFindGroundTruthToCalipers();
    showFindCircleGroundTruth();

    QStringList types;
    for (const FindGroundTruthItem& item : m_findGroundTruth.items) {
        types << QStringLiteral("%1:%2").arg(item.id, item.type);
    }
    setStatus(QStringLiteral("Find GT loaded: level=%1 items=%2%3")
                  .arg(m_findGroundTruth.gtLevel)
                  .arg(types.join(QStringLiteral(", ")))
                  .arg(applied ? QStringLiteral(", caliper ROI created") : QStringLiteral(", load image before ROI")));
    return true;
}

bool IntegratedDemoController::applyFindGroundTruthToCalipers()
{
    if (!m_display || !hasCurrentImage() || !m_findGroundTruth.valid) {
        return false;
    }

    bool applied = false;

    if (const FindGroundTruthItem* line = findGtItemByType(m_findGroundTruth, QStringLiteral("line"))) {
        const int count = std::max(2, line->numPointsFound > 0 ? line->numPointsFound : static_cast<int>(line->edgePoints.size()));
        const double searchLength = 120.0;
        const double projectionWidth = 20.0;
        if (line->length > 1.0 || std::hypot(line->x2 - line->x1, line->y2 - line->y1) > 1.0) {
            m_display->createEditableLineCalipers(QString::fromLatin1(findLineRegionToolId),
                                                  line->x1,
                                                  line->y1,
                                                  line->x2,
                                                  line->y2,
                                                  projectionWidth,
                                                  searchLength,
                                                  count);
            applied = true;
        }
    }

    const std::vector<const FindGroundTruthItem*> circles = findGtItemsByType(m_findGroundTruth, QStringLiteral("circle"));
    for (int i = 0; i < static_cast<int>(circles.size()); ++i) {
        const FindGroundTruthItem* circle = circles[static_cast<size_t>(i)];
        if (!circle) {
            continue;
        }
        const int count = std::max(3, circle->numPointsFound > 0 ? circle->numPointsFound : static_cast<int>(circle->edgePoints.size()));
        if (circle->radius > 1.0) {
            m_display->createEditableCircleCalipers(findCircleCalipersToolIdAt(i),
                                                    circle->centerX,
                                                    circle->centerY,
                                                    circle->radius,
                                                    48.0,
                                                    120.0,
                                                    count);
            applied = true;
        }
    }

    if (const FindGroundTruthItem* ellipse = findGtItemByType(m_findGroundTruth, QStringLiteral("ellipse"))) {
        const int count = std::max(5, ellipse->numPointsFound > 0 ? ellipse->numPointsFound : static_cast<int>(ellipse->edgePoints.size()));
        if (ellipse->radiusA > 1.0 && ellipse->radiusB > 1.0) {
            m_display->createEditableEllipseCalipers(QStringLiteral("FindEllipse_1"),
                                                     ellipse->centerX,
                                                     ellipse->centerY,
                                                     ellipse->radiusA,
                                                     ellipse->radiusB,
                                                     ellipse->angleDeg,
                                                     12.0,
                                                     75.0,
                                                     count);
            applied = true;
        }
    }

    return applied;
}

void IntegratedDemoController::showFindCircleGroundTruth()
{
    if (!m_display || !m_findGroundTruth.valid) {
        return;
    }
    m_display->clearToolGraphics(QString::fromLatin1(findCircleGroundTruthToolId));
    for (int i = 0; i < 64; ++i) {
        m_display->clearToolGraphics(QStringLiteral("%1_%2").arg(QString::fromLatin1(findCircleGroundTruthToolId)).arg(i + 1));
    }
    const std::vector<const FindGroundTruthItem*> circles = findGtItemsByType(m_findGroundTruth, QStringLiteral("circle"));
    for (int i = 0; i < static_cast<int>(circles.size()); ++i) {
        const FindGroundTruthItem* circle = circles[static_cast<size_t>(i)];
        if (!circle || circle->radius <= 0.0) {
            continue;
        }
        m_display->addGtCircleResult(QStringLiteral("%1_%2").arg(QString::fromLatin1(findCircleGroundTruthToolId)).arg(i + 1),
                                     circle->centerX,
                                     circle->centerY,
                                     circle->radius,
                                     circle->id.isEmpty() ? QStringLiteral("VisionPro GT %1").arg(i + 1) : circle->id);
    }
}

QVariantMap IntegratedDemoController::runCoarseShapeMatch()
{
    return runCoarseShapeMatchWithParams(QVariantMap());
}

QVariantMap IntegratedDemoController::runCoarseShapeMatchWithParams(const QVariantMap& uiParams)
{
    using namespace VisionTools::Matching::ShapeMatch;

    QVariantMap output;
    if (!hasCurrentImage()) {
        m_shapeMatchDiagnostics = QStringLiteral("Coarse shape match failed: image not ready");
        QString reportPath;
        QString reportError;
        const bool reportSaved = saveCoarseFailureReport(m_shapeMatchDiagnostics,
                                                         currentImageView(),
                                                         m_shapeTemplateRoi,
                                                         m_shapeTemplateModel.isValid(),
                                                         &reportPath,
                                                         &reportError);
        m_shapeMatchDiagnostics += reportSaved
            ? QStringLiteral("\nreport=%1").arg(reportPath)
            : QStringLiteral("\nreport save failed=%1").arg(reportError);
        setStatus(reportSaved ? QStringLiteral("Coarse shape match failed, report saved")
                              : QStringLiteral("Coarse shape match failed, report save failed"));
        output.insert(QStringLiteral("ok"), false);
        output.insert(QStringLiteral("message"), m_shapeMatchDiagnostics);
        output.insert(QStringLiteral("reportSaved"), reportSaved);
        output.insert(QStringLiteral("reportPath"), reportPath);
        return output;
    }
    if (!m_shapeTemplateModel.isValid()) {
        m_shapeMatchDiagnostics = QStringLiteral("Coarse shape match failed: build a valid shape template first");
        QString reportPath;
        QString reportError;
        const bool reportSaved = saveCoarseFailureReport(m_shapeMatchDiagnostics,
                                                         currentImageView(),
                                                         m_shapeTemplateRoi,
                                                         false,
                                                         &reportPath,
                                                         &reportError);
        m_shapeMatchDiagnostics += reportSaved
            ? QStringLiteral("\nreport=%1").arg(reportPath)
            : QStringLiteral("\nreport save failed=%1").arg(reportError);
        setStatus(reportSaved ? QStringLiteral("Coarse shape match failed, report saved")
                              : QStringLiteral("Coarse shape match failed, report save failed"));
        output.insert(QStringLiteral("ok"), false);
        output.insert(QStringLiteral("message"), m_shapeMatchDiagnostics);
        output.insert(QStringLiteral("reportSaved"), reportSaved);
        output.insert(QStringLiteral("reportPath"), reportPath);
        return output;
    }

    const cv::Mat gray0 = m_grayImage;
    if (gray0.empty()) {
        m_shapeMatchDiagnostics = QStringLiteral("Coarse shape match failed: input image must already be 8-bit grayscale");
        setStatus(m_shapeMatchDiagnostics);
        output.insert(QStringLiteral("ok"), false);
        output.insert(QStringLiteral("message"), m_shapeMatchDiagnostics);
        return output;
    }
    ShapeMatchParams params = uiShapeMatchParams(uiParams);

    PyramidShapeMatchOptions pyramidOptions;
    pyramidOptions.maxResults = intParam(uiParams, QStringLiteral("maxResults"), 32);
    pyramidOptions.maxTemplatePoints = intParam(uiParams, QStringLiteral("maxTemplatePoints"), 128);
    pyramidOptions.maxLevel3PeaksPerContour = intParam(uiParams, QStringLiteral("topK"), 4);
    pyramidOptions.minLevel3RectangleAreaRatio = doubleParam(uiParams, QStringLiteral("minAreaRatio"), 0.8);
    pyramidOptions.minScore = doubleParam(uiParams, QStringLiteral("minScore"), 0.20);
    pyramidOptions.level3AngleStepDeg = doubleParam(uiParams, QStringLiteral("level3AngleStepDeg"), 10.0);
    pyramidOptions.level2AngleStepDeg = doubleParam(uiParams, QStringLiteral("level2AngleStepDeg"), 5.0);
    pyramidOptions.level1AngleStepDeg = doubleParam(uiParams, QStringLiteral("level1AngleStepDeg"), 2.0);
    pyramidOptions.level0AngleStepDeg = doubleParam(uiParams, QStringLiteral("level0AngleStepDeg"), 1.0);
    pyramidOptions.angleStartDeg = doubleParam(uiParams, QStringLiteral("angleStartDeg"), 0.0);
    pyramidOptions.angleEndDeg = doubleParam(uiParams, QStringLiteral("angleEndDeg"), 360.0);
    pyramidOptions.normalize();

    QElapsedTimer pyramidTimer;
    pyramidTimer.start();
    const PyramidShapeMatchResult pyramidResult =
        PyramidShapeMatcher(params).match(m_shapeTemplateModel, gray0, pyramidOptions);
    const qint64 pyramidElapsedMs = pyramidTimer.elapsed();

    QStringList pyramidLines;
    pyramidLines << QStringLiteral("PyramidShapeMatcher V1");
    pyramidLines << QStringLiteral("ok=%1").arg(pyramidResult.ok ? QStringLiteral("true") : QStringLiteral("false"));
    pyramidLines << QStringLiteral("message=%1").arg(QString::fromStdString(pyramidResult.message));
    pyramidLines << QStringLiteral("pyramidLevels=4 orientationBins=%1").arg(pyramidOptions.orientationBinCount);
    pyramidLines << QStringLiteral("level3 contours=%1 acceptedRects=%2 peaks=%3")
                    .arg(pyramidResult.profile.level3ContourCount)
                    .arg(pyramidResult.profile.level3AcceptedRectCount)
                    .arg(pyramidResult.profile.level3PeakCount);
    pyramidLines << QStringLiteral("finalPoses=%1 elapsedMs=%2 moduleElapsedMs=%3")
                    .arg(pyramidResult.profile.finalPoseCount)
                    .arg(pyramidElapsedMs)
                    .arg(pyramidResult.profile.elapsedMs, 0, 'f', 2);
    pyramidLines << QStringLiteral("uniqueCenters=%1 beforeNms=%2 suppressed=%3 effectiveTemplatePoints=%4")
                    .arg(pyramidResult.profile.uniqueCenterCount)
                    .arg(pyramidResult.profile.finalPoseCountBeforeNms)
                    .arg(pyramidResult.profile.finalNmsSuppressedCount)
                    .arg(pyramidResult.profile.effectiveTemplatePointCount);
    pyramidLines << QStringLiteral("angleSteps=[%1,%2,%3,%4] angleRange=[%5,%6] minAreaRatio=%7 minScore=%8 topK=%9")
                    .arg(pyramidOptions.level3AngleStepDeg, 0, 'f', 1)
                    .arg(pyramidOptions.level2AngleStepDeg, 0, 'f', 1)
                    .arg(pyramidOptions.level1AngleStepDeg, 0, 'f', 1)
                    .arg(pyramidOptions.level0AngleStepDeg, 0, 'f', 1)
                    .arg(pyramidOptions.angleStartDeg, 0, 'f', 1)
                    .arg(pyramidOptions.angleEndDeg, 0, 'f', 1)
                    .arg(pyramidOptions.minLevel3RectangleAreaRatio, 0, 'f', 2)
                    .arg(pyramidOptions.minScore, 0, 'f', 2)
                    .arg(pyramidOptions.maxLevel3PeaksPerContour);
    pyramidLines << QStringLiteral("phase5To8=skipped lm=skipped");
    m_shapeMatchDiagnostics = pyramidLines.join(QLatin1Char('\n'));

    if (m_display) {
        m_display->clearToolGraphics(QString::fromLatin1(shapeMatchToolId));
        int poseIndex = 0;
        for (const PyramidShapeMatchPose& pose : pyramidResult.poses) {
            const std::vector<cv::Point2f> corners = rectangle2Corners(pose.rectangle0);
            for (int edgeIndex = 0; edgeIndex < static_cast<int>(corners.size()); ++edgeIndex) {
                const cv::Point2f& a = corners[static_cast<size_t>(edgeIndex)];
                const cv::Point2f& b = corners[static_cast<size_t>((edgeIndex + 1) % corners.size())];
                m_display->addToolLine(QString::fromLatin1(shapeMatchToolId),
                                       QStringLiteral("pyramid_match_%1_edge_%2").arg(poseIndex).arg(edgeIndex),
                                       a.x,
                                       a.y,
                                       b.x,
                                       b.y,
                                       40,
                                       255,
                                       120);
            }
            m_display->addToolPointMarker(QString::fromLatin1(shapeMatchToolId),
                                          QStringLiteral("pyramid_match_%1_center").arg(poseIndex),
                                          pose.pose0.x,
                                          pose.pose0.y,
                                          255,
                                          40,
                                          40,
                                          12.0);
            m_display->addToolStatusText(QString::fromLatin1(shapeMatchToolId),
                                         pose.pose0.x + 8.0,
                                         pose.pose0.y - 8.0,
                                         QStringLiteral("S=%1 A=%2")
                                             .arg(pose.score, 0, 'f', 2)
                                             .arg(pose.pose0.angleDeg, 0, 'f', 1),
                                         true);
            ++poseIndex;
        }
        m_display->addToolStatusText(QString::fromLatin1(shapeMatchToolId),
                                     12.0,
                                     24.0,
                                     m_shapeMatchDiagnostics,
                                     pyramidResult.ok);
    }

    QJsonObject pyramidReport;
    pyramidReport.insert(QStringLiteral("type"), QStringLiteral("ShapeMatchUiCoarseRunReport"));
    pyramidReport.insert(QStringLiteral("version"), 2);
    pyramidReport.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    pyramidReport.insert(QStringLiteral("ok"), pyramidResult.ok);
    pyramidReport.insert(QStringLiteral("algorithm"), QStringLiteral("PyramidShapeMatcherV1"));
    pyramidReport.insert(QStringLiteral("message"), QString::fromStdString(pyramidResult.message));
    pyramidReport.insert(QStringLiteral("imageWidth"), currentImageWidth());
    pyramidReport.insert(QStringLiteral("imageHeight"), currentImageHeight());
    pyramidReport.insert(QStringLiteral("templateRoi0"), rectToJson(m_shapeTemplateRoi));
    pyramidReport.insert(QStringLiteral("templatePointCount"), m_shapeTemplateModel.pointCount());
    pyramidReport.insert(QStringLiteral("templateBBox0"), cvRectToJson(m_shapeTemplateModel.bbox0));
    pyramidReport.insert(QStringLiteral("templateRectangle2Area"), rectangle2Area(m_shapeTemplateModel.rectangle2));

    QJsonObject reportParams;
    reportParams.insert(QStringLiteral("pyramidLevels"), 4);
    reportParams.insert(QStringLiteral("orientationBinCount"), pyramidOptions.orientationBinCount);
    reportParams.insert(QStringLiteral("maxTemplatePoints"), pyramidOptions.maxTemplatePoints);
    reportParams.insert(QStringLiteral("maxLevel3Contours"), pyramidOptions.maxLevel3Contours);
    reportParams.insert(QStringLiteral("maxLevel3PeaksPerContour"), pyramidOptions.maxLevel3PeaksPerContour);
    reportParams.insert(QStringLiteral("maxTrackedPeaksPerLevel"), pyramidOptions.maxTrackedPeaksPerLevel);
    reportParams.insert(QStringLiteral("maxResults"), pyramidOptions.maxResults);
    reportParams.insert(QStringLiteral("adaptiveTemplatePointMin"), pyramidOptions.adaptiveTemplatePointMin);
    reportParams.insert(QStringLiteral("adaptiveTemplatePointMid"), pyramidOptions.adaptiveTemplatePointMid);
    reportParams.insert(QStringLiteral("minLevel3RectangleAreaRatio"), pyramidOptions.minLevel3RectangleAreaRatio);
    reportParams.insert(QStringLiteral("level3FastRejectAreaRatio"), pyramidOptions.level3FastRejectAreaRatio);
    reportParams.insert(QStringLiteral("level3AngleStepDeg"), pyramidOptions.level3AngleStepDeg);
    reportParams.insert(QStringLiteral("level2AngleStepDeg"), pyramidOptions.level2AngleStepDeg);
    reportParams.insert(QStringLiteral("level1AngleStepDeg"), pyramidOptions.level1AngleStepDeg);
    reportParams.insert(QStringLiteral("level0AngleStepDeg"), pyramidOptions.level0AngleStepDeg);
    reportParams.insert(QStringLiteral("angleStartDeg"), pyramidOptions.angleStartDeg);
    reportParams.insert(QStringLiteral("angleEndDeg"), pyramidOptions.angleEndDeg);
    reportParams.insert(QStringLiteral("minScore"), pyramidOptions.minScore);
    reportParams.insert(QStringLiteral("level3PositionStep"), pyramidOptions.level3PositionStep);
    reportParams.insert(QStringLiteral("refineRadius"), pyramidOptions.refineRadius);
    reportParams.insert(QStringLiteral("responseSpreadRadius"), pyramidOptions.responseSpreadRadius);
    reportParams.insert(QStringLiteral("nmsCenterRatio"), pyramidOptions.nmsCenterRatio);
    reportParams.insert(QStringLiteral("nmsAngleDeg"), pyramidOptions.nmsAngleDeg);
    reportParams.insert(QStringLiteral("finalNmsIgnoreAngle"), pyramidOptions.finalNmsIgnoreAngle);
    reportParams.insert(QStringLiteral("mergeOppositeAngles"), pyramidOptions.mergeOppositeAngles);
    reportParams.insert(QStringLiteral("cannyLow"), params.contourCoarse.cannyLow);
    reportParams.insert(QStringLiteral("cannyHigh"), params.contourCoarse.cannyHigh);
    reportParams.insert(QStringLiteral("gaussianSigma"), params.contourCoarse.gaussianSigma);
    pyramidReport.insert(QStringLiteral("effectiveParams"), reportParams);

    QJsonObject reportProfile;
    reportProfile.insert(QStringLiteral("pyramidLevelCount"), pyramidResult.profile.pyramidLevelCount);
    reportProfile.insert(QStringLiteral("level3ContourCount"), pyramidResult.profile.level3ContourCount);
    reportProfile.insert(QStringLiteral("level3SmallContourRejectCount"), pyramidResult.profile.level3SmallContourRejectCount);
    reportProfile.insert(QStringLiteral("level3FastRejectCount"), pyramidResult.profile.level3FastRejectCount);
    reportProfile.insert(QStringLiteral("level3AreaRejectCount"), pyramidResult.profile.level3AreaRejectCount);
    reportProfile.insert(QStringLiteral("level3AcceptedRectCount"), pyramidResult.profile.level3AcceptedRectCount);
    reportProfile.insert(QStringLiteral("level3PeakCount"), pyramidResult.profile.level3PeakCount);
    reportProfile.insert(QStringLiteral("level3PeakCountAfterLimit"), pyramidResult.profile.level3PeakCountAfterLimit);
    reportProfile.insert(QStringLiteral("level2PeakCount"), pyramidResult.profile.level2PeakCount);
    reportProfile.insert(QStringLiteral("level1PeakCount"), pyramidResult.profile.level1PeakCount);
    reportProfile.insert(QStringLiteral("level0PeakCount"), pyramidResult.profile.level0PeakCount);
    reportProfile.insert(QStringLiteral("finalPoseCount"), pyramidResult.profile.finalPoseCount);
    reportProfile.insert(QStringLiteral("finalPoseCountBeforeNms"), pyramidResult.profile.finalPoseCountBeforeNms);
    reportProfile.insert(QStringLiteral("finalNmsSuppressedCount"), pyramidResult.profile.finalNmsSuppressedCount);
    reportProfile.insert(QStringLiteral("uniqueCenterCount"), pyramidResult.profile.uniqueCenterCount);
    reportProfile.insert(QStringLiteral("effectiveTemplatePointCount"), pyramidResult.profile.effectiveTemplatePointCount);
    reportProfile.insert(QStringLiteral("elapsedMs"), pyramidResult.profile.elapsedMs);
    reportProfile.insert(QStringLiteral("controllerElapsedMs"), static_cast<double>(pyramidElapsedMs));
    QJsonObject stageTimings;
    stageTimings.insert(QStringLiteral("pyramidBuildMs"), pyramidResult.profile.pyramidBuildMs);
    stageTimings.insert(QStringLiteral("levelDataMs"), pyramidResult.profile.levelDataMs);
    stageTimings.insert(QStringLiteral("templateSelectMs"), pyramidResult.profile.templateSelectMs);
    stageTimings.insert(QStringLiteral("templateCacheMs"), pyramidResult.profile.templateCacheMs);
    stageTimings.insert(QStringLiteral("level3ContourMs"), pyramidResult.profile.level3ContourMs);
    stageTimings.insert(QStringLiteral("level3SearchMs"), pyramidResult.profile.level3SearchMs);
    stageTimings.insert(QStringLiteral("refineLevel2Ms"), pyramidResult.profile.refineLevel2Ms);
    stageTimings.insert(QStringLiteral("refineLevel1Ms"), pyramidResult.profile.refineLevel1Ms);
    stageTimings.insert(QStringLiteral("refineLevel0Ms"), pyramidResult.profile.refineLevel0Ms);
    stageTimings.insert(QStringLiteral("finalNmsMs"), pyramidResult.profile.finalNmsMs);
    reportProfile.insert(QStringLiteral("stageTimings"), stageTimings);
    pyramidReport.insert(QStringLiteral("profile"), reportProfile);

    QJsonArray level3AcceptedContours;
    for (const PyramidLevel3AcceptedContourDebug& item : pyramidResult.level3AcceptedContours) {
        QJsonObject object;
        object.insert(QStringLiteral("acceptedIndex"), item.acceptedIndex);
        object.insert(QStringLiteral("contourId"), item.contourId);
        object.insert(QStringLiteral("rectL3"), item.rectL3.toJson());
        object.insert(QStringLiteral("searchRoiL3"), cvRectToJson(item.searchRoiL3));
        object.insert(QStringLiteral("centerRoiL3"), cvRectToJson(item.centerRoiL3));
        object.insert(QStringLiteral("sizeSimilarToTemplate"), item.sizeSimilarToTemplate);
        object.insert(QStringLiteral("searchMode"), QString::fromStdString(item.searchMode));
        object.insert(QStringLiteral("centerAngleDeg"), item.centerAngleDeg);
        object.insert(QStringLiteral("halfAngleRangeDeg"), item.halfAngleRangeDeg);
        object.insert(QStringLiteral("minScore"), item.minScore);
        object.insert(QStringLiteral("evaluatedPoseCount"), item.evaluatedPoseCount);
        object.insert(QStringLiteral("bestScore"), item.bestScore);
        object.insert(QStringLiteral("bestCenterL3"), pointToJson(QPointF(item.bestCenterL3.x, item.bestCenterL3.y)));
        object.insert(QStringLiteral("bestAngleDeg"), item.bestAngleDeg);
        object.insert(QStringLiteral("fullAngleAtCenterBestScore"), item.fullAngleAtCenterBestScore);
        object.insert(QStringLiteral("fullAngleAtCenterBestAngleDeg"), item.fullAngleAtCenterBestAngleDeg);
        object.insert(QStringLiteral("level3PeakCountBeforeLimit"), item.level3PeakCountBeforeLimit);
        object.insert(QStringLiteral("level3PeakCountAfterLimit"), item.level3PeakCountAfterLimit);
        object.insert(QStringLiteral("level2PeakCount"), item.level2PeakCount);
        object.insert(QStringLiteral("level1PeakCount"), item.level1PeakCount);
        object.insert(QStringLiteral("finalPoseCountBeforeNms"), item.finalPoseCountBeforeNms);
        object.insert(QStringLiteral("finalPoseCountAfterNms"), item.finalPoseCountAfterNms);
        object.insert(QStringLiteral("finalNmsSuppressedCount"), item.finalNmsSuppressedCount);
        object.insert(QStringLiteral("dropStage"), QString::fromStdString(item.dropStage));
        object.insert(QStringLiteral("dropReason"), QString::fromStdString(item.dropReason));
        level3AcceptedContours.append(object);
    }
    pyramidReport.insert(QStringLiteral("level3AcceptedContours"), level3AcceptedContours);

    QJsonArray reportPoses;
    int reportPoseIndex = 0;
    for (const PyramidShapeMatchPose& pose : pyramidResult.poses) {
        QJsonObject poseObject;
        poseObject.insert(QStringLiteral("rank"), reportPoseIndex + 1);
        poseObject.insert(QStringLiteral("x"), pose.pose0.x);
        poseObject.insert(QStringLiteral("y"), pose.pose0.y);
        poseObject.insert(QStringLiteral("angleDeg"), pose.pose0.angleDeg);
        poseObject.insert(QStringLiteral("score"), pose.score);
        poseObject.insert(QStringLiteral("sourceContourId"), pose.sourceContourId);
        poseObject.insert(QStringLiteral("roi0"), cvRectToJson(pose.roi0));
        poseObject.insert(QStringLiteral("rectangle2Area0"), rectangle2Area(pose.rectangle0));
        QJsonArray cornersArray;
        for (const cv::Point2f& corner : rectangle2Corners(pose.rectangle0)) {
            cornersArray.append(pointToJson(QPointF(corner.x, corner.y)));
        }
        poseObject.insert(QStringLiteral("rectangleCorners0"), cornersArray);
        reportPoses.append(poseObject);
        ++reportPoseIndex;
    }
    pyramidReport.insert(QStringLiteral("poses"), reportPoses);

    const PyramidLevel3DebugImages level3DebugImages =
        makePyramidLevel3DebugImages(gray0, params, m_shapeTemplateModel, pyramidOptions);
    const QDir reportDir(shapeMatchReportDir());
    const QString level3GrayPath = reportDir.filePath(QStringLiteral("latest_v1_level3_gray.bmp"));
    const QString level3EdgePath = reportDir.filePath(QStringLiteral("latest_v1_level3_edge_binary.bmp"));
    const QString level3EdgeSearchRoiPath = reportDir.filePath(QStringLiteral("latest_v1_level3_edge_search_roi2.bmp"));
    QString level3GrayError;
    QString level3EdgeError;
    QString level3EdgeSearchRoiError;
    const bool level3GraySaved = saveMatBmp(level3GrayPath, level3DebugImages.gray3, &level3GrayError);
    const bool level3EdgeSaved = saveMatBmp(level3EdgePath, level3DebugImages.edgeBinary3, &level3EdgeError);
    const bool level3EdgeSearchRoiSaved =
        saveMatBmp(level3EdgeSearchRoiPath, level3DebugImages.edgeSearchRoi3, &level3EdgeSearchRoiError);
    QJsonObject debugImages;
    debugImages.insert(QStringLiteral("level3GrayBmpSaved"), level3GraySaved);
    debugImages.insert(QStringLiteral("level3EdgeBinaryBmpSaved"), level3EdgeSaved);
    debugImages.insert(QStringLiteral("level3EdgeSearchRoiBmpSaved"), level3EdgeSearchRoiSaved);
    debugImages.insert(QStringLiteral("level3GrayBmpPath"), level3GrayPath);
    debugImages.insert(QStringLiteral("level3EdgeBinaryBmpPath"), level3EdgePath);
    debugImages.insert(QStringLiteral("level3EdgeSearchRoiBmpPath"), level3EdgeSearchRoiPath);
    debugImages.insert(QStringLiteral("level3GrayWidth"), level3DebugImages.gray3.cols);
    debugImages.insert(QStringLiteral("level3GrayHeight"), level3DebugImages.gray3.rows);
    debugImages.insert(QStringLiteral("level3EdgeNonZero"), level3DebugImages.edgeBinary3.empty() ? 0 : cv::countNonZero(level3DebugImages.edgeBinary3));
    debugImages.insert(QStringLiteral("level3SearchRoiCount"), level3DebugImages.searchRoiCount);
    if (!level3GraySaved) {
        debugImages.insert(QStringLiteral("level3GrayBmpError"), level3GrayError);
    }
    if (!level3EdgeSaved) {
        debugImages.insert(QStringLiteral("level3EdgeBinaryBmpError"), level3EdgeError);
    }
    if (!level3EdgeSearchRoiSaved) {
        debugImages.insert(QStringLiteral("level3EdgeSearchRoiBmpError"), level3EdgeSearchRoiError);
    }
    pyramidReport.insert(QStringLiteral("debugImages"), debugImages);

    QString pyramidReportError;
    const QString pyramidReportPath = defaultShapeMatchReportPath();
    const bool pyramidReportSaved = saveJsonObject(pyramidReportPath, pyramidReport, &pyramidReportError);

    output.insert(QStringLiteral("ok"), pyramidResult.ok);
    output.insert(QStringLiteral("message"), m_shapeMatchDiagnostics);
    output.insert(QStringLiteral("algorithm"), QStringLiteral("PyramidShapeMatcherV1"));
    output.insert(QStringLiteral("poses"), pyramidResult.profile.finalPoseCount);
    output.insert(QStringLiteral("level3Contours"), pyramidResult.profile.level3ContourCount);
    output.insert(QStringLiteral("level3AcceptedRects"), pyramidResult.profile.level3AcceptedRectCount);
    output.insert(QStringLiteral("level3Peaks"), pyramidResult.profile.level3PeakCount);
    output.insert(QStringLiteral("elapsedMs"), static_cast<double>(pyramidElapsedMs));
    output.insert(QStringLiteral("reportSaved"), pyramidReportSaved);
    output.insert(QStringLiteral("reportPath"), pyramidReportPath);
    output.insert(QStringLiteral("level3GrayBmpSaved"), level3GraySaved);
    output.insert(QStringLiteral("level3GrayBmpPath"), level3GrayPath);
    output.insert(QStringLiteral("level3EdgeBinaryBmpSaved"), level3EdgeSaved);
    output.insert(QStringLiteral("level3EdgeBinaryBmpPath"), level3EdgePath);
    output.insert(QStringLiteral("level3EdgeSearchRoiBmpSaved"), level3EdgeSearchRoiSaved);
    output.insert(QStringLiteral("level3EdgeSearchRoiBmpPath"), level3EdgeSearchRoiPath);
    if (!pyramidReportSaved) {
        output.insert(QStringLiteral("reportError"), pyramidReportError);
    }
    if (!pyramidResult.poses.empty()) {
        const PyramidShapeMatchPose& best = pyramidResult.poses.front();
        output.insert(QStringLiteral("bestX"), best.pose0.x);
        output.insert(QStringLiteral("bestY"), best.pose0.y);
        output.insert(QStringLiteral("bestAngleDeg"), best.pose0.angleDeg);
        output.insert(QStringLiteral("bestScore"), best.score);
    }
    setStatus(pyramidResult.ok ? QStringLiteral("Pyramid shape match V1 OK: %1 poses")
                                     .arg(pyramidResult.profile.finalPoseCount)
                               : QStringLiteral("Pyramid shape match V1 failed: %1")
                                     .arg(QString::fromStdString(pyramidResult.message)));
    return output;

    FullResContourVoteOptions voteOptions;
    voteOptions.enableDebug = true;
    voteOptions.cannyLow = params.contourCoarse.cannyLow;
    voteOptions.cannyHigh = params.contourCoarse.cannyHigh;
    voteOptions.gaussianSigma = params.contourCoarse.gaussianSigma;
    voteOptions.minAreaRatio = 0.80;
    voteOptions.enableSideLengthFilter = true;
    voteOptions.enableDirectionalDistanceScoring = true;
    voteOptions.enableMirrorRejection = false;

    QElapsedTimer fullResCoarseTimer;
    fullResCoarseTimer.start();
    const FullResContourVoteResult voteResult =
        FullResContourRTableVoter(params).match(m_shapeTemplateModel, gray0, voteOptions);
    const qint64 fullResCoarseElapsedMs = fullResCoarseTimer.elapsed();

    QStringList fullResLines;
    fullResLines << QStringLiteral("DirectDirectionDistanceField Level2 -> Level0 pose");
    fullResLines << QStringLiteral("ok=%1").arg(voteResult.ok ? QStringLiteral("true") : QStringLiteral("false"));
    fullResLines << QStringLiteral("message=%1").arg(QString::fromStdString(voteResult.message));
    fullResLines << QStringLiteral("contourRectangles=%1 poses=%2 rejectedPoses=%3")
                 .arg(static_cast<int>(voteResult.contourRectangles.size()))
                 .arg(static_cast<int>(voteResult.poses.size()))
                 .arg(static_cast<int>(voteResult.rejectedPoses.size()));
    fullResLines << QStringLiteral("elapsedMs=%1 moduleElapsedMs=%2")
                 .arg(fullResCoarseElapsedMs)
                 .arg(voteResult.elapsedMs, 0, 'f', 2);
    fullResLines << QStringLiteral("timings preprocess=%1 contour=%2 sampling=%3 voting=%4 support=%5 distance=%6 mirror=%7 nms=%8")
                     .arg(voteResult.profile.preprocessMs, 0, 'f', 2)
                     .arg(voteResult.profile.findContoursAndRectFilterMs, 0, 'f', 2)
                     .arg(voteResult.profile.samplingMs, 0, 'f', 2)
                     .arg(voteResult.profile.votingMs, 0, 'f', 2)
                     .arg(voteResult.profile.supportRefinementMs, 0, 'f', 2)
                     .arg(voteResult.profile.distanceScoringMs, 0, 'f', 2)
                     .arg(voteResult.profile.mirrorRejectionMs, 0, 'f', 2)
                     .arg(voteResult.profile.nmsMs, 0, 'f', 2);
    fullResLines << QStringLiteral("counts rawContours=%1 acceptedContours=%2 sampledPoints=%3 templateFeatures=%4 hypotheses=%5 scored=%6")
                     .arg(voteResult.profile.rawContourCount)
                     .arg(voteResult.profile.acceptedContourCount)
                     .arg(voteResult.profile.sampledPointCount)
                     .arg(voteResult.profile.templateFeatureCount)
                     .arg(voteResult.profile.rawHypothesisCount)
                     .arg(voteResult.profile.distanceScoredHypothesisCount);
    fullResLines << QStringLiteral("canny=[%1,%2] sigma=%3")
                 .arg(voteOptions.cannyLow, 0, 'f', 1)
                 .arg(voteOptions.cannyHigh, 0, 'f', 1)
                 .arg(voteOptions.gaussianSigma, 0, 'f', 2);
    fullResLines << QStringLiteral("processingLevel=2 poseCoordinateLevel=0");
    fullResLines << QStringLiteral("phase5To8=skipped");
    const QJsonObject groundTruthTrace =
        buildGroundTruthTraceReport(m_shapeGroundTruth, m_shapeTemplateModel, voteResult);
    if (m_shapeGroundTruth.valid) {
        const QJsonObject traceSummary = groundTruthTrace.value(QStringLiteral("summary")).toObject();
        fullResLines << QStringLiteral("gt instances=%1 accepted=%2 distanceRejected=%3 top50Truncated=%4 supportFailed=%5 accumulatorOnly=%6 contourOnly=%7 missedBeforeContour=%8")
                         .arg(traceSummary.value(QStringLiteral("instanceCount")).toInt())
                         .arg(traceSummary.value(QStringLiteral("acceptedNearCount")).toInt())
                         .arg(traceSummary.value(QStringLiteral("distanceRejectedNearCount")).toInt())
                         .arg(traceSummary.value(QStringLiteral("supportPassedTruncatedNearCount")).toInt())
                         .arg(traceSummary.value(QStringLiteral("supportFailedNearCount")).toInt())
                         .arg(traceSummary.value(QStringLiteral("accumulatorOnlyNearCount")).toInt())
                         .arg(traceSummary.value(QStringLiteral("contourOnlyCount")).toInt())
                         .arg(traceSummary.value(QStringLiteral("missedBeforeContourCount")).toInt());
    } else {
        fullResLines << QStringLiteral("gt=not loaded");
    }
    m_shapeMatchDiagnostics = fullResLines.join(QLatin1Char('\n'));

    if (m_display) {
        m_display->clearToolGraphics(QString::fromLatin1(shapeMatchToolId));
        int rectangleIndex = 0;
        for (const ContourRectangle& rectangle : voteResult.contourRectangles) {
            const std::vector<cv::Point2f> corners = rectangle2Corners(rectangle.rect2);
            if (corners.size() == 4) {
                for (int edgeIndex = 0; edgeIndex < 4; ++edgeIndex) {
                    const cv::Point2f& a = corners[static_cast<size_t>(edgeIndex)];
                    const cv::Point2f& b = corners[static_cast<size_t>((edgeIndex + 1) % 4)];
                    m_display->addToolLine(QString::fromLatin1(shapeMatchToolId),
                                           QStringLiteral("fullres_rectangle_%1_edge_%2").arg(rectangleIndex).arg(edgeIndex),
                                           a.x,
                                           a.y,
                                           b.x,
                                           b.y,
                                           40,
                                           220,
                                           120);
                }
            }
            ++rectangleIndex;
        }
        int poseIndex = 0;
        for (const FullResContourVotePose& pose : voteResult.poses) {
            const double angleRad = pose.pose0.angleDeg * CV_PI / 180.0;
            const double axisLen = std::max(12.0, rectangle2ShortSide(m_shapeTemplateModel.rectangle2) * 0.5);
            const double x2 = pose.pose0.x + std::cos(angleRad) * axisLen;
            const double y2 = pose.pose0.y - std::sin(angleRad) * axisLen;
            m_display->addToolPointMarker(QString::fromLatin1(shapeMatchToolId),
                                          QStringLiteral("fullres_pose_%1_center").arg(poseIndex),
                                          pose.pose0.x,
                                          pose.pose0.y,
                                          255,
                                          40,
                                          40,
                                          14.0);
            m_display->addToolLine(QString::fromLatin1(shapeMatchToolId),
                                   QStringLiteral("fullres_pose_%1_axis").arg(poseIndex),
                                   pose.pose0.x,
                                   pose.pose0.y,
                                   x2,
                                   y2,
                                   255,
                                   40,
                                   40);
            m_display->addToolStatusText(QString::fromLatin1(shapeMatchToolId),
                                         pose.pose0.x + 8.0,
                                         pose.pose0.y - 8.0,
                                         QStringLiteral("S=%1 A=%2")
                                             .arg(pose.finalScore, 0, 'f', 2)
                                             .arg(pose.pose0.angleDeg, 0, 'f', 1),
                                         true);
            ++poseIndex;
        }
        m_display->addToolStatusText(QString::fromLatin1(shapeMatchToolId),
                                     12.0,
                                     24.0,
                                     m_shapeMatchDiagnostics,
                                     voteResult.ok);
    }

    setStatus(voteResult.ok ? QStringLiteral("Full-res direction distance search OK")
                            : QStringLiteral("Full-res direction distance search failed"));
    output.insert(QStringLiteral("ok"), voteResult.ok);
    output.insert(QStringLiteral("message"), m_shapeMatchDiagnostics);
    output.insert(QStringLiteral("algorithm"), QStringLiteral("DirectDirectionDistanceField"));
    output.insert(QStringLiteral("contourRectangles"), static_cast<int>(voteResult.contourRectangles.size()));
    output.insert(QStringLiteral("poses"), static_cast<int>(voteResult.poses.size()));
    output.insert(QStringLiteral("rejectedPoses"), static_cast<int>(voteResult.rejectedPoses.size()));
    output.insert(QStringLiteral("elapsedMs"), static_cast<double>(fullResCoarseElapsedMs));
    QJsonObject fullResTimings;
    fullResTimings.insert(QStringLiteral("preprocessMs"), voteResult.profile.preprocessMs);
    fullResTimings.insert(QStringLiteral("templateModelMs"), voteResult.profile.templateModelMs);
    fullResTimings.insert(QStringLiteral("findContoursAndRectFilterMs"), voteResult.profile.findContoursAndRectFilterMs);
    fullResTimings.insert(QStringLiteral("samplingMs"), voteResult.profile.samplingMs);
    fullResTimings.insert(QStringLiteral("votingMs"), voteResult.profile.votingMs);
    fullResTimings.insert(QStringLiteral("supportRefinementMs"), voteResult.profile.supportRefinementMs);
    fullResTimings.insert(QStringLiteral("distanceScoringMs"), voteResult.profile.distanceScoringMs);
    fullResTimings.insert(QStringLiteral("mirrorRejectionMs"), voteResult.profile.mirrorRejectionMs);
    fullResTimings.insert(QStringLiteral("nmsMs"), voteResult.profile.nmsMs);
    fullResTimings.insert(QStringLiteral("elapsedMs"), voteResult.profile.elapsedMs);
    output.insert(QStringLiteral("timingsJson"), QString::fromUtf8(QJsonDocument(fullResTimings).toJson(QJsonDocument::Compact)));
    QJsonObject fullResCounts;
    fullResCounts.insert(QStringLiteral("rawContourCount"), voteResult.profile.rawContourCount);
    fullResCounts.insert(QStringLiteral("acceptedContourCount"), voteResult.profile.acceptedContourCount);
    fullResCounts.insert(QStringLiteral("sampledPointCount"), voteResult.profile.sampledPointCount);
    fullResCounts.insert(QStringLiteral("templateFeatureCount"), voteResult.profile.templateFeatureCount);
    fullResCounts.insert(QStringLiteral("rawHypothesisCount"), voteResult.profile.rawHypothesisCount);
    fullResCounts.insert(QStringLiteral("distanceScoredHypothesisCount"), voteResult.profile.distanceScoredHypothesisCount);
    fullResCounts.insert(QStringLiteral("acceptedPoseCount"), voteResult.profile.acceptedPoseCount);
    fullResCounts.insert(QStringLiteral("rejectedPoseCount"), voteResult.profile.rejectedPoseCount);
    fullResCounts.insert(QStringLiteral("accumulatorPeakPoseCount"), static_cast<int>(voteResult.debug.accumulatorPeakPoses.size()));
    fullResCounts.insert(QStringLiteral("supportPassedHypothesisCount"), static_cast<int>(voteResult.debug.supportPassedHypotheses.size()));
    fullResCounts.insert(QStringLiteral("distanceScoredDebugPoseCount"), static_cast<int>(voteResult.debug.distanceScoredHypotheses.size()));
    output.insert(QStringLiteral("countsJson"), QString::fromUtf8(QJsonDocument(fullResCounts).toJson(QJsonDocument::Compact)));

    QJsonObject fullResReport;
    fullResReport.insert(QStringLiteral("type"), QStringLiteral("ShapeMatchUiCoarseRunReport"));
    fullResReport.insert(QStringLiteral("version"), 1);
    fullResReport.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    fullResReport.insert(QStringLiteral("ok"), voteResult.ok);
    fullResReport.insert(QStringLiteral("algorithm"), QStringLiteral("DirectDirectionDistanceField"));
    fullResReport.insert(QStringLiteral("message"), m_shapeMatchDiagnostics);
    fullResReport.insert(QStringLiteral("imageWidth"), currentImageWidth());
    fullResReport.insert(QStringLiteral("imageHeight"), currentImageHeight());
    fullResReport.insert(QStringLiteral("templateRoi0"), rectToJson(m_shapeTemplateRoi));
    fullResReport.insert(QStringLiteral("templatePointCount"), m_shapeTemplateModel.pointCount());
    fullResReport.insert(QStringLiteral("templateBBox0"), cvRectToJson(m_shapeTemplateModel.bbox0));
    fullResReport.insert(QStringLiteral("timings"), fullResTimings);
    fullResReport.insert(QStringLiteral("counts"), fullResCounts);
    QJsonObject fullResParams;
    fullResParams.insert(QStringLiteral("processingLevel"), 2);
    fullResParams.insert(QStringLiteral("poseCoordinateLevel"), 0);
    fullResParams.insert(QStringLiteral("cannyLow"), voteOptions.cannyLow);
    fullResParams.insert(QStringLiteral("cannyHigh"), voteOptions.cannyHigh);
    fullResParams.insert(QStringLiteral("gaussianSigma"), voteOptions.gaussianSigma);
    fullResParams.insert(QStringLiteral("minAreaRatio"), voteOptions.minAreaRatio);
    fullResParams.insert(QStringLiteral("maxContoursAfterRectFilter"), voteOptions.maxContoursAfterRectFilter);
    fullResParams.insert(QStringLiteral("maxSampledPointsPerContour"), voteOptions.maxSampledPointsPerContour);
    fullResParams.insert(QStringLiteral("maxTemplateFeatures"), voteOptions.maxTemplateFeatures);
    fullResParams.insert(QStringLiteral("maxHypothesesForDistanceScoring"), voteOptions.maxHypothesesForDistanceScoring);
    fullResParams.insert(QStringLiteral("angleBinSizeDeg"), voteOptions.angleBinSizeDeg);
    fullResParams.insert(QStringLiteral("restrictVoteAnglesByContourRect"), voteOptions.restrictVoteAnglesByContourRect);
    fullResParams.insert(QStringLiteral("voteAngleAreaRatioMin"), voteOptions.voteAngleAreaRatioMin);
    fullResParams.insert(QStringLiteral("voteAngleAreaRatioMax"), voteOptions.voteAngleAreaRatioMax);
    fullResParams.insert(QStringLiteral("voteAngleSearchWindowDeg"), voteOptions.voteAngleSearchWindowDeg);
    fullResParams.insert(QStringLiteral("includePerpendicularVoteAngles"), voteOptions.includePerpendicularVoteAngles);
    fullResParams.insert(QStringLiteral("directDistanceSearchStepPx"), voteOptions.directDistanceSearchStepPx);
    fullResParams.insert(QStringLiteral("directDistanceTopKPerContour"), voteOptions.directDistanceTopKPerContour);
    fullResParams.insert(QStringLiteral("minDirectDistanceSearchScore"), voteOptions.minDirectDistanceSearchScore);
    fullResParams.insert(QStringLiteral("minDirectionDistanceScore"), voteOptions.minDirectionDistanceScore);
    fullResParams.insert(QStringLiteral("directDistanceSearchWindowLongSideFactor"), voteOptions.directDistanceSearchWindowLongSideFactor);
    fullResParams.insert(QStringLiteral("directDistanceSearchWindowMinRadiusPx"), voteOptions.directDistanceSearchWindowMinRadiusPx);
    fullResParams.insert(QStringLiteral("directDistanceSearchWindowPaddingPx"), voteOptions.directDistanceSearchWindowPaddingPx);
    fullResParams.insert(QStringLiteral("directDistanceSupportScoreWeight"), voteOptions.directDistanceSupportScoreWeight);
    fullResParams.insert(QStringLiteral("directDistanceContourNmsCenterPx"), voteOptions.directDistanceContourNmsCenterPx);
    fullResParams.insert(QStringLiteral("directDistanceContourNmsAngleDeg"), voteOptions.directDistanceContourNmsAngleDeg);
    fullResReport.insert(QStringLiteral("effectiveParams"), fullResParams);
    fullResReport.insert(QStringLiteral("groundTruthTrace"), groundTruthTrace);
    if (m_shapeGroundTruth.valid) {
        fullResReport.insert(QStringLiteral("groundTruth"), shapeGroundTruthToJson(m_shapeGroundTruth));
    }
    QJsonArray accumulatorPeakPoses;
    for (const FullResContourVotePose& pose : voteResult.debug.accumulatorPeakPoses) {
        accumulatorPeakPoses.append(fullResPoseToJson(pose));
    }
    fullResReport.insert(QStringLiteral("accumulatorPeakPoses"), accumulatorPeakPoses);
    QJsonArray supportPassedHypotheses;
    for (const FullResContourVotePose& pose : voteResult.debug.supportPassedHypotheses) {
        supportPassedHypotheses.append(fullResPoseToJson(pose));
    }
    fullResReport.insert(QStringLiteral("supportPassedHypotheses"), supportPassedHypotheses);
    QJsonArray distanceScoredHypotheses;
    for (const FullResContourVotePose& pose : voteResult.debug.distanceScoredHypotheses) {
        distanceScoredHypotheses.append(fullResPoseToJson(pose));
    }
    fullResReport.insert(QStringLiteral("distanceScoredHypotheses"), distanceScoredHypotheses);
    QJsonArray acceptedPoses;
    for (const FullResContourVotePose& pose : voteResult.poses) {
        acceptedPoses.append(fullResPoseToJson(pose));
    }
    fullResReport.insert(QStringLiteral("acceptedPoses"), acceptedPoses);
    QJsonArray rejectedPoses;
    for (const FullResContourVotePose& pose : voteResult.rejectedPoses) {
        rejectedPoses.append(fullResPoseToJson(pose));
    }
    fullResReport.insert(QStringLiteral("rejectedPoses"), rejectedPoses);
    fullResReport.insert(QStringLiteral("rejectedPoseReasonCounts"),
                         rejectedPoseReasonCountsJson(voteResult.rejectedPoses));
    QJsonObject fullResVisualizationFiles;
    fullResVisualizationFiles.insert(QStringLiteral("enabled"), false);
    fullResVisualizationFiles.insert(QStringLiteral("message"), QStringLiteral("image saving disabled"));
    fullResReport.insert(QStringLiteral("visualizationFiles"), fullResVisualizationFiles);

    if (!voteResult.poses.empty()) {
        const FullResContourVotePose& best = voteResult.poses.front();
        output.insert(QStringLiteral("bestX"), best.pose0.x);
        output.insert(QStringLiteral("bestY"), best.pose0.y);
        output.insert(QStringLiteral("bestAngleDeg"), best.pose0.angleDeg);
        output.insert(QStringLiteral("bestScore"), best.finalScore);
        output.insert(QStringLiteral("bestVoteScore"), best.voteScore);
        output.insert(QStringLiteral("bestDistanceScore"), best.distanceScore);
        output.insert(QStringLiteral("bestSupportRatio"), best.templateSupportRatio);
        QJsonObject bestPose;
        bestPose.insert(QStringLiteral("x"), best.pose0.x);
        bestPose.insert(QStringLiteral("y"), best.pose0.y);
        bestPose.insert(QStringLiteral("angleDeg"), best.pose0.angleDeg);
        bestPose.insert(QStringLiteral("finalScore"), best.finalScore);
        bestPose.insert(QStringLiteral("voteScore"), best.voteScore);
        bestPose.insert(QStringLiteral("distanceScore"), best.distanceScore);
        bestPose.insert(QStringLiteral("templateSupportRatio"), best.templateSupportRatio);
        bestPose.insert(QStringLiteral("voteCount"), best.voteCount);
        bestPose.insert(QStringLiteral("contourId"), best.contourId);
        fullResReport.insert(QStringLiteral("bestPose"), bestPose);
    }
    QString fullResReportError;
    const QString fullResReportPath = defaultShapeMatchReportPath();
    const bool fullResReportSaved = saveJsonObject(fullResReportPath, fullResReport, &fullResReportError);
    output.insert(QStringLiteral("reportSaved"), fullResReportSaved);
    output.insert(QStringLiteral("reportPath"), fullResReportPath);
    if (!fullResReportSaved) {
        output.insert(QStringLiteral("reportError"), fullResReportError);
    }
    return output;

    PreprocessOptions preprocessOptions;
    preprocessOptions.enableDebug = true;
    const ImagePreprocessResult preprocess = ImagePreprocessor(params).preprocess(gray0, preprocessOptions);
    if (!preprocess.ok) {
        m_shapeMatchDiagnostics = QStringLiteral("Preprocess failed: %1").arg(QString::fromStdString(preprocess.message));
        QString reportPath;
        QString reportError;
        const bool reportSaved = saveCoarseFailureReport(m_shapeMatchDiagnostics,
                                                         currentImageView(),
                                                         m_shapeTemplateRoi,
                                                         true,
                                                         &reportPath,
                                                         &reportError);
        m_shapeMatchDiagnostics += reportSaved
            ? QStringLiteral("\nreport=%1").arg(reportPath)
            : QStringLiteral("\nreport save failed=%1").arg(reportError);
        setStatus(reportSaved ? QStringLiteral("Preprocess failed, report saved")
                              : QStringLiteral("Preprocess failed, report save failed"));
        output.insert(QStringLiteral("ok"), false);
        output.insert(QStringLiteral("message"), m_shapeMatchDiagnostics);
        output.insert(QStringLiteral("reportSaved"), reportSaved);
        output.insert(QStringLiteral("reportPath"), reportPath);
        return output;
    }

    ContourCoarseMatcherParam contourOptions = params.contourCoarse;
    contourOptions.enableDebug = true;
    params.contourCoarse = contourOptions;
    QElapsedTimer coarseTimer;
    coarseTimer.start();
    const ContourCoarseResult contourCoarse =
        ContourCoarseMatcher(params).extractRectanglesFromEdgeBinary(
            preprocess.pyramid.gray2,
            preprocess.level2.edgeBinary2.empty() ? preprocess.level2.edge2 : preprocess.level2.edgeBinary2);
    const qint64 coarseElapsedMs = coarseTimer.elapsed();
    qInfo() << "[ShapeMatch] contour coarse elapsedMs" << coarseElapsedMs
            << "contours" << contourCoarse.rectangles.size()
            << "acceptedRectangles" << contourCoarse.acceptedRectangles.size()
            << "rejectedRectangles" << contourCoarse.rejectedRectangles.size();

    Rectangle2f templateRect2 = m_shapeTemplateModel.contourModel.rectangle2.isValid()
        ? m_shapeTemplateModel.contourModel.rectangle2
        : m_shapeTemplateModel.rectangle2;
    const cv::Rect templateOuterRect = templateRect2.isValid()
        ? axisAlignedRectFromRectangle2(templateRect2)
        : m_shapeTemplateModel.bbox0;
    const int templateWidth = std::max(0, templateOuterRect.width);
    const int templateHeight = std::max(0, templateOuterRect.height);
    const qint64 templateArea = static_cast<qint64>(templateWidth) * static_cast<qint64>(templateHeight);
    const double templateRect2Area = rectangle2Area(templateRect2);
    constexpr double kContourRoiAreaTolerance = 0.8;
    const double templateAreaThreshold = templateRect2Area * kContourRoiAreaTolerance;

    std::vector<const ContourRectangle*> selectedRectangles;
    selectedRectangles.reserve(contourCoarse.acceptedRectangles.size());
    for (const ContourRectangle& rectangle : contourCoarse.acceptedRectangles) {
        const Rectangle2f rect0 = mapRectangle2ByCorners(rectangle.rect2, preprocess.pyramid.geometry.level2ToLevel0);
        const double rect2Area0 = rectangle2Area(rect0);
        if (rect2Area0 >= templateAreaThreshold) {
            selectedRectangles.push_back(&rectangle);
        }
    }

    const bool ok = contourCoarse.ok && !selectedRectangles.empty();
    const QString selectionMessage = ok
        ? QStringLiteral("ok")
        : QStringLiteral("no contour Rectangle2 area >= template Rectangle2 area * 0.8");
    QStringList lines;
    lines << QStringLiteral("Contour Rectangles");
    lines << QStringLiteral("ok=%1").arg(ok ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("contours=%1 accepted=%2 rejected=%3")
                 .arg(static_cast<int>(contourCoarse.rectangles.size()))
                 .arg(static_cast<int>(contourCoarse.acceptedRectangles.size()))
                 .arg(static_cast<int>(contourCoarse.rejectedRectangles.size()));
    lines << QStringLiteral("selected=%1 templateRect2Area=%2 threshold=%3")
                 .arg(static_cast<int>(selectedRectangles.size()))
                 .arg(templateRect2Area, 0, 'f', 1)
                 .arg(templateAreaThreshold, 0, 'f', 1);
    lines << QStringLiteral("canny=[%1,%2] sigma=%3")
                 .arg(params.contourCoarse.cannyLow, 0, 'f', 1)
                 .arg(params.contourCoarse.cannyHigh, 0, 'f', 1)
                 .arg(params.contourCoarse.gaussianSigma, 0, 'f', 2);
    lines << QStringLiteral("level2Response=skipped");
    lines << QStringLiteral("phase5To8=skipped");

    if (selectedRectangles.empty()) {
        lines << QStringLiteral("message=%1").arg(selectionMessage);
    }
    m_shapeMatchDiagnostics = lines.join(QLatin1Char('\n'));

    if (m_display) {
        m_display->clearToolGraphics(QString::fromLatin1(shapeMatchToolId));
        int rectangleIndex = 0;
        for (const ContourRectangle* rectangle : selectedRectangles) {
            const Rectangle2f rect0 = mapRectangle2ByCorners(rectangle->rect2, preprocess.pyramid.geometry.level2ToLevel0);
            const std::vector<cv::Point2f> corners = rectangle2Corners(rect0);
            if (corners.size() != 4) {
                continue;
            }
            for (int edgeIndex = 0; edgeIndex < 4; ++edgeIndex) {
                const cv::Point2f& a = corners[static_cast<size_t>(edgeIndex)];
                const cv::Point2f& b = corners[static_cast<size_t>((edgeIndex + 1) % 4)];
                m_display->addToolLine(QString::fromLatin1(shapeMatchToolId),
                                       QStringLiteral("selected_rectangle2_%1_edge_%2").arg(rectangleIndex).arg(edgeIndex),
                                       a.x,
                                       a.y,
                                       b.x,
                                       b.y,
                                       40,
                                       255,
                                       120);
            }
            m_display->addToolPointMarker(QString::fromLatin1(shapeMatchToolId),
                                          QStringLiteral("selected_rectangle2_%1_center").arg(rectangleIndex),
                                          rect0.center.x,
                                          rect0.center.y,
                                          40,
                                          255,
                                          120,
                                          10.0);
            ++rectangleIndex;
        }
    }

    const QJsonObject visualizationFiles = saveShapeMatchV1Visualizations(gray0, params, preprocess, contourCoarse);
    lines << QStringLiteral("visualizationImageSave=%1")
                 .arg(visualizationFiles.value(QStringLiteral("message")).toString(QStringLiteral("disabled")));

    QJsonObject report;
    report.insert(QStringLiteral("type"), QStringLiteral("ShapeMatchUiCoarseRunReport"));
    report.insert(QStringLiteral("version"), 1);
    report.insert(QStringLiteral("timestamp"), QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs));
    report.insert(QStringLiteral("ok"), ok);
    report.insert(QStringLiteral("message"), selectionMessage);
    report.insert(QStringLiteral("imageWidth"), currentImageWidth());
    report.insert(QStringLiteral("imageHeight"), currentImageHeight());
    report.insert(QStringLiteral("templateRoi0"), rectToJson(m_shapeTemplateRoi));
    report.insert(QStringLiteral("templatePointCount"), m_shapeTemplateModel.pointCount());
    report.insert(QStringLiteral("templateBBox0"), cvRectToJson(m_shapeTemplateModel.bbox0));
    report.insert(QStringLiteral("visualizationFiles"), visualizationFiles);

    QJsonObject effectiveParams;
    effectiveParams.insert(QStringLiteral("level2CannyLow"), params.level2Edge.cannyLow);
    effectiveParams.insert(QStringLiteral("level2CannyHigh"), params.level2Edge.cannyHigh);
    effectiveParams.insert(QStringLiteral("level2GaussianSigma"), params.level2Edge.gaussianSigma);
    effectiveParams.insert(QStringLiteral("level2MinEdgePointCount"), params.level2Edge.minEdgePointCount);
    effectiveParams.insert(QStringLiteral("thresholdLow"), params.segmentation.thresholdLow);
    effectiveParams.insert(QStringLiteral("thresholdHigh"), params.segmentation.thresholdHigh);
    effectiveParams.insert(QStringLiteral("morphOpenSize"), params.segmentation.morphOpenSize);
    effectiveParams.insert(QStringLiteral("morphCloseSize"), params.segmentation.morphCloseSize);
    effectiveParams.insert(QStringLiteral("invert"), params.segmentation.invert);
    report.insert(QStringLiteral("effectiveParams"), effectiveParams);

    QJsonObject timings;
    timings.insert(QStringLiteral("preprocessMs"), preprocess.elapsedMs);
    timings.insert(QStringLiteral("contourRectanglesMs"), contourCoarse.elapsedMs);
    timings.insert(QStringLiteral("lineModL2OrientationBuildMs"), contourCoarse.lineModL2Profile.orientationBuildMs);
    timings.insert(QStringLiteral("lineModL2TemplateL2BuildMs"), contourCoarse.lineModL2Profile.templateL2BuildMs);
    timings.insert(QStringLiteral("lineModL2SearchMs"), contourCoarse.lineModL2Profile.searchMs);
    timings.insert(QStringLiteral("softLineMod360OrientationBuildMs"), 0.0);
    timings.insert(QStringLiteral("softLineMod360TemplateL2BuildMs"), 0.0);
    timings.insert(QStringLiteral("softLineMod360DenseSearchMs"), 0.0);
    timings.insert(QStringLiteral("softLineMod360PeakNmsMs"), 0.0);
    timings.insert(QStringLiteral("chamferL2ElapsedMs"), contourCoarse.chamferL2Profile.elapsedMs);
    timings.insert(QStringLiteral("chamferL2EdgeBinaryBuildMs"), contourCoarse.chamferL2Profile.edgeBinaryBuildMs);
    timings.insert(QStringLiteral("chamferL2DistanceTransformMs"), contourCoarse.chamferL2Profile.distanceTransformMs);
    timings.insert(QStringLiteral("chamferL2TemplateCacheBuildMs"), contourCoarse.chamferL2Profile.templateCacheBuildMs);
    timings.insert(QStringLiteral("chamferL2TemplateL2BuildMs"), contourCoarse.chamferL2Profile.templateL2BuildMs);
    timings.insert(QStringLiteral("chamferL2SearchMs"), contourCoarse.chamferL2Profile.searchMs);
    timings.insert(QStringLiteral("chamferL2NmsMs"), contourCoarse.chamferL2Profile.nmsMs);
    timings.insert(QStringLiteral("chamferL2OutputMs"), contourCoarse.chamferL2Profile.outputMs);
    timings.insert(QStringLiteral("candidateGenerationMs"), 0.0);
    timings.insert(QStringLiteral("candidateFilterMs"), 0.0);
    timings.insert(QStringLiteral("roiEdgeExtractionMs"), 0.0);
    timings.insert(QStringLiteral("responseSearchMs"), 0.0);
    report.insert(QStringLiteral("timings"), timings);

    QJsonObject counts;
    counts.insert(QStringLiteral("rawCandidates"), 0);
    counts.insert(QStringLiteral("filteredCandidates"), 0);
    counts.insert(QStringLiteral("filterRejectedCandidates"), 0);
    counts.insert(QStringLiteral("rawContours"), static_cast<int>(contourCoarse.rectangles.size()));
    counts.insert(QStringLiteral("acceptedContourRectangles"), static_cast<int>(contourCoarse.acceptedRectangles.size()));
    counts.insert(QStringLiteral("selectedContourRectangles"), static_cast<int>(selectedRectangles.size()));
    counts.insert(QStringLiteral("lineModL2Poses"), static_cast<int>(contourCoarse.candidatesWithLineModPose.size()));
    counts.insert(QStringLiteral("softLineMod360Poses"), static_cast<int>(contourCoarse.candidatesWithSoftLineModPose.size()));
    counts.insert(QStringLiteral("lineModL2RejectedCandidates"), static_cast<int>(contourCoarse.rejectedCandidates.size()));
    counts.insert(QStringLiteral("chamferL2Poses"), static_cast<int>(contourCoarse.candidatesWithChamferPose.size()));
    counts.insert(QStringLiteral("chamferL2RejectedCandidates"), static_cast<int>(contourCoarse.rejectedCandidates.size()));
    counts.insert(QStringLiteral("selectionRejectedContourRectangles"),
                  static_cast<int>(contourCoarse.acceptedRectangles.size() - selectedRectangles.size()));
    counts.insert(QStringLiteral("rejectedContourRectangles"), static_cast<int>(contourCoarse.rejectedRectangles.size()));
    counts.insert(QStringLiteral("templateOuterWidth"), templateWidth);
    counts.insert(QStringLiteral("templateOuterHeight"), templateHeight);
    counts.insert(QStringLiteral("templateOuterArea"), static_cast<double>(templateArea));
    counts.insert(QStringLiteral("templateRectangle2Area"), templateRect2Area);
    counts.insert(QStringLiteral("templateOuterAreaTolerance"), kContourRoiAreaTolerance);
    counts.insert(QStringLiteral("templateRectangle2AreaThreshold"), templateAreaThreshold);
    counts.insert(QStringLiteral("chamferTemplatePointCount"), contourCoarse.chamferL2Profile.templatePointCount);
    counts.insert(QStringLiteral("chamferTemplateCacheRotationCount"), contourCoarse.chamferL2Profile.templateCacheRotationCount);
    counts.insert(QStringLiteral("chamferTemplateL2RotationCount"), contourCoarse.chamferL2Profile.templateL2RotationCount);
    counts.insert(QStringLiteral("chamferTemplateOffsetMin"), contourCoarse.chamferL2Profile.templateOffsetMin);
    counts.insert(QStringLiteral("chamferTemplateOffsetMax"), contourCoarse.chamferL2Profile.templateOffsetMax);
    counts.insert(QStringLiteral("chamferTemplateOffsetAvg"), contourCoarse.chamferL2Profile.templateOffsetAvg);
    counts.insert(QStringLiteral("lineModOrientationBinCount"), contourCoarse.lineModL2Profile.orientationBinCount);
    counts.insert(QStringLiteral("lineModTemplateFeatureMin"), contourCoarse.lineModL2Profile.templateFeatureMin);
    counts.insert(QStringLiteral("lineModTemplateFeatureMax"), contourCoarse.lineModL2Profile.templateFeatureMax);
    counts.insert(QStringLiteral("lineModTemplateFeatureAvg"), contourCoarse.lineModL2Profile.templateFeatureAvg);
    counts.insert(QStringLiteral("lineModPointEvaluations"), static_cast<double>(contourCoarse.lineModL2Profile.pointEvaluations));
    counts.insert(QStringLiteral("softLineMod360OrientationBinCount"), contourCoarse.softLineMod360Profile.orientationBinCount);
    counts.insert(QStringLiteral("softLineMod360TemplateFeatureMin"), contourCoarse.softLineMod360Profile.templateFeatureMin);
    counts.insert(QStringLiteral("softLineMod360TemplateFeatureMax"), contourCoarse.softLineMod360Profile.templateFeatureMax);
    counts.insert(QStringLiteral("softLineMod360TemplateFeatureAvg"), contourCoarse.softLineMod360Profile.templateFeatureAvg);
    counts.insert(QStringLiteral("softLineMod360PointEvaluations"), static_cast<double>(contourCoarse.softLineMod360Profile.pointEvaluations));
    counts.insert(QStringLiteral("chamferTotalSearchRoiArea"), contourCoarse.chamferL2Profile.totalSearchRoiArea);
    counts.insert(QStringLiteral("chamferTotalEdgePointCountInSearchRoi"), contourCoarse.chamferL2Profile.totalEdgePointCountInSearchRoi);
    counts.insert(QStringLiteral("chamferTotalEdgePointCountInRectangle2"), contourCoarse.chamferL2Profile.totalEdgePointCountInRectangle2);
    counts.insert(QStringLiteral("chamferPointEvaluations"), static_cast<double>(contourCoarse.chamferL2Profile.pointEvaluations));
    counts.insert(QStringLiteral("chamferRowEvaluations"), static_cast<double>(contourCoarse.chamferL2Profile.rowEvaluations));
    counts.insert(QStringLiteral("chamferRowEvaluatedCenters"), static_cast<double>(contourCoarse.chamferL2Profile.rowEvaluatedCenters));
    counts.insert(QStringLiteral("chamferRefineCalls"), static_cast<double>(contourCoarse.chamferL2Profile.refineCalls));
    counts.insert(QStringLiteral("roiEdgeAcceptedCandidates"), 0);
    counts.insert(QStringLiteral("roiEdgeRejectedCandidates"), 0);
    counts.insert(QStringLiteral("responseCandidates"), 0);
    counts.insert(QStringLiteral("responseRejectedCandidates"), 0);
    report.insert(QStringLiteral("counts"), counts);

    QJsonObject chamferProfile;
    chamferProfile.insert(QStringLiteral("computeBackend"),
                          QString::fromStdString(contourCoarse.chamferL2Profile.computeBackend));
    chamferProfile.insert(QStringLiteral("simdAvailable"), contourCoarse.chamferL2Profile.simdAvailable);
    chamferProfile.insert(QStringLiteral("simdFallbackToScalarAllowed"),
                          contourCoarse.chamferL2Profile.simdFallbackToScalarAllowed);
    chamferProfile.insert(QStringLiteral("restrictAnglesToCandidateRectangle"),
                          contourCoarse.chamferL2Profile.restrictAnglesToCandidateRectangle);
    chamferProfile.insert(QStringLiteral("candidateAngleHalfRangeDeg"),
                          contourCoarse.chamferL2Profile.candidateAngleHalfRangeDeg);
    chamferProfile.insert(QStringLiteral("includeOppositeCandidateAngle"),
                          contourCoarse.chamferL2Profile.includeOppositeCandidateAngle);
    chamferProfile.insert(QStringLiteral("usedPrecomputedTemplateCache"),
                          contourCoarse.chamferL2Profile.usedPrecomputedTemplateCache);
    chamferProfile.insert(QStringLiteral("rectangleCandidateCount"),
                          contourCoarse.chamferL2Profile.rectangleCandidateCount);
    chamferProfile.insert(QStringLiteral("acceptedPoseCount"),
                          contourCoarse.chamferL2Profile.acceptedPoseCount);
    chamferProfile.insert(QStringLiteral("rejectedCandidateCount"),
                          contourCoarse.chamferL2Profile.rejectedCandidateCount);
    chamferProfile.insert(QStringLiteral("templatePointCount"),
                          contourCoarse.chamferL2Profile.templatePointCount);
    chamferProfile.insert(QStringLiteral("templateCacheRotationCount"),
                          contourCoarse.chamferL2Profile.templateCacheRotationCount);
    chamferProfile.insert(QStringLiteral("templateL2RotationCount"),
                          contourCoarse.chamferL2Profile.templateL2RotationCount);
    chamferProfile.insert(QStringLiteral("templateOffsetMin"),
                          contourCoarse.chamferL2Profile.templateOffsetMin);
    chamferProfile.insert(QStringLiteral("templateOffsetMax"),
                          contourCoarse.chamferL2Profile.templateOffsetMax);
    chamferProfile.insert(QStringLiteral("templateOffsetAvg"),
                          contourCoarse.chamferL2Profile.templateOffsetAvg);
    chamferProfile.insert(QStringLiteral("totalSearchRoiArea"),
                          contourCoarse.chamferL2Profile.totalSearchRoiArea);
    chamferProfile.insert(QStringLiteral("totalEdgePointCountInSearchRoi"),
                          contourCoarse.chamferL2Profile.totalEdgePointCountInSearchRoi);
    chamferProfile.insert(QStringLiteral("totalEdgePointCountInRectangle2"),
                          contourCoarse.chamferL2Profile.totalEdgePointCountInRectangle2);
    chamferProfile.insert(QStringLiteral("pointEvaluations"),
                          static_cast<double>(contourCoarse.chamferL2Profile.pointEvaluations));
    chamferProfile.insert(QStringLiteral("rowEvaluations"),
                          static_cast<double>(contourCoarse.chamferL2Profile.rowEvaluations));
    chamferProfile.insert(QStringLiteral("rowEvaluatedCenters"),
                          static_cast<double>(contourCoarse.chamferL2Profile.rowEvaluatedCenters));
    chamferProfile.insert(QStringLiteral("refineCalls"),
                          static_cast<double>(contourCoarse.chamferL2Profile.refineCalls));
    report.insert(QStringLiteral("chamferL2Profile"), chamferProfile);

    QJsonObject lineModProfile;
    lineModProfile.insert(QStringLiteral("orientationBinCount"),
                          contourCoarse.lineModL2Profile.orientationBinCount);
    lineModProfile.insert(QStringLiteral("rectangleCandidateCount"),
                          contourCoarse.lineModL2Profile.rectangleCandidateCount);
    lineModProfile.insert(QStringLiteral("acceptedCandidateCount"),
                          contourCoarse.lineModL2Profile.acceptedCandidateCount);
    lineModProfile.insert(QStringLiteral("rejectedCandidateCount"),
                          contourCoarse.lineModL2Profile.rejectedCandidateCount);
    lineModProfile.insert(QStringLiteral("templateFeatureMin"),
                          contourCoarse.lineModL2Profile.templateFeatureMin);
    lineModProfile.insert(QStringLiteral("templateFeatureMax"),
                          contourCoarse.lineModL2Profile.templateFeatureMax);
    lineModProfile.insert(QStringLiteral("templateFeatureAvg"),
                          contourCoarse.lineModL2Profile.templateFeatureAvg);
    lineModProfile.insert(QStringLiteral("pointEvaluations"),
                          static_cast<double>(contourCoarse.lineModL2Profile.pointEvaluations));
    lineModProfile.insert(QStringLiteral("orientationBuildMs"),
                          contourCoarse.lineModL2Profile.orientationBuildMs);
    lineModProfile.insert(QStringLiteral("templateL2BuildMs"),
                          contourCoarse.lineModL2Profile.templateL2BuildMs);
    lineModProfile.insert(QStringLiteral("searchMs"),
                          contourCoarse.lineModL2Profile.searchMs);
    report.insert(QStringLiteral("lineModL2Profile"), lineModProfile);

    QJsonObject softLineMod360Profile;
    softLineMod360Profile.insert(QStringLiteral("orientationBinCount"),
                                 contourCoarse.softLineMod360Profile.orientationBinCount);
    softLineMod360Profile.insert(QStringLiteral("rectangleCandidateCount"),
                                 contourCoarse.softLineMod360Profile.rectangleCandidateCount);
    softLineMod360Profile.insert(QStringLiteral("acceptedCandidateCount"),
                                 contourCoarse.softLineMod360Profile.acceptedCandidateCount);
    softLineMod360Profile.insert(QStringLiteral("rejectedCandidateCount"),
                                 contourCoarse.softLineMod360Profile.rejectedCandidateCount);
    softLineMod360Profile.insert(QStringLiteral("templateFeatureMin"),
                                 contourCoarse.softLineMod360Profile.templateFeatureMin);
    softLineMod360Profile.insert(QStringLiteral("templateFeatureMax"),
                                 contourCoarse.softLineMod360Profile.templateFeatureMax);
    softLineMod360Profile.insert(QStringLiteral("templateFeatureAvg"),
                                 contourCoarse.softLineMod360Profile.templateFeatureAvg);
    softLineMod360Profile.insert(QStringLiteral("pointEvaluations"),
                                 static_cast<double>(contourCoarse.softLineMod360Profile.pointEvaluations));
    softLineMod360Profile.insert(QStringLiteral("orientationBuildMs"),
                                 contourCoarse.softLineMod360Profile.orientationBuildMs);
    softLineMod360Profile.insert(QStringLiteral("templateL2BuildMs"),
                                 contourCoarse.softLineMod360Profile.templateL2BuildMs);
    softLineMod360Profile.insert(QStringLiteral("denseSearchMs"),
                                 contourCoarse.softLineMod360Profile.denseSearchMs);
    softLineMod360Profile.insert(QStringLiteral("peakNmsMs"),
                                 contourCoarse.softLineMod360Profile.peakNmsMs);
    report.insert(QStringLiteral("softLineMod360Profile"), softLineMod360Profile);

    QJsonObject phaseMessages;
    phaseMessages.insert(QStringLiteral("contourRectangles"), QString::fromStdString(contourCoarse.message));
    phaseMessages.insert(QStringLiteral("chamferLevel2"), QStringLiteral("skipped"));
    phaseMessages.insert(QStringLiteral("lineModLevel2"), QStringLiteral("skipped"));
    phaseMessages.insert(QStringLiteral("softLineMod360Level2"), QStringLiteral("skipped"));
    phaseMessages.insert(QStringLiteral("candidateGeneration"), QStringLiteral("skipped"));
    phaseMessages.insert(QStringLiteral("candidateFilter"), QStringLiteral("skipped"));
    phaseMessages.insert(QStringLiteral("edgeIntersection"), QStringLiteral("skipped"));
    phaseMessages.insert(QStringLiteral("roiEdgeExtraction"), QStringLiteral("skipped"));
    phaseMessages.insert(QStringLiteral("responseSearch"), QStringLiteral("skipped"));
    report.insert(QStringLiteral("phaseMessages"), phaseMessages);

    QJsonArray filteredArray;
    QJsonArray selectionRejectedArray;
    QJsonArray allAcceptedArray;
    for (const ContourRectangle* rectangle : selectedRectangles) {
        const Rectangle2f rect0 = mapRectangle2ByCorners(rectangle->rect2, preprocess.pyramid.geometry.level2ToLevel0);
        const cv::Rect roi0 = axisAlignedRectFromRectangle2(rect0);
        const qint64 roiArea = static_cast<qint64>(std::max(0, roi0.width)) * static_cast<qint64>(std::max(0, roi0.height));
        const double rect2Area0 = rectangle2Area(rect0);
        QJsonObject item;
        item.insert(QStringLiteral("contourId"), rectangle->contourId);
        item.insert(QStringLiteral("bboxL2"), cvRectToJson(rectangle->bbox));
        item.insert(QStringLiteral("roi0"), cvRectToJson(roi0));
        item.insert(QStringLiteral("roiArea"), static_cast<double>(roiArea));
        item.insert(QStringLiteral("rectangle2Area"), rect2Area0);
        item.insert(QStringLiteral("templateArea"), templateRect2Area);
        item.insert(QStringLiteral("areaThreshold"), templateAreaThreshold);
        item.insert(QStringLiteral("selected"), true);
        item.insert(QStringLiteral("selectionReason"), QStringLiteral("rectangle2Area >= templateRectangle2Area * 0.8"));
        item.insert(QStringLiteral("centerX"), rect0.center.x);
        item.insert(QStringLiteral("centerY"), rect0.center.y);
        item.insert(QStringLiteral("angleDeg"), rect0.angleDeg);
        item.insert(QStringLiteral("length1"), rect0.length1);
        item.insert(QStringLiteral("length2"), rect0.length2);
        filteredArray.append(item);
        allAcceptedArray.append(item);
    }
    report.insert(QStringLiteral("contourRectangles"), filteredArray);

    for (const ContourRectangle& rectangle : contourCoarse.acceptedRectangles) {
        const Rectangle2f rect0 = mapRectangle2ByCorners(rectangle.rect2, preprocess.pyramid.geometry.level2ToLevel0);
        const cv::Rect roi0 = axisAlignedRectFromRectangle2(rect0);
        const qint64 roiArea = static_cast<qint64>(std::max(0, roi0.width)) * static_cast<qint64>(std::max(0, roi0.height));
        const double rect2Area0 = rectangle2Area(rect0);
        bool selected = false;
        for (const ContourRectangle* selectedRectangle : selectedRectangles) {
            if (selectedRectangle->contourId == rectangle.contourId) {
                selected = true;
                break;
            }
        }
        if (selected) {
            continue;
        }

        QJsonObject item;
        item.insert(QStringLiteral("contourId"), rectangle.contourId);
        item.insert(QStringLiteral("bboxL2"), cvRectToJson(rectangle.bbox));
        item.insert(QStringLiteral("roi0"), cvRectToJson(roi0));
        item.insert(QStringLiteral("roiArea"), static_cast<double>(roiArea));
        item.insert(QStringLiteral("rectangle2Area"), rect2Area0);
        item.insert(QStringLiteral("templateArea"), templateRect2Area);
        item.insert(QStringLiteral("areaThreshold"), templateAreaThreshold);
        item.insert(QStringLiteral("selected"), false);
        item.insert(QStringLiteral("selectionReason"), QStringLiteral("rectangle2Area < templateRectangle2Area * 0.8"));
        item.insert(QStringLiteral("centerX"), rect0.center.x);
        item.insert(QStringLiteral("centerY"), rect0.center.y);
        item.insert(QStringLiteral("angleDeg"), rect0.angleDeg);
        item.insert(QStringLiteral("length1"), rect0.length1);
        item.insert(QStringLiteral("length2"), rect0.length2);
        selectionRejectedArray.append(item);
        allAcceptedArray.append(item);
    }
    report.insert(QStringLiteral("allAcceptedContourRectangles"), allAcceptedArray);
    report.insert(QStringLiteral("selectionRejectedContourRectangles"), selectionRejectedArray);

    QJsonArray lineModArray;
    for (const Candidate& candidate : contourCoarse.candidatesWithLineModPose) {
        QJsonObject item;
        item.insert(QStringLiteral("candidateId"), candidate.id);
        item.insert(QStringLiteral("contourId"), candidate.contourId);
        item.insert(QStringLiteral("hasLineModPose"), candidate.hasLineModPose);
        item.insert(QStringLiteral("lineModScore"), candidate.lineModScore);
        item.insert(QStringLiteral("normalScore"), candidate.lineModNormalScore);
        item.insert(QStringLiteral("mirrorScore"), candidate.lineModMirrorScore);
        item.insert(QStringLiteral("mirrorSeparation"), candidate.lineModMirrorSeparation);
        item.insert(QStringLiteral("angleIndex"), candidate.lineModAngleIndex);
        item.insert(QStringLiteral("xL2"), candidate.lineModPoseL2.x);
        item.insert(QStringLiteral("yL2"), candidate.lineModPoseL2.y);
        item.insert(QStringLiteral("x"), candidate.lineModPose0.x);
        item.insert(QStringLiteral("y"), candidate.lineModPose0.y);
        item.insert(QStringLiteral("angleDeg"), candidate.lineModPose0.angleDeg);
        item.insert(QStringLiteral("valid"), candidate.lineModPose0.valid);
        lineModArray.append(item);
    }
    report.insert(QStringLiteral("lineModL2Candidates"), lineModArray);

    QJsonArray lineModDataArray;
    for (const LineModL2CandidateData& data : contourCoarse.lineModL2CandidateData) {
        QJsonObject item;
        item.insert(QStringLiteral("candidateId"), data.candidateId);
        item.insert(QStringLiteral("searchRoiL2"), cvRectToJson(data.searchRoiL2));
        item.insert(QStringLiteral("coarsePeakCount"), static_cast<int>(data.coarsePeaks.size()));
        item.insert(QStringLiteral("refinedPeakCount"), static_cast<int>(data.refinedPeaks.size()));
        item.insert(QStringLiteral("acceptedPeakCount"), static_cast<int>(data.acceptedPeaks.size()));
        item.insert(QStringLiteral("rejectedPeakCount"), static_cast<int>(data.rejectedPeaks.size()));
        item.insert(QStringLiteral("ok"), data.ok);
        item.insert(QStringLiteral("message"), QString::fromStdString(data.message));
        QJsonArray peaks;
        for (const LineModL2Peak& peak : data.acceptedPeaks) {
            QJsonObject peakJson;
            peakJson.insert(QStringLiteral("xL2"), peak.centerL2.x);
            peakJson.insert(QStringLiteral("yL2"), peak.centerL2.y);
            peakJson.insert(QStringLiteral("angleDeg"), peak.angleDeg);
            peakJson.insert(QStringLiteral("score"), peak.score);
            peakJson.insert(QStringLiteral("normalScore"), peak.normalScore);
            peakJson.insert(QStringLiteral("mirrorScore"), peak.mirrorScore);
            peakJson.insert(QStringLiteral("angleIndex"), peak.angleIndex);
            peaks.append(peakJson);
        }
        item.insert(QStringLiteral("acceptedPeaks"), peaks);
        lineModDataArray.append(item);
    }
    report.insert(QStringLiteral("lineModL2CandidateData"), lineModDataArray);

    QJsonArray lineModProfileCandidatesArray;
    for (const LineModL2CandidateProfile& profile : contourCoarse.lineModL2Profile.candidates) {
        QJsonObject item;
        item.insert(QStringLiteral("candidateId"), profile.candidateId);
        item.insert(QStringLiteral("contourId"), profile.contourId);
        item.insert(QStringLiteral("searchRoiL2"), cvRectToJson(profile.searchRoiL2));
        item.insert(QStringLiteral("angleCount"), profile.angleCount);
        item.insert(QStringLiteral("featureCountMin"), profile.featureCountMin);
        item.insert(QStringLiteral("featureCountMax"), profile.featureCountMax);
        item.insert(QStringLiteral("featureCountAvg"), profile.featureCountAvg);
        item.insert(QStringLiteral("pointEvaluations"), static_cast<double>(profile.pointEvaluations));
        item.insert(QStringLiteral("searchMs"), profile.searchMs);
        item.insert(QStringLiteral("acceptedPeakCount"), profile.acceptedPeakCount);
        item.insert(QStringLiteral("bestPeakScore"), profile.bestPeakScore);
        item.insert(QStringLiteral("message"), QString::fromStdString(profile.message));
        lineModProfileCandidatesArray.append(item);
    }
    report.insert(QStringLiteral("lineModL2CandidateProfiles"), lineModProfileCandidatesArray);

    QJsonArray softLineMod360Array;
    for (const Candidate& candidate : contourCoarse.candidatesWithSoftLineModPose) {
        QJsonObject item;
        item.insert(QStringLiteral("candidateId"), candidate.id);
        item.insert(QStringLiteral("contourId"), candidate.contourId);
        item.insert(QStringLiteral("hasSoftLineModPose"), candidate.hasSoftLineModPose);
        item.insert(QStringLiteral("softLineModScore"), candidate.softLineModScore);
        item.insert(QStringLiteral("normalScore"), candidate.softLineModNormalScore);
        item.insert(QStringLiteral("mirrorScore"), candidate.softLineModMirrorScore);
        item.insert(QStringLiteral("mirrorSeparation"), candidate.softLineModMirrorSeparation);
        item.insert(QStringLiteral("normalToMirrorRatio"), candidate.softLineModNormalToMirrorRatio);
        item.insert(QStringLiteral("mirrorRejected"), candidate.softLineModMirrorRejected);
        item.insert(QStringLiteral("angleIndex"), candidate.softLineModAngleIndex);
        item.insert(QStringLiteral("xL2"), candidate.softLineModPoseL2.x);
        item.insert(QStringLiteral("yL2"), candidate.softLineModPoseL2.y);
        item.insert(QStringLiteral("x"), candidate.softLineModPose0.x);
        item.insert(QStringLiteral("y"), candidate.softLineModPose0.y);
        item.insert(QStringLiteral("angleDeg"), candidate.softLineModPose0.angleDeg);
        item.insert(QStringLiteral("valid"), candidate.softLineModPose0.valid);
        softLineMod360Array.append(item);
    }
    report.insert(QStringLiteral("softLineMod360Candidates"), softLineMod360Array);

    QJsonArray softLineMod360DataArray;
    for (const SoftLineMod360CandidateData& data : contourCoarse.softLineMod360CandidateData) {
        QJsonObject item;
        item.insert(QStringLiteral("candidateId"), data.candidateId);
        item.insert(QStringLiteral("searchRoiL2"), cvRectToJson(data.searchRoiL2));
        item.insert(QStringLiteral("rectangle2L2CenterX"), data.rectangle2L2.center.x);
        item.insert(QStringLiteral("rectangle2L2CenterY"), data.rectangle2L2.center.y);
        item.insert(QStringLiteral("peakCount"), static_cast<int>(data.peaks.size()));
        item.insert(QStringLiteral("acceptedPeakCount"), static_cast<int>(data.acceptedPeaks.size()));
        item.insert(QStringLiteral("rejectedPeakCount"), static_cast<int>(data.rejectedPeaks.size()));
        item.insert(QStringLiteral("ok"), data.ok);
        item.insert(QStringLiteral("message"), QString::fromStdString(data.message));
        item.insert(QStringLiteral("hasBestResponseMap"), !data.bestResponseMap.empty());
        QJsonArray peaks;
        for (const SoftLineMod360Peak& peak : data.acceptedPeaks) {
            QJsonObject peakJson;
            peakJson.insert(QStringLiteral("xL2"), peak.centerL2.x);
            peakJson.insert(QStringLiteral("yL2"), peak.centerL2.y);
            peakJson.insert(QStringLiteral("x"), peak.center0.x);
            peakJson.insert(QStringLiteral("y"), peak.center0.y);
            peakJson.insert(QStringLiteral("angleDeg"), peak.angleDeg);
            peakJson.insert(QStringLiteral("score"), peak.score);
            peakJson.insert(QStringLiteral("normalScore"), peak.normalScore);
            peakJson.insert(QStringLiteral("mirrorScore"), peak.mirrorScore);
            peakJson.insert(QStringLiteral("mirrorSeparation"), peak.mirrorSeparation);
            peakJson.insert(QStringLiteral("normalToMirrorRatio"), peak.normalToMirrorRatio);
            peakJson.insert(QStringLiteral("angleIndex"), peak.angleIndex);
            peaks.append(peakJson);
        }
        item.insert(QStringLiteral("acceptedPeaks"), peaks);
        QJsonArray rejectedPeaks;
        for (const SoftLineMod360Peak& peak : data.rejectedPeaks) {
            QJsonObject peakJson;
            peakJson.insert(QStringLiteral("xL2"), peak.centerL2.x);
            peakJson.insert(QStringLiteral("yL2"), peak.centerL2.y);
            peakJson.insert(QStringLiteral("angleDeg"), peak.angleDeg);
            peakJson.insert(QStringLiteral("score"), peak.score);
            peakJson.insert(QStringLiteral("normalScore"), peak.normalScore);
            peakJson.insert(QStringLiteral("mirrorScore"), peak.mirrorScore);
            peakJson.insert(QStringLiteral("rejectReason"), QString::fromStdString(peak.rejectReason));
            rejectedPeaks.append(peakJson);
        }
        item.insert(QStringLiteral("rejectedPeaks"), rejectedPeaks);
        softLineMod360DataArray.append(item);
    }
    report.insert(QStringLiteral("softLineMod360CandidateData"), softLineMod360DataArray);

    QJsonArray chamferArray;
    for (const Candidate& candidate : contourCoarse.candidatesWithChamferPose) {
        QJsonObject item;
        item.insert(QStringLiteral("candidateId"), candidate.id);
        item.insert(QStringLiteral("contourId"), candidate.contourId);
        item.insert(QStringLiteral("hasChamferL2Pose"), candidate.hasChamferL2Pose);
        item.insert(QStringLiteral("chamferL2Score"), candidate.chamferL2Score);
        item.insert(QStringLiteral("meanDistance"), candidate.chamferL2MeanDistance);
        item.insert(QStringLiteral("angleIndex"), candidate.chamferL2AngleIndex);
        item.insert(QStringLiteral("xL2"), candidate.chamferL2PoseL2.x);
        item.insert(QStringLiteral("yL2"), candidate.chamferL2PoseL2.y);
        item.insert(QStringLiteral("x"), candidate.chamferL2Pose0.x);
        item.insert(QStringLiteral("y"), candidate.chamferL2Pose0.y);
        item.insert(QStringLiteral("angleDeg"), candidate.chamferL2Pose0.angleDeg);
        item.insert(QStringLiteral("valid"), candidate.chamferL2Pose0.valid);
        chamferArray.append(item);
    }
    report.insert(QStringLiteral("chamferL2Candidates"), chamferArray);

    QJsonArray chamferRejectedArray;
    for (const Candidate& candidate : contourCoarse.rejectedCandidates) {
        if (!candidate.hasChamferL2Pose && candidate.rejectReason.isEmpty()) {
            continue;
        }
        QJsonObject item;
        item.insert(QStringLiteral("candidateId"), candidate.id);
        item.insert(QStringLiteral("contourId"), candidate.contourId);
        item.insert(QStringLiteral("rejectReason"), candidate.rejectReason);
        item.insert(QStringLiteral("chamferL2Score"), candidate.chamferL2Score);
        chamferRejectedArray.append(item);
    }
    report.insert(QStringLiteral("chamferL2RejectedCandidates"), chamferRejectedArray);

    QJsonArray chamferDataArray;
    for (const ChamferL2CandidateData& data : contourCoarse.chamferL2CandidateData) {
        QJsonObject item;
        item.insert(QStringLiteral("candidateId"), data.candidateId);
        item.insert(QStringLiteral("searchRoiL2"), cvRectToJson(data.searchRoiL2));
        item.insert(QStringLiteral("coarsePeakCount"), static_cast<int>(data.coarsePeaks.size()));
        item.insert(QStringLiteral("refinedPeakCount"), static_cast<int>(data.refinedPeaks.size()));
        item.insert(QStringLiteral("acceptedPeakCount"), static_cast<int>(data.acceptedPeaks.size()));
        item.insert(QStringLiteral("ok"), data.ok);
        item.insert(QStringLiteral("message"), QString::fromStdString(data.message));
        QJsonArray peaks;
        for (const ChamferL2Peak& peak : data.acceptedPeaks) {
            QJsonObject peakJson;
            peakJson.insert(QStringLiteral("xL2"), peak.centerL2.x);
            peakJson.insert(QStringLiteral("yL2"), peak.centerL2.y);
            peakJson.insert(QStringLiteral("angleDeg"), peak.angleDeg);
            peakJson.insert(QStringLiteral("score"), peak.score);
            peakJson.insert(QStringLiteral("meanDistance"), peak.meanDistance);
            peakJson.insert(QStringLiteral("angleIndex"), peak.angleIndex);
            peaks.append(peakJson);
        }
        item.insert(QStringLiteral("acceptedPeaks"), peaks);
        item.insert(QStringLiteral("hasBestResponseMap"), !data.bestResponseMap.empty());
        chamferDataArray.append(item);
    }
    report.insert(QStringLiteral("chamferL2CandidateData"), chamferDataArray);

    QJsonArray chamferProfileCandidatesArray;
    for (const ChamferL2CandidateProfile& profile : contourCoarse.chamferL2Profile.candidates) {
        QJsonObject item;
        item.insert(QStringLiteral("candidateId"), profile.candidateId);
        item.insert(QStringLiteral("contourId"), profile.contourId);
        item.insert(QStringLiteral("searchRoiL2"), cvRectToJson(profile.searchRoiL2));
        item.insert(QStringLiteral("searchRoiArea"), profile.searchRoiArea);
        item.insert(QStringLiteral("edgePointCountInSearchRoi"), profile.edgePointCountInSearchRoi);
        item.insert(QStringLiteral("edgePointCountInRectangle2"), profile.edgePointCountInRectangle2);
        item.insert(QStringLiteral("angleCount"), profile.angleCount);
        item.insert(QStringLiteral("usedFullAngleFallback"), profile.usedFullAngleFallback);
        item.insert(QStringLiteral("templateOffsetMin"), profile.templateOffsetMin);
        item.insert(QStringLiteral("templateOffsetMax"), profile.templateOffsetMax);
        item.insert(QStringLiteral("templateOffsetAvg"), profile.templateOffsetAvg);
        item.insert(QStringLiteral("pointEvaluations"), static_cast<double>(profile.pointEvaluations));
        item.insert(QStringLiteral("rowEvaluations"), static_cast<double>(profile.rowEvaluations));
        item.insert(QStringLiteral("rowEvaluatedCenters"), static_cast<double>(profile.rowEvaluatedCenters));
        item.insert(QStringLiteral("refineCalls"), static_cast<double>(profile.refineCalls));
        item.insert(QStringLiteral("searchMs"), profile.searchMs);
        item.insert(QStringLiteral("nmsMs"), profile.nmsMs);
        item.insert(QStringLiteral("coarsePeakCount"), profile.coarsePeakCount);
        item.insert(QStringLiteral("refinedPeakCount"), profile.refinedPeakCount);
        item.insert(QStringLiteral("acceptedPeakCount"), profile.acceptedPeakCount);
        item.insert(QStringLiteral("rejectedPeakCount"), profile.rejectedPeakCount);
        item.insert(QStringLiteral("bestPeakScore"), profile.bestPeakScore);
        item.insert(QStringLiteral("bestPeakMeanDistance"), profile.bestPeakMeanDistance);
        item.insert(QStringLiteral("bestAcceptedScore"), profile.bestAcceptedScore);
        item.insert(QStringLiteral("ok"), profile.ok);
        item.insert(QStringLiteral("message"), QString::fromStdString(profile.message));
        chamferProfileCandidatesArray.append(item);
    }
    report.insert(QStringLiteral("chamferL2CandidateProfiles"), chamferProfileCandidatesArray);

    QJsonArray rawRejectedArray;
    for (const ContourRectangle& rectangle : contourCoarse.rejectedRectangles) {
        QJsonObject item;
        item.insert(QStringLiteral("contourId"), rectangle.contourId);
        item.insert(QStringLiteral("bboxL2"), cvRectToJson(rectangle.bbox));
        item.insert(QStringLiteral("pointCount"), static_cast<int>(rectangle.points.size()));
        item.insert(QStringLiteral("arcLength"), rectangle.arcLength);
        item.insert(QStringLiteral("rejectReason"), QString::fromStdString(rectangle.rejectReason));
        rawRejectedArray.append(item);
    }
    report.insert(QStringLiteral("rawRejectedContourRectangles"), rawRejectedArray);

    report.insert(QStringLiteral("responseCandidates"), QJsonArray());

    const QString reportPath = defaultShapeMatchReportPath();
    QString reportError;
    const bool reportSaved = saveJsonObject(reportPath, report, &reportError);

    output.insert(QStringLiteral("ok"), ok);
    output.insert(QStringLiteral("message"), selectionMessage);
    output.insert(QStringLiteral("rawCandidates"), 0);
    output.insert(QStringLiteral("filteredCandidates"), 0);
    output.insert(QStringLiteral("contourRectangles"), static_cast<int>(selectedRectangles.size()));
    output.insert(QStringLiteral("lineModL2Candidates"), static_cast<int>(contourCoarse.candidatesWithLineModPose.size()));
    output.insert(QStringLiteral("softLineMod360Candidates"), static_cast<int>(contourCoarse.candidatesWithSoftLineModPose.size()));
    output.insert(QStringLiteral("chamferL2Candidates"), static_cast<int>(contourCoarse.candidatesWithChamferPose.size()));
    output.insert(QStringLiteral("responseCandidates"), 0);
    output.insert(QStringLiteral("reportSaved"), reportSaved);
    output.insert(QStringLiteral("reportPath"), reportPath);
    QVariantList selectedOutput;
    for (const ContourRectangle* rectangle : selectedRectangles) {
        const Rectangle2f rect0 = mapRectangle2ByCorners(rectangle->rect2, preprocess.pyramid.geometry.level2ToLevel0);
        QVariantMap item;
        item.insert(QStringLiteral("contourId"), rectangle->contourId);
        item.insert(QStringLiteral("x"), rect0.center.x);
        item.insert(QStringLiteral("y"), rect0.center.y);
        item.insert(QStringLiteral("angleDeg"), rect0.angleDeg);
        selectedOutput.push_back(item);
    }
    output.insert(QStringLiteral("selectedRectangles"), selectedOutput);

    if (reportSaved) {
        lines << QStringLiteral("report=%1").arg(reportPath);
        m_shapeMatchDiagnostics = lines.join(QLatin1Char('\n'));
    } else {
        lines << QStringLiteral("report save failed=%1").arg(reportError);
        m_shapeMatchDiagnostics = lines.join(QLatin1Char('\n'));
    }

    setStatus(ok ? QStringLiteral("Selected contour ROI OK count=%1, report saved")
                       .arg(static_cast<int>(selectedRectangles.size()))
                       + QStringLiteral(": %1").arg(reportPath)
                 : QStringLiteral("Contour rectangles NG, report saved: %1").arg(reportPath));
    return output;
}

bool IntegratedDemoController::buildShapeTemplateV2FromCurrentModelRoi()
{
    return buildShapeTemplateV2FromCurrentModelRoiWithParams(QVariantMap());
}

bool IntegratedDemoController::buildShapeTemplateV2FromCurrentModelRoiWithParams(const QVariantMap& params)
{
    if (!m_display) {
        setStatus(QStringLiteral("Display not ready"));
        return false;
    }
    if (!hasCurrentImage()) {
        m_shapeMatchDiagnostics = QStringLiteral("ShapeMatchV2 build failed: image not ready");
        setStatus(m_shapeMatchDiagnostics);
        return false;
    }

    const QRectF roiF = m_display->modelRoi();
    const QRect roi = normalizedImageRect(roiF.x(), roiF.y(), roiF.width(), roiF.height(), currentImageSize());
    if (roi.width() < 16 || roi.height() < 16) {
        m_shapeMatchDiagnostics = QStringLiteral("ShapeMatchV2 build failed: ROI is too small");
        setStatus(m_shapeMatchDiagnostics);
        return false;
    }

    const cv::Mat gray0 = m_grayImage;
    if (gray0.empty()) {
        m_shapeMatchDiagnostics = QStringLiteral("ShapeMatchV2 build failed: input image must already be 8-bit grayscale");
        setStatus(m_shapeMatchDiagnostics);
        return false;
    }

    const VisionTools::Matching::ShapeMatchV2::Options options = uiShapeMatchV2Options(params);
    VisionTools::Matching::ShapeMatchV2::Detector detector(options);
    const cv::Mat templateImage = gray0(cv::Rect(roi.x(), roi.y(), roi.width(), roi.height())).clone();
    const cv::Mat rawTemplateMask = buildShapeMatchV2ForegroundMask(templateImage, params);
    const ShapeMatchV2Region largestRegion = largestShapeMatchV2Region(rawTemplateMask);
    const cv::Mat templateMask = largestRegion.valid ? largestRegion.mask : rawTemplateMask;
    QElapsedTimer timer;
    timer.start();
    const int templateId = detector.addTemplate(templateImage, templateMask);
    const qint64 elapsedMs = timer.elapsed();
    const bool ok = templateId >= 0 && !detector.templates().empty() && detector.templates().front().valid;
    if (ok) {
        m_shapeMatchV2Detector = detector;
        m_shapeTemplateV2Roi = roi;
    } else {
        m_shapeMatchV2Detector.clear();
        m_shapeTemplateV2Roi = {};
    }

    QStringList lines;
    lines << QStringLiteral("ShapeMatchV2 Template");
    lines << QStringLiteral("ok=%1").arg(ok ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("elapsedMs=%1").arg(elapsedMs);
    lines << QStringLiteral("roi=(%1,%2,%3,%4)").arg(roi.x()).arg(roi.y()).arg(roi.width()).arg(roi.height());
    lines << QStringLiteral("features=%1").arg(ok ? static_cast<int>(m_shapeMatchV2Detector.templates().front().features.size()) : 0);
    lines << QStringLiteral("numFeatures=%1 weak=%2 strong=%3 stride=%4 spreadT=%5 threshold=%6")
                 .arg(options.numFeatures)
                 .arg(options.weakThreshold)
                 .arg(options.strongThreshold)
                 .arg(options.stride)
                 .arg(options.spreadT)
                 .arg(options.similarityThreshold, 0, 'f', 1);
    lines << QStringLiteral("foregroundMaskNonZero=%1 largestArea=%2 largestContourPoints=%3")
                 .arg(rawTemplateMask.empty() ? 0 : cv::countNonZero(rawTemplateMask))
                 .arg(largestRegion.area)
                 .arg(static_cast<int>(largestRegion.contour.size()));
    if (ok) {
        const auto& templ = m_shapeMatchV2Detector.templates().front();
        lines << QStringLiteral("featureTl=(%1,%2) featureSize=(%3,%4)")
                     .arg(templ.tl.x)
                     .arg(templ.tl.y)
                     .arg(templ.width)
                     .arg(templ.height);
    }
    m_shapeMatchDiagnostics = lines.join(QLatin1Char('\n'));

    if (m_display) {
        const QString toolId = QString::fromLatin1(shapeMatchV2ToolId);
        m_display->clearToolGraphics(toolId);
        m_display->clearOverlayData(toolId);
        m_display->addToolRect(toolId,
                               QStringLiteral("shape_match_v2_template_roi"),
                               roi.x(),
                               roi.y(),
                               roi.width(),
                               roi.height(),
                               60,
                               180,
                               255);
        if (ok) {
            const auto& templ = m_shapeMatchV2Detector.templates().front();
            addShapeMatchV2ContourOverlay(m_display,
                                          toolId,
                                          largestRegion.contour,
                                          QPointF(roi.x(), roi.y()));
            if (largestRegion.valid && largestRegion.bbox.width > 0 && largestRegion.bbox.height > 0) {
                m_display->addToolRect(toolId,
                                       QStringLiteral("shape_match_v2_largest_region_bbox"),
                                       roi.x() + largestRegion.bbox.x,
                                       roi.y() + largestRegion.bbox.y,
                                       largestRegion.bbox.width,
                                       largestRegion.bbox.height,
                                       255,
                                       190,
                                       40);
            }
            m_display->addToolRect(toolId,
                                   QStringLiteral("shape_match_v2_feature_bbox"),
                                   roi.x() + templ.tl.x,
                                   roi.y() + templ.tl.y,
                                   templ.width,
                                   templ.height,
                                   80,
                                   220,
                                   120);
            const int maxOverlayFeatures = std::min<int>(static_cast<int>(templ.features.size()), 256);
            for (int i = 0; i < maxOverlayFeatures; ++i) {
                const auto& feature = templ.features[static_cast<size_t>(i)];
                m_display->addToolPointMarker(toolId,
                                              QStringLiteral("shape_match_v2_feature_%1").arg(i),
                                              roi.x() + templ.tl.x + feature.x,
                                              roi.y() + templ.tl.y + feature.y,
                                              80,
                                              220,
                                              120,
                                              5.0);
            }
        }
        m_display->addToolStatusText(toolId,
                                     roi.x(),
                                     roi.y() - 24.0,
                                     ok ? QStringLiteral("ShapeMatchV2 Template OK features=%1")
                                              .arg(static_cast<int>(m_shapeMatchV2Detector.templates().front().features.size()))
                                        : QStringLiteral("ShapeMatchV2 Template failed"),
                                     ok);
    }

    setStatus(ok ? QStringLiteral("ShapeMatchV2 template built: %1 features")
                       .arg(static_cast<int>(m_shapeMatchV2Detector.templates().front().features.size()))
                 : QStringLiteral("ShapeMatchV2 template build failed"));
    return ok;
}

QVariantMap IntegratedDemoController::runCoarseShapeMatchV2()
{
    return runCoarseShapeMatchV2WithParams(QVariantMap());
}

QVariantMap IntegratedDemoController::runCoarseShapeMatchV2WithParams(const QVariantMap& params)
{
    QVariantMap output;
    if (!hasCurrentImage()) {
        m_shapeMatchDiagnostics = QStringLiteral("ShapeMatchV2 coarse match failed: image not ready");
        setStatus(m_shapeMatchDiagnostics);
        output.insert(QStringLiteral("ok"), false);
        output.insert(QStringLiteral("message"), m_shapeMatchDiagnostics);
        return output;
    }
    if (m_shapeMatchV2Detector.templates().empty() || !m_shapeMatchV2Detector.templates().front().valid) {
        m_shapeMatchDiagnostics = QStringLiteral("ShapeMatchV2 coarse match failed: build model v2 first");
        setStatus(m_shapeMatchDiagnostics);
        output.insert(QStringLiteral("ok"), false);
        output.insert(QStringLiteral("message"), m_shapeMatchDiagnostics);
        return output;
    }

    const cv::Mat gray0 = m_grayImage;
    if (gray0.empty()) {
        m_shapeMatchDiagnostics = QStringLiteral("ShapeMatchV2 coarse match failed: input image must already be 8-bit grayscale");
        setStatus(m_shapeMatchDiagnostics);
        output.insert(QStringLiteral("ok"), false);
        output.insert(QStringLiteral("message"), m_shapeMatchDiagnostics);
        return output;
    }

    VisionTools::Matching::ShapeMatchV2::Options options = uiShapeMatchV2Options(params);
    m_shapeMatchV2Detector.setOptions(options);
    QElapsedTimer timer;
    timer.start();
    const VisionTools::Matching::ShapeMatchV2::Result result = m_shapeMatchV2Detector.match(gray0);
    const qint64 elapsedMs = timer.elapsed();
    const auto& templ = m_shapeMatchV2Detector.templates().front();

    QStringList lines;
    lines << QStringLiteral("ShapeMatchV2 Coarse Match");
    lines << QStringLiteral("ok=%1").arg(result.ok ? QStringLiteral("true") : QStringLiteral("false"));
    lines << QStringLiteral("message=%1").arg(QString::fromStdString(result.message));
    lines << QStringLiteral("elapsedMs=%1 detectorElapsedMs=%2").arg(elapsedMs).arg(result.elapsedMs, 0, 'f', 3);
    lines << QStringLiteral("matches=%1 threshold=%2 stride=%3 spreadT=%4")
                 .arg(static_cast<int>(result.matches.size()))
                 .arg(options.similarityThreshold, 0, 'f', 1)
                 .arg(options.stride)
                 .arg(options.spreadT);
    lines << QStringLiteral("templateFeatureTl=(%1,%2) featureSize=(%3,%4)")
                 .arg(templ.tl.x)
                 .arg(templ.tl.y)
                 .arg(templ.width)
                 .arg(templ.height);

    if (m_display) {
        const QString toolId = QString::fromLatin1(shapeMatchV2ToolId);
        m_display->clearToolGraphics(toolId);
        const int maxOverlayMatches = std::min<int>(static_cast<int>(result.matches.size()), 100);
        for (int i = 0; i < maxOverlayMatches; ++i) {
            const auto& match = result.matches[static_cast<size_t>(i)];
            const double centerX = match.position.x + templ.width * 0.5;
            const double centerY = match.position.y + templ.height * 0.5;
            m_display->addToolPointMarker(toolId,
                                          QStringLiteral("shape_match_v2_match_center_%1").arg(i),
                                          centerX,
                                          centerY,
                                          80,
                                          220,
                                          120,
                                          16.0);
            m_display->addToolRect(toolId,
                                   QStringLiteral("shape_match_v2_match_feature_bbox_%1").arg(i),
                                   match.position.x,
                                   match.position.y,
                                   templ.width,
                                   templ.height,
                                   80,
                                   220,
                                   120);
            m_display->addToolStatusText(toolId,
                                         match.position.x,
                                         std::max(0, match.position.y - 18),
                                         QStringLiteral("V2 %1 score=%2").arg(i).arg(match.similarity, 0, 'f', 1),
                                         true);
        }
    }

    QJsonObject report;
    report.insert(QStringLiteral("type"), QStringLiteral("ShapeMatchV2CoarseMatchReport"));
    report.insert(QStringLiteral("timestamp"), QDateTime::currentDateTime().toString(Qt::ISODateWithMs));
    report.insert(QStringLiteral("ok"), result.ok);
    report.insert(QStringLiteral("message"), QString::fromStdString(result.message));
    report.insert(QStringLiteral("elapsedMs"), elapsedMs);
    report.insert(QStringLiteral("detectorElapsedMs"), result.elapsedMs);
    report.insert(QStringLiteral("matchCount"), static_cast<int>(result.matches.size()));
    report.insert(QStringLiteral("templateRoi"), rectToJson(m_shapeTemplateV2Roi));
    report.insert(QStringLiteral("template"), templ.toJson());
    QJsonObject optionJson;
    optionJson.insert(QStringLiteral("numFeatures"), options.numFeatures);
    optionJson.insert(QStringLiteral("weakThreshold"), options.weakThreshold);
    optionJson.insert(QStringLiteral("strongThreshold"), options.strongThreshold);
    optionJson.insert(QStringLiteral("nmsKernelSize"), options.nmsKernelSize);
    optionJson.insert(QStringLiteral("spreadT"), options.spreadT);
    optionJson.insert(QStringLiteral("minFeatureDistance"), options.minFeatureDistance);
    optionJson.insert(QStringLiteral("stride"), options.stride);
    optionJson.insert(QStringLiteral("similarityThreshold"), options.similarityThreshold);
    report.insert(QStringLiteral("options"), optionJson);
    QJsonArray matches;
    for (const auto& match : result.matches) {
        QJsonObject item = match.toJson();
        item.insert(QStringLiteral("featureCenterX"), match.position.x + templ.width * 0.5);
        item.insert(QStringLiteral("featureCenterY"), match.position.y + templ.height * 0.5);
        item.insert(QStringLiteral("fullTemplateTopLeftX"), match.position.x - templ.tl.x);
        item.insert(QStringLiteral("fullTemplateTopLeftY"), match.position.y - templ.tl.y);
        matches.append(item);
    }
    report.insert(QStringLiteral("matches"), matches);
    const QString reportPath = defaultShapeMatchV2ReportPath();
    QString reportError;
    const bool reportSaved = saveJsonObject(reportPath, report, &reportError);
    lines << (reportSaved ? QStringLiteral("report=%1").arg(reportPath)
                          : QStringLiteral("report save failed=%1").arg(reportError));
    m_shapeMatchDiagnostics = lines.join(QLatin1Char('\n'));

    output.insert(QStringLiteral("ok"), result.ok);
    output.insert(QStringLiteral("message"), QString::fromStdString(result.message));
    output.insert(QStringLiteral("matches"), static_cast<int>(result.matches.size()));
    output.insert(QStringLiteral("reportSaved"), reportSaved);
    output.insert(QStringLiteral("reportPath"), reportPath);
    setStatus(result.ok ? QStringLiteral("ShapeMatchV2 coarse match: %1 matches, report saved: %2")
                              .arg(static_cast<int>(result.matches.size()))
                              .arg(reportPath)
                        : QStringLiteral("ShapeMatchV2 coarse match failed: %1").arg(QString::fromStdString(result.message)));
    return output;
}

QString IntegratedDemoController::lastShapeMatchDiagnostics() const
{
    return m_shapeMatchDiagnostics;
}

void IntegratedDemoController::clearShapeMatchGraphics()
{
    if (m_display) {
        m_display->clearToolGraphics(QString::fromLatin1(shapeMatchToolId));
        m_display->clearToolGraphics(QString::fromLatin1(shapeMatchV2ToolId));
        m_display->clearOverlayData(QString::fromLatin1(shapeMatchToolId));
        m_display->clearOverlayData(QString::fromLatin1(shapeMatchV2ToolId));
    }
    m_shapeMatchDiagnostics.clear();
    setStatus(QStringLiteral("Shape match graphics cleared"));
}

QString IntegratedDemoController::runDependencySelfTest()
{
    const QString diagnostics = VisionTools::Backend::DependencySelfTest::run();
    qDebug().noquote() << diagnostics;
    setStatus(QStringLiteral("Dependency self test completed"));
    return diagnostics;
}

QImage IntegratedDemoController::createSyntheticImage() const
{
    constexpr int width = 800;
    constexpr int height = 600;
    QImage image(width, height, QImage::Format_Grayscale8);

    const double lineAngleRad = lineAngleDeg * pi / 180.0;
    const double nx = -std::sin(lineAngleRad);
    const double ny = std::cos(lineAngleRad);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> noise(-4, 4);

    for (int y = 0; y < height; ++y) {
        uchar* row = image.scanLine(y);
        for (int x = 0; x < width; ++x) {
            const double lineDistance = (x - lineCenterX) * nx + (y - lineCenterY) * ny;
            int value = lineDistance < 0.0 ? 45 : 180;

            const double dx = x - circleCenterX;
            const double dy = y - circleCenterY;
            const double circleDistance = std::sqrt(dx * dx + dy * dy);
            if (circleDistance < circleRadius) {
                value = 55;
            }

            row[x] = static_cast<uchar>(std::clamp(value + noise(rng), 0, 255));
        }
    }

    return image;
}

QImage IntegratedDemoController::createCircleRegressionImage() const
{
    constexpr int width = 800;
    constexpr int height = 600;
    QImage image(width, height, QImage::Format_Grayscale8);

    for (int y = 0; y < height; ++y) {
        uchar* row = image.scanLine(y);
        for (int x = 0; x < width; ++x) {
            const double dx = x - regressionCircleCenterX;
            const double dy = y - regressionCircleCenterY;
            const double distance = std::sqrt(dx * dx + dy * dy);
            row[x] = distance <= regressionCircleRadius ? 200 : 50;
        }
    }

    return image;
}

QImage IntegratedDemoController::createEllipseImage() const
{
    constexpr int width = 800;
    constexpr int height = 600;
    QImage image(width, height, QImage::Format_Grayscale8);

    const double theta = ellipseAngleDeg * pi / 180.0;
    const double c = std::cos(theta);
    const double s = std::sin(theta);

    std::mt19937 rng(31);
    std::uniform_int_distribution<int> noise(-4, 4);

    for (int y = 0; y < height; ++y) {
        uchar* row = image.scanLine(y);
        for (int x = 0; x < width; ++x) {
            const double dx = x - ellipseCenterX;
            const double dy = y - ellipseCenterY;
            const double xLocal = c * dx + s * dy;
            const double yLocal = -s * dx + c * dy;
            const double implicit = xLocal * xLocal / (ellipseRadiusA * ellipseRadiusA)
                                  + yLocal * yLocal / (ellipseRadiusB * ellipseRadiusB);
            int value = implicit <= 1.0 ? 200 : 50;

            const bool gap = implicit > 0.96 && implicit < 1.05 && xLocal > -80.0 && xLocal < -35.0 && yLocal > 55.0;
            if (gap) {
                value = 50;
            }

            const bool distractor = implicit > 1.15 && implicit < 1.22 && xLocal > 60.0 && xLocal < 120.0 && yLocal < -20.0;
            if (distractor) {
                value = 200;
            }

            const bool strongOutlierEdge = std::abs(xLocal - ellipseRadiusA - 22.0) < 2.5 && yLocal > -60.0 && yLocal < 55.0;
            if (strongOutlierEdge) {
                value = 200;
            }

            row[x] = static_cast<uchar>(std::clamp(value + noise(rng), 0, 255));
        }
    }

    return image;
}

QString IntegratedDemoController::localFilePath(const QString& pathOrUrl) const
{
    const QUrl url(pathOrUrl);
    if (url.isLocalFile()) {
        return url.toLocalFile();
    }
    return pathOrUrl;
}

void IntegratedDemoController::createSyntheticCircleCalipers()
{
    if (!m_display) {
        return;
    }

    m_display->createEditableCircleCalipers(QString::fromLatin1(findCircleCalipersToolId),
                                            circleCenterX,
                                            circleCenterY,
                                            circleRadius,
                                            48.0,
                                            120.0,
                                            48);
}

void IntegratedDemoController::createRegressionCircleCalipers()
{
    if (!m_display) {
        return;
    }

    m_display->createEditableCircleCalipers(QString::fromLatin1(findCircleCalipersToolId),
                                            regressionCircleCenterX,
                                            regressionCircleCenterY,
                                            regressionCircleRadius,
                                            8.0,
                                            40.0,
                                            36);
}

void IntegratedDemoController::runFindCircleRegressionInternal(bool robustOff, const QString& label)
{
    if (!m_display) {
        setStatus(QStringLiteral("Display not ready"));
        return;
    }

    setCurrentImage(createCircleRegressionImage());
    m_imageKind = DemoImageKind::CircleSynthetic;
    m_display->setKeepViewTransformOnNewImage(false);
    m_display->setAutoFitOnNewImage(true);
    updateDisplayImage();
    m_display->fitToWindow();
    m_display->clearAllToolGraphics();
    createRegressionCircleCalipers();

    VisionTools::CircleSearchRegion region;
    region.centerX = regressionCircleCenterX;
    region.centerY = regressionCircleCenterY;
    region.radius = regressionCircleRadius;
    region.searchLength = 40.0;
    region.caliperWidth = 8.0;
    region.startAngleDeg = 0.0;
    region.spanAngleDeg = 360.0;
    region.caliperCount = 36;
    region.searchDirection = VisionTools::CircleSearchDirection::Outward;

    VisionTools::FindCircleParams params;
    params.caliperParams.sampleCount = 161;
    params.caliperParams.projectionCount = 9;
    params.caliperParams.smoothingSigma = 1.0;
    params.caliperParams.minResponse = 5.0;
    params.caliperParams.polarity = VisionTools::EdgePolarity::Any;
    params.caliperParams.selection = VisionTools::EdgeSelection::NearestToExpected;
    params.caliperParams.expectedPosition1D = 0.0;
    params.caliperParams.maxPositionDeviation = 10.0;
    params.caliperParams.allowFallbackSelection = false;
    params.caliperParams.enableSubpixel = true;
    params.fitParams.maxResidual = 3.0;
    params.fitParams.minInlierCount = 12;
    params.fitParams.maxIterations = 20;
    params.fitParams.damping = 1.0e-3;
    params.fitParams.ransacResidual = 4.0;
    params.fitParams.huberDelta = 2.0;
    if (robustOff) {
        params.fitParams.enableRansac = false;
        params.fitParams.enableHuber = false;
    }
    params.minEdgeResponse = 5.0;

    VisionTools::FindCircleTool tool;
    tool.setParams(params);
    const VisionTools::FindCircleResult result = tool.run(VisionTools::ImageView(currentImageView()), region);

    ToolResultDisplayAdapter::showFindCircle(m_display, QStringLiteral("FindCircle_1"), region, result);

    const double dx = result.fitResult.circle.centerX - regressionCircleCenterX;
    const double dy = result.fitResult.circle.centerY - regressionCircleCenterY;
    const double centerError = std::sqrt(dx * dx + dy * dy);
    const double radiusError = result.fitResult.circle.radius - regressionCircleRadius;

    auto isSamePoint = [](const VisionTools::EdgePoint& a, const VisionTools::EdgePoint& b) {
        return std::abs(a.x - b.x) < 1.0e-6 && std::abs(a.y - b.y) < 1.0e-6;
    };
    auto containsPoint = [&](const std::vector<VisionTools::EdgePoint>& points, const VisionTools::EdgePoint& edge) {
        return std::any_of(points.begin(), points.end(), [&](const VisionTools::EdgePoint& point) {
            return isSamePoint(point, edge);
        });
    };

    QStringList lines;
    lines << QStringLiteral("FindCircle %1").arg(label);
    lines << QStringLiteral("Expected: center=(400.000,300.000), radius=120.000");
    lines << QStringLiteral("Fitted: center=(%1,%2), radius=%3")
                 .arg(result.fitResult.circle.centerX, 0, 'f', 3)
                 .arg(result.fitResult.circle.centerY, 0, 'f', 3)
                 .arg(result.fitResult.circle.radius, 0, 'f', 3);
    lines << QStringLiteral("Error: center=%1 px, dx=%2, dy=%3, radius=%4")
                 .arg(centerError, 0, 'f', 3)
                 .arg(dx, 0, 'f', 3)
                 .arg(dy, 0, 'f', 3)
                 .arg(radiusError, 0, 'f', 3);
    lines << QStringLiteral("Fit: ok=%1, message=%2, rms=%3, max=%4, inliers=%5, outliers=%6, score=%7")
                 .arg(result.ok ? QStringLiteral("true") : QStringLiteral("false"))
                 .arg(result.message)
                 .arg(result.fitResult.rmsError, 0, 'f', 3)
                 .arg(result.fitResult.maxError, 0, 'f', 3)
                 .arg(static_cast<int>(result.fitResult.inlierPoints.size()))
                 .arg(static_cast<int>(result.fitResult.outlierPoints.size()))
                 .arg(result.fitResult.score, 0, 'f', 3);
    lines << QStringLiteral("Params: searchLength=40, projectionWidth=8, polarity=Any, selection=Strongest, searchDirection=Outward, RANSAC=%1, Huber=%2")
                 .arg(params.fitParams.enableRansac ? QStringLiteral("on") : QStringLiteral("off"))
                 .arg(params.fitParams.enableHuber ? QStringLiteral("on") : QStringLiteral("off"));
    lines << QStringLiteral("Calipers:");

    for (size_t i = 0; i < result.calipers.size(); ++i) {
        const VisionTools::CaliperRegion& caliper = result.calipers[i];
        const VisionTools::CaliperResult* caliperResult = i < result.caliperResults.size() ? &result.caliperResults[i] : nullptr;
        const bool valid = caliperResult && caliperResult->ok && !caliperResult->selectedEdges.empty();
        VisionTools::EdgePoint edge;
        if (valid) {
            edge = caliperResult->selectedEdges.front();
        }
        const double residual = valid
            ? std::sqrt((edge.x - result.fitResult.circle.centerX) * (edge.x - result.fitResult.circle.centerX)
                        + (edge.y - result.fitResult.circle.centerY) * (edge.y - result.fitResult.circle.centerY))
                  - result.fitResult.circle.radius
            : 0.0;
        const bool inlier = valid && containsPoint(result.fitResult.inlierPoints, edge);
        const bool outlier = valid && containsPoint(result.fitResult.outlierPoints, edge);
        lines << QStringLiteral("#%1 caliper=(%2,%3) dir=%4 edge=(%5,%6) response=%7 pos1D=%8 residual=%9 valid=%10 inlier=%11 outlier=%12")
                     .arg(static_cast<int>(i), 2)
                     .arg(caliper.centerX, 0, 'f', 3)
                     .arg(caliper.centerY, 0, 'f', 3)
                     .arg(caliper.angleDeg, 0, 'f', 3)
                     .arg(valid ? edge.x : 0.0, 0, 'f', 3)
                     .arg(valid ? edge.y : 0.0, 0, 'f', 3)
                     .arg(valid ? edge.response : 0.0, 0, 'f', 3)
                     .arg(valid ? edge.position1D : 0.0, 0, 'f', 3)
                     .arg(residual, 0, 'f', 3)
                     .arg(valid ? QStringLiteral("true") : QStringLiteral("false"))
                     .arg(inlier ? QStringLiteral("true") : QStringLiteral("false"))
                     .arg(outlier ? QStringLiteral("true") : QStringLiteral("false"));
    }

    m_circleDiagnostics = lines.join(QLatin1Char('\n'));
    qDebug().noquote() << m_circleDiagnostics;

    setStatus(QStringLiteral("%1 %2 centerError=%3 radiusError=%4 rms=%5 in/out=%6/%7")
                  .arg(label)
                  .arg(result.ok ? QStringLiteral("OK") : QStringLiteral("NG"))
                  .arg(centerError, 0, 'f', 3)
                  .arg(radiusError, 0, 'f', 3)
                  .arg(result.fitResult.rmsError, 0, 'f', 3)
                  .arg(static_cast<int>(result.fitResult.inlierPoints.size()))
                  .arg(static_cast<int>(result.fitResult.outlierPoints.size())));
}

QString IntegratedDemoController::saveSingleCaliperDiagnosticsToFile() const
{
    if (m_singleCaliperDiagnostics.isEmpty()) {
        return {};
    }

    QDir outputDir(QCoreApplication::applicationDirPath());
    if (!outputDir.exists(QStringLiteral("single_caliper_debug"))
        && !outputDir.mkpath(QStringLiteral("single_caliper_debug"))) {
        return {};
    }

    if (!outputDir.cd(QStringLiteral("single_caliper_debug"))) {
        return {};
    }

    const QString fileName = QStringLiteral("single_caliper_%1.txt")
                                 .arg(QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss_zzz")));
    const QString filePath = outputDir.filePath(fileName);

    QFile file(filePath);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
        return {};
    }
    if (file.write(m_singleCaliperDiagnostics.toUtf8()) < 0) {
        return {};
    }

    return QDir::toNativeSeparators(filePath);
}

void IntegratedDemoController::setStatus(const QString& status)
{
    if (m_status == status) {
        return;
    }
    m_status = status;
    emit statusChanged();
}

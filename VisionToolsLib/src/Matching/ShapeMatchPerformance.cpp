#include "VisionTools/Matching/ShapeMatchPerformance.h"

#include "VisionTools/Matching/ContourCoarseMatcher.h"
#include "VisionTools/Matching/ImagePreprocessor.h"
#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QDateTime>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QMap>
#include <QSaveFile>
#include <QTextStream>
#include <QtGlobal>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <sstream>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr double kEps = 1.0e-9;

double clamp01(double value)
{
    if (!std::isfinite(value)) {
        return 0.0;
    }
    return std::max(0.0, std::min(1.0, value));
}

QJsonArray phasesToJson(const std::vector<PhaseTiming>& phases)
{
    QJsonArray array;
    for (const auto& phase : phases) {
        array.append(phase.toJson());
    }
    return array;
}

QJsonArray accuracyToJson(const std::vector<ShapeMatchAccuracyMetrics>& accuracy)
{
    QJsonArray array;
    for (const auto& item : accuracy) {
        array.append(item.toJson());
    }
    return array;
}

QJsonArray profilesToJson(const std::vector<ShapeMatchRunProfile>& profiles)
{
    QJsonArray array;
    for (const auto& profile : profiles) {
        array.append(profile.toJson());
    }
    return array;
}

QString csvEscape(const QString& value)
{
    QString out = value;
    out.replace('"', "\"\"");
    if (out.contains(',') || out.contains('"') || out.contains('\n') || out.contains('\r')) {
        out = '"' + out + '"';
    }
    return out;
}

double phaseElapsed(const ShapeMatchRunProfile& profile, const QString& name)
{
    for (const auto& phase : profile.phases) {
        if (phase.phaseName == name) {
            return phase.elapsedMs;
        }
    }
    return 0.0;
}

void tuneFastSyntheticParams(ShapeMatchParams& params)
{
    params.normalize();
    params.enableDebug = false;
    params.segmentation.candidateMaskSource = CandidateMaskSource::EdgeStrength;
    params.segmentation.thresholdLow = 20;
    params.segmentation.thresholdHigh = 255;
    params.segmentation.morphOpenSize = 0;
    params.segmentation.morphCloseSize = 0;
    params.candidateFilter.foregroundAreaRatioMin = 0.05;
    params.candidateFilter.foregroundAreaRatioMax = 20.0;
    params.candidateFilter.bboxAreaRatioMin = 0.05;
    params.candidateFilter.bboxAreaRatioMax = 20.0;
    params.candidateFilter.aspectRatioMin = 0.05;
    params.candidateFilter.aspectRatioMax = 20.0;
    params.candidateFilter.areaFilterMode = CandidateAreaFilterMode::Disabled;
    params.candidateFilter.enableFillRatioFilter = false;
    params.candidateFilter.allowLargeComponentForIntersectionSearch = false;
    params.candidateFilter.maxCandidates = 8;
    params.roi.fixedPadding = 16;
    params.roi.paddingRatio = 0.08;
    params.response.coarseAngleStepDeg = 45;
    params.response.fineAngleStepDeg = 30;
    params.response.fineAngleRangeDeg = 30;
    params.response.fineAngleRangeDeg = 5;
    params.response.maxTemplatePointsForResponse = 120;
    params.response.keepBestResponseMap = false;
    params.lm.iterations = 3;
    params.lm.minInlierRatio = 0.1;
    params.lm.maxRmsError = 12.0;
    params.lm.minLmPoints = 8;
    params.lm.maxTemplatePointsForRefine = 160;
    params.normalize();
}

void drawShape(cv::Mat& image, cv::Mat& mask, SyntheticShapeType type, uchar gray)
{
    const int w = image.cols;
    const int h = image.rows;
    const cv::Point c(w / 2, h / 2);
    const int thick = std::max(6, std::min(w, h) / 5);
    const cv::Scalar object(gray);
    const cv::Scalar white(255);

    auto fillRect = [&](const cv::Rect& r) {
        const cv::Rect clipped = r & cv::Rect(0, 0, w, h);
        if (!clipped.empty()) {
            cv::rectangle(image, clipped, object, cv::FILLED);
            cv::rectangle(mask, clipped, white, cv::FILLED);
        }
    };

    switch (type) {
    case SyntheticShapeType::Rectangle:
        fillRect(cv::Rect(w / 5, h / 4, 3 * w / 5, h / 2));
        break;
    case SyntheticShapeType::Cross:
        fillRect(cv::Rect(c.x - thick / 2, h / 6, thick, 2 * h / 3));
        fillRect(cv::Rect(w / 6, c.y - thick / 2, 2 * w / 3, thick));
        break;
    case SyntheticShapeType::Ring:
        cv::circle(image, c, std::min(w, h) / 3, object, cv::FILLED);
        cv::circle(image, c, std::min(w, h) / 6, cv::Scalar(20), cv::FILLED);
        cv::circle(mask, c, std::min(w, h) / 3, white, cv::FILLED);
        cv::circle(mask, c, std::min(w, h) / 6, cv::Scalar(0), cv::FILLED);
        break;
    case SyntheticShapeType::Triangle: {
        std::vector<cv::Point> pts{{c.x, h / 6}, {w / 6, 5 * h / 6}, {5 * w / 6, 2 * h / 3}};
        cv::fillConvexPoly(image, pts, object);
        cv::fillConvexPoly(mask, pts, white);
        break;
    }
    case SyntheticShapeType::Arrow: {
        std::vector<cv::Point> pts{{w / 6, c.y - thick / 2}, {3 * w / 5, c.y - thick / 2}, {3 * w / 5, h / 5},
                                   {5 * w / 6, c.y}, {3 * w / 5, 4 * h / 5}, {3 * w / 5, c.y + thick / 2},
                                   {w / 6, c.y + thick / 2}};
        cv::fillPoly(image, std::vector<std::vector<cv::Point>>{pts}, object);
        cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{pts}, white);
        break;
    }
    case SyntheticShapeType::LShape:
    case SyntheticShapeType::CustomTemplate:
    default:
        fillRect(cv::Rect(w / 5, h / 6, thick, 2 * h / 3));
        fillRect(cv::Rect(w / 5, 2 * h / 3, 3 * w / 5, thick));
        fillRect(cv::Rect(w / 2, h / 2, thick, thick)); // small asymmetric spur.
        break;
    }
}

void pastePatch(cv::Mat& dst, const cv::Mat& patch, const cv::Mat& mask, const cv::Point2f& center)
{
    const int x0 = static_cast<int>(std::round(center.x - patch.cols * 0.5f));
    const int y0 = static_cast<int>(std::round(center.y - patch.rows * 0.5f));
    const cv::Rect dstRect(0, 0, dst.cols, dst.rows);
    const cv::Rect patchRect(x0, y0, patch.cols, patch.rows);
    const cv::Rect clipped = patchRect & dstRect;
    if (clipped.empty()) {
        return;
    }

    const cv::Rect srcRect(clipped.x - x0, clipped.y - y0, clipped.width, clipped.height);
    patch(srcRect).copyTo(dst(clipped), mask(srcRect));
}

cv::Mat makeRotated(const cv::Mat& src, double angleDeg, uchar borderValue)
{
    const cv::Point2f center((src.cols - 1) * 0.5f, (src.rows - 1) * 0.5f);
    const cv::Mat m = cv::getRotationMatrix2D(center, angleDeg, 1.0);
    cv::Mat out;
    cv::warpAffine(src, out, m, src.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(borderValue));
    return out;
}

} // namespace

ValidationResult ShapeMatchOptimizationOptions::validate() const
{
    ValidationResult result;
    if (precomputeAngleStepDeg <= 0.0 || !std::isfinite(precomputeAngleStepDeg)) {
        result.addError("precomputeAngleStepDeg must be positive");
    }
    if (minCandidatesForParallel < 1) {
        result.addError("minCandidatesForParallel must be >= 1");
    }
    if (maxThreads < 0) {
        result.addError("maxThreads must be >= 0");
    }
    const int backendCount = (useOpenCvParallelFor ? 1 : 0) + (useQtConcurrent ? 1 : 0) + (useStdParallel ? 1 : 0);
    if (backendCount > 1) {
        result.addError("only one parallel backend can be enabled");
    }
    if (parallelizeCandidates && backendCount == 0) {
        result.addWarning("parallelizeCandidates is enabled but no backend is selected; runner will stay serial");
    }
    return result;
}

QJsonObject ShapeMatchOptimizationOptions::toJson() const
{
    QJsonObject obj;
    obj["enabled"] = enabled;
    obj["disableDebugDataForRuntime"] = disableDebugDataForRuntime;
    obj["skipBestResponseMap"] = skipBestResponseMap;
    obj["reuseBuffers"] = reuseBuffers;
    obj["parallelizeCandidates"] = parallelizeCandidates;
    obj["minCandidatesForParallel"] = minCandidatesForParallel;
    obj["maxThreads"] = maxThreads;
    obj["precomputeRotatedTemplatePoints"] = precomputeRotatedTemplatePoints;
    obj["precomputeAngleStepDeg"] = precomputeAngleStepDeg;
    obj["precomputeResponseKernels"] = precomputeResponseKernels;
    obj["cacheOrientationBinnedDistanceMaps"] = cacheOrientationBinnedDistanceMaps;
    obj["optimizeTemplatePointSampling"] = optimizeTemplatePointSampling;
    obj["optimizeRefinePointSampling"] = optimizeRefinePointSampling;
    obj["enableEarlyReject"] = enableEarlyReject;
    obj["enableAngleEarlyExit"] = enableAngleEarlyExit;
    obj["useOpenCvParallelFor"] = useOpenCvParallelFor;
    obj["useQtConcurrent"] = useQtConcurrent;
    obj["useStdParallel"] = useStdParallel;
    obj["collectDetailedStats"] = collectDetailedStats;
    return obj;
}

QJsonObject PhaseTiming::toJson() const
{
    QJsonObject obj;
    obj["phaseName"] = phaseName;
    obj["elapsedMs"] = elapsedMs;
    obj["candidateCountIn"] = candidateCountIn;
    obj["candidateCountOut"] = candidateCountOut;
    obj["rejectedCount"] = rejectedCount;
    obj["imageWidth"] = imageWidth;
    obj["imageHeight"] = imageHeight;
    obj["templatePointCount"] = templatePointCount;
    obj["roiEdgePointCount"] = roiEdgePointCount;
    obj["angleCount"] = angleCount;
    obj["responseMapCount"] = responseMapCount;
    obj["lmIterationCount"] = lmIterationCount;
    obj["extra"] = QJsonObject::fromVariantMap(extra);
    return obj;
}

QJsonObject ShapeMatchRunProfile::toJson() const
{
    QJsonObject obj;
    obj["caseId"] = caseId;
    obj["caseName"] = caseName;
    obj["totalElapsedMs"] = totalElapsedMs;
    obj["rawCandidateCount"] = rawCandidateCount;
    obj["filteredCandidateCount"] = filteredCandidateCount;
    obj["roiEdgeCandidateCount"] = roiEdgeCandidateCount;
    obj["responseCandidateCount"] = responseCandidateCount;
    obj["refinedCandidateCount"] = refinedCandidateCount;
    obj["finalCandidateCount"] = finalCandidateCount;
    obj["matchResult"] = matchResult.toJson();
    obj["metadata"] = QJsonObject::fromVariantMap(metadata);
    obj["phases"] = phasesToJson(phases);
    return obj;
}

QJsonObject ShapeMatchAccuracyMetrics::toJson() const
{
    QJsonObject obj;
    obj["caseId"] = caseId;
    obj["expectedHasTarget"] = expectedHasTarget;
    obj["detected"] = detected;
    obj["truePositive"] = truePositive;
    obj["falsePositive"] = falsePositive;
    obj["falseNegative"] = falseNegative;
    obj["trueNegative"] = trueNegative;
    obj["centerErrorPx"] = centerErrorPx;
    obj["angleErrorDeg"] = angleErrorDeg;
    obj["finalScore"] = finalScore;
    obj["responseScore"] = responseScore;
    obj["refineScore"] = refineScore;
    obj["rmsError"] = rmsError;
    obj["inlierRatio"] = inlierRatio;
    obj["poseWithinTolerance"] = poseWithinTolerance;
    obj["failureReason"] = failureReason;
    obj["extra"] = QJsonObject::fromVariantMap(extra);
    return obj;
}

QJsonObject ShapeMatchBenchmarkSummary::toJson() const
{
    QJsonObject obj;
    obj["caseCount"] = caseCount;
    obj["truePositiveCount"] = truePositiveCount;
    obj["falsePositiveCount"] = falsePositiveCount;
    obj["falseNegativeCount"] = falseNegativeCount;
    obj["trueNegativeCount"] = trueNegativeCount;
    obj["detectionRate"] = detectionRate;
    obj["falsePositiveRate"] = falsePositiveRate;
    obj["falseNegativeRate"] = falseNegativeRate;
    obj["meanCenterErrorPx"] = meanCenterErrorPx;
    obj["medianCenterErrorPx"] = medianCenterErrorPx;
    obj["p95CenterErrorPx"] = p95CenterErrorPx;
    obj["meanAngleErrorDeg"] = meanAngleErrorDeg;
    obj["medianAngleErrorDeg"] = medianAngleErrorDeg;
    obj["p95AngleErrorDeg"] = p95AngleErrorDeg;
    obj["meanRuntimeMs"] = meanRuntimeMs;
    obj["medianRuntimeMs"] = medianRuntimeMs;
    obj["p95RuntimeMs"] = p95RuntimeMs;
    obj["p99RuntimeMs"] = p99RuntimeMs;
    obj["phaseRuntimeStats"] = QJsonObject::fromVariantMap(phaseRuntimeStats);
    return obj;
}

QJsonObject ShapeMatchBenchmarkReport::toJson() const
{
    QJsonObject obj;
    obj["reportId"] = reportId;
    obj["timestamp"] = timestamp;
    QJsonObject build;
    build["gitCommit"] = gitCommit;
    build["buildType"] = buildType;
    build["compilerInfo"] = compilerInfo;
    build["qtVersion"] = qtVersion;
    build["opencvVersion"] = opencvVersion;
    obj["build"] = build;
    obj["params"] = params.toJson();
    obj["optimizationOptions"] = optimizationOptions.toJson();
    obj["summary"] = summary.toJson();
    obj["profiles"] = profilesToJson(profiles);
    obj["accuracy"] = accuracyToJson(accuracy);
    return obj;
}

bool ShapeMatchBenchmarkReport::saveJson(const QString& path, QString* errorMessage) const
{
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        if (errorMessage) {
            *errorMessage = "cannot write json report: " + file.errorString();
        }
        return false;
    }
    file.write(QJsonDocument(toJson()).toJson(QJsonDocument::Indented));
    if (!file.commit()) {
        if (errorMessage) {
            *errorMessage = "cannot commit json report: " + file.errorString();
        }
        return false;
    }
    return true;
}

bool ShapeMatchBenchmarkReport::saveCsv(const QString& path, QString* errorMessage) const
{
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
        if (errorMessage) {
            *errorMessage = "cannot write csv report: " + file.errorString();
        }
        return false;
    }

    QTextStream out(&file);
    out << "caseId,caseName,expectedHasTarget,detected,tp,fp,fn,tn,centerErrorPx,angleErrorDeg,finalScore,totalElapsedMs,"
           "templateBuildMs,preprocessMs,candidateGenerationMs,candidateFilterMs,roiEdgeMs,responseMs,refineMs,finalizeMs,"
           "rawCandidates,filteredCandidates,responseCandidates,refinedCandidates,finalCandidates\n";
    const int n = static_cast<int>(std::min(profiles.size(), accuracy.size()));
    for (int i = 0; i < n; ++i) {
        const auto& p = profiles[static_cast<std::size_t>(i)];
        const auto& a = accuracy[static_cast<std::size_t>(i)];
        out << csvEscape(p.caseId) << ',' << csvEscape(p.caseName) << ','
            << (a.expectedHasTarget ? 1 : 0) << ',' << (a.detected ? 1 : 0) << ','
            << (a.truePositive ? 1 : 0) << ',' << (a.falsePositive ? 1 : 0) << ','
            << (a.falseNegative ? 1 : 0) << ',' << (a.trueNegative ? 1 : 0) << ','
            << a.centerErrorPx << ',' << a.angleErrorDeg << ',' << a.finalScore << ',' << p.totalElapsedMs << ','
            << phaseElapsed(p, "templateBuild") << ',' << phaseElapsed(p, "preprocess") << ','
            << phaseElapsed(p, "candidateGeneration") << ',' << phaseElapsed(p, "candidateFilter") << ','
            << phaseElapsed(p, "roiEdgeExtraction") << ',' << phaseElapsed(p, "responseSearch") << ','
            << phaseElapsed(p, "poseRefine") << ',' << phaseElapsed(p, "finalSelection") << ','
            << p.rawCandidateCount << ',' << p.filteredCandidateCount << ',' << p.responseCandidateCount << ','
            << p.refinedCandidateCount << ',' << p.finalCandidateCount << '\n';
    }
    if (!file.commit()) {
        if (errorMessage) {
            *errorMessage = "cannot commit csv report: " + file.errorString();
        }
        return false;
    }
    return true;
}

ScopedPhaseTimer::ScopedPhaseTimer(const QString& phaseName, ShapeMatchRunProfile* profile)
    : profile_(profile), start_(std::chrono::steady_clock::now())
{
    if (profile_) {
        profile_->phases.push_back(PhaseTiming{});
        index_ = profile_->phases.size() - 1;
        profile_->phases[index_].phaseName = phaseName;
    }
}

ScopedPhaseTimer::~ScopedPhaseTimer()
{
    if (!profile_ || index_ >= profile_->phases.size()) {
        return;
    }
    const auto end = std::chrono::steady_clock::now();
    profile_->phases[index_].elapsedMs =
        std::chrono::duration<double, std::milli>(end - start_).count();
}

PhaseTiming& ScopedPhaseTimer::timing()
{
    return profile_->phases[index_];
}

double mean(const std::vector<double>& values)
{
    if (values.empty()) {
        return 0.0;
    }
    return std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
}

double median(std::vector<double> values)
{
    return percentile(std::move(values), 50.0);
}

double percentile(std::vector<double> values, double p)
{
    values.erase(std::remove_if(values.begin(), values.end(), [](double v) { return !std::isfinite(v); }), values.end());
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double clamped = std::max(0.0, std::min(100.0, p));
    const double pos = (clamped / 100.0) * static_cast<double>(values.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const auto hi = static_cast<std::size_t>(std::ceil(pos));
    if (lo == hi) {
        return values[lo];
    }
    const double alpha = pos - static_cast<double>(lo);
    return values[lo] * (1.0 - alpha) + values[hi] * alpha;
}

ShapeMatchTestCase ShapeMatchSyntheticData::generateSyntheticCase(const SyntheticCaseOptions& options)
{
    ShapeMatchTestCase testCase;
    testCase.id = options.id.isEmpty() ? QStringLiteral("synthetic") : options.id;
    testCase.name = options.name.isEmpty() ? testCase.id : options.name;
    testCase.params = options.params;
    testCase.params.normalize();

    const uchar bg = static_cast<uchar>(std::clamp(options.backgroundGray, 0.0, 255.0));
    const uchar fg = static_cast<uchar>(std::clamp(options.objectGray, 0.0, 255.0));
    testCase.templateImage = cv::Mat(options.templateSize, CV_8UC1, cv::Scalar(bg));
    testCase.templateMask = cv::Mat(options.templateSize, CV_8UC1, cv::Scalar(0));
    drawShape(testCase.templateImage, testCase.templateMask, options.shapeType, fg);
    testCase.templateRoi = cv::Rect(0, 0, options.templateSize.width, options.templateSize.height);

    testCase.inputImage = cv::Mat(options.imageSize, CV_8UC1, cv::Scalar(bg));
    cv::RNG rng(options.randomSeed);
    if (options.backgroundTextureStrength > 0.0) {
        cv::Mat texture(options.imageSize, CV_8SC1);
        rng.fill(texture, cv::RNG::NORMAL, 0.0, options.backgroundTextureStrength);
        cv::Mat tmp16;
        testCase.inputImage.convertTo(tmp16, CV_16S);
        tmp16 += texture;
        tmp16.convertTo(testCase.inputImage, CV_8U);
    }

    Pose2D pose = options.pose0;
    if (!pose.valid) {
        pose.x = options.imageSize.width * 0.5;
        pose.y = options.imageSize.height * 0.5;
        pose.angleDeg = 0.0;
        pose.valid = true;
    }
    pose.angleDeg = Geometry::normalizeAngleDeg(pose.angleDeg);

    if (options.hasTarget) {
        const cv::Mat rotated = makeRotated(testCase.templateImage, pose.angleDeg, bg);
        const cv::Mat rotatedMask = makeRotated(testCase.templateMask, pose.angleDeg, 0);
        pastePatch(testCase.inputImage, rotated, rotatedMask, cv::Point2f(static_cast<float>(pose.x), static_cast<float>(pose.y)));

        if (options.occlusionRatio > 0.0) {
            const int occW = std::max(1, static_cast<int>(options.templateSize.width * std::sqrt(options.occlusionRatio)));
            const int occH = std::max(1, static_cast<int>(options.templateSize.height * std::sqrt(options.occlusionRatio)));
            const int ox = static_cast<int>(std::round(pose.x)) - occW / 2 + (options.randomSeed % 7);
            const int oy = static_cast<int>(std::round(pose.y)) - occH / 2 - (options.randomSeed % 5);
            cv::rectangle(testCase.inputImage, cv::Rect(ox, oy, occW, occH) & cv::Rect(0, 0, options.imageSize.width, options.imageSize.height),
                          cv::Scalar(bg), cv::FILLED);
        }
    }

    for (int i = 0; i < options.distractorCount; ++i) {
        Pose2D dpose;
        dpose.x = 30.0 + (i * 47 + options.randomSeed * 13) % std::max(40, options.imageSize.width - 60);
        dpose.y = 30.0 + (i * 31 + options.randomSeed * 11) % std::max(40, options.imageSize.height - 60);
        dpose.angleDeg = Geometry::normalizeAngleDeg(45.0 + i * 33.0);
        const cv::Mat rotated = makeRotated(testCase.templateImage, dpose.angleDeg, bg);
        const cv::Mat rotatedMask = makeRotated(testCase.templateMask, dpose.angleDeg, 0);
        pastePatch(testCase.inputImage, rotated, rotatedMask, cv::Point2f(static_cast<float>(dpose.x), static_cast<float>(dpose.y)));
    }

    if (std::abs(options.contrastScale - 1.0) > kEps || std::abs(options.brightnessOffset) > kEps) {
        testCase.inputImage.convertTo(testCase.inputImage, CV_8U, options.contrastScale, options.brightnessOffset);
    }
    if (options.noiseStdDev > 0.0) {
        cv::Mat noise(testCase.inputImage.size(), CV_16SC1);
        rng.fill(noise, cv::RNG::NORMAL, 0.0, options.noiseStdDev);
        cv::Mat tmp16;
        testCase.inputImage.convertTo(tmp16, CV_16S);
        tmp16 += noise;
        tmp16.convertTo(testCase.inputImage, CV_8U);
    }
    if (options.blurSigma > 0.0) {
        cv::GaussianBlur(testCase.inputImage, testCase.inputImage, cv::Size(), options.blurSigma);
    }

    testCase.groundTruth.hasTarget = options.hasTarget;
    testCase.groundTruth.pose0 = pose;
    testCase.groundTruth.pose0.valid = options.hasTarget;
    testCase.groundTruth.bbox0 = cv::Rect2f(static_cast<float>(pose.x - options.templateSize.width * 0.5),
                                            static_cast<float>(pose.y - options.templateSize.height * 0.5),
                                            static_cast<float>(options.templateSize.width),
                                            static_cast<float>(options.templateSize.height));
    testCase.groundTruth.rotationalSymmetryOrder =
        options.shapeType == SyntheticShapeType::Rectangle ? 2 : 1;
    testCase.metadata["randomSeed"] = options.randomSeed;
    testCase.metadata["shapeType"] = static_cast<int>(options.shapeType);
    return testCase;
}

std::vector<ShapeMatchTestCase> ShapeMatchSyntheticData::generateSyntheticSuite()
{
    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    tuneFastSyntheticParams(params);

    std::vector<ShapeMatchTestCase> cases;
    auto make = [&](QString id, SyntheticShapeType type, double angle, int seed) {
        SyntheticCaseOptions opt;
        opt.id = id;
        opt.name = id;
        opt.imageSize = cv::Size(240, 180);
        opt.templateSize = cv::Size(54, 44);
        opt.shapeType = type;
        opt.pose0 = Pose2D{120.0, 90.0, angle, 1.0, true};
        opt.randomSeed = seed;
        opt.params = params;
        cases.push_back(generateSyntheticCase(opt));
    };
    make("lshape_0", SyntheticShapeType::LShape, 0.0, 1);
    make("lshape_30", SyntheticShapeType::LShape, 30.0, 2);
    make("lshape_315", SyntheticShapeType::LShape, 315.0, 3);
    make("arrow_90", SyntheticShapeType::Arrow, 90.0, 4);

    SyntheticCaseOptions noisy;
    noisy.id = "lshape_noise";
    noisy.name = noisy.id;
    noisy.imageSize = cv::Size(240, 180);
    noisy.templateSize = cv::Size(54, 44);
    noisy.pose0 = Pose2D{120.0, 90.0, 20.0, 1.0, true};
    noisy.noiseStdDev = 6.0;
    noisy.randomSeed = 5;
    noisy.params = params;
    cases.push_back(generateSyntheticCase(noisy));

    SyntheticCaseOptions blur = noisy;
    blur.id = "lshape_blur";
    blur.noiseStdDev = 0.0;
    blur.blurSigma = 1.0;
    blur.randomSeed = 6;
    cases.push_back(generateSyntheticCase(blur));

    SyntheticCaseOptions occluded = noisy;
    occluded.id = "lshape_occlusion";
    occluded.noiseStdDev = 0.0;
    occluded.occlusionRatio = 0.12;
    occluded.randomSeed = 7;
    cases.push_back(generateSyntheticCase(occluded));

    SyntheticCaseOptions noTarget = noisy;
    noTarget.id = "no_target";
    noTarget.hasTarget = false;
    noTarget.distractorCount = 2;
    noTarget.randomSeed = 8;
    cases.push_back(generateSyntheticCase(noTarget));
    return cases;
}

double ShapeMatchAccuracyEvaluator::poseAngleErrorDeg(double predictedDeg, double truthDeg, int rotationalSymmetryOrder)
{
    double diff = std::abs(Geometry::angleDiffDeg(predictedDeg, truthDeg));
    if (rotationalSymmetryOrder <= 1) {
        return diff;
    }
    const double period = 360.0 / static_cast<double>(rotationalSymmetryOrder);
    diff = std::fmod(diff, period);
    if (diff < 0.0) {
        diff += period;
    }
    return std::min(diff, period - diff);
}

ShapeMatchAccuracyMetrics ShapeMatchAccuracyEvaluator::evaluateCase(const ShapeMatchTestCase& testCase, const MatchResult& result)
{
    ShapeMatchAccuracyMetrics metrics;
    metrics.caseId = testCase.id;
    metrics.expectedHasTarget = testCase.groundTruth.hasTarget;
    metrics.detected = result.ok;
    metrics.finalScore = result.ok ? result.bestPose0.score : 0.0;

    if (testCase.groundTruth.hasTarget) {
        if (result.ok) {
            metrics.truePositive = true;
            const double dx = result.bestPose0.x - testCase.groundTruth.pose0.x;
            const double dy = result.bestPose0.y - testCase.groundTruth.pose0.y;
            metrics.centerErrorPx = std::sqrt(dx * dx + dy * dy);
            metrics.angleErrorDeg = poseAngleErrorDeg(result.bestPose0.angleDeg,
                                                      testCase.groundTruth.pose0.angleDeg,
                                                      testCase.groundTruth.rotationalSymmetryOrder);
            metrics.poseWithinTolerance =
                metrics.centerErrorPx <= testCase.groundTruth.centerTolerancePx &&
                metrics.angleErrorDeg <= testCase.groundTruth.angleToleranceDeg;
            if (!metrics.poseWithinTolerance) {
                metrics.failureReason = "pose outside tolerance";
            }
            if (!result.candidates.empty()) {
                const Candidate& best = result.candidates.front();
                metrics.responseScore = best.responseScore;
                metrics.refineScore = best.refineScore;
                metrics.rmsError = best.rmsError;
                metrics.inlierRatio = best.inlierRatio;
            }
        } else {
            metrics.falseNegative = true;
            metrics.failureReason = result.message;
        }
    } else {
        if (result.ok) {
            metrics.falsePositive = true;
            metrics.failureReason = "false positive";
        } else {
            metrics.trueNegative = true;
        }
    }
    return metrics;
}

ShapeMatchBenchmarkSummary ShapeMatchAccuracyEvaluator::summarize(
    const std::vector<ShapeMatchAccuracyMetrics>& accuracy,
    const std::vector<ShapeMatchRunProfile>& profiles)
{
    ShapeMatchBenchmarkSummary summary;
    summary.caseCount = static_cast<int>(accuracy.size());
    int expectedTarget = 0;
    int expectedNoTarget = 0;
    std::vector<double> centerErrors;
    std::vector<double> angleErrors;
    for (const auto& item : accuracy) {
        expectedTarget += item.expectedHasTarget ? 1 : 0;
        expectedNoTarget += item.expectedHasTarget ? 0 : 1;
        summary.truePositiveCount += item.truePositive ? 1 : 0;
        summary.falsePositiveCount += item.falsePositive ? 1 : 0;
        summary.falseNegativeCount += item.falseNegative ? 1 : 0;
        summary.trueNegativeCount += item.trueNegative ? 1 : 0;
        if (item.truePositive) {
            centerErrors.push_back(item.centerErrorPx);
            angleErrors.push_back(item.angleErrorDeg);
        }
    }
    summary.detectionRate = expectedTarget > 0 ? static_cast<double>(summary.truePositiveCount) / expectedTarget : 0.0;
    summary.falsePositiveRate = expectedNoTarget > 0 ? static_cast<double>(summary.falsePositiveCount) / expectedNoTarget : 0.0;
    summary.falseNegativeRate = expectedTarget > 0 ? static_cast<double>(summary.falseNegativeCount) / expectedTarget : 0.0;
    summary.meanCenterErrorPx = mean(centerErrors);
    summary.medianCenterErrorPx = median(centerErrors);
    summary.p95CenterErrorPx = percentile(centerErrors, 95.0);
    summary.meanAngleErrorDeg = mean(angleErrors);
    summary.medianAngleErrorDeg = median(angleErrors);
    summary.p95AngleErrorDeg = percentile(angleErrors, 95.0);

    std::vector<double> runtimes;
    QMap<QString, std::vector<double>> phaseTimes;
    for (const auto& profile : profiles) {
        runtimes.push_back(profile.totalElapsedMs);
        for (const auto& phase : profile.phases) {
            phaseTimes[phase.phaseName].push_back(phase.elapsedMs);
        }
    }
    summary.meanRuntimeMs = mean(runtimes);
    summary.medianRuntimeMs = median(runtimes);
    summary.p95RuntimeMs = percentile(runtimes, 95.0);
    summary.p99RuntimeMs = percentile(runtimes, 99.0);
    QVariantMap phaseStats;
    for (auto it = phaseTimes.cbegin(); it != phaseTimes.cend(); ++it) {
        QVariantMap stats;
        stats["meanMs"] = mean(it.value());
        stats["medianMs"] = median(it.value());
        stats["p95Ms"] = percentile(it.value(), 95.0);
        stats["p99Ms"] = percentile(it.value(), 99.0);
        phaseStats[it.key()] = stats;
    }
    summary.phaseRuntimeStats = phaseStats;
    return summary;
}

ShapeMatchPipelineRunner::ShapeMatchPipelineRunner()
    : params_(ShapeMatchParams::defaultParams())
{
    params_.normalize();
}

void ShapeMatchPipelineRunner::setParams(const ShapeMatchParams& params)
{
    params_ = params;
    params_.normalize();
}

const ShapeMatchParams& ShapeMatchPipelineRunner::params() const
{
    return params_;
}

void ShapeMatchPipelineRunner::setOptimizationOptions(const ShapeMatchOptimizationOptions& options)
{
    optimizationOptions_ = options;
}

const ShapeMatchOptimizationOptions& ShapeMatchPipelineRunner::optimizationOptions() const
{
    return optimizationOptions_;
}

ShapeMatchPipelineRunner::RunResult ShapeMatchPipelineRunner::run(const ShapeMatchTestCase& testCase) const
{
    RunResult result;
    result.profile.caseId = testCase.id;
    result.profile.caseName = testCase.name;
    const auto totalStart = std::chrono::steady_clock::now();

    if (testCase.templateImage.empty()) {
        result.message = "template image is empty";
        return result;
    }
    if (testCase.inputImage.empty()) {
        result.message = "input image is empty";
        return result;
    }

    ShapeMatchParams runParams = testCase.params;
    runParams.normalize();
    if (!runParams.isValid()) {
        runParams = params_;
    }
    if (optimizationOptions_.enabled && optimizationOptions_.disableDebugDataForRuntime) {
        runParams.enableDebug = false;
    }
    const bool debugEnabled = runParams.enableDebug;

    {
        ScopedPhaseTimer timer("templateBuild", &result.profile);
        TemplateBuildOptions options;
        options.enableDebug = debugEnabled;
        if (!testCase.templateMask.empty()) {
            options.mask0 = testCase.templateMask;
        }
        if (!testCase.templateRoi.empty()) {
            options.roi0 = testCase.templateRoi;
        }
        result.templateBuild = TemplateBuilder(runParams).build(testCase.templateImage, options);
        timer.timing().templatePointCount = result.templateBuild.model.pointCount();
        timer.timing().imageWidth = testCase.templateImage.cols;
        timer.timing().imageHeight = testCase.templateImage.rows;
    }
    if (!result.templateBuild.ok) {
        result.message = QString::fromStdString(result.templateBuild.message);
        return result;
    }

    {
        ScopedPhaseTimer timer("preprocess", &result.profile);
        PreprocessOptions options;
        options.enableDebug = debugEnabled;
        result.preprocess = ImagePreprocessor(runParams).preprocess(testCase.inputImage, options);
        timer.timing().imageWidth = testCase.inputImage.cols;
        timer.timing().imageHeight = testCase.inputImage.rows;
    }
    if (!result.preprocess.ok) {
        result.message = QString::fromStdString(result.preprocess.message);
        return result;
    }

    {
        ScopedPhaseTimer timer("contourCoarse", &result.profile);
        ContourCoarseMatcherParam options = runParams.contourCoarse;
        options.enabled = true;
        options.enableDebug = debugEnabled;
        runParams.contourCoarse = options;
        const cv::Mat edge = result.preprocess.level2.edgeBinary2.empty()
            ? result.preprocess.level2.edge2
            : result.preprocess.level2.edgeBinary2;
        result.contourCoarse =
            ContourCoarseMatcher(runParams).extractRectanglesFromEdgeBinary(result.preprocess.pyramid.gray2, edge);
        result.profile.rawCandidateCount = static_cast<int>(result.contourCoarse.rectangles.size());
        result.profile.filteredCandidateCount = static_cast<int>(result.contourCoarse.acceptedRectangles.size());
        timer.timing().candidateCountIn = result.profile.rawCandidateCount;
        timer.timing().candidateCountOut = result.profile.filteredCandidateCount;
        timer.timing().rejectedCount = static_cast<int>(result.contourCoarse.rejectedRectangles.size());
    }
    if (!result.contourCoarse.ok) {
        result.message = QString::fromStdString(result.contourCoarse.message);
        return result;
    }
    result.candidateGeneration.ok = true;
    result.candidateGeneration.message = "skipped: contour rectangle extraction only";
    result.candidateFilter.ok = true;
    result.candidateFilter.message = "skipped: contour rectangle extraction only";
    result.edgeIntersection.ok = true;
    result.edgeIntersection.message = "skipped: contour rectangle extraction only";
    result.roiEdges.ok = true;
    result.roiEdges.message = "skipped: contour rectangle extraction only";
    result.response.ok = true;
    result.response.message = "skipped: contour rectangle extraction only";
    result.refine.ok = true;
    result.refine.message = "skipped: contour rectangle extraction only";
    result.finalSelection.ok = true;
    result.finalSelection.message = "skipped: contour rectangle extraction only";

    const auto totalEnd = std::chrono::steady_clock::now();
    result.profile.totalElapsedMs = std::chrono::duration<double, std::milli>(totalEnd - totalStart).count();
    result.profile.matchResult.elapsedMs = result.profile.totalElapsedMs;
    result.ok = result.contourCoarse.ok;
    result.message = QStringLiteral("stopped after contour rectangle extraction");
    return result;
}

ShapeMatchRegressionSuite::ShapeMatchRegressionSuite(const ShapeMatchPipelineRunner& runner)
    : runner_(runner)
{
}

RegressionResult ShapeMatchRegressionSuite::run(const std::vector<RegressionCase>& cases) const
{
    RegressionResult result;
    for (const auto& regressionCase : cases) {
        const auto runResult = runner_.run(regressionCase.testCase);
        const auto metrics = ShapeMatchAccuracyEvaluator::evaluateCase(regressionCase.testCase,
                                                                       runResult.profile.matchResult);
        result.accuracy.push_back(metrics);
        result.profiles.push_back(runResult.profile);

        bool pass = runResult.ok;
        if (regressionCase.expectation.expectOk) {
            pass = pass && metrics.detected;
            pass = pass && metrics.finalScore >= regressionCase.expectation.minFinalScore;
            if (!regressionCase.expectation.allowPoseOutsideTolerance) {
                pass = pass &&
                    metrics.centerErrorPx <= regressionCase.expectation.maxCenterErrorPx &&
                    metrics.angleErrorDeg <= regressionCase.expectation.maxAngleErrorDeg;
            }
        } else {
            pass = pass && !metrics.detected;
        }
        if (regressionCase.expectation.maxRuntimeMs > 0.0) {
            pass = pass && runResult.profile.totalElapsedMs <= regressionCase.expectation.maxRuntimeMs;
        }
        if (!pass) {
            result.failedCaseIds.push_back(regressionCase.testCase.id);
        }
    }
    result.summary = ShapeMatchAccuracyEvaluator::summarize(result.accuracy, result.profiles);
    result.ok = result.failedCaseIds.empty();
    result.message = result.ok ? "ok" : "some regression cases failed";
    return result;
}

std::vector<RegressionCase> ShapeMatchRegressionSuite::defaultSyntheticRegressionCases()
{
    std::vector<RegressionCase> cases;
    for (auto& testCase : ShapeMatchSyntheticData::generateSyntheticSuite()) {
        RegressionCaseExpectation expectation;
        expectation.expectOk = testCase.groundTruth.hasTarget;
        expectation.maxCenterErrorPx = testCase.id.contains("occlusion") ? 5.0 : 4.0;
        expectation.maxAngleErrorDeg = testCase.id.contains("blur") ? 5.0 : 4.0;
        expectation.minFinalScore = 0.01;
        expectation.allowPoseOutsideTolerance = testCase.id.contains("occlusion") || testCase.id.contains("noise");
        cases.push_back(RegressionCase{testCase, expectation});
    }
    return cases;
}

QJsonObject RegressionResult::toJson() const
{
    QJsonObject obj;
    obj["ok"] = ok;
    obj["message"] = message;
    obj["summary"] = summary.toJson();
    QJsonArray failed;
    for (const auto& id : failedCaseIds) {
        failed.append(id);
    }
    obj["failedCaseIds"] = failed;
    obj["accuracy"] = accuracyToJson(accuracy);
    obj["profiles"] = profilesToJson(profiles);
    return obj;
}

} // namespace VisionTools::Matching::ShapeMatch

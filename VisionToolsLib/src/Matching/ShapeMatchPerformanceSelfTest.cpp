#include "VisionTools/Matching/ShapeMatchPerformance.h"

#include <QDir>
#include <QJsonDocument>
#include <QTemporaryDir>

#include <opencv2/core.hpp>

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

bool matEqual(const cv::Mat& a, const cv::Mat& b)
{
    if (a.size() != b.size() || a.type() != b.type()) {
        return false;
    }
    if (a.empty() && b.empty()) {
        return true;
    }
    cv::Mat diff;
    cv::absdiff(a, b, diff);
    return cv::countNonZero(diff.reshape(1)) == 0;
}

bool close(double a, double b, double eps = 1.0e-6)
{
    return std::abs(a - b) <= eps;
}

ShapeMatchTestCase makeSmallCase(QString id = "smoke")
{
    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    params.normalize();
    params.enableDebug = false;
    params.segmentation.candidateMaskSource = CandidateMaskSource::EdgeStrength;
    params.segmentation.thresholdLow = 20;
    params.candidateFilter.foregroundAreaRatioMin = 0.05;
    params.candidateFilter.foregroundAreaRatioMax = 20.0;
    params.candidateFilter.bboxAreaRatioMin = 0.05;
    params.candidateFilter.bboxAreaRatioMax = 20.0;
    params.candidateFilter.aspectRatioMin = 0.05;
    params.candidateFilter.aspectRatioMax = 20.0;
    params.candidateFilter.areaFilterMode = CandidateAreaFilterMode::Disabled;
    params.candidateFilter.enableFillRatioFilter = false;
    params.candidateFilter.allowLargeComponentForIntersectionSearch = false;
    params.candidateFilter.maxCandidates = 1;
    params.response.coarseAngleStepDeg = 180;
    params.response.fineAngleStepDeg = 30;
    params.response.fineAngleRangeDeg = 30;
    params.response.keepBestResponseMap = false;
    params.response.maxTemplatePointsForResponse = 32;
    params.lm.iterations = 2;
    params.lm.minInlierRatio = 0.1;
    params.lm.maxRmsError = 12.0;
    params.lm.minLmPoints = 8;
    params.lm.maxTemplatePointsForRefine = 64;
    params.normalize();

    SyntheticCaseOptions options;
    options.id = id;
    options.name = id;
    options.imageSize = cv::Size(220, 160);
    options.templateSize = cv::Size(48, 38);
    options.shapeType = SyntheticShapeType::LShape;
    options.pose0 = Pose2D{110.0, 80.0, 20.0, 1.0, true};
    options.randomSeed = 42;
    options.params = params;
    return ShapeMatchSyntheticData::generateSyntheticCase(options);
}

} // namespace

bool shapeMatchPerformancePhase10SelfTest(QString* errorMessage)
{
    SyntheticCaseOptions reproducible;
    reproducible.id = "reproducible";
    reproducible.imageSize = cv::Size(180, 140);
    reproducible.templateSize = cv::Size(46, 36);
    reproducible.pose0 = Pose2D{90.0, 70.0, 30.0, 1.0, true};
    reproducible.noiseStdDev = 4.0;
    reproducible.distractorCount = 2;
    reproducible.randomSeed = 123;
    const auto a = ShapeMatchSyntheticData::generateSyntheticCase(reproducible);
    const auto b = ShapeMatchSyntheticData::generateSyntheticCase(reproducible);
    if (!matEqual(a.templateImage, b.templateImage) || !matEqual(a.inputImage, b.inputImage) ||
        !matEqual(a.templateMask, b.templateMask)) {
        return fail(errorMessage, "synthetic data is not reproducible");
    }
    if (!close(a.groundTruth.pose0.angleDeg, b.groundTruth.pose0.angleDeg)) {
        return fail(errorMessage, "ground truth pose is not reproducible");
    }

    SyntheticCaseOptions angleCase = reproducible;
    angleCase.id = "angle90";
    angleCase.pose0.angleDeg = 90.0;
    const auto angleGenerated = ShapeMatchSyntheticData::generateSyntheticCase(angleCase);
    if (!close(angleGenerated.groundTruth.pose0.angleDeg, 90.0) || angleGenerated.inputImage.empty()) {
        return fail(errorMessage,
                    QString("synthetic +90 degree case failed: angle=%1 imageEmpty=%2 size=%3x%4")
                        .arg(angleGenerated.groundTruth.pose0.angleDeg)
                        .arg(angleGenerated.inputImage.empty())
                        .arg(angleGenerated.inputImage.cols)
                        .arg(angleGenerated.inputImage.rows));
    }

    ShapeMatchTestCase evalCase;
    evalCase.id = "eval";
    evalCase.groundTruth.hasTarget = true;
    evalCase.groundTruth.pose0 = Pose2D{100.0, 50.0, 10.0, 1.0, true};
    evalCase.groundTruth.centerTolerancePx = 5.0;
    evalCase.groundTruth.angleToleranceDeg = 3.0;
    MatchResult evalResult;
    evalResult.ok = true;
    evalResult.bestPose0 = Pose2D{103.0, 54.0, 12.0, 0.8, true};
    const auto evalMetrics = ShapeMatchAccuracyEvaluator::evaluateCase(evalCase, evalResult);
    if (!close(evalMetrics.centerErrorPx, 5.0) || !close(evalMetrics.angleErrorDeg, 2.0)) {
        return fail(errorMessage, "accuracy evaluator center/angle error failed");
    }
    if (!close(ShapeMatchAccuracyEvaluator::poseAngleErrorDeg(1.0, 359.0, 1), 2.0)) {
        return fail(errorMessage, "angle wrap-around error failed");
    }
    if (!close(ShapeMatchAccuracyEvaluator::poseAngleErrorDeg(190.0, 10.0, 2), 0.0)) {
        return fail(errorMessage, "symmetry angle error failed");
    }

    ShapeMatchTestCase noTarget;
    noTarget.id = "none";
    noTarget.groundTruth.hasTarget = false;
    MatchResult noDetection;
    noDetection.ok = false;
    if (!ShapeMatchAccuracyEvaluator::evaluateCase(noTarget, noDetection).trueNegative) {
        return fail(errorMessage, "true negative evaluation failed");
    }
    MatchResult falsePositive;
    falsePositive.ok = true;
    falsePositive.bestPose0 = Pose2D{1.0, 2.0, 3.0, 0.1, true};
    if (!ShapeMatchAccuracyEvaluator::evaluateCase(noTarget, falsePositive).falsePositive) {
        return fail(errorMessage, "false positive evaluation failed");
    }

    ShapeMatchOptimizationOptions invalidOptions;
    invalidOptions.precomputeAngleStepDeg = 0.0;
    if (invalidOptions.validate().ok) {
        return fail(errorMessage, "invalid optimization options passed validation");
    }
    ShapeMatchOptimizationOptions defaultOptions;
    if (!defaultOptions.validate().ok) {
        return fail(errorMessage, "default optimization options failed validation");
    }

    const auto smokeCase = makeSmallCase();
    ShapeMatchPipelineRunner runner;
    runner.setParams(smokeCase.params);
    auto runA = runner.run(smokeCase);
    if (runA.profile.phases.empty() || runA.profile.totalElapsedMs <= 0.0) {
        return fail(errorMessage,
                    QString("pipeline runner did not collect a profile: phases=%1 elapsedMs=%2 ok=%3 message=%4")
                        .arg(runA.profile.phases.size())
                        .arg(runA.profile.totalElapsedMs)
                        .arg(runA.ok)
                        .arg(runA.message));
    }
    if (!runA.ok || runA.contourCoarse.rectangles.empty()) {
        return fail(errorMessage, "pipeline runner did not stop with contour rectangle extraction data");
    }
    if (!runA.roiEdges.candidatesWithEdges.empty() ||
        !runA.response.candidatesWithInitPose.empty() ||
        !runA.refine.refinedCandidates.empty() ||
        runA.finalSelection.matchResult.ok) {
        return fail(errorMessage,
                    QString("pipeline runner unexpectedly continued into Phase 5-8: roi=%1 response=%2 refine=%3 finalOk=%4")
                        .arg(runA.roiEdges.candidatesWithEdges.size())
                        .arg(runA.response.candidatesWithInitPose.size())
                        .arg(runA.refine.refinedCandidates.size())
                        .arg(runA.finalSelection.matchResult.ok));
    }

    ShapeMatchOptimizationOptions debugOff;
    debugOff.enabled = true;
    debugOff.disableDebugDataForRuntime = true;
    debugOff.skipBestResponseMap = true;
    ShapeMatchPipelineRunner optimizedRunner;
    optimizedRunner.setParams(smokeCase.params);
    optimizedRunner.setOptimizationOptions(debugOff);
    auto runB = optimizedRunner.run(smokeCase);
    if (runA.profile.matchResult.ok != runB.profile.matchResult.ok) {
        return fail(errorMessage, "debug-off equivalence changed ok state");
    }
    if (runA.contourCoarse.acceptedRectangles.size() != runB.contourCoarse.acceptedRectangles.size()) {
        return fail(errorMessage, "debug-off equivalence changed contour rectangle count");
    }
    if (runA.profile.matchResult.ok && runB.profile.matchResult.ok) {
        const auto& pa = runA.profile.matchResult.bestPose0;
        const auto& pb = runB.profile.matchResult.bestPose0;
        if (std::hypot(pa.x - pb.x, pa.y - pb.y) > 1.0e-4 ||
            ShapeMatchAccuracyEvaluator::poseAngleErrorDeg(pa.angleDeg, pb.angleDeg, 1) > 1.0e-4 ||
            std::abs(pa.score - pb.score) > 1.0e-5) {
            return fail(errorMessage, "debug-off equivalence changed result pose");
        }
    }

    for (int i = 0; i < 1; ++i) {
        const auto repeated = runner.run(smokeCase);
        if (repeated.profile.matchResult.ok != runA.profile.matchResult.ok ||
            repeated.contourCoarse.acceptedRectangles.size() != runA.contourCoarse.acceptedRectangles.size()) {
            return fail(errorMessage, "repeated run stability failed");
        }
    }

    ShapeMatchRegressionSuite suite(runner);
    RegressionCaseExpectation smokeExpectation;
    smokeExpectation.expectOk = false;
    smokeExpectation.maxCenterErrorPx = 8.0;
    smokeExpectation.maxAngleErrorDeg = 10.0;
    smokeExpectation.minFinalScore = 0.01;
    smokeExpectation.allowPoseOutsideTolerance = true;
    const auto regression = suite.run({RegressionCase{smokeCase, smokeExpectation}});
    if (regression.accuracy.empty() || regression.profiles.empty()) {
        return fail(errorMessage, "regression suite did not produce results");
    }

    ShapeMatchBenchmarkReport report;
    report.reportId = "phase10_self_test";
    report.timestamp = QDateTime::currentDateTimeUtc().toString(Qt::ISODate);
    report.qtVersion = QT_VERSION_STR;
    report.opencvVersion = CV_VERSION;
    report.params = smokeCase.params;
    report.optimizationOptions = defaultOptions;
    report.profiles = {runA.profile};
    report.accuracy = {ShapeMatchAccuracyEvaluator::evaluateCase(smokeCase, runA.profile.matchResult)};
    report.summary = ShapeMatchAccuracyEvaluator::summarize(report.accuracy, report.profiles);

    QTemporaryDir dir;
    if (!dir.isValid()) {
        return fail(errorMessage, "cannot create temporary directory");
    }
    QString ioError;
    if (!report.saveJson(dir.filePath("report.json"), &ioError)) {
        return fail(errorMessage, ioError);
    }
    if (!report.saveCsv(dir.filePath("report.csv"), &ioError)) {
        return fail(errorMessage, ioError);
    }
    QFile jsonFile(dir.filePath("report.json"));
    if (!jsonFile.open(QIODevice::ReadOnly) ||
        QJsonDocument::fromJson(jsonFile.readAll()).object().isEmpty()) {
        return fail(errorMessage, "json report is not parseable");
    }
    QFile csvFile(dir.filePath("report.csv"));
    if (!csvFile.open(QIODevice::ReadOnly) || !QString::fromUtf8(csvFile.readAll()).contains("caseId,caseName")) {
        return fail(errorMessage, "csv report header missing");
    }

    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

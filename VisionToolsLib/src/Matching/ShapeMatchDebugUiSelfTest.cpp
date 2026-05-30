#include "VisionTools/Matching/ShapeMatchDebugUi.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QCoreApplication>
#include <QDir>
#include <QTemporaryDir>

#include <opencv2/core.hpp>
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

Candidate makeDebugCandidate(int id)
{
    Candidate c;
    c.id = id;
    c.rectL2 = {2, 3, 10, 8};
    c.centerL2 = {7.0f, 7.0f};
    c.rect0 = {20, 30, 40, 32};
    c.center0 = {40.0f, 46.0f};
    c.roi0 = {10, 20, 80, 60};
    c.coarseScore = 0.8;
    c.responseScore = 0.7;
    c.refineScore = 0.9;
    c.finalScore = 0.75;
    c.rmsError = 0.8;
    c.inlierRatio = 0.9;
    c.orientationConsistency = 0.85;
    c.refinedPose0 = {40.0, 46.0, 12.0, 0.75, true};
    return c;
}

bool testImagePreview(QString* errorMessage)
{
    cv::Mat gray(8, 10, CV_8UC1, cv::Scalar(128));
    cv::Mat bgr(8, 10, CV_8UC3, cv::Scalar(10, 20, 30));
    cv::Mat bgra(8, 10, CV_8UC4, cv::Scalar(10, 20, 30, 255));
    cv::Mat f32(8, 10, CV_32FC1, cv::Scalar(0.5f));
    f32.at<float>(0, 0) = std::numeric_limits<float>::quiet_NaN();
    f32.at<float>(1, 0) = std::numeric_limits<float>::infinity();
    cv::Mat labels(8, 10, CV_32SC1, cv::Scalar(0));
    labels(cv::Rect(2, 2, 2, 2)).setTo(1);
    labels(cv::Rect(5, 2, 2, 2)).setTo(2);

    const QList<QImage> images = {
        ShapeMatchImagePreview::matToQImageCopy(gray),
        ShapeMatchImagePreview::matToQImageCopy(bgr),
        ShapeMatchImagePreview::matToQImageCopy(bgra),
        ShapeMatchImagePreview::matToQImageCopy(f32),
        ShapeMatchImagePreview::matToQImageCopy(labels),
        ShapeMatchImagePreview::floatMatToGrayscalePreview(f32),
        ShapeMatchImagePreview::labelMatToPreview(labels)
    };

    for (const QImage& image : images) {
        if (image.isNull() || image.width() != 10 || image.height() != 8) {
            return fail(errorMessage, QStringLiteral("image preview conversion returned invalid image"));
        }
    }
    if (!ShapeMatchImagePreview::matToQImageCopy(cv::Mat()).isNull()) {
        return fail(errorMessage, QStringLiteral("empty Mat should produce empty QImage"));
    }

    QImage copy = ShapeMatchImagePreview::matToQImageCopy(gray);
    gray.release();
    if (copy.isNull() || copy.constBits() == nullptr) {
        return fail(errorMessage, QStringLiteral("QImage preview does not own stable data"));
    }
    return true;
}

bool testParameterController(QString* errorMessage)
{
    ShapeMatchParameterController controller;
    const double original = controller.getParam(QStringLiteral("response.chamferSigma")).toDouble();
    if (!controller.setParam(QStringLiteral("response.chamferSigma"), 5.0)) {
        return fail(errorMessage, QStringLiteral("setParam response.chamferSigma failed"));
    }
    if (std::abs(controller.getParam(QStringLiteral("response.chamferSigma")).toDouble() - 5.0) > 1e-9 || !controller.isDirty()) {
        return fail(errorMessage, QStringLiteral("parameter value or dirty flag is wrong"));
    }
    if (controller.setParam(QStringLiteral("unknown.path"), 1.0)) {
        return fail(errorMessage, QStringLiteral("unknown parameter path should fail"));
    }
    if (!controller.setParam(QStringLiteral("roiEdge.cannyLow"), 200.0)
        || !controller.setParam(QStringLiteral("roiEdge.cannyHigh"), 100.0)
        || controller.isValid()
        || controller.validationIssuesVariant().isEmpty()) {
        return fail(errorMessage, QStringLiteral("invalid parameter values should produce validation errors"));
    }

    QVariantMap map = controller.paramsVariant();
    ShapeMatchParameterController restored;
    restored.setParamsVariant(map);
    if (std::abs(restored.getParam(QStringLiteral("response.chamferSigma")).toDouble() - 5.0) > 1e-9) {
        return fail(errorMessage, QStringLiteral("parameter QVariantMap round-trip failed"));
    }

    controller.resetToDefaults();
    if (std::abs(controller.getParam(QStringLiteral("response.chamferSigma")).toDouble() - original) > 1e-9) {
        return fail(errorMessage, QStringLiteral("resetToDefaults failed"));
    }
    return true;
}

bool testPresetAndSettings(QString* errorMessage)
{
    QTemporaryDir dir;
    if (!dir.isValid()) {
        return fail(errorMessage, QStringLiteral("temporary directory creation failed"));
    }

    ShapeMatchPresetStore store(dir.path());
    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    params.response.chamferSigma = 7.0;
    if (!store.savePreset(QStringLiteral("preset_a"), params, errorMessage)) {
        return false;
    }
    if (!store.presetNames().contains(QStringLiteral("preset_a"))) {
        return fail(errorMessage, QStringLiteral("preset was not listed"));
    }
    ShapeMatchParams loaded;
    if (!store.loadPreset(QStringLiteral("preset_a"), &loaded, errorMessage)
        || std::abs(loaded.response.chamferSigma - 7.0) > 1e-9) {
        return fail(errorMessage, QStringLiteral("preset load failed"));
    }
    if (store.savePreset(QStringLiteral("../bad"), params, nullptr)) {
        return fail(errorMessage, QStringLiteral("unsafe preset name should be rejected"));
    }
    if (!store.deletePreset(QStringLiteral("preset_a"), errorMessage)) {
        return false;
    }

    QCoreApplication::setOrganizationName(QStringLiteral("VisionToolsPhase9SelfTest"));
    QCoreApplication::setApplicationName(QStringLiteral("ShapeMatchDebugUi"));
    ShapeMatchParameterController controller;
    controller.setParam(QStringLiteral("response.chamferSigma"), 6.0);
    if (!controller.saveParamsToSettings()) {
        return fail(errorMessage, QStringLiteral("saveParamsToSettings failed"));
    }
    controller.resetToDefaults();
    if (!controller.loadParamsFromSettings()
        || std::abs(controller.getParam(QStringLiteral("response.chamferSigma")).toDouble() - 6.0) > 1e-9) {
        return fail(errorMessage, QStringLiteral("loadParamsFromSettings failed"));
    }
    return true;
}

bool testModels(QString* errorMessage)
{
    ShapeMatchCandidateListModel candidateModel;
    Candidate accepted = makeDebugCandidate(1);
    Candidate rejected = makeDebugCandidate(2);
    rejected.rejected = true;
    rejected.rejectReason = QStringLiteral("test reject");
    Candidate suppressed = makeDebugCandidate(3);
    suppressed.rejectReason = QStringLiteral("duplicate of candidate 1");
    candidateModel.setCandidates({accepted}, {rejected}, {suppressed});
    if (candidateModel.rowCount() != 3) {
        return fail(errorMessage, QStringLiteral("candidate model rowCount is wrong"));
    }
    if (candidateModel.data(candidateModel.index(0), ShapeMatchCandidateListModel::CandidateIdRole).toInt() != 1
        || !candidateModel.data(candidateModel.index(2), ShapeMatchCandidateListModel::IsSuppressedRole).toBool()) {
        return fail(errorMessage, QStringLiteral("candidate model roles are wrong"));
    }
    if (candidateModel.data(QModelIndex(), ShapeMatchCandidateListModel::CandidateIdRole).isValid()) {
        return fail(errorMessage, QStringLiteral("candidate model invalid index should return invalid QVariant"));
    }

    DebugStageFrame frame;
    frame.stage = DebugStageId::InputLevel0;
    frame.name = displayName(frame.stage);
    frame.image.coordinateSpace = DebugCoordinateSpace::Level0;
    frame.image.image = QImage(10, 8, QImage::Format_Grayscale8);
    frame.valid = true;

    ShapeMatchStageImageModel stageModel;
    stageModel.setFrames({frame});
    if (stageModel.rowCount() != 1
        || stageModel.data(stageModel.index(0), ShapeMatchStageImageModel::StageIdRole).toString() != QStringLiteral("InputLevel0")
        || stageModel.data(stageModel.index(0), ShapeMatchStageImageModel::CoordinateSpaceRole).toString() != QStringLiteral("Level0")) {
        return fail(errorMessage, QStringLiteral("stage image model roles are wrong"));
    }
    stageModel.clear();
    if (stageModel.rowCount() != 0) {
        return fail(errorMessage, QStringLiteral("stage image model clear failed"));
    }
    return true;
}

bool testSessionAndExport(QString* errorMessage)
{
    ShapeMatchDebugSession session;

    ImagePreprocessResult preprocess;
    preprocess.ok = true;
    preprocess.pyramid.gray0 = cv::Mat(80, 100, CV_8UC1, cv::Scalar(20));
    preprocess.pyramid.gray1 = cv::Mat(40, 50, CV_8UC1, cv::Scalar(30));
    preprocess.pyramid.gray2 = cv::Mat(20, 25, CV_8UC1, cv::Scalar(40));
    preprocess.level2.thresholdMask2 = cv::Mat(20, 25, CV_8UC1, cv::Scalar(0));
    preprocess.level2.thresholdMask2(cv::Rect(5, 5, 5, 4)).setTo(255);
    session.setPreprocessResult(preprocess);

    Candidate candidate = makeDebugCandidate(1);
    CandidateGenerationResult generation;
    generation.ok = true;
    generation.candidates = {candidate};
    generation.labels2 = cv::Mat(20, 25, CV_32SC1, cv::Scalar(0));
    generation.labels2(cv::Rect(5, 5, 5, 4)).setTo(1);
    session.setCandidateGenerationResult(generation);

    CandidateFilterResult filter;
    filter.ok = true;
    filter.candidates = {candidate};
    session.setCandidateFilterResult(filter);

    FinalSelectionResult final;
    final.ok = true;
    final.matchResult.ok = true;
    final.acceptedCandidates = {candidate};
    final.matchResult.candidates = {candidate};
    final.matchResult.bestPose0 = candidate.refinedPose0;
    session.setFinalSelectionResult(final);

    const std::vector<DebugStageFrame> frames = session.buildStageFrames();
    bool hasLevel0 = false;
    bool hasLevel2 = false;
    bool hasFinal = false;
    for (const DebugStageFrame& frame : frames) {
        hasLevel0 = hasLevel0 || frame.stage == DebugStageId::InputLevel0;
        hasLevel2 = hasLevel2 || frame.stage == DebugStageId::PyramidLevel2;
        hasFinal = hasFinal || frame.stage == DebugStageId::FinalResult;
    }
    if (!hasLevel0 || !hasLevel2 || !hasFinal) {
        return fail(errorMessage, QStringLiteral("debug session did not build expected frames"));
    }

    QTemporaryDir dir;
    if (!dir.isValid()) {
        return fail(errorMessage, QStringLiteral("temporary export directory creation failed"));
    }
    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    if (!exportDebugSnapshot(session, params, dir.path(), errorMessage)) {
        return false;
    }
    if (!QFile::exists(QDir(dir.path()).filePath(QStringLiteral("summary.json")))
        || !QFile::exists(QDir(dir.path()).filePath(QStringLiteral("params.json")))
        || !QFile::exists(QDir(dir.path()).filePath(QStringLiteral("candidates.json")))) {
        return fail(errorMessage, QStringLiteral("debug snapshot did not write required JSON files"));
    }
    if (QDir(QDir(dir.path()).filePath(QStringLiteral("images"))).entryList({QStringLiteral("*.png")}, QDir::Files).isEmpty()) {
        return fail(errorMessage, QStringLiteral("debug snapshot did not write image previews"));
    }
    return true;
}

bool testTemplateAndRoiCoordinateOverlays(QString* errorMessage)
{
    TemplateBuildResult templateResult;
    templateResult.ok = true;
    templateResult.debug.gray0 = cv::Mat(100, 100, CV_8UC1, cv::Scalar(0));
    templateResult.model.center0 = {50.0f, 50.0f};
    templateResult.model.bbox0 = {40, 40, 20, 20};
    ShapePoint point;
    point.p = {10.0f, 0.0f};
    point.n = {1.0f, 0.0f};
    templateResult.model.points.push_back(point);
    templateResult.model.valid = true;

    ShapeMatchDebugSession session;
    session.setTemplateBuildResult(templateResult);
    const std::vector<DebugStageFrame> frames = session.buildStageFrames();
    if (frames.empty()) {
        return fail(errorMessage, QStringLiteral("template frame was not built"));
    }
    bool foundCenteredPoint = false;
    for (const DebugOverlayPrimitive& overlay : frames.front().overlays) {
        for (const cv::Point2f& p : overlay.points) {
            if (std::abs(p.x - 60.0f) < 1e-5f && std::abs(p.y - 50.0f) < 1e-5f) {
                foundCenteredPoint = true;
            }
        }
    }
    if (!foundCenteredPoint) {
        return fail(errorMessage, QStringLiteral("template centerized point was not displayed in template image coordinates"));
    }

    RoiEdgeData edge;
    edge.candidateId = 1;
    edge.roi0 = {100, 50, 80, 60};
    edge.roiGray = cv::Mat(60, 80, CV_8UC1, cv::Scalar(0));
    ShapePoint roiPoint;
    roiPoint.p = {10.0f, 20.0f};
    roiPoint.n = {1.0f, 0.0f};
    edge.points.push_back(roiPoint);
    edge.ok = true;

    RoiEdgeExtractionResult edgeResult;
    edgeResult.ok = true;
    edgeResult.roiEdges.push_back(edge);
    session.clear();
    session.setRoiEdgeExtractionResult(edgeResult);
    const std::vector<DebugStageFrame> roiFrames = session.buildStageFrames(1);
    if (roiFrames.empty() || roiFrames.front().overlays.empty()
        || std::abs(roiFrames.front().overlays.front().points.front().x - 10.0f) > 1e-5f
        || std::abs(roiFrames.front().overlays.front().points.front().y - 20.0f) > 1e-5f) {
        return fail(errorMessage, QStringLiteral("ROI local overlay point should stay local"));
    }
    const cv::Point2f global = Geometry::roiLocalToImage(roiPoint.p, edge.roi0);
    if (std::abs(global.x - 110.0f) > 1e-5f || std::abs(global.y - 70.0f) > 1e-5f) {
        return fail(errorMessage, QStringLiteral("ROI local to Level0 conversion helper failed"));
    }
    return true;
}

} // namespace

bool shapeMatchDebugUiPhase9SelfTest(QString* errorMessage)
{
    if (!testImagePreview(errorMessage)) return false;
    if (!testParameterController(errorMessage)) return false;
    if (!testPresetAndSettings(errorMessage)) return false;
    if (!testModels(errorMessage)) return false;
    if (!testSessionAndExport(errorMessage)) return false;
    if (!testTemplateAndRoiCoordinateOverlays(errorMessage)) return false;
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

#include "VisionTools/Matching/CandidateFilter.h"

#include <cmath>
#include <iostream>

namespace VisionTools::Matching::ShapeMatch {
namespace {

bool near(double a, double b, double eps)
{
    return std::abs(a - b) <= eps;
}

bool fail(QString* errorMessage, const QString& message)
{
    if (errorMessage) {
        *errorMessage = message;
    }
    return false;
}

TemplateModel baseModel()
{
    TemplateModel model;
    model.name = QStringLiteral("phase4-test-model");
    model.version = QStringLiteral("test");
    model.imageSize = {80, 60};
    model.bbox0 = cv::Rect(0, 0, 40, 20);
    model.center0 = {20.0f, 10.0f};
    model.foregroundArea0 = 800.0;
    model.updateGeometryFromBBoxAndForegroundArea();
    model.rectangle2 = makeRectangle2FromAxisAlignedRect(model.bbox0);
    model.valid = true;
    ShapePoint point;
    point.p = {};
    point.n = {1.0f, 0.0f};
    point.t = {0.0f, 1.0f};
    model.points.push_back(point);
    return model;
}

Candidate baseCandidate(int id = 0)
{
    Candidate candidate;
    candidate.id = id;
    candidate.rectL2 = cv::Rect(25, 20, 10, 5);
    candidate.centerL2 = {30.0f, 22.5f};
    candidate.rect0 = cv::Rect(100, 80, 40, 20);
    candidate.center0 = {120.0f, 90.0f};
    candidate.roi0 = {};
    candidate.area0 = 800.0;
    candidate.bboxArea0 = 800.0;
    candidate.aspectRatio = 2.0;
    candidate.fillRatio = 1.0;
    candidate.rectangle2L2 = makeRectangle2FromAxisAlignedRect(candidate.rectL2);
    candidate.rectangle2_0 = makeRectangle2FromAxisAlignedRect(candidate.rect0);
    return candidate;
}

ShapeMatchParams baseParams()
{
    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    params.candidateFilter.foregroundAreaRatioMin = 0.5;
    params.candidateFilter.foregroundAreaRatioMax = 1.8;
    params.candidateFilter.bboxAreaRatioMin = 0.5;
    params.candidateFilter.bboxAreaRatioMax = 2.0;
    params.candidateFilter.aspectRatioMin = 0.5;
    params.candidateFilter.aspectRatioMax = 2.0;
    params.candidateFilter.fillRatioMin = 0.5;
    params.candidateFilter.fillRatioMax = 2.0;
    params.candidateFilter.maxCandidates = 32;
    params.candidateFilter.areaFilterMode = CandidateAreaFilterMode::ForegroundArea;
    params.candidateFilter.enableFillRatioFilter = true;
    params.roi.fixedPadding = 8;
    params.roi.paddingRatio = 0.05;
    params.roi.useTemplateDiagonal = true;
    params.roi.minRoiWidth = 8;
    params.roi.minRoiHeight = 8;
    params.roi.maxRoiWidth = 4096;
    params.roi.maxRoiHeight = 4096;
    params.enableDebug = true;
    return params;
}

bool containsRect(const cv::Rect& outer, const cv::Rect& inner)
{
    return (inner & outer) == inner;
}

bool testSingleCandidatePass(QString* errorMessage)
{
    const CandidateFilterResult result = CandidateFilter(baseParams()).filter({baseCandidate()}, baseModel(), {400, 300});
    if (!result.ok || result.candidates.size() != 1) {
        return fail(errorMessage, QStringLiteral("Single candidate should pass"));
    }
    const Candidate& candidate = result.candidates.front();
    if (candidate.coarseScore <= 0.9 || !near(candidate.finalScore, candidate.coarseScore, 1.0e-12)) {
        return fail(errorMessage, QStringLiteral("coarseScore/finalScore is incorrect"));
    }
    if (candidate.roi0.empty() || !containsRect(candidate.roi0, candidate.rect0)) {
        return fail(errorMessage, QStringLiteral("ROI should be non-empty and contain candidate.rect0"));
    }
    if ((candidate.roi0 & cv::Rect(0, 0, 400, 300)) != candidate.roi0) {
        return fail(errorMessage, QStringLiteral("ROI should be clipped inside image"));
    }
    return true;
}

bool testRejectReasons(QString* errorMessage)
{
    struct Case
    {
        Candidate candidate;
        QString reason;
    };
    Candidate smallArea = baseCandidate();
    smallArea.area0 = 100.0;
    Candidate badBbox = baseCandidate();
    badBbox.bboxArea0 = 5000.0;
    Candidate badAspect = baseCandidate();
    badAspect.aspectRatio = 10.0;
    Candidate badFill = baseCandidate();
    badFill.fillRatio = 0.05;

    const std::vector<Case> cases = {
        {smallArea, QStringLiteral("foreground area ratio")},
        {badBbox, QStringLiteral("bbox area ratio")},
        {badAspect, QStringLiteral("aspect ratio factor")},
        {badFill, QStringLiteral("fill ratio factor")}
    };
    for (const Case& testCase : cases) {
        const CandidateFilterResult result = CandidateFilter(baseParams()).filter({testCase.candidate}, baseModel(), {400, 300});
        if (!result.ok || !result.candidates.empty() || result.rejectedCandidates.size() != 1
            || !result.rejectedCandidates.front().rejectReason.contains(testCase.reason)) {
            return fail(errorMessage, QStringLiteral("Reject reason missing: %1").arg(testCase.reason));
        }
    }
    return true;
}

bool testRoiPadding(QString* errorMessage)
{
    ShapeMatchParams params = baseParams();
    params.roi.fixedPadding = 10;
    params.roi.paddingRatio = 0.0;
    params.roi.useTemplateDiagonal = false;
    CandidateFilterOptions options;
    options.roiBuildMode = RoiBuildMode::FromCandidateRect;
    const Candidate candidate = baseCandidate();
    const CandidateFilterResult result = CandidateFilter(params).filter({candidate}, baseModel(), {400, 300}, options);
    if (!result.ok || result.candidates.size() != 1) {
        return fail(errorMessage, QStringLiteral("ROI padding candidate should pass"));
    }
    if (result.candidates.front().roi0.x > candidate.rect0.x - 10
        || result.candidates.front().roi0.y > candidate.rect0.y - 10
        || result.candidates.front().roi0.br().x < candidate.rect0.br().x + 10
        || result.candidates.front().roi0.br().y < candidate.rect0.br().y + 10) {
        return fail(errorMessage, QStringLiteral("ROI padding did not expand by fixed padding"));
    }
    return true;
}

bool testTemplateDiagonal(QString* errorMessage)
{
    ShapeMatchParams params = baseParams();
    params.roi.fixedPadding = 0;
    params.roi.paddingRatio = 0.0;
    params.roi.useTemplateDiagonal = true;
    CandidateFilterOptions options;
    options.roiBuildMode = RoiBuildMode::FromCandidateCenterAndTemplate;
    const CandidateFilterResult result = CandidateFilter(params).filter({baseCandidate()}, baseModel(), {400, 300}, options);
    if (!result.ok || result.candidates.size() != 1) {
        return fail(errorMessage, QStringLiteral("Template diagonal ROI candidate should pass"));
    }
    const double diagonal = std::sqrt(40.0 * 40.0 + 20.0 * 20.0);
    if (result.candidates.front().roi0.width < static_cast<int>(std::floor(diagonal))
        || result.candidates.front().roi0.height < static_cast<int>(std::floor(diagonal))) {
        return fail(errorMessage, QStringLiteral("Template diagonal ROI is too small"));
    }
    return true;
}

bool testBoundaryClipping(QString* errorMessage)
{
    Candidate candidate = baseCandidate();
    candidate.rect0 = cv::Rect(0, 0, 20, 20);
    candidate.center0 = {5.0f, 5.0f};
    candidate.rectangle2_0 = makeRectangle2FromAxisAlignedRect(candidate.rect0);
    candidate.area0 = 800.0;
    candidate.bboxArea0 = 800.0;
    CandidateFilterOptions options;
    options.allowClippedRoi = true;
    CandidateFilterResult result = CandidateFilter(baseParams()).filter({candidate}, baseModel(), {100, 80}, options);
    if (!result.ok || result.candidates.size() != 1 || result.candidates.front().roi0.x != 0 || result.candidates.front().roi0.y != 0) {
        return fail(errorMessage, QStringLiteral("Boundary ROI should pass when clipping is allowed"));
    }
    options.allowClippedRoi = false;
    options.minRoiRetainedAreaRatio = 0.95;
    result = CandidateFilter(baseParams()).filter({candidate}, baseModel(), {100, 80}, options);
    if (!result.ok || !result.candidates.empty() || result.rejectedCandidates.empty()
        || !result.rejectedCandidates.front().rejectReason.contains(QStringLiteral("roi clipped too much"))) {
        return fail(errorMessage, QStringLiteral("Boundary ROI should reject when clipping too much"));
    }
    return true;
}

bool testRoiTooSmall(QString* errorMessage)
{
    ShapeMatchParams params = baseParams();
    params.roi.minRoiWidth = 200;
    params.roi.minRoiHeight = 200;
    const CandidateFilterResult result = CandidateFilter(params).filter({baseCandidate()}, baseModel(), {120, 100});
    if (!result.ok || !result.candidates.empty() || result.rejectedCandidates.empty()
        || !result.rejectedCandidates.front().rejectReason.contains(QStringLiteral("roi too small after clipping"))) {
        return fail(errorMessage, QStringLiteral("ROI too small rejection is incorrect"));
    }
    return true;
}

bool testEdgeMaskDefaultIgnoresForegroundArea(QString* errorMessage)
{
    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    params.candidateFilter.bboxAreaRatioMin = 0.5;
    params.candidateFilter.bboxAreaRatioMax = 2.0;
    params.candidateFilter.aspectRatioMin = 0.5;
    params.candidateFilter.aspectRatioMax = 2.0;
    params.roi.minRoiWidth = 8;
    params.roi.minRoiHeight = 8;
    Candidate edgeCandidate = baseCandidate();
    edgeCandidate.area0 = 80.0;
    edgeCandidate.fillRatio = 0.1;

    CandidateFilterResult result = CandidateFilter(params).filter({edgeCandidate}, baseModel(), {400, 300});
    if (!result.ok || result.candidates.size() != 1) {
        return fail(errorMessage, QStringLiteral("Default EdgeMask filter should ignore foreground area and fill ratio"));
    }
    if (result.candidates.front().coarseScore <= 0.0 || result.candidates.front().coarseScore > 1.0) {
        return fail(errorMessage, QStringLiteral("Default EdgeMask coarseScore is invalid"));
    }

    params.candidateFilter.areaFilterMode = CandidateAreaFilterMode::ForegroundArea;
    result = CandidateFilter(params).filter({edgeCandidate}, baseModel(), {400, 300});
    if (!result.ok || !result.candidates.empty() || result.rejectedCandidates.empty()) {
        return fail(errorMessage, QStringLiteral("ForegroundArea mode should reject tiny edge pixel area"));
    }
    return true;
}

bool testEdgeMaskRectangle2Reject(QString* errorMessage)
{
    ShapeMatchParams params = ShapeMatchParams::defaultParams();
    params.candidateFilter.allowLargeComponentForIntersectionSearch = false;
    params.roi.minRoiWidth = 8;
    params.roi.minRoiHeight = 8;
    Candidate mismatch = baseCandidate();
    mismatch.area0 = 80.0;
    mismatch.fillRatio = 0.1;
    mismatch.rectangle2_0 = makeRectangle2FromAxisAlignedRect(cv::Rect(100, 80, 120, 20));
    mismatch.rect0 = cv::Rect(100, 80, 120, 20);
    mismatch.bboxArea0 = 2400.0;
    mismatch.aspectRatio = 6.0;

    const CandidateFilterResult result = CandidateFilter(params).filter({mismatch}, baseModel(), {400, 300});
    if (!result.ok || !result.candidates.empty() || result.rejectedCandidates.empty()
        || !result.rejectedCandidates.front().rejectReason.contains(QStringLiteral("oriented"))) {
        return fail(errorMessage, QStringLiteral("EdgeMask rectangle2 mismatch should reject candidate"));
    }
    return true;
}

bool testMaxCandidates(QString* errorMessage)
{
    ShapeMatchParams params = baseParams();
    params.candidateFilter.maxCandidates = 3;
    std::vector<Candidate> candidates;
    for (int i = 0; i < 5; ++i) {
        Candidate candidate = baseCandidate(i);
        candidate.area0 = 800.0 + i * 40.0;
        candidate.bboxArea0 = candidate.area0;
        candidate.rect0.x += i * 5;
        candidate.center0.x += i * 5.0f;
        candidates.push_back(candidate);
    }
    const CandidateFilterResult result = CandidateFilter(params).filter(candidates, baseModel(), {400, 300});
    if (!result.ok || result.candidates.size() != 3 || result.rejectedCandidates.size() != 2) {
        return fail(errorMessage, QStringLiteral("maxCandidates limit failed"));
    }
    for (const Candidate& candidate : result.rejectedCandidates) {
        if (!candidate.rejectReason.contains(QStringLiteral("exceed maxCandidates"))) {
            return fail(errorMessage, QStringLiteral("maxCandidates reject reason missing"));
        }
    }
    for (size_t i = 1; i < result.candidates.size(); ++i) {
        if (result.candidates[i - 1].coarseScore < result.candidates[i].coarseScore) {
            return fail(errorMessage, QStringLiteral("Candidates are not sorted by coarseScore"));
        }
    }
    return true;
}

bool testEmptyAndInvalidInputs(QString* errorMessage)
{
    CandidateFilter filter(baseParams());
    const CandidateFilterResult empty = filter.filter({}, baseModel(), {400, 300});
    if (!empty.ok || !empty.candidates.empty() || QString::fromStdString(empty.message).contains(QStringLiteral("no raw candidates")) == false) {
        return fail(errorMessage, QStringLiteral("Empty raw candidates behavior is incorrect"));
    }
    if (filter.filter({baseCandidate()}, baseModel(), {}).ok) {
        return fail(errorMessage, QStringLiteral("Invalid image size should fail"));
    }
    TemplateModel invalidModel = baseModel();
    invalidModel.valid = false;
    if (filter.filter({baseCandidate()}, invalidModel, {400, 300}).ok) {
        return fail(errorMessage, QStringLiteral("Invalid TemplateModel should fail"));
    }
    invalidModel = baseModel();
    invalidModel.foregroundArea0 = 0.0;
    if (filter.filter({baseCandidate()}, invalidModel, {400, 300}).ok) {
        return fail(errorMessage, QStringLiteral("Invalid template foreground area should fail"));
    }
    ShapeMatchParams badFilterParams = baseParams();
    badFilterParams.candidateFilter.foregroundAreaRatioMin = 2.0;
    badFilterParams.candidateFilter.foregroundAreaRatioMax = 1.0;
    if (CandidateFilter(badFilterParams).filter({baseCandidate()}, baseModel(), {400, 300}).ok) {
        return fail(errorMessage, QStringLiteral("Invalid candidateFilter params should fail"));
    }
    ShapeMatchParams badRoiParams = baseParams();
    badRoiParams.roi.maxRoiWidth = 1;
    badRoiParams.roi.minRoiWidth = 10;
    if (CandidateFilter(badRoiParams).filter({baseCandidate()}, baseModel(), {400, 300}).ok) {
        return fail(errorMessage, QStringLiteral("Invalid roi params should fail"));
    }
    return true;
}

bool testFromGenerationResult(QString* errorMessage)
{
    CandidateGenerationResult generation;
    generation.ok = true;
    generation.candidates.push_back(baseCandidate());
    const CandidateFilterResult fromGeneration = CandidateFilter(baseParams()).filterFromGenerationResult(generation, baseModel(), {400, 300});
    const CandidateFilterResult direct = CandidateFilter(baseParams()).filter(generation.candidates, baseModel(), {400, 300});
    if (!fromGeneration.ok || fromGeneration.candidates.size() != direct.candidates.size()) {
        return fail(errorMessage, QStringLiteral("filterFromGenerationResult does not match direct filter"));
    }
    generation.ok = false;
    if (CandidateFilter(baseParams()).filterFromGenerationResult(generation, baseModel(), {400, 300}).ok) {
        return fail(errorMessage, QStringLiteral("filterFromGenerationResult should fail when generation failed"));
    }
    return true;
}

bool testDebugData(QString* errorMessage)
{
    ShapeMatchParams params = baseParams();
    params.enableDebug = true;
    CandidateFilterOptions options;
    options.enableDebug = true;
    const CandidateFilterResult debugResult = CandidateFilter(params).filter({baseCandidate()}, baseModel(), {400, 300}, options);
    if (!debugResult.ok
        || debugResult.debug.inputCandidates.empty()
        || debugResult.debug.passedCandidates.empty()
        || debugResult.debug.metrics.empty()
        || debugResult.debug.unclippedRois0.empty()
        || debugResult.debug.clippedRois0.empty()) {
        return fail(errorMessage, QStringLiteral("Debug data is missing"));
    }
    params.enableDebug = false;
    options.enableDebug = false;
    const CandidateFilterResult noDebugResult = CandidateFilter(params).filter({baseCandidate()}, baseModel(), {400, 300}, options);
    if (!noDebugResult.ok || noDebugResult.candidates.empty() || !noDebugResult.debug.inputCandidates.empty()) {
        return fail(errorMessage, QStringLiteral("Debug disable behavior is incorrect"));
    }
    return true;
}

} // namespace

bool candidateFilterPhase4SelfTest(QString* errorMessage)
{
    std::cout << "  single candidate pass" << std::endl;
    if (!testSingleCandidatePass(errorMessage)) {
        return false;
    }
    std::cout << "  reject reasons" << std::endl;
    if (!testRejectReasons(errorMessage)) {
        return false;
    }
    std::cout << "  roi padding" << std::endl;
    if (!testRoiPadding(errorMessage)) {
        return false;
    }
    std::cout << "  template diagonal" << std::endl;
    if (!testTemplateDiagonal(errorMessage)) {
        return false;
    }
    std::cout << "  boundary clipping" << std::endl;
    if (!testBoundaryClipping(errorMessage)) {
        return false;
    }
    std::cout << "  roi too small" << std::endl;
    if (!testRoiTooSmall(errorMessage)) {
        return false;
    }
    std::cout << "  edge mask default ignores foreground area" << std::endl;
    if (!testEdgeMaskDefaultIgnoresForegroundArea(errorMessage)) {
        return false;
    }
    std::cout << "  edge mask rectangle2 reject" << std::endl;
    if (!testEdgeMaskRectangle2Reject(errorMessage)) {
        return false;
    }
    std::cout << "  max candidates" << std::endl;
    if (!testMaxCandidates(errorMessage)) {
        return false;
    }
    std::cout << "  empty and invalid inputs" << std::endl;
    if (!testEmptyAndInvalidInputs(errorMessage)) {
        return false;
    }
    std::cout << "  from generation result" << std::endl;
    if (!testFromGenerationResult(errorMessage)) {
        return false;
    }
    std::cout << "  debug data" << std::endl;
    if (!testDebugData(errorMessage)) {
        return false;
    }
    if (errorMessage) {
        errorMessage->clear();
    }
    return true;
}

} // namespace VisionTools::Matching::ShapeMatch

#include "VisionTools/FindCircleTool.h"

#include <QElapsedTimer>
#include <QStringList>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace VisionTools {

namespace {

constexpr double pi = 3.14159265358979323846;

FindCircleParams legacyParamsFromRunParams(const FindCircleRunParams& runParams)
{
    FindCircleParams params;
    params.caliperParams = runParams.caliperRunParams;
    params.fitParams = runParams.fitParams;
    params.minEdgeResponse = runParams.minEdgeResponse;
    params.circleExpectedPositionTolerance = runParams.expectedPositionTolerance;
    return params;
}

CircleSearchRegion searchRegionFromRunParams(const FindCircleRunParams& runParams)
{
    const CircleArc& arc = runParams.expectedCircularArc;
    CircleSearchRegion region;
    region.centerX = arc.centerX;
    region.centerY = arc.centerY;
    region.radius = arc.radius;
    region.startAngleDeg = arc.startAngleDeg;
    region.spanAngleDeg = arc.spanAngleDeg;
    region.searchLength = runParams.caliperSearchLength;
    region.caliperWidth = runParams.caliperProjectionLength;
    region.caliperCount = std::max(3, runParams.numCalipers);
    region.searchDirection = runParams.searchDirection;
    return region;
}

CircleArc arcFromCircle(const CircleModel& circle)
{
    CircleArc arc;
    arc.centerX = circle.centerX;
    arc.centerY = circle.centerY;
    arc.radius = circle.radius;
    arc.startAngleDeg = 0.0;
    arc.spanAngleDeg = 360.0;
    return arc;
}

FindCircleResults resultsFromLegacyResult(const FindCircleResult& result)
{
    FindCircleResults results;
    results.rawResult = result;
    results.expectedCircularArc.centerX = result.searchRegion.centerX;
    results.expectedCircularArc.centerY = result.searchRegion.centerY;
    results.expectedCircularArc.radius = result.searchRegion.radius;
    results.expectedCircularArc.startAngleDeg = result.searchRegion.startAngleDeg;
    results.expectedCircularArc.spanAngleDeg = result.searchRegion.spanAngleDeg;
    results.fittedCircle = result.fitResult.circle;
    results.fittedCircularArc = arcFromCircle(result.fitResult.circle);
    results.calipers = result.calipers;
    results.caliperResults = result.caliperResults;
    results.candidatePoints = result.candidateEdgePoints;
    results.usedPoints = result.inlierPoints;
    results.ignoredPoints = result.rejectedEdgePoints;
    results.outlierPoints = result.outlierPoints;
    results.diagnostics = result.diagnostics;
    results.rmsError = result.rmsError;
    results.maxError = result.maxError;
    results.score = result.score;
    return results;
}

bool sameEdgePoint(const EdgePoint& a, const EdgePoint& b)
{
    constexpr double epsilon = 1.0e-6;
    return std::abs(a.x - b.x) <= epsilon
        && std::abs(a.y - b.y) <= epsilon
        && std::abs(a.position1D - b.position1D) <= epsilon;
}

double normalizedAngleDeg(double angleDeg)
{
    if (!std::isfinite(angleDeg)) {
        return 0.0;
    }
    while (angleDeg < 0.0) {
        angleDeg += 360.0;
    }
    while (angleDeg >= 360.0) {
        angleDeg -= 360.0;
    }
    return angleDeg;
}

bool isValidCircleForGeometryRefinement(const CircleSearchRegion& originalRegion, const CircleModel& circle)
{
    if (!std::isfinite(circle.centerX) || !std::isfinite(circle.centerY) || !std::isfinite(circle.radius)
        || circle.radius <= 0.0) {
        return false;
    }

    const double scale = std::max(1.0, originalRegion.searchLength);
    const double centerShiftX = circle.centerX - originalRegion.centerX;
    const double centerShiftY = circle.centerY - originalRegion.centerY;
    const double centerShift = std::sqrt(centerShiftX * centerShiftX + centerShiftY * centerShiftY);
    const double radiusShift = std::abs(circle.radius - originalRegion.radius);
    return centerShift <= scale && radiusShift <= scale;
}

double expectedPosition1DForCaliper(const CircleSearchRegion& region, const CaliperRegion& caliper)
{
    const double radialAngleDeg = region.searchDirection == CircleSearchDirection::Outward
        ? caliper.angleDeg
        : caliper.angleDeg - 180.0;
    const double radialAngleRad = normalizedAngleDeg(radialAngleDeg) * pi / 180.0;
    const double expectedX = region.centerX + region.radius * std::cos(radialAngleRad);
    const double expectedY = region.centerY + region.radius * std::sin(radialAngleRad);
    const double searchAngleRad = caliper.angleDeg * pi / 180.0;
    const double dirX = std::cos(searchAngleRad);
    const double dirY = std::sin(searchAngleRad);
    return (expectedX - caliper.centerX) * dirX + (expectedY - caliper.centerY) * dirY;
}

QString diagnosticSummaryText(const FindCircleDiagnosticSummary& diagnostics)
{
    return QStringLiteral(
               "FindCircle Summary:\n"
               "- caliperCount=%1\n"
               "- caliperHitCount=%2\n"
               "- selectedEdgeCount=%3\n"
               "- withinExpectedCount=%4\n"
               "- rejectedByExpectedWindowCount=%5\n"
               "- fitInputPointsCount=%6\n"
               "- initialFitPointCount=%7\n"
               "- inlierCount=%8\n"
               "- outlierCount=%9\n"
               "- finalFitPointCount=%10\n"
               "- ok=%11")
        .arg(diagnostics.caliperCount)
        .arg(diagnostics.caliperHitCount)
        .arg(diagnostics.selectedEdgeCount)
        .arg(diagnostics.withinExpectedCount)
        .arg(diagnostics.rejectedByExpectedWindowCount)
        .arg(diagnostics.fitInputPointsCount)
        .arg(diagnostics.initialFitPointCount)
        .arg(diagnostics.inlierCount)
        .arg(diagnostics.outlierCount)
        .arg(diagnostics.finalFitPointCount)
        .arg(diagnostics.ok ? QStringLiteral("true") : QStringLiteral("false"));
}

QString caliperDiagnosticText(const FindCircleCaliperDiagnostic& diagnostic)
{
    return QStringLiteral("FindCircle Caliper index=%1 center=(%2,%3) searchDirectionAngleDeg=%4 "
                          "selected=(%5,%6) response=%7 position1D=%8 expectedPosition1D=%9 "
                          "maxPositionDeviation=%10 withinExpected=%11 selectedByFallback=%12 "
                          "acceptedForFit=%13 rejectedReason=%14")
        .arg(diagnostic.index)
        .arg(diagnostic.centerX, 0, 'f', 3)
        .arg(diagnostic.centerY, 0, 'f', 3)
        .arg(diagnostic.searchDirectionAngleDeg, 0, 'f', 3)
        .arg(diagnostic.selectedX, 0, 'f', 3)
        .arg(diagnostic.selectedY, 0, 'f', 3)
        .arg(diagnostic.response, 0, 'f', 3)
        .arg(diagnostic.position1D, 0, 'f', 3)
        .arg(diagnostic.expectedPosition1D, 0, 'f', 3)
        .arg(diagnostic.maxPositionDeviation, 0, 'f', 3)
        .arg(diagnostic.withinExpected ? QStringLiteral("true") : QStringLiteral("false"))
        .arg(diagnostic.selectedByFallback ? QStringLiteral("true") : QStringLiteral("false"))
        .arg(diagnostic.acceptedForFit ? QStringLiteral("true") : QStringLiteral("false"))
        .arg(diagnostic.rejectedReason);
}

} // namespace

FindCircleTool::FindCircleTool()
{
    m_params.caliperParams.selection = EdgeSelection::NearestToExpected;
    m_params.caliperParams.expectedPosition1D = 0.0;
    m_params.caliperParams.allowFallbackSelection = false;
    m_runParams.caliperRunParams = m_params.caliperParams;
    m_runParams.fitParams = m_params.fitParams;
    m_runParams.minEdgeResponse = m_params.minEdgeResponse;
    m_runParams.expectedPositionTolerance = m_params.circleExpectedPositionTolerance;
}

void FindCircleTool::setInputImage(const ImageView& image)
{
    m_inputImage = image;
}

const ImageView& FindCircleTool::inputImage() const
{
    return m_inputImage;
}

FindCircleRunParams& FindCircleTool::runParams()
{
    return m_runParams;
}

const FindCircleRunParams& FindCircleTool::runParams() const
{
    return m_runParams;
}

const FindCircleResults& FindCircleTool::results() const
{
    return m_results;
}

const ToolRunStatus& FindCircleTool::runStatus() const
{
    return m_runStatus;
}

void FindCircleTool::run()
{
    QElapsedTimer timer;
    timer.start();

    const FindCircleParams savedParams = m_params;
    m_params = legacyParamsFromRunParams(m_runParams);
    const FindCircleResult legacyResult = run(m_inputImage, searchRegionFromRunParams(m_runParams));
    m_params = savedParams;

    m_results = resultsFromLegacyResult(legacyResult);
    m_runStatus.state = legacyResult.ok ? ToolRunState::Accept : ToolRunState::Error;
    m_runStatus.message = legacyResult.message;
    m_runStatus.code = legacyResult.ok ? 0 : 1;
    m_runStatus.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1000000.0;
}

void FindCircleTool::setParams(const FindCircleParams& params)
{
    m_params = params;
    m_params.minEdgeResponse = std::max(0.0, m_params.minEdgeResponse);
    m_runParams.caliperRunParams = m_params.caliperParams;
    m_runParams.fitParams = m_params.fitParams;
    m_runParams.minEdgeResponse = m_params.minEdgeResponse;
    m_runParams.expectedPositionTolerance = m_params.circleExpectedPositionTolerance;
}

const FindCircleParams& FindCircleTool::params() const
{
    return m_params;
}

FindCircleResult FindCircleTool::run(const ImageView& image, const CircleSearchRegion& region) const
{
    FindCircleResult result;
    result.searchRegion = region;

    if (!image.isValid()) {
        result.message = QStringLiteral("Invalid image");
        return result;
    }
    if (region.radius <= 0.0 || region.searchLength <= 0.0 || region.caliperCount < 3 || region.caliperWidth < 0.0) {
        result.message = QStringLiteral("Invalid circle search region");
        return result;
    }

    auto runCaliperPass = [&](const CircleSearchRegion& passRegion) {
        FindCircleResult passResult;
        passResult.searchRegion = passRegion;
        passResult.calipers = generateCalipers(passRegion);
        passResult.diagnostics.caliperCount = static_cast<int>(passResult.calipers.size());
        passResult.candidateEdgePoints.reserve(passResult.calipers.size());
        passResult.edgePoints.reserve(passResult.calipers.size());
        passResult.rejectedEdgePoints.reserve(passResult.calipers.size());

        CaliperParams caliperParams = m_params.caliperParams;
        caliperParams.selection = EdgeSelection::NearestToExpected;
        caliperParams.allowFallbackSelection = false;
        const double expectedTolerance = m_params.circleExpectedPositionTolerance > 0.0
            ? m_params.circleExpectedPositionTolerance
            : std::max(caliperParams.maxPositionDeviation, passRegion.searchLength * 0.5);
        caliperParams.maxPositionDeviation = std::max(0.0, expectedTolerance);

        CaliperTool caliperTool;
        for (size_t i = 0; i < passResult.calipers.size(); ++i) {
            const CaliperRegion& caliper = passResult.calipers[i];
            caliperParams.expectedPosition1D = expectedPosition1DForCaliper(passRegion, caliper);
            caliperTool.setParams(caliperParams);

            CaliperResult caliperResult = caliperTool.run(image, caliper);
            FindCircleCaliperDiagnostic diagnostic;
            diagnostic.index = static_cast<int>(i);
            diagnostic.centerX = caliper.centerX;
            diagnostic.centerY = caliper.centerY;
            diagnostic.searchDirectionAngleDeg = caliper.angleDeg;
            diagnostic.expectedPosition1D = caliperParams.expectedPosition1D;
            diagnostic.maxPositionDeviation = caliperParams.maxPositionDeviation;
            diagnostic.selectedByFallback = caliperResult.selectedByFallback;

            for (const EdgePoint& candidate : caliperResult.candidates) {
                if (candidate.valid) {
                    passResult.candidateEdgePoints.push_back(candidate);
                }
            }

            if (caliperResult.ok && !caliperResult.selectedEdges.empty()) {
                const EdgePoint edge = caliperResult.selectedEdges.front();
                diagnostic.hasSelectedEdge = edge.valid;
                diagnostic.selectedX = edge.x;
                diagnostic.selectedY = edge.y;
                diagnostic.response = edge.response;
                diagnostic.position1D = edge.position1D;
                ++passResult.diagnostics.caliperHitCount;
                ++passResult.diagnostics.selectedEdgeCount;

                const bool withinExpected = std::abs(edge.position1D - caliperParams.expectedPosition1D)
                    <= caliperParams.maxPositionDeviation;
                diagnostic.withinExpected = withinExpected;
                if (withinExpected) {
                    ++passResult.diagnostics.withinExpectedCount;
                }

                if (!edge.valid) {
                    diagnostic.rejectedReason = QStringLiteral("selected edge is invalid");
                } else if (!withinExpected) {
                    ++passResult.diagnostics.rejectedByExpectedWindowCount;
                    diagnostic.rejectedReason = QStringLiteral("outside expected position window");
                } else if (caliperResult.selectedByFallback && !m_params.caliperParams.allowFallbackSelection) {
                    diagnostic.rejectedReason = QStringLiteral("selected by fallback while fallback selection is disabled");
                } else if (std::abs(edge.response) < m_params.minEdgeResponse) {
                    diagnostic.rejectedReason = QStringLiteral("response below minEdgeResponse");
                } else {
                    diagnostic.acceptedForFit = true;
                    passResult.edgePoints.push_back(edge);
                }

                if (edge.valid && !diagnostic.acceptedForFit) {
                    passResult.rejectedEdgePoints.push_back(edge);
                }
            } else {
                diagnostic.rejectedReason = caliperResult.message.isEmpty()
                    ? QStringLiteral("no selected edge")
                    : caliperResult.message;
                for (const EdgePoint& candidate : caliperResult.candidates) {
                    if (candidate.valid) {
                        passResult.rejectedEdgePoints.push_back(candidate);
                    }
                }
            }

            CaliperResult storedCaliperResult;
            storedCaliperResult.ok = caliperResult.ok;
            storedCaliperResult.profile = caliperResult.profile;
            storedCaliperResult.smoothedProfile = caliperResult.smoothedProfile;
            storedCaliperResult.gradient = caliperResult.gradient;
            storedCaliperResult.candidates = caliperResult.candidates;
            storedCaliperResult.selectedEdges = caliperResult.selectedEdges;
            storedCaliperResult.selectedByFallback = caliperResult.selectedByFallback;
            storedCaliperResult.message = caliperResult.message;
            passResult.caliperResults.push_back(std::move(storedCaliperResult));
        }
        passResult.diagnostics.fitInputPointsCount = static_cast<int>(passResult.edgePoints.size());
        return passResult;
    };

    FindCircleResult initialPass = runCaliperPass(region);
    initialPass.searchRegion = region;
    initialPass.diagnostics.initialFitPointCount = initialPass.diagnostics.fitInputPointsCount;
    if (initialPass.edgePoints.size() < 3) {
        initialPass.message = QStringLiteral("Not enough accepted edge points for circle fitting. fitInputPointsCount=%1")
                                  .arg(static_cast<int>(initialPass.edgePoints.size()));
        initialPass.diagnostics.ok = false;
        return initialPass;
    }

    CircleFitter fitter;
    fitter.setParams(m_params.fitParams);
    const CircleFitResult initialFitResult = fitter.fit(initialPass.edgePoints);
    initialPass.initialFitResult = initialFitResult;
    if (!initialFitResult.ok || !isValidCircleForGeometryRefinement(region, initialFitResult.circle)) {
        initialPass.fitResult = initialFitResult;
        initialPass.inputPoints = initialFitResult.inputPoints;
        initialPass.inlierPoints = initialFitResult.inlierPoints;
        initialPass.outlierPoints = initialFitResult.outlierPoints;
        initialPass.rmsError = initialFitResult.rmsError;
        initialPass.maxError = initialFitResult.maxError;
        initialPass.score = initialFitResult.score;
        initialPass.ok = initialFitResult.ok;
        initialPass.message = initialFitResult.message;
        initialPass.diagnostics.inlierCount = static_cast<int>(initialPass.inlierPoints.size());
        initialPass.diagnostics.outlierCount = static_cast<int>(initialPass.outlierPoints.size());
        initialPass.diagnostics.finalFitPointCount = initialPass.diagnostics.inlierCount;
        initialPass.diagnostics.ok = initialPass.ok;
        return initialPass;
    }

    CircleSearchRegion refinedRegion = region;
    refinedRegion.centerX = initialFitResult.circle.centerX;
    refinedRegion.centerY = initialFitResult.circle.centerY;
    refinedRegion.radius = initialFitResult.circle.radius;
    FindCircleResult finalResult = runCaliperPass(refinedRegion);
    finalResult.searchRegion = region;
    finalResult.initialFitResult = initialFitResult;
    finalResult.diagnostics.initialFitPointCount = static_cast<int>(initialPass.edgePoints.size());
    finalResult.diagnostics.geometryRefinementUsed = true;

    if (finalResult.edgePoints.size() < 3) {
        finalResult.message = QStringLiteral("Not enough accepted edge points after geometry refinement. fitInputPointsCount=%1")
                                  .arg(static_cast<int>(finalResult.edgePoints.size()));
        finalResult.diagnostics.ok = false;
        return finalResult;
    }

    CircleFitResult fitResult = fitter.fit(finalResult.edgePoints);
    finalResult.fitResult.ok = fitResult.ok;
    finalResult.fitResult.circle = fitResult.circle;
    finalResult.fitResult.rmsError = fitResult.rmsError;
    finalResult.fitResult.maxError = fitResult.maxError;
    finalResult.fitResult.score = fitResult.score;
    finalResult.fitResult.message = fitResult.ok ? QStringLiteral("OK") : QStringLiteral("Circle fit failed");
    finalResult.inputPoints = std::move(fitResult.inputPoints);
    finalResult.inlierPoints = std::move(fitResult.inlierPoints);
    finalResult.outlierPoints = std::move(fitResult.outlierPoints);
    finalResult.rmsError = finalResult.fitResult.rmsError;
    finalResult.maxError = finalResult.fitResult.maxError;
    finalResult.score = finalResult.fitResult.score;
    finalResult.ok = finalResult.fitResult.ok;
    finalResult.message = finalResult.fitResult.message;
    finalResult.diagnostics.inlierCount = static_cast<int>(finalResult.inlierPoints.size());
    finalResult.diagnostics.outlierCount = static_cast<int>(finalResult.outlierPoints.size());
    finalResult.diagnostics.finalFitPointCount = finalResult.diagnostics.inlierCount;
    finalResult.diagnostics.ok = finalResult.ok;
    return finalResult;
}

std::vector<CaliperRegion> FindCircleTool::generateCalipers(const CircleSearchRegion& region) const
{
    std::vector<CaliperRegion> calipers;
    if (region.caliperCount <= 0) {
        return calipers;
    }

    calipers.reserve(static_cast<size_t>(region.caliperCount));
    const bool fullCircle = std::abs(region.spanAngleDeg) >= 360.0;
    const double denominator = fullCircle
        ? static_cast<double>(region.caliperCount)
        : static_cast<double>(std::max(1, region.caliperCount - 1));
    const double angleStep = region.spanAngleDeg / denominator;

    for (int i = 0; i < region.caliperCount; ++i) {
        const double angleDeg = region.startAngleDeg + i * angleStep;
        const double angleRad = angleDeg * pi / 180.0;
        const double radialX = std::cos(angleRad);
        const double radialY = std::sin(angleRad);

        CaliperRegion caliper;
        caliper.centerX = region.centerX + region.radius * radialX;
        caliper.centerY = region.centerY + region.radius * radialY;
        caliper.length = region.searchLength;
        caliper.width = region.caliperWidth;
        caliper.angleDeg = region.searchDirection == CircleSearchDirection::Outward
            ? angleDeg
            : angleDeg + 180.0;
        calipers.push_back(caliper);
    }

    return calipers;
}

} // namespace VisionTools

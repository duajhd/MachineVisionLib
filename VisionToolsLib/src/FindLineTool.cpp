#include "VisionTools/FindLineTool.h"

#include <QElapsedTimer>

#include <algorithm>
#include <cmath>

namespace VisionTools {

namespace {

constexpr double pi = 3.14159265358979323846;

FindLineParams legacyParamsFromRunParams(const FindLineRunParams& runParams)
{
    FindLineParams params;
    params.caliperParams = runParams.caliperRunParams;
    params.fitParams = runParams.fitParams;
    params.minEdgeResponse = runParams.minEdgeResponse;
    return params;
}

LineSearchRegion searchRegionFromRunParams(const FindLineRunParams& runParams)
{
    const LineSegment& segment = runParams.expectedLineSegment;
    LineSearchRegion region;
    region.centerX = 0.5 * (segment.x1 + segment.x2);
    region.centerY = 0.5 * (segment.y1 + segment.y2);
    const double dx = segment.x2 - segment.x1;
    const double dy = segment.y2 - segment.y1;
    region.length = std::hypot(dx, dy);
    region.searchLength = runParams.caliperSearchLength;
    region.angleDeg = std::atan2(dy, dx) * 180.0 / pi;
    region.searchDirectionAngleDeg = runParams.searchDirectionAngleDeg;
    region.caliperCount = std::max(2, runParams.numCalipers);
    region.caliperWidth = runParams.caliperProjectionLength;
    return region;
}

FindLineResults resultsFromLegacyResult(const FindLineResult& result)
{
    FindLineResults results;
    results.rawResult = result;
    results.fittedLine = result.fitResult.line;
    results.searchRegion = result.searchRegion;
    results.calipers = result.calipers;
    results.caliperResults = result.caliperResults;
    results.candidatePoints = result.edgePoints;
    results.usedPoints = result.inlierPoints;
    results.ignoredPoints = result.outlierPoints;
    results.outlierPoints = result.outlierPoints;
    results.rmsError = result.rmsError;
    results.maxError = result.maxError;
    results.score = result.score;
    return results;
}

} // namespace

FindLineTool::FindLineTool()
{
    m_params.caliperParams.selection = EdgeSelection::Strongest;
    m_runParams.caliperRunParams = m_params.caliperParams;
    m_runParams.fitParams = m_params.fitParams;
    m_runParams.minEdgeResponse = m_params.minEdgeResponse;
}

void FindLineTool::setInputImage(const ImageView& image)
{
    m_inputImage = image;
}

const ImageView& FindLineTool::inputImage() const
{
    return m_inputImage;
}

FindLineRunParams& FindLineTool::runParams()
{
    return m_runParams;
}

const FindLineRunParams& FindLineTool::runParams() const
{
    return m_runParams;
}

const FindLineResults& FindLineTool::results() const
{
    return m_results;
}

const ToolRunStatus& FindLineTool::runStatus() const
{
    return m_runStatus;
}

void FindLineTool::run()
{
    QElapsedTimer timer;
    timer.start();

    const FindLineParams savedParams = m_params;
    m_params = legacyParamsFromRunParams(m_runParams);
    const FindLineResult legacyResult = run(m_inputImage, searchRegionFromRunParams(m_runParams));
    m_params = savedParams;

    m_results = resultsFromLegacyResult(legacyResult);
    m_runStatus.state = legacyResult.ok ? ToolRunState::Accept : ToolRunState::Error;
    m_runStatus.message = legacyResult.message;
    m_runStatus.code = legacyResult.ok ? 0 : 1;
    m_runStatus.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1000000.0;
}

void FindLineTool::setParams(const FindLineParams& params)
{
    m_params = params;
    m_params.minEdgeResponse = std::max(0.0, m_params.minEdgeResponse);
    m_runParams.caliperRunParams = m_params.caliperParams;
    m_runParams.fitParams = m_params.fitParams;
    m_runParams.minEdgeResponse = m_params.minEdgeResponse;
}

const FindLineParams& FindLineTool::params() const
{
    return m_params;
}

FindLineResult FindLineTool::run(const ImageView& image, const LineSearchRegion& region) const
{
    FindLineResult result;
    result.searchRegion = region;

    if (!image.isValid()) {
        result.message = QStringLiteral("Invalid image");
        return result;
    }
    if (region.length <= 0.0 || region.searchLength <= 0.0 || region.caliperCount < 2 || region.caliperWidth < 0.0
        || !std::isfinite(region.angleDeg) || !std::isfinite(region.searchDirectionAngleDeg)) {
        result.message = QStringLiteral("Invalid line search region");
        return result;
    }

    result.calipers = generateCalipers(region);

    CaliperTool caliperTool;
    caliperTool.setParams(m_params.caliperParams);

    for (const CaliperRegion& caliper : result.calipers) {
        CaliperResult caliperResult = caliperTool.run(image, caliper);
        if (caliperResult.ok && !caliperResult.selectedEdges.empty()) {
            const EdgePoint& edge = caliperResult.selectedEdges.front();
            if (edge.valid && std::abs(edge.response) >= m_params.minEdgeResponse) {
                result.edgePoints.push_back(edge);
            }
        }
        result.caliperResults.push_back(std::move(caliperResult));
    }

    LineFitter fitter;
    fitter.setParams(m_params.fitParams);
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

std::vector<CaliperRegion> FindLineTool::generateCalipers(const LineSearchRegion& region) const
{
    std::vector<CaliperRegion> calipers;
    if (region.caliperCount <= 0) {
        return calipers;
    }

    calipers.reserve(static_cast<size_t>(region.caliperCount));
    const double angleRad = region.angleDeg * pi / 180.0;
    const double lineDirX = std::cos(angleRad);
    const double lineDirY = std::sin(angleRad);
    const double searchAngleDeg = region.searchDirectionAngleDeg;
    const double step = region.caliperCount > 1
        ? region.length / static_cast<double>(region.caliperCount - 1)
        : 0.0;

    for (int i = 0; i < region.caliperCount; ++i) {
        const double offset = region.caliperCount > 1 ? -region.length * 0.5 + i * step : 0.0;

        CaliperRegion caliper;
        caliper.centerX = region.centerX + offset * lineDirX;
        caliper.centerY = region.centerY + offset * lineDirY;
        caliper.length = region.searchLength;
        caliper.width = region.caliperWidth;
        caliper.angleDeg = searchAngleDeg;
        calipers.push_back(caliper);
    }

    return calipers;
}

} // namespace VisionTools

#include "VisionTools/FindLineTool.h"
#include "VisionTools/ImageView.h"

#include <QCoreApplication>
#include <QDir>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QPainter>
#include <QPen>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace VisionTools;

namespace {

constexpr double pi = 3.14159265358979323846;

struct SyntheticLineCase
{
    std::string name;
    double lineAngleDeg = 0.0;
    double centerX = 320.0;
    double centerY = 240.0;
    EdgePolarity polarity = EdgePolarity::DarkToLight;
};

struct GroundTruthLine
{
    double nx = 0.0;
    double ny = 0.0;
    double rho = 0.0;
};

QImage createSlantedEdgeImage(const SyntheticLineCase& testCase)
{
    constexpr int width = 640;
    constexpr int height = 480;
    QImage image(width, height, QImage::Format_Grayscale8);

    const double angleRad = testCase.lineAngleDeg * pi / 180.0;
    const double nx = -std::sin(angleRad);
    const double ny = std::cos(angleRad);

    std::mt19937 rng(7);
    std::uniform_int_distribution<int> noise(-3, 3);

    for (int y = 0; y < height; ++y) {
        uchar* row = image.scanLine(y);
        for (int x = 0; x < width; ++x) {
            const double signedDistance = (x - testCase.centerX) * nx + (y - testCase.centerY) * ny;
            const bool darkToLight = testCase.polarity == EdgePolarity::DarkToLight;
            const int base = signedDistance < 0.0
                ? (darkToLight ? 50 : 200)
                : (darkToLight ? 200 : 50);
            row[x] = static_cast<uchar>(std::clamp(base + noise(rng), 0, 255));
        }
    }

    return image;
}

GroundTruthLine groundTruthLine(const SyntheticLineCase& testCase)
{
    const double angleRad = testCase.lineAngleDeg * pi / 180.0;
    GroundTruthLine line;
    line.nx = -std::sin(angleRad);
    line.ny = std::cos(angleRad);
    line.rho = line.nx * testCase.centerX + line.ny * testCase.centerY;
    if (line.rho < 0.0) {
        line.rho = -line.rho;
        line.nx = -line.nx;
        line.ny = -line.ny;
    }
    return line;
}

double fittedLineAngleDeg(const LineModel& line)
{
    const double angle = std::atan2(line.y2 - line.y1, line.x2 - line.x1) * 180.0 / pi;
    return angle < 0.0 ? angle + 180.0 : angle;
}

double lineAngleErrorDeg(double measuredDeg, double expectedDeg)
{
    double delta = std::fmod(measuredDeg - expectedDeg + 90.0, 180.0);
    if (delta < 0.0) {
        delta += 180.0;
    }
    return delta - 90.0;
}

double lineRhoError(const LineModel& measured, const GroundTruthLine& expected)
{
    double dot = measured.nx * expected.nx + measured.ny * expected.ny;
    double rho = measured.rho;
    if (dot < 0.0) {
        rho = -rho;
    }
    return rho - expected.rho;
}

QJsonObject edgePointToJson(const EdgePoint& point)
{
    QJsonObject object;
    object.insert(QStringLiteral("x"), point.x);
    object.insert(QStringLiteral("y"), point.y);
    object.insert(QStringLiteral("response"), point.response);
    object.insert(QStringLiteral("position1D"), point.position1D);
    object.insert(QStringLiteral("subIndex"), point.subIndex);
    object.insert(QStringLiteral("valid"), point.valid);
    return object;
}

QJsonArray edgePointsToJson(const std::vector<EdgePoint>& points)
{
    QJsonArray array;
    for (const EdgePoint& point : points) {
        array.append(edgePointToJson(point));
    }
    return array;
}

QJsonObject lineToJson(const LineModel& line)
{
    QJsonObject object;
    object.insert(QStringLiteral("thetaRad"), line.theta);
    object.insert(QStringLiteral("rho"), line.rho);
    object.insert(QStringLiteral("x1"), line.x1);
    object.insert(QStringLiteral("y1"), line.y1);
    object.insert(QStringLiteral("x2"), line.x2);
    object.insert(QStringLiteral("y2"), line.y2);
    object.insert(QStringLiteral("nx"), line.nx);
    object.insert(QStringLiteral("ny"), line.ny);
    object.insert(QStringLiteral("angleDeg"), fittedLineAngleDeg(line));
    return object;
}

QImage createOverlay(const QImage& source,
                     const FindLineResult& result,
                     const SyntheticLineCase& testCase)
{
    QImage overlay = source.convertToFormat(QImage::Format_RGB32);
    QPainter painter(&overlay);
    painter.setRenderHint(QPainter::Antialiasing, true);

    const double gtAngleRad = testCase.lineAngleDeg * pi / 180.0;
    const double gtDx = std::cos(gtAngleRad);
    const double gtDy = std::sin(gtAngleRad);
    painter.setPen(QPen(QColor(80, 220, 255), 2.0));
    painter.drawLine(QPointF(testCase.centerX - gtDx * 300.0, testCase.centerY - gtDy * 300.0),
                     QPointF(testCase.centerX + gtDx * 300.0, testCase.centerY + gtDy * 300.0));

    painter.setPen(QPen(QColor(255, 210, 80), 1.0));
    for (const CaliperRegion& caliper : result.calipers) {
        const double angleRad = caliper.angleDeg * pi / 180.0;
        const double dx = std::cos(angleRad) * caliper.length * 0.5;
        const double dy = std::sin(angleRad) * caliper.length * 0.5;
        painter.drawLine(QPointF(caliper.centerX - dx, caliper.centerY - dy),
                         QPointF(caliper.centerX + dx, caliper.centerY + dy));
    }

    painter.setPen(QPen(QColor(60, 240, 110), 2.0));
    if (result.ok) {
        painter.drawLine(QPointF(result.fitResult.line.x1, result.fitResult.line.y1),
                         QPointF(result.fitResult.line.x2, result.fitResult.line.y2));
    }

    painter.setPen(QPen(QColor(255, 80, 80), 5.0));
    for (const EdgePoint& point : result.edgePoints) {
        painter.drawPoint(QPointF(point.x, point.y));
    }

    return overlay;
}

void saveCaseReport(const QString& outputDir,
                    const SyntheticLineCase& testCase,
                    const FindLineResult& result,
                    double angleErrorDeg,
                    double rhoError)
{
    QJsonObject report;
    report.insert(QStringLiteral("type"), QStringLiteral("FindLineSyntheticSelfTest"));
    report.insert(QStringLiteral("caseName"), QString::fromStdString(testCase.name));
    report.insert(QStringLiteral("ok"), result.ok);
    report.insert(QStringLiteral("message"), result.message);
    report.insert(QStringLiteral("trueAngleDeg"), testCase.lineAngleDeg);
    report.insert(QStringLiteral("fittedAngleDeg"), result.ok ? fittedLineAngleDeg(result.fitResult.line) : 0.0);
    report.insert(QStringLiteral("angleErrorDeg"), angleErrorDeg);
    report.insert(QStringLiteral("rhoError"), rhoError);
    report.insert(QStringLiteral("edgePointCount"), static_cast<int>(result.edgePoints.size()));
    report.insert(QStringLiteral("inlierCount"), static_cast<int>(result.inlierPoints.size()));
    report.insert(QStringLiteral("outlierCount"), static_cast<int>(result.outlierPoints.size()));
    report.insert(QStringLiteral("rmsError"), result.rmsError);
    report.insert(QStringLiteral("maxError"), result.maxError);
    report.insert(QStringLiteral("score"), result.score);
    report.insert(QStringLiteral("line"), lineToJson(result.fitResult.line));
    report.insert(QStringLiteral("edgePoints"), edgePointsToJson(result.edgePoints));

    QFile file(outputDir + QStringLiteral("/") + QString::fromStdString(testCase.name) + QStringLiteral(".json"));
    if (file.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        file.write(QJsonDocument(report).toJson(QJsonDocument::Indented));
    }
}

} // namespace

int main(int argc, char* argv[])
{
    QCoreApplication app(argc, argv);

    const QString outputDir = QDir::current().filePath(QStringLiteral("findline_selftest"));
    QDir().mkpath(outputDir);

    const std::vector<SyntheticLineCase> cases = {
        {"angle_0_dark_to_light", 0.0, 320.0, 240.0, EdgePolarity::DarkToLight},
        {"angle_12_dark_to_light", 12.0, 320.0, 240.0, EdgePolarity::DarkToLight},
        {"angle_45_dark_to_light", 45.0, 320.0, 240.0, EdgePolarity::DarkToLight},
        {"angle_88_dark_to_light", 88.0, 320.0, 240.0, EdgePolarity::DarkToLight},
        {"angle_135_dark_to_light", 135.0, 320.0, 240.0, EdgePolarity::DarkToLight},
        {"angle_12_light_to_dark", 12.0, 320.0, 240.0, EdgePolarity::LightToDark},
    };

    bool allOk = true;
    QJsonArray summary;

    for (const SyntheticLineCase& testCase : cases) {
        const QImage image = createSlantedEdgeImage(testCase);
        const ImageView imageView(image);

        LineSearchRegion region;
        region.centerX = testCase.centerX;
        region.centerY = testCase.centerY;
        region.length = 360.0;
        region.searchLength = 100.0;
        region.angleDeg = testCase.lineAngleDeg;
        region.searchDirectionAngleDeg = testCase.lineAngleDeg + 90.0;
        region.caliperCount = 15;
        region.caliperWidth = 18.0;

        FindLineParams params;
        params.caliperParams.sampleCount = 101;
        params.caliperParams.projectionCount = 7;
        params.caliperParams.smoothingSigma = 1.0;
        params.caliperParams.minResponse = 5.0;
        params.caliperParams.polarity = testCase.polarity;
        params.caliperParams.selection = EdgeSelection::Strongest;
        params.caliperParams.enableSubpixel = true;
        params.fitParams.maxResidual = 2.0;
        params.fitParams.minInlierCount = 6;
        params.minEdgeResponse = 5.0;

        FindLineTool tool;
        tool.setParams(params);
        const FindLineResult result = tool.run(imageView, region);
        const double fitAngleDeg = result.ok ? fittedLineAngleDeg(result.fitResult.line) : 0.0;
        const double angleError = result.ok ? lineAngleErrorDeg(fitAngleDeg, testCase.lineAngleDeg) : 999.0;
        const double rhoError = result.ok ? lineRhoError(result.fitResult.line, groundTruthLine(testCase)) : 999.0;
        const bool caseOk = result.ok
            && std::abs(angleError) <= 0.25
            && std::abs(rhoError) <= 1.0
            && result.rmsError <= 0.75
            && result.edgePoints.size() >= 12;
        allOk = allOk && caseOk;

        const QString baseName = QString::fromStdString(testCase.name);
        image.save(outputDir + QStringLiteral("/") + baseName + QStringLiteral("_input.png"));
        createOverlay(image, result, testCase).save(outputDir + QStringLiteral("/") + baseName + QStringLiteral("_overlay.png"));
        saveCaseReport(outputDir, testCase, result, angleError, rhoError);

        QJsonObject row;
        row.insert(QStringLiteral("caseName"), baseName);
        row.insert(QStringLiteral("ok"), caseOk);
        row.insert(QStringLiteral("toolOk"), result.ok);
        row.insert(QStringLiteral("trueAngleDeg"), testCase.lineAngleDeg);
        row.insert(QStringLiteral("fittedAngleDeg"), fitAngleDeg);
        row.insert(QStringLiteral("angleErrorDeg"), angleError);
        row.insert(QStringLiteral("rhoError"), rhoError);
        row.insert(QStringLiteral("edgePointCount"), static_cast<int>(result.edgePoints.size()));
        row.insert(QStringLiteral("rmsError"), result.rmsError);
        row.insert(QStringLiteral("maxError"), result.maxError);
        summary.append(row);

        std::cout << testCase.name
                  << " ok=" << (caseOk ? "true" : "false")
                  << " toolOk=" << (result.ok ? "true" : "false")
                  << " points=" << result.edgePoints.size()
                  << " trueAngle=" << testCase.lineAngleDeg
                  << " fittedAngle=" << fitAngleDeg
                  << " angleErr=" << angleError
                  << " rhoErr=" << rhoError
                  << " rms=" << result.rmsError
                  << " max=" << result.maxError
                  << "\n";
    }

    QJsonObject summaryReport;
    summaryReport.insert(QStringLiteral("type"), QStringLiteral("FindLineSyntheticSelfTestSummary"));
    summaryReport.insert(QStringLiteral("ok"), allOk);
    summaryReport.insert(QStringLiteral("outputDir"), outputDir);
    summaryReport.insert(QStringLiteral("cases"), summary);

    QFile summaryFile(outputDir + QStringLiteral("/summary.json"));
    if (summaryFile.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        summaryFile.write(QJsonDocument(summaryReport).toJson(QJsonDocument::Indented));
    }

    std::cout << "OutputDir: " << outputDir.toStdString() << "\n";
    return allOk ? 0 : 1;
}

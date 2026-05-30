#pragma once

#include "VisionTools/Matching/MatchFinalizer.h"
#include "VisionTools/Matching/EdgeIntersectionPoseEstimator.h"
#include "VisionTools/Matching/ContourCoarseMatcher.h"
#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/Matching/TemplateBuilder.h"
#include "VisionTools/VisionTools_global.h"

#include <QJsonObject>
#include <QString>
#include <QStringList>
#include <QVariantMap>

#include <opencv2/core.hpp>

#include <chrono>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

struct VISIONTOOLS_API ShapeMatchOptimizationOptions
{
    bool enabled = false;
    bool disableDebugDataForRuntime = true;
    bool skipBestResponseMap = true;
    bool reuseBuffers = true;
    bool parallelizeCandidates = false;
    int minCandidatesForParallel = 2;
    int maxThreads = 0;
    bool precomputeRotatedTemplatePoints = true;
    double precomputeAngleStepDeg = 1.0;
    bool precomputeResponseKernels = true;
    bool cacheOrientationBinnedDistanceMaps = true;
    bool optimizeTemplatePointSampling = true;
    bool optimizeRefinePointSampling = true;
    bool enableEarlyReject = true;
    bool enableAngleEarlyExit = false;
    bool useOpenCvParallelFor = false;
    bool useQtConcurrent = false;
    bool useStdParallel = false;
    bool collectDetailedStats = true;

    ValidationResult validate() const;
    QJsonObject toJson() const;
};

struct VISIONTOOLS_API PhaseTiming
{
    QString phaseName;
    double elapsedMs = 0.0;
    int candidateCountIn = 0;
    int candidateCountOut = 0;
    int rejectedCount = 0;
    int imageWidth = 0;
    int imageHeight = 0;
    int templatePointCount = 0;
    int roiEdgePointCount = 0;
    int angleCount = 0;
    int responseMapCount = 0;
    int lmIterationCount = 0;
    QVariantMap extra;

    QJsonObject toJson() const;
};

struct VISIONTOOLS_API ShapeMatchRunProfile
{
    QString caseId;
    QString caseName;
    std::vector<PhaseTiming> phases;
    double totalElapsedMs = 0.0;
    int rawCandidateCount = 0;
    int filteredCandidateCount = 0;
    int roiEdgeCandidateCount = 0;
    int responseCandidateCount = 0;
    int refinedCandidateCount = 0;
    int finalCandidateCount = 0;
    MatchResult matchResult;
    QVariantMap metadata;

    QJsonObject toJson() const;
};

struct VISIONTOOLS_API GroundTruthPose
{
    bool hasTarget = true;
    Pose2D pose0;
    cv::Rect2f bbox0;
    double centerTolerancePx = 2.0;
    double angleToleranceDeg = 2.0;
    int rotationalSymmetryOrder = 1;
};

struct VISIONTOOLS_API ShapeMatchTestCase
{
    QString id;
    QString name;
    cv::Mat templateImage;
    cv::Mat inputImage;
    cv::Rect templateRoi;
    cv::Mat templateMask;
    ShapeMatchParams params;
    GroundTruthPose groundTruth;
    QVariantMap metadata;
};

struct VISIONTOOLS_API ShapeMatchAccuracyMetrics
{
    QString caseId;
    bool expectedHasTarget = false;
    bool detected = false;
    bool truePositive = false;
    bool falsePositive = false;
    bool falseNegative = false;
    bool trueNegative = false;
    double centerErrorPx = 0.0;
    double angleErrorDeg = 0.0;
    double finalScore = 0.0;
    double responseScore = 0.0;
    double refineScore = 0.0;
    double rmsError = 0.0;
    double inlierRatio = 0.0;
    bool poseWithinTolerance = false;
    QString failureReason;
    QVariantMap extra;

    QJsonObject toJson() const;
};

struct VISIONTOOLS_API ShapeMatchBenchmarkSummary
{
    int caseCount = 0;
    int truePositiveCount = 0;
    int falsePositiveCount = 0;
    int falseNegativeCount = 0;
    int trueNegativeCount = 0;
    double detectionRate = 0.0;
    double falsePositiveRate = 0.0;
    double falseNegativeRate = 0.0;
    double meanCenterErrorPx = 0.0;
    double medianCenterErrorPx = 0.0;
    double p95CenterErrorPx = 0.0;
    double meanAngleErrorDeg = 0.0;
    double medianAngleErrorDeg = 0.0;
    double p95AngleErrorDeg = 0.0;
    double meanRuntimeMs = 0.0;
    double medianRuntimeMs = 0.0;
    double p95RuntimeMs = 0.0;
    double p99RuntimeMs = 0.0;
    QVariantMap phaseRuntimeStats;

    QJsonObject toJson() const;
};

struct VISIONTOOLS_API ShapeMatchBenchmarkReport
{
    QString reportId;
    QString timestamp;
    QString gitCommit;
    QString buildType;
    QString compilerInfo;
    QString qtVersion;
    QString opencvVersion;
    ShapeMatchParams params;
    ShapeMatchOptimizationOptions optimizationOptions;
    std::vector<ShapeMatchRunProfile> profiles;
    std::vector<ShapeMatchAccuracyMetrics> accuracy;
    ShapeMatchBenchmarkSummary summary;

    QJsonObject toJson() const;
    bool saveJson(const QString& path, QString* errorMessage = nullptr) const;
    bool saveCsv(const QString& path, QString* errorMessage = nullptr) const;
};

class VISIONTOOLS_API ScopedPhaseTimer
{
public:
    ScopedPhaseTimer(const QString& phaseName, ShapeMatchRunProfile* profile);
    ~ScopedPhaseTimer();

    PhaseTiming& timing();

private:
    ShapeMatchRunProfile* profile_ = nullptr;
    std::size_t index_ = 0;
    std::chrono::steady_clock::time_point start_;
};

VISIONTOOLS_API double mean(const std::vector<double>& values);
VISIONTOOLS_API double median(std::vector<double> values);
VISIONTOOLS_API double percentile(std::vector<double> values, double p);

enum class SyntheticShapeType
{
    Rectangle,
    LShape,
    Cross,
    Ring,
    Triangle,
    Arrow,
    CustomTemplate
};

struct VISIONTOOLS_API SyntheticCaseOptions
{
    QString id;
    QString name;
    cv::Size imageSize = cv::Size(640, 480);
    cv::Size templateSize = cv::Size(80, 60);
    SyntheticShapeType shapeType = SyntheticShapeType::LShape;
    Pose2D pose0;
    double backgroundGray = 20.0;
    double objectGray = 200.0;
    double noiseStdDev = 0.0;
    double blurSigma = 0.0;
    double brightnessOffset = 0.0;
    double contrastScale = 1.0;
    double occlusionRatio = 0.0;
    int distractorCount = 0;
    bool hasTarget = true;
    int randomSeed = 0;
    double backgroundTextureStrength = 0.0;
    bool generateTemplateMask = true;
    ShapeMatchParams params;
};

class VISIONTOOLS_API ShapeMatchSyntheticData
{
public:
    static ShapeMatchTestCase generateSyntheticCase(const SyntheticCaseOptions& options);
    static std::vector<ShapeMatchTestCase> generateSyntheticSuite();
};

class VISIONTOOLS_API ShapeMatchAccuracyEvaluator
{
public:
    static double poseAngleErrorDeg(double predictedDeg, double truthDeg, int rotationalSymmetryOrder);
    static ShapeMatchAccuracyMetrics evaluateCase(const ShapeMatchTestCase& testCase, const MatchResult& result);
    static ShapeMatchBenchmarkSummary summarize(const std::vector<ShapeMatchAccuracyMetrics>& accuracy,
                                                const std::vector<ShapeMatchRunProfile>& profiles);
};

struct VISIONTOOLS_API RegressionCaseExpectation
{
    bool expectOk = true;
    double maxCenterErrorPx = 2.0;
    double maxAngleErrorDeg = 2.0;
    double minFinalScore = 0.05;
    double maxRuntimeMs = 0.0;
    bool allowPoseOutsideTolerance = false;
};

struct VISIONTOOLS_API RegressionCase
{
    ShapeMatchTestCase testCase;
    RegressionCaseExpectation expectation;
};

struct VISIONTOOLS_API RegressionResult
{
    bool ok = false;
    QString message;
    std::vector<ShapeMatchAccuracyMetrics> accuracy;
    std::vector<ShapeMatchRunProfile> profiles;
    QStringList failedCaseIds;
    ShapeMatchBenchmarkSummary summary;

    QJsonObject toJson() const;
};

class VISIONTOOLS_API ShapeMatchPipelineRunner
{
public:
    struct RunResult
    {
        bool ok = false;
        QString message;
        TemplateBuildResult templateBuild;
        ImagePreprocessResult preprocess;
        CandidateGenerationResult candidateGeneration;
        CandidateFilterResult candidateFilter;
        ContourCoarseResult contourCoarse;
        EdgeIntersectionPoseResult edgeIntersection;
        RoiEdgeExtractionResult roiEdges;
        ResponseSearchResult response;
        PoseRefineResult refine;
        FinalSelectionResult finalSelection;
        ShapeMatchRunProfile profile;
    };

    ShapeMatchPipelineRunner();

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    void setOptimizationOptions(const ShapeMatchOptimizationOptions& options);
    const ShapeMatchOptimizationOptions& optimizationOptions() const;

    RunResult run(const ShapeMatchTestCase& testCase) const;

private:
    ShapeMatchParams params_;
    ShapeMatchOptimizationOptions optimizationOptions_;
};

class VISIONTOOLS_API ShapeMatchRegressionSuite
{
public:
    explicit ShapeMatchRegressionSuite(const ShapeMatchPipelineRunner& runner);

    RegressionResult run(const std::vector<RegressionCase>& cases) const;
    static std::vector<RegressionCase> defaultSyntheticRegressionCases();

private:
    ShapeMatchPipelineRunner runner_;
};

VISIONTOOLS_API bool shapeMatchPerformancePhase10SelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

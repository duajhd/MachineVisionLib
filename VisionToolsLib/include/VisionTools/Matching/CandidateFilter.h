#pragma once

#include "VisionTools/Matching/CandidateGenerationTypes.h"
#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/Matching/TemplateBuilder.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

enum class RoiBuildMode
{
    FromCandidateRect,
    FromCandidateCenterAndTemplate,
    Hybrid
};

struct VISIONTOOLS_API CandidateFilterOptions
{
    cv::Size imageSize0;
    bool keepRejectedCandidates = true;
    bool rejectOverflowCandidates = true;
    bool buildRoi = true;
    RoiBuildMode roiBuildMode = RoiBuildMode::Hybrid;
    bool allowClippedRoi = true;
    double minRoiRetainedAreaRatio = 0.8;
    bool enableDebug = true;
};

struct VISIONTOOLS_API CandidateGeometryMetrics
{
    double foregroundAreaRatio = 0.0;
    double bboxAreaRatio = 0.0;
    double aspectRatioFactor = 0.0;
    double fillRatioFactor = 0.0;
    double obbLongSideRatio = 0.0;
    double obbShortSideRatio = 0.0;
    double obbAreaRatio = 0.0;
    double obbAspectRatioFactor = 0.0;
    double foregroundAreaScore = 0.0;
    double bboxAreaScore = 0.0;
    double aspectRatioScore = 0.0;
    double fillRatioScore = 0.0;
    double obbLongSideScore = 0.0;
    double obbShortSideScore = 0.0;
    double obbAreaScore = 0.0;
    double obbAspectScore = 0.0;
    double coarseScore = 0.0;
    bool pass = false;
    std::string rejectReason;
};

struct VISIONTOOLS_API CandidateFilterDebugData
{
    std::vector<Candidate> inputCandidates;
    std::vector<Candidate> passedCandidates;
    std::vector<Candidate> rejectedCandidates;
    std::vector<CandidateGeometryMetrics> metrics;
    std::vector<cv::Rect2f> unclippedRois0;
    std::vector<cv::Rect> clippedRois0;

    void clear();
};

struct VISIONTOOLS_API CandidateFilterResult
{
    bool ok = false;
    std::string message;
    std::vector<Candidate> candidates;
    std::vector<Candidate> rejectedCandidates;
    std::vector<CandidateGeometryMetrics> metrics;
    ValidationResult validation;
    CandidateFilterDebugData debug;
    double elapsedMs = 0.0;
};

class VISIONTOOLS_API CandidateFilter
{
public:
    CandidateFilter();
    explicit CandidateFilter(const ShapeMatchParams& params);

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    CandidateFilterResult filter(
        const std::vector<Candidate>& rawCandidates,
        const TemplateModel& templateModel,
        const cv::Size& imageSize0,
        const CandidateFilterOptions& options = CandidateFilterOptions()) const;

    CandidateFilterResult filterFromGenerationResult(
        const CandidateGenerationResult& generationResult,
        const TemplateModel& templateModel,
        const cv::Size& imageSize0,
        const CandidateFilterOptions& options = CandidateFilterOptions()) const;

private:
    ShapeMatchParams params_;
};

VISIONTOOLS_API bool candidateFilterPhase4SelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

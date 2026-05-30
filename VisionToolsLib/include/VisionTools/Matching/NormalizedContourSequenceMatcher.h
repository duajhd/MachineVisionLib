#pragma once

#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

enum class SequenceUnwrapMode
{
    ContourArcLength,
    RectanglePerimeter
};

struct ContourSequenceSample
{
    int sampleId = -1;
    int contourId = -1;
    double s = 0.0;
    double u = 0.0;
    double v = 0.0;
    int sideId = -1;
    double normalRelDeg = 0.0;
    double tangentRelDeg = 0.0;
    double curvature = 0.0;
    double cornerness = 0.0;
    int curvatureSign = 0;
    double gradMag = 0.0;
    double weight = 1.0;
    bool valid = false;
};

struct ContourSequence
{
    std::vector<ContourSequenceSample> samples;
    double totalWeight = 0.0;
    bool closed = false;
    bool valid = false;
};

struct SequenceMatchPair
{
    int templateIndex = -1;
    int observedIndex = -1;
    double score = 0.0;
};

struct ContourSequenceMatchResult
{
    bool ok = false;
    double normalScore = 0.0;
    double mirrorScore = 0.0;
    double mirrorSeparation = 0.0;
    double templateCoverage = 0.0;
    double observedCoverage = 0.0;
    double normalConsistency = 0.0;
    double curvatureConsistency = 0.0;
    double cornernessConsistency = 0.0;
    std::vector<SequenceMatchPair> matchedPairs;
    bool mirrorRejected = false;
    std::string message;
};

struct NormalizedContourSequenceOptions
{
    bool enabled = true;
    SequenceUnwrapMode unwrapMode = SequenceUnwrapMode::RectanglePerimeter;
    int maxTemplateSamples = 512;
    int maxObservedSamples = 1200;
    double maxNormalAngleDiffDeg = 25.0;
    double maxTangentAngleDiffDeg = 25.0;
    bool useCurvature = true;
    bool useCornerness = true;
    double minTemplateCoverage = 0.35;
    double minNormalScore = 0.35;
    bool enableMirrorCheck = true;
    double minMirrorSeparation = 0.10;
    double minNormalToMirrorRatio = 1.15;
    bool enableCircularShift = true;
    bool enableDebug = true;
};

class VISIONTOOLS_API NormalizedContourSequenceMatcher
{
public:
    explicit NormalizedContourSequenceMatcher(NormalizedContourSequenceOptions options = {});

    const NormalizedContourSequenceOptions& options() const;
    void setOptions(const NormalizedContourSequenceOptions& options);

    ContourSequence buildTemplateSequence(const TemplateModel& model) const;
    ContourSequence buildObservedSequence(const std::vector<ShapePoint>& points,
                                          const Rectangle2f& rect,
                                          bool closed = true) const;
    ContourSequence buildObservedSequenceFromContours(const std::vector<std::vector<cv::Point>>& contours,
                                                      const cv::Mat& gray,
                                                      const Rectangle2f& rect) const;

    ContourSequenceMatchResult match(const ContourSequence& templateSequence,
                                     const ContourSequence& observedSequence) const;

private:
    NormalizedContourSequenceOptions options_;
};

VISIONTOOLS_API bool normalizedContourSequenceMatcherSelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

#pragma once

#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/Matching/TemplateBuilder.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

struct VISIONTOOLS_API CandidateGenerationDebugData
{
    cv::Mat inputMask2;
    cv::Mat usedMask2;
    cv::Mat labels2;
    cv::Mat labelPreview2;
    std::vector<Candidate> rawCandidates;

    void clear()
    {
        inputMask2.release();
        usedMask2.release();
        labels2.release();
        labelPreview2.release();
        rawCandidates.clear();
    }

    void setInputMask2(const cv::Mat& mat) { inputMask2 = mat.clone(); }
    void setUsedMask2(const cv::Mat& mat) { usedMask2 = mat.clone(); }
    void setLabels2(const cv::Mat& mat) { labels2 = mat.clone(); }
    void setLabelPreview2(const cv::Mat& mat) { labelPreview2 = mat.clone(); }
};

struct VISIONTOOLS_API CandidateGenerationResult
{
    bool ok = false;
    std::string message;
    std::vector<Candidate> candidates;
    cv::Mat usedMask2;
    cv::Mat labels2;
    ValidationResult validation;
    CandidateGenerationDebugData debug;
    double elapsedMs = 0.0;
};

} // namespace VisionTools::Matching::ShapeMatch

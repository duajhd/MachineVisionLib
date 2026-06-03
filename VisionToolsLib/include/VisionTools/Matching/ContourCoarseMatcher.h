#pragma once

#include "VisionTools/Matching/ChamferLevel2Matcher.h"
#include "VisionTools/Matching/ImagePreprocessor.h"
#include "VisionTools/Matching/LineModLevel2Matcher.h"
#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/Matching/SoftLineMod360Matcher.h"
#include "VisionTools/VisionTools_global.h"

#include <QString>

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

struct VISIONTOOLS_API ContourRectangle
{
    int contourId = -1;

    std::vector<cv::Point> points;
    std::vector<cv::Point2f> pointsF;

    cv::Rect bbox;
    Rectangle2f rect2;

    double arcLength = 0.0;

    bool accepted = false;
    std::string rejectReason;
};

struct VISIONTOOLS_API ContourRectangleResult
{
    bool ok = false;
    std::string message;

    cv::Mat gray;
    cv::Mat edgeBinary;

    std::vector<ContourRectangle> rectangles;
    std::vector<ContourRectangle> acceptedRectangles;
    std::vector<ContourRectangle> rejectedRectangles;
    std::vector<Candidate> candidatesWithVotePose;
    std::vector<Candidate> candidatesWithLineModPose;
    std::vector<Candidate> candidatesWithSoftLineModPose;
    std::vector<Candidate> candidatesWithChamferPose;
    std::vector<Candidate> rejectedCandidates;
    std::vector<LineModL2CandidateData> lineModL2CandidateData;
    LineModLevel2Profile lineModL2Profile;
    std::vector<SoftLineMod360CandidateData> softLineMod360CandidateData;
    SoftLineMod360Profile softLineMod360Profile;
    std::vector<ChamferL2CandidateData> chamferL2CandidateData;
    ChamferLevel2Profile chamferL2Profile;

    double elapsedMs = 0.0;
};

using ContourCoarseResult = ContourRectangleResult;

class VISIONTOOLS_API ContourCoarseMatcher
{
public:
    ContourCoarseMatcher();
    explicit ContourCoarseMatcher(const ShapeMatchParams& params);

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    ContourRectangleResult extractRectangles(const cv::Mat& inputImage) const;
    ContourRectangleResult extractRectanglesFromGray(const cv::Mat& gray) const;
    ContourRectangleResult extractRectanglesFromEdgeBinary(const cv::Mat& gray,
                                                           const cv::Mat& edgeBinary) const;

    // Deprecated, not used by the simplified contour rectangle extraction path.
    ContourCoarseResult match(const TemplateModel& templateModel,
                              const ImagePreprocessResult& preprocessResult,
                              const ContourCoarseMatcherParam& options = ContourCoarseMatcherParam()) const;

    // Deprecated, not used by the simplified contour rectangle extraction path.
    ContourCoarseResult match(const TemplateModel& templateModel,
                              const cv::Mat& gray2,
                              const cv::Mat& edgeBinary2,
                              const PyramidInfo& geometry,
                              cv::Size imageSize0,
                              const ContourCoarseMatcherParam& options = ContourCoarseMatcherParam()) const;

private:
    ShapeMatchParams params_;
};

VISIONTOOLS_API bool contourCoarseMatcherSelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

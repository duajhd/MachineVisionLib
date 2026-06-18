#pragma once

#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

struct VISIONTOOLS_API PyramidShapeMatchOptions
{
    int orientationBinCount = 18;
    int maxTemplatePoints = 128;
    int maxLevel3Contours = 256;
    int maxLevel3PeaksPerContour = 4;
    int maxTrackedPeaksPerLevel = 96;
    int maxResults = 32;
    int adaptiveTemplatePointMin = 64;
    int adaptiveTemplatePointMid = 96;
    double minLevel3RectangleAreaRatio = 0.8;
    double level3FastRejectAreaRatio = 0.45;
    double level3AngleStepDeg = 10.0;
    double level2AngleStepDeg = 5.0;
    double level1AngleStepDeg = 2.0;
    double level0AngleStepDeg = 1.0;
    double angleStartDeg = 0.0;
    double angleEndDeg = 360.0;
    double minScore = 0.20;
    int level3PositionStep = 2;
    int refineRadius = 5;
    int responseSpreadRadius = 1;
    double nmsCenterRatio = 0.35;
    double nmsAngleDeg = 8.0;
    bool finalNmsIgnoreAngle = true;
    bool mergeOppositeAngles = true;

    void normalize();
};

struct VISIONTOOLS_API PyramidShapeMatchPose
{
    Pose2D pose0;
    double score = 0.0;
    cv::Rect roi0;
    Rectangle2f rectangle0;
    int sourceContourId = -1;
};

struct VISIONTOOLS_API PyramidShapeMatchProfile
{
    int pyramidLevelCount = 0;
    int level3ContourCount = 0;
    int level3SmallContourRejectCount = 0;
    int level3FastRejectCount = 0;
    int level3AreaRejectCount = 0;
    int level3AcceptedRectCount = 0;
    int level3PeakCount = 0;
    int level3PeakCountAfterLimit = 0;
    int level2PeakCount = 0;
    int level1PeakCount = 0;
    int level0PeakCount = 0;
    int finalPoseCount = 0;
    int finalPoseCountBeforeNms = 0;
    int finalNmsSuppressedCount = 0;
    int uniqueCenterCount = 0;
    int effectiveTemplatePointCount = 0;
    double elapsedMs = 0.0;
    double pyramidBuildMs = 0.0;
    double levelDataMs = 0.0;
    double templateSelectMs = 0.0;
    double templateCacheMs = 0.0;
    double level3ContourMs = 0.0;
    double level3SearchMs = 0.0;
    double refineLevel2Ms = 0.0;
    double refineLevel1Ms = 0.0;
    double refineLevel0Ms = 0.0;
    double finalNmsMs = 0.0;
};

struct VISIONTOOLS_API PyramidLevel3AcceptedContourDebug
{
    int acceptedIndex = -1;
    int contourId = -1;
    Rectangle2f rectL3;
    cv::Rect searchRoiL3;
    cv::Rect centerRoiL3;
    bool sizeSimilarToTemplate = false;
    std::string searchMode;
    double centerAngleDeg = 0.0;
    double halfAngleRangeDeg = 0.0;
    double minScore = 0.0;
    int evaluatedPoseCount = 0;
    double bestScore = 0.0;
    cv::Point2f bestCenterL3;
    double bestAngleDeg = 0.0;
    double fullAngleAtCenterBestScore = 0.0;
    double fullAngleAtCenterBestAngleDeg = 0.0;
    int level3PeakCountBeforeLimit = 0;
    int level3PeakCountAfterLimit = 0;
    int level2PeakCount = 0;
    int level1PeakCount = 0;
    int finalPoseCountBeforeNms = 0;
    int finalPoseCountAfterNms = 0;
    int finalNmsSuppressedCount = 0;
    std::string dropStage;
    std::string dropReason;
};

struct VISIONTOOLS_API PyramidShapeMatchResult
{
    bool ok = false;
    std::string message;
    std::vector<PyramidShapeMatchPose> poses;
    PyramidShapeMatchProfile profile;
    std::vector<PyramidLevel3AcceptedContourDebug> level3AcceptedContours;
};

class VISIONTOOLS_API PyramidShapeMatcher
{
public:
    PyramidShapeMatcher();
    explicit PyramidShapeMatcher(const ShapeMatchParams& params);

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    PyramidShapeMatchResult match(const TemplateModel& templateModel,
                                  const cv::Mat& image,
                                  const PyramidShapeMatchOptions& options = {}) const;

private:
    ShapeMatchParams params_;
};

} // namespace VisionTools::Matching::ShapeMatch

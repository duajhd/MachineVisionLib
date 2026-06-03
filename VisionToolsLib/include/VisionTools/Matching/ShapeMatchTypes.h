#pragma once

#include "VisionTools/VisionTools_global.h"

#include <QJsonObject>
#include <QString>
#include <QVariantMap>

#include <opencv2/core.hpp>

#include <cstdint>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

// Coordinate convention:
// - Image coordinates: x right, y down, unit is pixel, floating points are continuous pixel centers.
// - OpenCV rectangles use half-open ranges: [x, x + width), [y, y + height).
// - Pose2D::angleDeg is visually counter-clockwise in image display coordinates, matching
//   OpenCV getRotationMatrix2D's positive-angle visual direction.
// - Template points are centered coordinates q = p - templateCenter.

struct VISIONTOOLS_API Pose2D
{
    double x = 0.0;
    double y = 0.0;
    double angleDeg = 0.0;
    double score = 0.0;
    bool valid = false;

    bool isFinite() const;
    void normalizeAngle();
    static double normalizeAngleDeg(double angleDeg);
    QJsonObject toJson() const;
    static Pose2D fromJson(const QJsonObject& object);
    QVariantMap toVariantMap() const;
};

struct VISIONTOOLS_API Scale2D
{
    double sx = 1.0;
    double sy = 1.0;

    bool isValid() const;
    double areaScale() const;
};

struct VISIONTOOLS_API PyramidInfo
{
    cv::Size level0Size;
    cv::Size level1Size;
    cv::Size level2Size;
    Scale2D level2ToLevel0;
    Scale2D level0ToLevel2;
    Scale2D level1ToLevel0;
    Scale2D level0ToLevel1;

    static PyramidInfo fromSizes(cv::Size level0, cv::Size level1, cv::Size level2);
    bool isValid() const;
};

struct VISIONTOOLS_API Rectangle2f
{
    cv::Point2f center;
    float angleDeg = 0.0f;
    float length1 = 0.0f;
    float length2 = 0.0f;
    bool valid = false;

    bool isValid() const;
    QJsonObject toJson() const;
    static Rectangle2f fromJson(const QJsonObject& object);
    QVariantMap toVariantMap() const;
};

struct VISIONTOOLS_API ContourDescriptor
{
    int width = 64;
    int height = 64;
    std::vector<uint64_t> bits;
    std::vector<uint64_t> dilatedBits;
    int bitCount = 0;
    int dilatedBitCount = 0;
    bool valid = false;

    void clear();
    QJsonObject toJson() const;
};

struct VISIONTOOLS_API TemplateContourModel
{
    std::vector<std::vector<cv::Point2f>> contoursImage0;
    std::vector<cv::Point2f> allPointsImage0;
    Rectangle2f rectangle2;
    ContourDescriptor descriptor;
    double totalArcLength = 0.0;
    bool valid = false;

    void clear();
    QJsonObject toJson() const;
};

struct VISIONTOOLS_API RTableEntry
{
    int id = -1;
    cv::Point2f q0;
    cv::Point2f r0;
    cv::Point2f normal;
    cv::Point2f tangent;
    double orientationDeg = 0.0;
    float weight = 1.0f;
    float curvature = 0.0f;
    float cornerness = 0.0f;
    int contourId = -1;
    int contourIndex = -1;
    bool valid = false;

    QJsonObject toJson() const;
};

struct VISIONTOOLS_API RTableModel
{
    std::vector<RTableEntry> entries;
    std::vector<std::vector<int>> bins;
    double orientationBinSizeDeg = 5.0;
    int binCount = 36;
    double totalWeight = 0.0;
    bool undirectedOrientation = true;
    bool valid = false;

    void clear();
    QJsonObject toJson() const;
};

struct VISIONTOOLS_API ChamferRotatedTemplatePoint
{
    cv::Point2f p0;
    cv::Point2f normal;
    float weight = 1.0f;
};

struct VISIONTOOLS_API RotatedTemplateLut
{
    double angleDeg = 0.0;
    std::vector<ChamferRotatedTemplatePoint> points;
    cv::Rect2f bbox0;
    double totalWeight = 0.0;
    bool valid = false;
};

struct VISIONTOOLS_API ChamferTemplateCache
{
    double angleStepDeg = 1.0;
    std::vector<RotatedTemplateLut> rotations;
    bool valid = false;

    void clear();
    QJsonObject toJson() const;
};

struct VISIONTOOLS_API TemplateVoteFeature
{
    int id = -1;
    cv::Point2f q0;
    cv::Point2f normal;
    cv::Point2f tangent;
    double orientationDeg = 0.0;
    int orientationBin = -1;
    float weight = 1.0f;
    float informationScore = 0.0f;
    float curvature = 0.0f;
    float cornerness = 0.0f;
    float gradMag = 0.0f;
    float contrast = 0.0f;
    int polarity = 0;
    bool hasPolarity = false;
    int contourId = -1;
    int contourIndex = -1;
    bool valid = false;
};

struct VISIONTOOLS_API TemplateVoteModel
{
    std::vector<TemplateVoteFeature> features;
    std::vector<std::vector<int>> orientationBins;
    int orientationBinCount = 36;
    double orientationBinSizeDeg = 10.0;
    double totalWeight = 0.0;
    Rectangle2f templateRect2;
    bool valid = false;

    void clear();
    QJsonObject toJson() const;
};

struct VISIONTOOLS_API LineModTemplateFeature
{
    cv::Point2f p0;
    cv::Point2f normal;
    cv::Point2f tangent;
    int orientationBin = -1;
    float weight = 1.0f;
    float informationScore = 0.0f;
    int polarity = 0;
    bool hasPolarity = false;
    int contourId = -1;
    int contourIndex = -1;
    int sourcePointIndex = -1;
    bool valid = false;
};

struct VISIONTOOLS_API LineModTemplateLut
{
    double angleDeg = 0.0;
    std::vector<LineModTemplateFeature> features;
    cv::Rect2f bbox0;
    double totalWeight = 0.0;
    bool valid = false;
};

struct VISIONTOOLS_API LineModTemplateCache
{
    double angleStepDeg = 1.0;
    int orientationBinCount = 16;
    std::vector<LineModTemplateLut> rotations;
    bool valid = false;

    void clear();
    QJsonObject toJson() const;
};

struct VISIONTOOLS_API SoftLineModFeature0
{
    cv::Point2f p0;
    cv::Point2f normal;
    cv::Point2f tangent;
    double preciseOrientationDeg = 0.0;
    int orientationBin = -1;
    float weight = 1.0f;
    float informationScore = 0.0f;
    float gradMag = 0.0f;
    float contrast = 0.0f;
    float curvature = 0.0f;
    float cornerness = 0.0f;
    int polarity = 0;
    bool hasPolarity = false;
    int contourId = -1;
    int contourIndex = -1;
    int sourcePointIndex = -1;
    bool valid = false;
};

struct VISIONTOOLS_API SoftLineModAngleTemplate0
{
    double angleDeg = 0.0;
    std::vector<SoftLineModFeature0> features;
    cv::Rect2f bbox0;
    double totalWeight = 0.0;
    bool valid = false;
};

struct VISIONTOOLS_API SoftLineMod360TemplateCache
{
    int angleCount = 360;
    double angleStepDeg = 1.0;
    std::vector<SoftLineModAngleTemplate0> angles;
    bool valid = false;

    void clear();
    QJsonObject toJson() const;
};

struct VISIONTOOLS_API RTableOffset
{
    int dx = 0;
    int dy = 0;
    float weight = 1.0f;
    float informationScore = 0.0f;
    cv::Point2f normal;
    cv::Point2f tangent;
    int sourcePointIndex = -1;
    int contourId = -1;
    bool valid = false;
};

struct VISIONTOOLS_API RTableBinLayer
{
    std::vector<RTableOffset> offsets;
    double totalWeight = 0.0;
};

struct VISIONTOOLS_API RTableAngleLayer
{
    double angleDeg = 0.0;
    std::vector<RTableBinLayer> bins;
    cv::Rect offsetBBox;
    double totalWeight = 0.0;
    bool valid = false;
};

struct VISIONTOOLS_API LayeredRTableTemplateCache
{
    double angleStepDeg = 5.0;
    int angleLayerCount = 72;
    int orientationBinCount = 36;
    std::vector<RTableAngleLayer> layers;
    bool valid = false;

    void clear();
    QJsonObject toJson() const;
};

struct VISIONTOOLS_API ShapePoint
{
    cv::Point2f p;
    cv::Point2f n;
    cv::Point2f t;
    float gradMag = 0.0f;
    float contrast = 0.0f;
    int polarity = 0;
    float curvature = 0.0f;
    float cornerness = 0.0f;
    int curvatureSign = 0;
    int contourId = -1;
    int contourIndex = -1;
    float arcLength = 0.0f;
    float reliability = 1.0f;
    float informationScore = 0.0f;
    float weight = 1.0f;

    bool isValid() const;
    void normalizeDirections();
    static cv::Point2f normalToTangent(const cv::Point2f& normal);
    QJsonObject toJson() const;
    static ShapePoint fromJson(const QJsonObject& object);
};

struct VISIONTOOLS_API TemplateModel
{
    QString name;
    QString version;
    cv::Size imageSize;
    cv::Rect bbox0;
    cv::Point2f center0;
    double bboxArea0 = 0.0;
    double foregroundArea0 = 0.0;
    double aspectRatio = 0.0;
    double fillRatio = 0.0;
    Rectangle2f rectangle2;
    std::vector<ShapePoint> points;
    std::vector<std::vector<int>> contours;
    std::vector<float> orientationHist;
    std::vector<float> curvatureHist;
    TemplateContourModel contourModel;
    RTableModel rTable;
    TemplateVoteModel voteModel;
    ChamferTemplateCache chamferCache;
    LineModTemplateCache lineModCache;
    SoftLineMod360TemplateCache softLineMod360Cache;
    LayeredRTableTemplateCache layeredRTable;
    bool valid = false;

    void clear();
    bool isValid() const;
    int pointCount() const;
    void updateGeometryFromBBoxAndForegroundArea();
    QJsonObject toJson() const;
    static TemplateModel fromJson(const QJsonObject& object);
};

struct VISIONTOOLS_API Candidate
{
    int id = -1;
    int labelId = -1;
    int sourceCandidateId = -1;
    int contourId = -1;
    cv::Rect rectL2;
    cv::Point2f centerL2;
    cv::Rect rect0;
    cv::Point2f center0;
    Rectangle2f rectangle2L2;
    Rectangle2f rectangle2_0;
    cv::Rect roi0;
    double area0 = 0.0;
    double bboxArea0 = 0.0;
    double aspectRatio = 0.0;
    double fillRatio = 0.0;
    double coarseScore = 0.0;
    double responseScore = 0.0;
    double refineScore = 0.0;
    double finalScore = 0.0;
    double rmsError = 0.0;
    double inlierRatio = 0.0;
    double orientationConsistency = 0.0;
    double polarityConsistency = 0.0;
    double contourCoverage = 0.0;
    int contourGroupId = -1;
    Pose2D initPose0;
    Pose2D rtVotePose0;
    bool hasRtVotePose = false;
    double rtVoteScore = 0.0;
    double rtTemplateSupportRatio = 0.0;
    double rtNormalScore = 0.0;
    double rtMirrorScore = 0.0;
    double rtMirrorSeparation = 0.0;
    bool mirrorRejected = false;
    bool hasSequenceMatch = false;
    double sequenceNormalScore = 0.0;
    double sequenceMirrorScore = 0.0;
    double sequenceMirrorSeparation = 0.0;
    double sequenceTemplateCoverage = 0.0;
    double sequenceObservedCoverage = 0.0;
    bool sequenceMirrorRejected = false;
    Pose2D chamferL2PoseL2;
    Pose2D chamferL2Pose0;
    double chamferL2Score = 0.0;
    double chamferL2MeanDistance = 0.0;
    int chamferL2AngleIndex = -1;
    bool hasChamferL2Pose = false;
    Pose2D lineModPoseL2;
    Pose2D lineModPose0;
    double lineModScore = 0.0;
    double lineModNormalScore = 0.0;
    double lineModMirrorScore = 0.0;
    double lineModMirrorSeparation = 0.0;
    int lineModAngleIndex = -1;
    bool hasLineModPose = false;
    bool lineModMirrorRejected = false;
    Pose2D softLineModPoseL2;
    Pose2D softLineModPose0;
    double softLineModScore = 0.0;
    double softLineModNormalScore = 0.0;
    double softLineModMirrorScore = 0.0;
    double softLineModMirrorSeparation = 0.0;
    double softLineModNormalToMirrorRatio = 0.0;
    int softLineModAngleIndex = -1;
    bool hasSoftLineModPose = false;
    bool softLineModMirrorRejected = false;
    Pose2D contourVotePose0;
    bool hasContourVotePose = false;
    double contourVoteScore = 0.0;
    double contourVoteSupportRatio = 0.0;
    double contourVoteDistanceScore = 0.0;
    double contourVoteNormalScore = 0.0;
    double contourVoteMirrorScore = 0.0;
    Pose2D rtableVotePose0;
    bool hasRTableVotePose = false;
    double rtableVoteScore = 0.0;
    double rtableVoteSupportRatio = 0.0;
    Pose2D refinedPose0;
    Pose2D edgeIntersectionPose0;
    cv::Point2f edgeIntersectionCenterL2;
    double edgeIntersectionAngleDeg = 0.0;
    double edgeIntersectionRatio = 0.0;
    double edgeIntersectionOverlapWeight = 0.0;
    int edgeIntersectionOverlapPointCount = 0;
    bool hasEdgeIntersectionPose = false;
    bool needsIntersectionPose = false;
    QString rejectReason;
    bool rejected = false;

    bool isValid() const;
    QJsonObject toJson() const;
    QVariantMap toVariantMap() const;
};

struct VISIONTOOLS_API MatchResult
{
    bool ok = false;
    QString message;
    Pose2D bestPose0;
    std::vector<Candidate> candidates;
    double elapsedMs = 0.0;

    void clear();
    bool hasCandidate() const;
    const Candidate* bestCandidate() const;
    QJsonObject toJson() const;
    QVariantMap toVariantMap() const;
};

VISIONTOOLS_API QJsonObject pointToJson(const cv::Point2f& point);
VISIONTOOLS_API cv::Point2f pointFromJson(const QJsonObject& object, const cv::Point2f& fallback = {});
VISIONTOOLS_API QJsonObject sizeToJson(const cv::Size& size);
VISIONTOOLS_API cv::Size sizeFromJson(const QJsonObject& object, const cv::Size& fallback = {});
VISIONTOOLS_API QJsonObject rectToJson(const cv::Rect& rect);
VISIONTOOLS_API cv::Rect rectFromJson(const QJsonObject& object, const cv::Rect& fallback = {});
VISIONTOOLS_API double normalizeAngle180Deg(double angleDeg);
VISIONTOOLS_API std::vector<cv::Point2f> rectangle2Corners(const Rectangle2f& rect);
VISIONTOOLS_API Rectangle2f makeRectangle2FromMinAreaRect(const cv::RotatedRect& rect);
VISIONTOOLS_API Rectangle2f makeRectangle2FromPoints(const std::vector<cv::Point2f>& points);
VISIONTOOLS_API Rectangle2f makeRectangle2FromAxisAlignedRect(const cv::Rect& rect);
VISIONTOOLS_API Rectangle2f makeRectangle2FromAxisAlignedRect(const cv::Rect2f& rect);
VISIONTOOLS_API Rectangle2f mapRectangle2ByCorners(const Rectangle2f& rect, const Scale2D& scale);
VISIONTOOLS_API double rectangle2Area(const Rectangle2f& rect);
VISIONTOOLS_API double rectangle2LongSide(const Rectangle2f& rect);
VISIONTOOLS_API double rectangle2ShortSide(const Rectangle2f& rect);
VISIONTOOLS_API double rectangle2Aspect(const Rectangle2f& rect);

} // namespace VisionTools::Matching::ShapeMatch

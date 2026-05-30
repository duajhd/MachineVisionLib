#pragma once

#include "VisionTools/Matching/ShapeMatchParams.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/Matching/TemplateBuilder.h"
#include "VisionTools/VisionTools_global.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

struct ObservedAnchor
{
    int id = -1;
    int contourId = -1;
    cv::Point2f pL2;
    cv::Point2f normal;
    cv::Point2f tangent;
    double orientationDeg = 0.0;
    float strength = 1.0f;
    float curvature = 0.0f;
    float weight = 1.0f;
    bool valid = false;
};

struct RTableVotePeak
{
    cv::Point2f centerL2;
    Pose2D pose0;
    double angleDeg = 0.0;
    double voteWeight = 0.0;
    int voteCount = 0;
    int supportedTemplateEntryCount = 0;
    int supportingObservedAnchorCount = 0;
    double templateSupportRatio = 0.0;
    double observedSupportRatio = 0.0;
    double normalScore = 0.0;
    double mirrorScore = 0.0;
    double mirrorSeparation = 0.0;
    double score = 0.0;
    bool mirrorRejected = false;
    std::vector<int> supportTemplateEntryIds;
    std::vector<int> supportObservedAnchorIds;
    bool valid = false;
    std::string rejectReason;
};

struct RTableVoteResult
{
    RTableVoteResult();
    RTableVoteResult(const RTableVoteResult& other);
    RTableVoteResult(RTableVoteResult&& other) noexcept;
    RTableVoteResult& operator=(const RTableVoteResult& other);
    RTableVoteResult& operator=(RTableVoteResult&& other) noexcept;
    ~RTableVoteResult();

    bool ok = false;
    std::string message;
    std::vector<Candidate> candidatesWithVotePose;
    std::vector<Candidate> rejectedCandidates;
    std::vector<RTableVotePeak> acceptedPeaks;
    std::vector<RTableVotePeak> rejectedPeaks;
    double elapsedMs = 0.0;
};

struct RTablePoseVoterOptions
{
    enum class MirrorMode
    {
        MirrorX,
        MirrorY,
        Both
    };

    bool enabled = true;
    int maxTemplateEntries = 512;
    double orientationBinSizeDeg = 5.0;
    bool useUndirectedOrientation = true;
    int maxObservedAnchorsPerContour = 800;
    int minContourPointCount = 5;
    double minContourArcLength = 5.0;
    bool useRdpAnchors = true;
    double rdpEpsilonL2 = 1.5;
    bool useUniformAnchors = true;
    double uniformAnchorStepL2 = 3.0;
    bool useCornerAnchors = true;
    double cornerAngleThresholdDeg = 25.0;
    double minObservedAnchorDistanceL2 = 2.0;
    double xyBinSizeL2 = 4.0;
    double angleBinSizeDeg = 5.0;
    int maxAccumulatorPeaksPerContour = 100;
    int maxOutputPosesPerContour = 2;
    double normalConsistencyMin = 0.35;
    bool useTangentConsistency = false;
    double tangentConsistencyMin = 0.35;
    int minVoteCount = 6;
    int minSupportedTemplateEntries = 6;
    int minSupportingObservedAnchors = 6;
    double minTemplateSupportRatio = 0.20;
    double refineCenterWindowL2 = 6.0;
    double refineAngleWindowDeg = 8.0;
    bool refinePeakByWeightedMean = true;
    double nmsCenterDistanceL2 = 0.0;
    double nmsCenterShortSideFactor = 0.35;
    double nmsAngleThresholdDeg = 8.0;
    int rotationalSymmetryOrder = 1;
    bool nmsIgnoreAngle = false;
    bool useSupportOverlapNms = true;
    double supportOverlapThreshold = 0.60;
    bool enableMirrorRejection = true;
    double minMirrorScoreMargin = 0.10;
    double minNormalToMirrorRatio = 1.15;
    bool rejectIfMirrorBetter = true;
    MirrorMode mirrorMode = MirrorMode::Both;
    bool writeToInitPose0 = true;
    bool buildRoiFromVotePose = false;
    bool enableDebug = true;

    ValidationResult validate(const std::string& prefix = "rTableVote") const;
};

VISIONTOOLS_API RTableModel buildRTableModel(const TemplateModel& model,
                                             const RTablePoseVoterOptions& options = RTablePoseVoterOptions());

class VISIONTOOLS_API RTablePoseVoter
{
public:
    RTablePoseVoter();
    explicit RTablePoseVoter(const ShapeMatchParams& params);

    void setParams(const ShapeMatchParams& params);
    const ShapeMatchParams& params() const;

    std::vector<ObservedAnchor> extractObservedAnchors(const std::vector<cv::Point>& contour,
                                                       int contourId,
                                                       const cv::Mat& gray2,
                                                       const RTablePoseVoterOptions& options) const;

    RTableVoteResult vote(const TemplateModel& templateModel,
                          const std::vector<Candidate>& contourCandidates,
                          const std::vector<std::vector<cv::Point>>& contours,
                          const cv::Mat& gray2,
                          const PyramidInfo& geometry,
                          const RTablePoseVoterOptions& options = RTablePoseVoterOptions()) const;

private:
    ShapeMatchParams params_;
};

VISIONTOOLS_API bool rTablePoseVoterSelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

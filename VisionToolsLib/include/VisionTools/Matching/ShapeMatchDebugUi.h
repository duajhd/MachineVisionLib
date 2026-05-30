#pragma once

#include "VisionTools/Matching/CandidateFilter.h"
#include "VisionTools/Matching/CandidateGenerationTypes.h"
#include "VisionTools/Matching/ImagePreprocessor.h"
#include "VisionTools/Matching/MatchFinalizer.h"
#include "VisionTools/Matching/PoseRefiner.h"
#include "VisionTools/Matching/ResponseMatcher.h"
#include "VisionTools/Matching/RoiEdgeExtractor.h"
#include "VisionTools/Matching/ShapeMatchDebug.h"
#include "VisionTools/Matching/TemplateBuilder.h"
#include "VisionTools/VisionTools_global.h"

#include <QAbstractListModel>
#include <QColor>
#include <QImage>
#include <QObject>
#include <QSettings>
#include <QUrl>
#include <QVariantMap>

#include <opencv2/core.hpp>

#include <optional>
#include <limits>
#include <vector>

namespace VisionTools::Matching::ShapeMatch {

enum class DebugCoordinateSpace
{
    Unknown = 0,
    TemplateImage,
    Level0,
    Level1,
    Level2,
    RoiLocal,
    ResponseMapLocal
};

enum class DebugStageId
{
    None = 0,
    TemplateModel,
    InputLevel0,
    PyramidLevel1,
    PyramidLevel2,
    Level2ThresholdMask,
    Level2Edge,
    Level2ConnectedLabels,
    RawCandidatesLevel2,
    FilteredCandidatesLevel0,
    CandidateRoiGray,
    CandidateRoiEdge,
    CandidateRoiDistanceMap,
    CandidateResponseMap,
    CandidateInitPose,
    CandidateRefinedPose,
    Level2EdgeStrength,
    Level2EdgeBinary,
    Level2CandidateMask,
    FinalResult
};

VISIONTOOLS_API QString toString(DebugCoordinateSpace space);
VISIONTOOLS_API QString toString(DebugStageId stage);
VISIONTOOLS_API QString displayName(DebugStageId stage);
VISIONTOOLS_API QString toString(DebugOverlayType type);

struct VISIONTOOLS_API DebugImageItem
{
    QString id;
    QString name;
    DebugStageId stage = DebugStageId::None;
    DebugCoordinateSpace coordinateSpace = DebugCoordinateSpace::Unknown;
    QImage image;
    cv::Mat sourceMat;
    cv::Rect roi0;
    int candidateId = -1;
    QVariantMap metadata;
};

struct VISIONTOOLS_API DebugOverlayPrimitive
{
    QString id;
    QString name;
    DebugOverlayType type = DebugOverlayType::Point;
    DebugCoordinateSpace coordinateSpace = DebugCoordinateSpace::Unknown;
    int candidateId = -1;
    std::vector<cv::Point2f> points;
    cv::Rect2f rect;
    QString text;
    QColor color = Qt::green;
    float thickness = 1.0f;
    float pointSize = 3.0f;
    bool visible = true;
    QVariantMap metadata;
};

struct VISIONTOOLS_API DebugStageFrame
{
    DebugStageId stage = DebugStageId::None;
    QString name;
    DebugImageItem image;
    std::vector<DebugOverlayPrimitive> overlays;
    QVariantMap metadata;
    bool valid = false;
};

class VISIONTOOLS_API ShapeMatchImagePreview
{
public:
    static QImage matToQImageCopy(const cv::Mat& mat);
    static QImage floatMatToGrayscalePreview(const cv::Mat& mat32f,
                                             double minValue = std::numeric_limits<double>::quiet_NaN(),
                                             double maxValue = std::numeric_limits<double>::quiet_NaN(),
                                             bool invert = false);
    static QImage labelMatToPreview(const cv::Mat& labels32s);
    static QImage responseMapToPreview(const cv::Mat& responseMap);
    static QImage distanceMapToPreview(const cv::Mat& distanceMap);
};

class VISIONTOOLS_API ShapeMatchDebugSession
{
public:
    void clear();

    void setTemplateBuildResult(const TemplateBuildResult& result);
    void setPreprocessResult(const ImagePreprocessResult& result);
    void setCandidateGenerationResult(const CandidateGenerationResult& result);
    void setCandidateFilterResult(const CandidateFilterResult& result);
    void setRoiEdgeExtractionResult(const RoiEdgeExtractionResult& result);
    void setResponseSearchResult(const ResponseSearchResult& result);
    void setPoseRefineResult(const PoseRefineResult& result);
    void setFinalSelectionResult(const FinalSelectionResult& result);

    std::vector<DebugStageFrame> buildStageFrames(int selectedCandidateId = -1) const;
    std::vector<Candidate> allCandidatesForUi() const;
    std::vector<Candidate> acceptedCandidatesForUi() const;
    std::vector<Candidate> rejectedCandidatesForUi() const;
    std::vector<Candidate> suppressedCandidatesForUi() const;
    QVariantMap summary() const;
    bool hasFinalResult() const;
    MatchResult finalMatchResult() const;

private:
    std::optional<TemplateBuildResult> templateResult_;
    std::optional<ImagePreprocessResult> preprocessResult_;
    std::optional<CandidateGenerationResult> generationResult_;
    std::optional<CandidateFilterResult> filterResult_;
    std::optional<RoiEdgeExtractionResult> roiEdgeResult_;
    std::optional<ResponseSearchResult> responseResult_;
    std::optional<PoseRefineResult> refineResult_;
    std::optional<FinalSelectionResult> finalResult_;
};

class VISIONTOOLS_API ShapeMatchCandidateListModel : public QAbstractListModel
{
    Q_OBJECT

public:
    enum Roles
    {
        CandidateIdRole = Qt::UserRole + 1,
        StatusRole,
        DecisionRole,
        XRole,
        YRole,
        AngleDegRole,
        CoarseScoreRole,
        ResponseScoreRole,
        RefineScoreRole,
        FinalScoreRole,
        RmsErrorRole,
        InlierRatioRole,
        OrientationConsistencyRole,
        RoiRole,
        RectRole,
        RejectReasonRole,
        SuppressReasonRole,
        IsAcceptedRole,
        IsRejectedRole,
        IsSuppressedRole,
        IsBestRole
    };

    explicit ShapeMatchCandidateListModel(QObject* parent = nullptr);

    int rowCount(const QModelIndex& parent = QModelIndex()) const override;
    QVariant data(const QModelIndex& index, int role = Qt::DisplayRole) const override;
    QHash<int, QByteArray> roleNames() const override;

    void setCandidates(const std::vector<Candidate>& accepted,
                       const std::vector<Candidate>& rejected,
                       const std::vector<Candidate>& suppressed);
    void clear();

private:
    struct Row
    {
        Candidate candidate;
        QString decision;
        bool accepted = false;
        bool rejected = false;
        bool suppressed = false;
        bool best = false;
    };

    std::vector<Row> rows_;
};

class VISIONTOOLS_API ShapeMatchStageImageModel : public QAbstractListModel
{
    Q_OBJECT

public:
    enum Roles
    {
        StageIdRole = Qt::UserRole + 1,
        NameRole,
        CoordinateSpaceRole,
        CandidateIdRole,
        WidthRole,
        HeightRole,
        HasImageRole,
        MetadataRole
    };

    explicit ShapeMatchStageImageModel(QObject* parent = nullptr);

    int rowCount(const QModelIndex& parent = QModelIndex()) const override;
    QVariant data(const QModelIndex& index, int role = Qt::DisplayRole) const override;
    QHash<int, QByteArray> roleNames() const override;

    void setFrames(const std::vector<DebugStageFrame>& frames);
    const std::vector<DebugStageFrame>& frames() const;
    void clear();

private:
    std::vector<DebugStageFrame> frames_;
};

class VISIONTOOLS_API ShapeMatchPresetStore
{
public:
    explicit ShapeMatchPresetStore(QString baseDir = QString());

    bool savePreset(const QString& name, const ShapeMatchParams& params, QString* errorMessage = nullptr) const;
    bool loadPreset(const QString& name, ShapeMatchParams* params, QString* errorMessage = nullptr) const;
    bool deletePreset(const QString& name, QString* errorMessage = nullptr) const;
    QStringList presetNames() const;
    QString baseDir() const;

private:
    QString presetPath(const QString& name) const;
    static bool isSafePresetName(const QString& name);

    QString baseDir_;
};

class VISIONTOOLS_API ShapeMatchParameterController : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QVariantMap params READ paramsVariant NOTIFY paramsChanged)
    Q_PROPERTY(QVariantList validationIssues READ validationIssuesVariant NOTIFY validationChanged)
    Q_PROPERTY(bool valid READ isValid NOTIFY validationChanged)
    Q_PROPERTY(bool dirty READ isDirty NOTIFY dirtyChanged)
    Q_PROPERTY(QString currentPresetName READ currentPresetName NOTIFY currentPresetChanged)

public:
    explicit ShapeMatchParameterController(QObject* parent = nullptr);

    const ShapeMatchParams& params() const;
    void setParams(const ShapeMatchParams& params);

    QVariantMap paramsVariant() const;
    Q_INVOKABLE QVariant getParam(const QString& path) const;
    Q_INVOKABLE bool setParam(const QString& path, const QVariant& value);
    Q_INVOKABLE bool setParamsVariant(const QVariantMap& map);
    Q_INVOKABLE QVariantList validationIssuesVariant() const;
    Q_INVOKABLE void resetToDefaults();
    Q_INVOKABLE bool validate();
    Q_INVOKABLE bool savePreset(const QString& name);
    Q_INVOKABLE bool loadPreset(const QString& name);
    Q_INVOKABLE bool deletePreset(const QString& name);
    Q_INVOKABLE QStringList presetNames() const;
    Q_INVOKABLE bool saveParamsToFile(const QUrl& fileUrl);
    Q_INVOKABLE bool loadParamsFromFile(const QUrl& fileUrl);
    Q_INVOKABLE bool saveParamsToSettings();
    Q_INVOKABLE bool loadParamsFromSettings();
    Q_INVOKABLE void markClean();

    bool isValid() const;
    bool isDirty() const;
    QString currentPresetName() const;

signals:
    void paramsChanged();
    void validationChanged();
    void dirtyChanged();
    void currentPresetChanged();
    void requestRerun();
    void message(QString text);

private:
    bool setByPath(const QString& path, const QVariant& value, QString* errorMessage);
    QVariant getByPath(const QString& path, bool* ok) const;
    void updateValidation();
    void setDirty(bool dirty);

    ShapeMatchParams params_;
    QVariantList validationIssues_;
    bool valid_ = true;
    bool dirty_ = false;
    QString currentPresetName_;
    ShapeMatchPresetStore presetStore_;
};

class VISIONTOOLS_API ShapeMatchDebugController : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QObject* stageModel READ stageModel CONSTANT)
    Q_PROPERTY(QObject* candidateModel READ candidateModel CONSTANT)
    Q_PROPERTY(int selectedStageIndex READ selectedStageIndex WRITE setSelectedStageIndex NOTIFY selectedStageIndexChanged)
    Q_PROPERTY(int selectedCandidateId READ selectedCandidateId WRITE setSelectedCandidateId NOTIFY selectedCandidateIdChanged)
    Q_PROPERTY(QString currentImageUrl READ currentImageUrl NOTIFY currentFrameChanged)
    Q_PROPERTY(QVariantList currentOverlays READ currentOverlays NOTIFY currentFrameChanged)
    Q_PROPERTY(QVariantMap summary READ summary NOTIFY sessionChanged)
    Q_PROPERTY(bool hasSession READ hasSession NOTIFY sessionChanged)
    Q_PROPERTY(bool hasFinalResult READ hasFinalResult NOTIFY sessionChanged)

public:
    explicit ShapeMatchDebugController(QObject* parent = nullptr);

    QObject* stageModel();
    QObject* candidateModel();
    int selectedStageIndex() const;
    void setSelectedStageIndex(int index);
    int selectedCandidateId() const;
    void setSelectedCandidateId(int candidateId);
    QString currentImageUrl() const;
    QVariantList currentOverlays() const;
    QVariantMap summary() const;
    bool hasSession() const;
    bool hasFinalResult() const;

    Q_INVOKABLE void clearSession();
    Q_INVOKABLE void selectStageById(const QString& stageId);
    Q_INVOKABLE void selectCandidate(int candidateId);
    Q_INVOKABLE QVariantMap currentFrameMetadata() const;
    Q_INVOKABLE QVariantList currentOverlayList() const;
    Q_INVOKABLE bool exportDebugSnapshot(const QUrl& directoryUrl);

    void setTemplateBuildResult(const TemplateBuildResult& result);
    void setPreprocessResult(const ImagePreprocessResult& result);
    void setCandidateGenerationResult(const CandidateGenerationResult& result);
    void setCandidateFilterResult(const CandidateFilterResult& result);
    void setRoiEdgeExtractionResult(const RoiEdgeExtractionResult& result);
    void setResponseSearchResult(const ResponseSearchResult& result);
    void setPoseRefineResult(const PoseRefineResult& result);
    void setFinalSelectionResult(const FinalSelectionResult& result);
    void setParams(const ShapeMatchParams& params);

signals:
    void selectedStageIndexChanged();
    void selectedCandidateIdChanged();
    void currentFrameChanged();
    void sessionChanged();
    void exportFinished(bool ok, QString message);
    void requestDisplayRefresh();

private:
    void rebuildFrames();
    const DebugStageFrame* currentFrame() const;

    ShapeMatchDebugSession session_;
    ShapeMatchParams params_;
    ShapeMatchStageImageModel stageModel_;
    ShapeMatchCandidateListModel candidateModel_;
    std::vector<DebugStageFrame> frames_;
    int selectedStageIndex_ = -1;
    int selectedCandidateId_ = -1;
    bool hasSession_ = false;
};

VISIONTOOLS_API QVariantList overlaysToVariantList(const std::vector<DebugOverlayPrimitive>& overlays);
VISIONTOOLS_API bool exportDebugSnapshot(const ShapeMatchDebugSession& session,
                                         const ShapeMatchParams& params,
                                         const QString& directoryPath,
                                         QString* errorMessage = nullptr);
VISIONTOOLS_API bool shapeMatchDebugUiPhase9SelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatch

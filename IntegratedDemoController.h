#pragma once

#include <QObject>
#include <QImage>
#include <QPointF>
#include <QPointer>
#include <QRect>
#include <QRectF>
#include <QString>
#include <QVariantMap>

#include <opencv2/core.hpp>

#include <vector>

#include "VisionTools/Matching/GrayTemplate.h"
#include "VisionTools/Matching/ShapeMatchTypes.h"
#include "VisionTools/Matching/ShapeMatchV2.h"

namespace VisionDisplay {
class VisionDisplayItem;
}

struct ShapeGroundTruthInstance
{
    QString id;
    double x = 0.0;
    double y = 0.0;
    double thetaDeg = 0.0;
    double scale = 1.0;
    double score = 0.0;
};

struct ShapeGroundTruthData
{
    bool valid = false;
    QString path;
    QString schema;
    QString imagePath;
    QString templateName;
    QString source;
    QRectF trainingRoi;
    QPointF trainingOrigin;
    QString trainingOriginKind;
    std::vector<ShapeGroundTruthInstance> instances;

    void clear()
    {
        valid = false;
        path.clear();
        schema.clear();
        imagePath.clear();
        templateName.clear();
        source.clear();
        trainingRoi = QRectF();
        trainingOrigin = QPointF();
        trainingOriginKind.clear();
        instances.clear();
    }
};

struct FindGroundTruthPoint
{
    int index = -1;
    double x = 0.0;
    double y = 0.0;
    double score = 0.0;
    double contrast = 0.0;
    bool used = true;
};

struct FindGroundTruthItem
{
    QString id;
    QString type;
    QString toolName;
    bool ok = true;

    double x1 = 0.0;
    double y1 = 0.0;
    double x2 = 0.0;
    double y2 = 0.0;
    double midX = 0.0;
    double midY = 0.0;
    double angleDeg = 0.0;
    double nx = 0.0;
    double ny = 0.0;
    double c = 0.0;
    double length = 0.0;

    double centerX = 0.0;
    double centerY = 0.0;
    double radius = 0.0;
    double radiusA = 0.0;
    double radiusB = 0.0;
    double diameter = 0.0;
    double startAngleDeg = 0.0;
    double spanAngleDeg = 360.0;

    double rmsErrorPx = 0.0;
    int numPointsFound = 0;
    int numPointsUsed = 0;
    int numPointsRejected = 0;
    std::vector<FindGroundTruthPoint> edgePoints;
};

struct FindGroundTruthData
{
    bool valid = false;
    QString path;
    QString schemaName;
    QString schemaVersion;
    int gtLevel = 0;
    QString imageId;
    QString imageFile;
    int imageWidth = 0;
    int imageHeight = 0;
    std::vector<FindGroundTruthItem> items;

    void clear()
    {
        valid = false;
        path.clear();
        schemaName.clear();
        schemaVersion.clear();
        gtLevel = 0;
        imageId.clear();
        imageFile.clear();
        imageWidth = 0;
        imageHeight = 0;
        items.clear();
    }
};

class IntegratedDemoController : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QString status READ status NOTIFY statusChanged)

public:
    explicit IntegratedDemoController(QObject* parent = nullptr);

    QString status() const;

    Q_INVOKABLE void bindDisplay(QObject* displayObject);
    Q_INVOKABLE void resetImage();
    Q_INVOKABLE void resetEllipseImage();
    Q_INVOKABLE void generateCircleTestImage();
    Q_INVOKABLE bool loadImage(const QString& pathOrUrl);
    Q_INVOKABLE void createFindCircleCalipers();
    Q_INVOKABLE void runCaliper();
    Q_INVOKABLE void runFindLine();
    Q_INVOKABLE void runFindLineWithParams(int polarity,
                                           double minResponse,
                                           int searchDirection,
                                           int caliperCount,
                                           double projectionWidth,
                                           double searchLength);
    Q_INVOKABLE QString runFindLineStabilityTest(int polarity,
                                                 double minResponse,
                                                 int searchDirection,
                                                 int caliperCount,
                                                 double projectionWidth,
                                                 double searchLength);
    Q_INVOKABLE void runFindCircle();
    Q_INVOKABLE void runFindCircleWithParams(int polarity,
                                             double minResponse,
                                             int searchDirection,
                                             int caliperCount,
                                             double projectionWidth,
                                             double searchLength);
    Q_INVOKABLE QString runFindCircleStabilityTest(int polarity,
                                                   double minResponse,
                                                   int searchDirection,
                                                   int caliperCount,
                                                   double projectionWidth,
                                                   double searchLength);
    Q_INVOKABLE void runFindCircleRegression();
    Q_INVOKABLE void runFindCircleRegressionRobustOff();
    Q_INVOKABLE void runFindCircleRegressionCurrentSettings();
    Q_INVOKABLE QVariantMap runSingleCaliperDebug(double centerX,
                                                  double centerY,
                                                  double searchLength,
                                                  double projectionWidth,
                                                  double searchDirectionAngleDeg,
                                                  int polarity,
                                                  int edgeSelection,
                                                  double minResponse,
                                                  int projectionCount,
                                                  double smoothingSigma,
                                                  double expectedPosition1D,
                                                  double maxPositionDeviation,
                                                  int fallbackEdgeSelection);
    Q_INVOKABLE void clearSingleCaliperDebugGraphics();
    Q_INVOKABLE QString lastSingleCaliperDiagnostics() const;
    Q_INVOKABLE QString lastFindLineDiagnostics() const;
    Q_INVOKABLE QString lastFindCircleDiagnostics() const;
    Q_INVOKABLE void runFindEllipse();
    Q_INVOKABLE void runFindEllipseWithLoss(const QString& lossType);
    Q_INVOKABLE void runFindEllipseWithParams(int polarity,
                                              double minResponse,
                                              int searchDirection,
                                              int caliperCount,
                                              double projectionWidth,
                                              double searchLength,
                                              const QString& lossType);
    Q_INVOKABLE void clearCaliperGraphics();
    Q_INVOKABLE void clearFindLineGraphics();
    Q_INVOKABLE void clearFindCircleGraphics();
    Q_INVOKABLE void clearFindEllipseGraphics();
    Q_INVOKABLE bool buildGrayTemplateFromCurrentImage(double x, double y, double width, double height);
    Q_INVOKABLE bool buildGrayTemplateFromCurrentModelRoi();
    Q_INVOKABLE QVariantMap runGrayMatch(double searchX,
                                         double searchY,
                                         double searchWidth,
                                         double searchHeight,
                                         double minScore,
                                         int stepX,
                                         int stepY,
                                         int topK,
                                         bool enableSubpixelRefine);
    Q_INVOKABLE QVariantMap runGrayTemplateMatch(double minScore,
                                                 int stepX,
                                                 int stepY,
                                                 int topK,
                                                 bool enableSubpixelRefine);
    Q_INVOKABLE QString lastGrayMatchDiagnostics() const;
    Q_INVOKABLE void clearGrayMatchGraphics();
    Q_INVOKABLE void showEditableShapeTemplateRoi();
    Q_INVOKABLE bool buildShapeTemplateFromCurrentModelRoi();
    Q_INVOKABLE bool buildShapeTemplateFromCurrentModelRoiWithParams(const QVariantMap& params);
    Q_INVOKABLE bool buildShapeTemplateFromCurrentImage(double x, double y, double width, double height);
    Q_INVOKABLE bool buildShapeTemplateFromCurrentImageWithParams(double x, double y, double width, double height, const QVariantMap& params);
    Q_INVOKABLE bool loadShapeGroundTruth(const QString& pathOrUrl);
    Q_INVOKABLE bool loadFindGroundTruth(const QString& pathOrUrl);
    Q_INVOKABLE QVariantMap runCoarseShapeMatch();
    Q_INVOKABLE QVariantMap runCoarseShapeMatchWithParams(const QVariantMap& params);
    Q_INVOKABLE bool buildShapeTemplateV2FromCurrentModelRoi();
    Q_INVOKABLE bool buildShapeTemplateV2FromCurrentModelRoiWithParams(const QVariantMap& params);
    Q_INVOKABLE QVariantMap runCoarseShapeMatchV2();
    Q_INVOKABLE QVariantMap runCoarseShapeMatchV2WithParams(const QVariantMap& params);
    Q_INVOKABLE QString lastShapeMatchDiagnostics() const;
    Q_INVOKABLE void clearShapeMatchGraphics();
    Q_INVOKABLE QString runDependencySelfTest();
    Q_INVOKABLE void clearToolGraphics();

signals:
    void statusChanged();

private:
    enum class DemoImageKind
    {
        CircleSynthetic,
        EllipseSynthetic,
        External
    };

    QImage createSyntheticImage() const;
    QImage createCircleRegressionImage() const;
    QImage createEllipseImage() const;
    QString localFilePath(const QString& pathOrUrl) const;
    void createSyntheticCircleCalipers();
    void createRegressionCircleCalipers();
    bool applyFindGroundTruthToCalipers();
    void showFindCircleGroundTruth();
    void runFindCircleRegressionInternal(bool robustOff, const QString& label);
    QString saveSingleCaliperDiagnosticsToFile() const;
    bool hasCurrentImage() const;
    int currentImageWidth() const;
    int currentImageHeight() const;
    QSize currentImageSize() const;
    QImage currentImageView() const;
    void setCurrentImage(const QImage& image);
    void setCurrentImage(const cv::Mat& gray);
    bool ensureGrayImageStorage(int width, int height);
    void assignGrayImageFromStorage(int width, int height);
    bool copyToReusableGrayImage(const cv::Mat& gray);
    void updateDisplayImage();
    void setStatus(const QString& status);

    QPointer<VisionDisplay::VisionDisplayItem> m_display;
    cv::Mat m_grayImageStorage;
    cv::Mat m_grayImage;
    DemoImageKind m_imageKind = DemoImageKind::CircleSynthetic;
    QString m_status;
    QString m_circleDiagnostics;
    QString m_singleCaliperDiagnostics;
    QString m_findLineDiagnostics;
    QString m_findCircleDiagnostics;
    FindGroundTruthData m_findGroundTruth;
    VisionTools::Matching::GrayTemplate m_grayTemplate;
    QRect m_grayTemplateRoi;
    QString m_grayMatchDiagnostics;
    VisionTools::Matching::ShapeMatch::TemplateModel m_shapeTemplateModel;
    QRect m_shapeTemplateRoi;
    ShapeGroundTruthData m_shapeGroundTruth;
    VisionTools::Matching::ShapeMatchV2::Detector m_shapeMatchV2Detector;
    QRect m_shapeTemplateV2Roi;
    QString m_shapeMatchDiagnostics;
};

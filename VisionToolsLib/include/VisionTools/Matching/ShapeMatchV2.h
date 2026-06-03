#pragma once

#include "VisionTools/VisionTools_global.h"

#include <QJsonObject>
#include <QString>

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace VisionTools::Matching::ShapeMatchV2 {

struct VISIONTOOLS_API Feature
{
    int x = 0;
    int y = 0;
    int label = -1; // 0..7
    float score = 0.0f;

    QJsonObject toJson() const;
};

struct VISIONTOOLS_API Template
{
    int width = 0;
    int height = 0;
    int pyramidLevel = 0;
    cv::Point tl;
    std::vector<Feature> features;
    bool valid = false;

    QJsonObject toJson() const;
};

struct VISIONTOOLS_API Match
{
    cv::Point position;
    int templateId = -1;
    double similarity = 0.0;
    bool valid = false;

    QJsonObject toJson() const;
};

struct VISIONTOOLS_API Options
{
    int numFeatures = 128;
    int weakThreshold = 30;
    int strongThreshold = 60;
    int nmsKernelSize = 5;
    int spreadT = 4;
    int minFeatureDistance = 4;
    int stride = 4;
    double similarityThreshold = 80.0; // percent
    bool enableDebug = true;

    void normalize();
    bool isValid() const;
};

struct VISIONTOOLS_API Result
{
    bool ok = false;
    std::string message;
    std::vector<Match> matches;
    cv::Mat quantized;
    std::vector<cv::Mat> responseMaps;
    double elapsedMs = 0.0;
};

class VISIONTOOLS_API Detector
{
public:
    Detector();
    explicit Detector(const Options& options);

    void setOptions(const Options& options);
    const Options& options() const;

    int addTemplate(const cv::Mat& image, const cv::Mat& mask = {}, int pyramidLevel = 0);
    void clear();
    const std::vector<Template>& templates() const;

    Result match(const cv::Mat& image) const;

private:
    Options options_;
    std::vector<Template> templates_;
};

VISIONTOOLS_API cv::Mat quantizeOrientations(const cv::Mat& image,
                                             const cv::Mat& mask,
                                             const Options& options,
                                             cv::Mat* magnitudeOut = nullptr);

VISIONTOOLS_API std::vector<cv::Mat> buildResponseMaps(const cv::Mat& quantized, const Options& options);

VISIONTOOLS_API bool shapeMatchV2SelfTest(QString* errorMessage = nullptr);

} // namespace VisionTools::Matching::ShapeMatchV2

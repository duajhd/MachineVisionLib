#include "VisionTools/Matching/ShapeMatchV2.h"

#include <QElapsedTimer>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace VisionTools::Matching::ShapeMatchV2 {
namespace {

constexpr uchar kInvalidLabel = 255;
constexpr int kLabelCount = 8;

cv::Mat makeGray8(const cv::Mat& input)
{
    if (input.empty()) {
        return {};
    }
    cv::Mat gray;
    if (input.channels() == 1) {
        gray = input;
    } else if (input.channels() == 3) {
        cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
    } else if (input.channels() == 4) {
        cv::cvtColor(input, gray, cv::COLOR_BGRA2GRAY);
    } else {
        return {};
    }
    if (gray.type() == CV_8UC1) {
        return gray.clone();
    }
    cv::Mat gray8;
    gray.convertTo(gray8, CV_8U);
    return gray8;
}

cv::Mat normalizeMask(const cv::Mat& mask, cv::Size size)
{
    if (mask.empty()) {
        return cv::Mat(size, CV_8UC1, cv::Scalar(255));
    }
    if (mask.size() != size || mask.channels() != 1) {
        return {};
    }
    cv::Mat mask8;
    if (mask.type() == CV_8UC1) {
        mask8 = mask;
    } else {
        mask.convertTo(mask8, CV_8U);
    }
    cv::Mat binary;
    cv::compare(mask8, 0, binary, cv::CMP_GT);
    return binary;
}

cv::Mat thresholdForegroundMask(const cv::Mat& gray)
{
    if (gray.empty() || gray.type() != CV_8UC1) {
        return {};
    }
    cv::Mat mask;
    cv::threshold(gray, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    return mask;
}

cv::Mat contourMaskFromForeground(const cv::Mat& foregroundMask)
{
    if (foregroundMask.empty() || foregroundMask.type() != CV_8UC1) {
        return {};
    }
    cv::Mat binary;
    cv::compare(foregroundMask, 0, binary, cv::CMP_GT);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    cv::Mat contourMask(foregroundMask.size(), CV_8UC1, cv::Scalar(0));
    for (const std::vector<cv::Point>& contour : contours) {
        if (contour.size() < 2) {
            continue;
        }
        for (const cv::Point& point : contour) {
            if (point.x >= 0 && point.y >= 0 && point.x < contourMask.cols && point.y < contourMask.rows) {
                contourMask.ptr<uchar>(point.y)[point.x] = 255;
            }
        }
    }
    return contourMask;
}

int angleToLabel(float gx, float gy)
{
    double angle = std::atan2(-static_cast<double>(gy), static_cast<double>(gx)) * 180.0 / CV_PI;
    if (angle < 0.0) {
        angle += 360.0;
    }
    const int label16 = std::clamp(static_cast<int>(std::floor(angle / 22.5 + 0.5)) & 15, 0, 15);
    return label16 % kLabelCount;
}

int labelDistance(int a, int b)
{
    const int d = std::abs(a - b);
    return std::min(d, kLabelCount - d);
}

uchar similarityForLabels(int expected, int observed)
{
    if (expected < 0 || observed < 0 || expected >= kLabelCount || observed >= kLabelCount) {
        return 0;
    }
    const int d = labelDistance(expected, observed);
    if (d == 0) return 4;
    if (d == 1) return 3;
    return 0;
}

cv::Mat hysteresisQuantized(const cv::Mat& rawLabels, const cv::Mat& strongMask)
{
    cv::Mat stable(rawLabels.size(), CV_8UC1, cv::Scalar(kInvalidLabel));
    for (int y = 1; y < rawLabels.rows - 1; ++y) {
        for (int x = 1; x < rawLabels.cols - 1; ++x) {
            const uchar label = rawLabels.ptr<uchar>(y)[x];
            if (label == kInvalidLabel || strongMask.ptr<uchar>(y)[x] == 0) {
                continue;
            }
            int votes[kLabelCount] = {};
            for (int yy = y - 1; yy <= y + 1; ++yy) {
                const uchar* row = rawLabels.ptr<uchar>(yy);
                for (int xx = x - 1; xx <= x + 1; ++xx) {
                    const uchar neighbor = row[xx];
                    if (neighbor < kLabelCount) {
                        votes[neighbor] += 1;
                    }
                }
            }
            int bestLabel = -1;
            int bestVotes = 0;
            for (int i = 0; i < kLabelCount; ++i) {
                if (votes[i] > bestVotes) {
                    bestVotes = votes[i];
                    bestLabel = i;
                }
            }
            if (bestLabel >= 0 && labelDistance(bestLabel, label) <= 1 && bestVotes >= 3) {
                stable.ptr<uchar>(y)[x] = static_cast<uchar>(bestLabel);
            }
        }
    }
    return stable;
}

std::vector<Feature> candidateFeatures(const cv::Mat& labels,
                                       const cv::Mat& magnitude,
                                       const cv::Mat& mask,
                                       const Options& options)
{
    cv::Mat magNms(labels.size(), CV_32FC1, cv::Scalar(0));
    const int radius = std::max(1, options.nmsKernelSize / 2);
    for (int y = radius; y < labels.rows - radius; ++y) {
        const uchar* labelRow = labels.ptr<uchar>(y);
        const float* magRow = magnitude.ptr<float>(y);
        const uchar* maskRow = mask.ptr<uchar>(y);
        for (int x = radius; x < labels.cols - radius; ++x) {
            if (labelRow[x] == kInvalidLabel || maskRow[x] == 0) {
                continue;
            }
            const float value = magRow[x];
            bool localMax = true;
            for (int yy = y - radius; yy <= y + radius && localMax; ++yy) {
                const float* row = magnitude.ptr<float>(yy);
                for (int xx = x - radius; xx <= x + radius; ++xx) {
                    if (row[xx] > value) {
                        localMax = false;
                        break;
                    }
                }
            }
            if (localMax) {
                magNms.ptr<float>(y)[x] = value;
            }
        }
    }

    std::vector<Feature> features;
    for (int y = 0; y < labels.rows; ++y) {
        const uchar* labelRow = labels.ptr<uchar>(y);
        const float* magRow = magNms.ptr<float>(y);
        for (int x = 0; x < labels.cols; ++x) {
            if (labelRow[x] < kLabelCount && magRow[x] > 0.0f) {
                features.push_back({x, y, static_cast<int>(labelRow[x]), magRow[x]});
            }
        }
    }
    std::sort(features.begin(), features.end(), [](const Feature& a, const Feature& b) {
        if (std::abs(a.score - b.score) > 1.0e-6f) return a.score > b.score;
        if (a.y != b.y) return a.y < b.y;
        return a.x < b.x;
    });
    return features;
}

std::vector<Feature> selectScatteredFeatures(const std::vector<Feature>& candidates,
                                             int maxCount,
                                             int minDistance)
{
    std::vector<Feature> selected;
    selected.reserve(static_cast<size_t>(std::max(0, maxCount)));
    const int dist2 = std::max(1, minDistance) * std::max(1, minDistance);
    for (const Feature& feature : candidates) {
        bool tooClose = false;
        for (const Feature& kept : selected) {
            const int dx = feature.x - kept.x;
            const int dy = feature.y - kept.y;
            if (dx * dx + dy * dy < dist2) {
                tooClose = true;
                break;
            }
        }
        if (!tooClose) {
            selected.push_back(feature);
            if (static_cast<int>(selected.size()) >= maxCount) {
                break;
            }
        }
    }
    return selected;
}

double evaluateAt(const std::vector<cv::Mat>& responseMaps,
                  const Template& templ,
                  int x0,
                  int y0)
{
    if (!templ.valid || templ.features.empty()) {
        return 0.0;
    }
    int sum = 0;
    for (const Feature& feature : templ.features) {
        const int x = x0 + feature.x;
        const int y = y0 + feature.y;
        uchar response = 0;
        if (feature.label >= 0 && feature.label < static_cast<int>(responseMaps.size())
            && y >= 0 && y < responseMaps[static_cast<size_t>(feature.label)].rows
            && x >= 0 && x < responseMaps[static_cast<size_t>(feature.label)].cols) {
            response = responseMaps[static_cast<size_t>(feature.label)].ptr<uchar>(y)[x];
        }
        sum += response;
    }
    return 100.0 * static_cast<double>(sum) / (4.0 * static_cast<double>(templ.features.size()));
}

} // namespace

QJsonObject Feature::toJson() const
{
    return {
        {QStringLiteral("x"), x},
        {QStringLiteral("y"), y},
        {QStringLiteral("label"), label},
        {QStringLiteral("score"), score}
    };
}

QJsonObject Template::toJson() const
{
    return {
        {QStringLiteral("width"), width},
        {QStringLiteral("height"), height},
        {QStringLiteral("pyramidLevel"), pyramidLevel},
        {QStringLiteral("x"), tl.x},
        {QStringLiteral("y"), tl.y},
        {QStringLiteral("featureCount"), static_cast<int>(features.size())},
        {QStringLiteral("valid"), valid}
    };
}

QJsonObject Match::toJson() const
{
    return {
        {QStringLiteral("x"), position.x},
        {QStringLiteral("y"), position.y},
        {QStringLiteral("templateId"), templateId},
        {QStringLiteral("similarity"), similarity},
        {QStringLiteral("valid"), valid}
    };
}

void Options::normalize()
{
    numFeatures = std::max(1, numFeatures);
    weakThreshold = std::max(0, weakThreshold);
    strongThreshold = std::max(weakThreshold, strongThreshold);
    nmsKernelSize = std::max(3, nmsKernelSize | 1);
    spreadT = std::max(0, spreadT);
    minFeatureDistance = std::max(1, minFeatureDistance);
    stride = std::max(1, stride);
    similarityThreshold = std::clamp(similarityThreshold, 0.0, 100.0);
}

bool Options::isValid() const
{
    return numFeatures > 0
        && weakThreshold >= 0
        && strongThreshold >= weakThreshold
        && nmsKernelSize >= 3
        && nmsKernelSize % 2 == 1
        && spreadT >= 0
        && minFeatureDistance > 0
        && stride > 0
        && similarityThreshold >= 0.0
        && similarityThreshold <= 100.0;
}

Detector::Detector() = default;

Detector::Detector(const Options& options)
    : options_(options)
{
    options_.normalize();
}

void Detector::setOptions(const Options& options)
{
    options_ = options;
    options_.normalize();
}

const Options& Detector::options() const
{
    return options_;
}

int Detector::addTemplate(const cv::Mat& image, const cv::Mat& mask, int pyramidLevel)
{
    Options options = options_;
    options.normalize();
    const cv::Mat gray = makeGray8(image);
    if (gray.empty()) {
        return -1;
    }
    const cv::Mat mask8 = mask.empty() ? thresholdForegroundMask(gray) : normalizeMask(mask, gray.size());
    const cv::Mat contourMask = contourMaskFromForeground(mask8);
    if (mask8.empty() || contourMask.empty() || cv::countNonZero(contourMask) <= 0) {
        return -1;
    }
    cv::Mat magnitude;
    const cv::Mat labels = quantizeOrientations(gray, mask8, options, &magnitude);
    if (labels.empty() || magnitude.empty()) {
        return -1;
    }
    std::vector<Feature> candidates = candidateFeatures(labels, magnitude, contourMask, options);
    std::vector<Feature> selected = selectScatteredFeatures(candidates, options.numFeatures, options.minFeatureDistance);
    if (selected.empty()) {
        return -1;
    }

    std::vector<cv::Point> selectedPoints;
    selectedPoints.reserve(selected.size());
    for (const Feature& feature : selected) {
        selectedPoints.push_back({feature.x, feature.y});
    }
    cv::Rect bbox = cv::boundingRect(selectedPoints);
    Template templ;
    templ.width = bbox.width;
    templ.height = bbox.height;
    templ.pyramidLevel = pyramidLevel;
    templ.tl = bbox.tl();
    templ.features.reserve(selected.size());
    for (Feature feature : selected) {
        feature.x -= bbox.x;
        feature.y -= bbox.y;
        templ.features.push_back(feature);
    }
    templ.valid = !templ.features.empty() && templ.width > 0 && templ.height > 0;
    templates_.push_back(std::move(templ));
    return static_cast<int>(templates_.size()) - 1;
}

void Detector::clear()
{
    templates_.clear();
}

const std::vector<Template>& Detector::templates() const
{
    return templates_;
}

Result Detector::match(const cv::Mat& image) const
{
    QElapsedTimer timer;
    timer.start();
    Result result;
    if (templates_.empty()) {
        result.message = "no templates";
        return result;
    }
    Options options = options_;
    options.normalize();
    if (!options.isValid()) {
        result.message = "invalid options";
        return result;
    }
    const cv::Mat gray = makeGray8(image);
    if (gray.empty()) {
        result.message = "invalid input image";
        return result;
    }
    cv::Mat mask(gray.size(), CV_8UC1, cv::Scalar(255));
    result.quantized = quantizeOrientations(gray, mask, options);
    result.responseMaps = buildResponseMaps(result.quantized, options);
    if (result.responseMaps.empty()) {
        result.message = "failed to build response maps";
        return result;
    }

    for (int templateId = 0; templateId < static_cast<int>(templates_.size()); ++templateId) {
        const Template& templ = templates_[static_cast<size_t>(templateId)];
        if (!templ.valid || templ.width > gray.cols || templ.height > gray.rows) {
            continue;
        }
        for (int y = 0; y <= gray.rows - templ.height; y += options.stride) {
            for (int x = 0; x <= gray.cols - templ.width; x += options.stride) {
                const double similarity = evaluateAt(result.responseMaps, templ, x, y);
                if (similarity >= options.similarityThreshold) {
                    result.matches.push_back({{x, y}, templateId, similarity, true});
                }
            }
        }
    }
    std::sort(result.matches.begin(), result.matches.end(), [](const Match& a, const Match& b) {
        if (std::abs(a.similarity - b.similarity) > 1.0e-9) return a.similarity > b.similarity;
        if (a.position.y != b.position.y) return a.position.y < b.position.y;
        return a.position.x < b.position.x;
    });
    result.elapsedMs = timer.nsecsElapsed() / 1000000.0;
    result.ok = true;
    result.message = result.matches.empty() ? "no matches" : "ok";
    return result;
}

cv::Mat quantizeOrientations(const cv::Mat& image,
                             const cv::Mat& mask,
                             const Options& inputOptions,
                             cv::Mat* magnitudeOut)
{
    Options options = inputOptions;
    options.normalize();
    const cv::Mat gray = makeGray8(image);
    const cv::Mat mask8 = normalizeMask(mask, gray.size());
    if (gray.empty() || mask8.empty()) {
        return {};
    }
    cv::Mat gx;
    cv::Mat gy;
    cv::Mat mag;
    cv::Sobel(gray, gx, CV_32F, 1, 0, 3);
    cv::Sobel(gray, gy, CV_32F, 0, 1, 3);
    cv::magnitude(gx, gy, mag);
    cv::Mat raw(gray.size(), CV_8UC1, cv::Scalar(kInvalidLabel));
    cv::Mat strong(gray.size(), CV_8UC1, cv::Scalar(0));
    for (int y = 0; y < gray.rows; ++y) {
        const float* gxRow = gx.ptr<float>(y);
        const float* gyRow = gy.ptr<float>(y);
        const float* magRow = mag.ptr<float>(y);
        const uchar* maskRow = mask8.ptr<uchar>(y);
        uchar* rawRow = raw.ptr<uchar>(y);
        uchar* strongRow = strong.ptr<uchar>(y);
        for (int x = 0; x < gray.cols; ++x) {
            if (maskRow[x] == 0 || magRow[x] < options.weakThreshold) {
                continue;
            }
            rawRow[x] = static_cast<uchar>(angleToLabel(gxRow[x], gyRow[x]));
            if (magRow[x] >= options.strongThreshold) {
                strongRow[x] = 255;
            }
        }
    }
    if (magnitudeOut) {
        *magnitudeOut = mag;
    }
    return hysteresisQuantized(raw, strong);
}

std::vector<cv::Mat> buildResponseMaps(const cv::Mat& quantized, const Options& inputOptions)
{
    Options options = inputOptions;
    options.normalize();
    if (quantized.empty() || quantized.type() != CV_8UC1) {
        return {};
    }
    std::vector<cv::Mat> maps;
    maps.reserve(kLabelCount);
    for (int expected = 0; expected < kLabelCount; ++expected) {
        cv::Mat response(quantized.size(), CV_8UC1, cv::Scalar(0));
        for (int y = 0; y < quantized.rows; ++y) {
            const uchar* q = quantized.ptr<uchar>(y);
            uchar* r = response.ptr<uchar>(y);
            for (int x = 0; x < quantized.cols; ++x) {
                r[x] = q[x] < kLabelCount ? similarityForLabels(expected, static_cast<int>(q[x])) : 0;
            }
        }
        if (options.spreadT > 0) {
            cv::dilate(response, response, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(options.spreadT * 2 + 1, options.spreadT * 2 + 1)));
        }
        maps.push_back(std::move(response));
    }
    return maps;
}

bool shapeMatchV2SelfTest(QString* errorMessage)
{
    Options options;
    options.numFeatures = 64;
    options.similarityThreshold = 70.0;
    options.stride = 1;
    options.spreadT = 1;
    cv::Mat templ(64, 64, CV_8UC1, cv::Scalar(0));
    cv::rectangle(templ, cv::Rect(18, 20, 28, 18), cv::Scalar(255), 2);
    cv::line(templ, {18, 20}, {46, 38}, cv::Scalar(255), 2);
    Detector detector(options);
    const int id = detector.addTemplate(templ);
    if (id < 0 || detector.templates().empty() || !detector.templates().front().valid) {
        if (errorMessage) *errorMessage = QStringLiteral("ShapeMatchV2 addTemplate failed");
        return false;
    }
    cv::Mat image(96, 96, CV_8UC1, cv::Scalar(0));
    templ.copyTo(image(cv::Rect(16, 14, templ.cols, templ.rows)));
    const Result result = detector.match(image);
    if (!result.ok || result.matches.empty()) {
        if (errorMessage) *errorMessage = QStringLiteral("ShapeMatchV2 match failed");
        return false;
    }
    const Template& storedTemplate = detector.templates().front();
    const cv::Point expectedFeatureOrigin(16 + storedTemplate.tl.x, 14 + storedTemplate.tl.y);
    auto nearExpected = [&](const Match& match) {
        return std::abs(match.position.x - expectedFeatureOrigin.x) <= 2
            && std::abs(match.position.y - expectedFeatureOrigin.y) <= 2;
    };
    if (std::none_of(result.matches.begin(), result.matches.end(), nearExpected)) {
        const Match& best = result.matches.front();
        if (errorMessage) {
            *errorMessage = QStringLiteral("ShapeMatchV2 expected feature-origin match was not found: expected x=%1 y=%2, best x=%3 y=%4 score=%5")
                                .arg(expectedFeatureOrigin.x)
                                .arg(expectedFeatureOrigin.y)
                                .arg(best.position.x)
                                .arg(best.position.y)
                                .arg(best.similarity);
        }
        return false;
    }
    return true;
}

} // namespace VisionTools::Matching::ShapeMatchV2

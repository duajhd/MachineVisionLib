#include "VisionTools/CaliperTool.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace VisionTools {

namespace {

constexpr double pi = 3.14159265358979323846;

double clampDouble(double value, double low, double high)
{
    return std::max(low, std::min(high, value));
}

CaliperParams normalizedParams(CaliperParams params)
{
    params.sampleCount = std::max(3, params.sampleCount);
    if (params.sampleCount % 2 == 0) {
        ++params.sampleCount;
    }
    params.projectionCount = std::max(1, params.projectionCount);
    params.minResponse = std::max(0.0, params.minResponse);
    params.maxPositionDeviation = std::max(0.0, params.maxPositionDeviation);
    params.postEdgeFraction = clampDouble(params.postEdgeFraction, 0.5, 0.95);
    return params;
}

double responseAt(double gradient, EdgePolarity polarity)
{
    switch (polarity) {
    case EdgePolarity::DarkToLight:
        return gradient;
    case EdgePolarity::LightToDark:
        return -gradient;
    case EdgePolarity::Any:
        return std::abs(gradient);
    }
    return 0.0;
}

std::vector<EdgePoint> singleEdgeResult(const EdgePoint& edge)
{
    std::vector<EdgePoint> result;
    result.reserve(1);
    result.push_back(edge);
    return result;
}

bool signedProfileCrosses(double a, double b, double threshold, double sign)
{
    const double va = sign * (a - threshold);
    const double vb = sign * (b - threshold);
    return va <= 0.0 && vb >= 0.0 && std::abs(b - a) > std::numeric_limits<double>::epsilon();
}

double transitionMidpointSubIndex(const std::vector<double>& profile,
                                  const std::vector<double>& gradient,
                                  int peakIndex,
                                  EdgePolarity polarity,
                                  double fallbackSubIndex)
{
    const int count = static_cast<int>(profile.size());
    if (count < 3 || peakIndex <= 0 || peakIndex + 1 >= count) {
        return fallbackSubIndex;
    }

    double sign = 0.0;
    switch (polarity) {
    case EdgePolarity::DarkToLight:
        sign = 1.0;
        break;
    case EdgePolarity::LightToDark:
        sign = -1.0;
        break;
    case EdgePolarity::Any:
        sign = gradient[static_cast<size_t>(peakIndex)] >= 0.0 ? 1.0 : -1.0;
        break;
    }

    const int searchRadius = 4;
    const int left = std::max(0, peakIndex - searchRadius);
    const int right = std::min(count - 1, peakIndex + searchRadius);
    double low = sign * profile[static_cast<size_t>(left)];
    double high = sign * profile[static_cast<size_t>(right)];
    for (int i = left; i <= right; ++i) {
        const double value = sign * profile[static_cast<size_t>(i)];
        low = std::min(low, value);
        high = std::max(high, value);
    }
    if (high - low <= std::numeric_limits<double>::epsilon()) {
        return fallbackSubIndex;
    }

    const double threshold = sign * ((low + high) * 0.5);
    int bestIndex = -1;
    double bestDistance = std::numeric_limits<double>::max();
    for (int i = left; i < right; ++i) {
        const double a = profile[static_cast<size_t>(i)];
        const double b = profile[static_cast<size_t>(i + 1)];
        if (!signedProfileCrosses(a, b, threshold, sign)) {
            continue;
        }
        const double distance = std::abs((static_cast<double>(i) + 0.5) - static_cast<double>(peakIndex));
        if (distance < bestDistance) {
            bestDistance = distance;
            bestIndex = i;
        }
    }
    if (bestIndex < 0) {
        return fallbackSubIndex;
    }

    const double a = profile[static_cast<size_t>(bestIndex)];
    const double b = profile[static_cast<size_t>(bestIndex + 1)];
    const double fraction = clampDouble((threshold - a) / (b - a), 0.0, 1.0);
    return static_cast<double>(bestIndex) + fraction;
}

double midpointCrossingSubIndex(const std::vector<double>& profile,
                                const std::vector<double>& gradient,
                                int peakIndex,
                                EdgePolarity polarity,
                                int radius,
                                double fallbackSubIndex)
{
    const int count = static_cast<int>(profile.size());
    if (count < 3 || peakIndex <= 0 || peakIndex + 1 >= count) {
        return fallbackSubIndex;
    }

    double sign = 0.0;
    switch (polarity) {
    case EdgePolarity::DarkToLight:
        sign = 1.0;
        break;
    case EdgePolarity::LightToDark:
        sign = -1.0;
        break;
    case EdgePolarity::Any:
        sign = gradient[static_cast<size_t>(peakIndex)] >= 0.0 ? 1.0 : -1.0;
        break;
    }

    const int window = std::max(1, radius);
    const int left = std::max(0, peakIndex - window);
    const int right = std::min(count - 1, peakIndex + window);
    if (left >= right) {
        return fallbackSubIndex;
    }

    double low = sign * profile[static_cast<size_t>(left)];
    double high = low;
    for (int i = left; i <= right; ++i) {
        const double value = sign * profile[static_cast<size_t>(i)];
        low = std::min(low, value);
        high = std::max(high, value);
    }
    if (high - low <= std::numeric_limits<double>::epsilon()) {
        return fallbackSubIndex;
    }

    const double threshold = sign * ((low + high) * 0.5);
    int bestIndex = -1;
    double bestDistance = std::numeric_limits<double>::max();
    for (int i = left; i < right; ++i) {
        const double a = profile[static_cast<size_t>(i)];
        const double b = profile[static_cast<size_t>(i + 1)];
        if (!signedProfileCrosses(a, b, threshold, sign)) {
            continue;
        }
        const double distance = std::abs((static_cast<double>(i) + 0.5) - static_cast<double>(peakIndex));
        if (distance < bestDistance) {
            bestDistance = distance;
            bestIndex = i;
        }
    }
    if (bestIndex < 0) {
        return fallbackSubIndex;
    }

    const double a = profile[static_cast<size_t>(bestIndex)];
    const double b = profile[static_cast<size_t>(bestIndex + 1)];
    const double fraction = clampDouble((threshold - a) / (b - a), 0.0, 1.0);
    return static_cast<double>(bestIndex) + fraction;
}

double postEdgeSampleSubIndex(const std::vector<double>& rawProfile,
                              const std::vector<double>& smoothedProfile,
                              const std::vector<double>& gradient,
                              int peakIndex,
                              EdgePolarity polarity,
                              double postEdgeFraction,
                              double fallbackSubIndex)
{
    const int count = static_cast<int>(smoothedProfile.size());
    if (count < 3 || peakIndex < 0 || peakIndex >= count
        || rawProfile.size() != smoothedProfile.size()
        || smoothedProfile.size() != gradient.size()) {
        return fallbackSubIndex;
    }

    double signedGradient = gradient[static_cast<size_t>(peakIndex)];
    if (polarity == EdgePolarity::DarkToLight) {
        signedGradient = std::abs(signedGradient);
    } else if (polarity == EdgePolarity::LightToDark) {
        signedGradient = -std::abs(signedGradient);
    }
    const double sign = signedGradient >= 0.0 ? 1.0 : -1.0;

    constexpr int searchRadius = 6;
    const int left = std::max(0, peakIndex - searchRadius);
    const int right = std::min(count - 1, peakIndex + searchRadius);
    if (left >= right) {
        return fallbackSubIndex;
    }

    double low = sign * smoothedProfile[static_cast<size_t>(left)];
    double high = sign * smoothedProfile[static_cast<size_t>(left)];
    for (int i = left; i <= right; ++i) {
        const double value = sign * smoothedProfile[static_cast<size_t>(i)];
        low = std::min(low, value);
        high = std::max(high, value);
    }
    const double contrast = high - low;
    if (contrast <= std::numeric_limits<double>::epsilon()) {
        return fallbackSubIndex;
    }

    constexpr double midpointToVisionProPostEdgeOffset = 0.625;
    const double rawMidpointR2 = midpointCrossingSubIndex(rawProfile, gradient, peakIndex, polarity, 2, std::numeric_limits<double>::quiet_NaN());
    if (std::isfinite(rawMidpointR2)) {
        return clampDouble(rawMidpointR2 + midpointToVisionProPostEdgeOffset, static_cast<double>(left), static_cast<double>(right));
    }

    const double threshold = low + contrast * postEdgeFraction;
    const int searchStart = std::max(left, peakIndex - 2);
    for (int i = searchStart; i < right; ++i) {
        const double a = sign * rawProfile[static_cast<size_t>(i)];
        const double b = sign * rawProfile[static_cast<size_t>(i + 1)];
        if (a <= threshold && b >= threshold && std::abs(b - a) > std::numeric_limits<double>::epsilon()) {
            const double fraction = clampDouble((threshold - a) / (b - a), 0.0, 1.0);
            return static_cast<double>(i) + fraction;
        }
    }

    const double peakResponse = std::abs(gradient[static_cast<size_t>(peakIndex)]);
    if (peakResponse <= std::numeric_limits<double>::epsilon()) {
        return fallbackSubIndex;
    }
    constexpr double gradientTailFraction = 0.25;
    for (int i = peakIndex; i < right; ++i) {
        const double a = std::abs(gradient[static_cast<size_t>(i)]);
        const double b = std::abs(gradient[static_cast<size_t>(i + 1)]);
        const double thresholdResponse = peakResponse * gradientTailFraction;
        if (a >= thresholdResponse && b <= thresholdResponse && std::abs(a - b) > std::numeric_limits<double>::epsilon()) {
            const double fraction = clampDouble((a - thresholdResponse) / (a - b), 0.0, 1.0);
            return static_cast<double>(i) + fraction;
        }
    }

    return fallbackSubIndex;
}

} // namespace

CaliperTool::CaliperTool() = default;

void CaliperTool::setParams(const CaliperParams& params)
{
    m_params = normalizedParams(params);
}

const CaliperParams& CaliperTool::params() const
{
    return m_params;
}

CaliperResult CaliperTool::run(const ImageView& image, const CaliperRegion& region) const
{
    CaliperResult result;
    if (!image.isValid()) {
        result.message = QStringLiteral("Invalid image");
        return result;
    }
    if (region.length <= 0.0 || region.width < 0.0) {
        result.message = QStringLiteral("Invalid caliper region");
        return result;
    }

    bool hadInvalidSamples = false;
    result.profile = sampleProfile(image, region, &hadInvalidSamples);
    result.smoothedProfile = smoothProfile(result.profile);
    result.gradient = computeGradient(result.smoothedProfile);
    result.candidates = detectCandidates(result.profile, result.smoothedProfile, result.gradient, region);
    result.selectedEdges = selectEdges(result.candidates, &result.selectedByFallback);
    result.ok = !result.selectedEdges.empty();

    if (result.ok) {
        result.message = hadInvalidSamples
            ? QStringLiteral("OK; some samples were outside the image")
            : QStringLiteral("OK");
    } else {
        if (result.candidates.empty()) {
            result.message = QStringLiteral("No edge candidate found");
        } else if (m_params.selection == EdgeSelection::NearestToExpected) {
            result.message = QStringLiteral("No edge selected inside expected window");
        } else {
            result.message = QStringLiteral("No edge selected");
        }
        if (hadInvalidSamples) {
            result.message += QStringLiteral("; some samples were outside the image");
        }
    }
    return result;
}

std::vector<double> CaliperTool::sampleProfile(const ImageView& image,
                                               const CaliperRegion& region,
                                               bool* hadInvalidSamples) const
{
    const CaliperParams p = normalizedParams(m_params);
    std::vector<double> profile(static_cast<size_t>(p.sampleCount), 0.0);
    const double angleRad = region.angleDeg * pi / 180.0;
    const double dirX = std::cos(angleRad);
    const double dirY = std::sin(angleRad);
    const double tanX = -dirY;
    const double tanY = dirX;
    const double sampleStep = region.length / static_cast<double>(p.sampleCount - 1);
    const double widthStep = p.projectionCount > 1
        ? region.width / static_cast<double>(p.projectionCount - 1)
        : 0.0;

    bool invalid = false;
    for (int i = 0; i < p.sampleCount; ++i) {
        const double s = -region.length * 0.5 + i * sampleStep;
        double sum = 0.0;
        int validCount = 0;

        for (int j = 0; j < p.projectionCount; ++j) {
            const double t = p.projectionCount > 1 ? -region.width * 0.5 + j * widthStep : 0.0;
            const double x = region.centerX + s * dirX + t * tanX;
            const double y = region.centerY + s * dirY + t * tanY;
            bool ok = false;
            const double value = image.sampleBilinear(x, y, &ok);
            if (ok) {
                sum += value;
                ++validCount;
            } else {
                invalid = true;
            }
        }

        if (validCount > 0) {
            profile[static_cast<size_t>(i)] = sum / validCount;
        } else if (i > 0) {
            profile[static_cast<size_t>(i)] = profile[static_cast<size_t>(i - 1)];
        } else {
            profile[static_cast<size_t>(i)] = 0.0;
        }
    }

    if (hadInvalidSamples) {
        *hadInvalidSamples = invalid;
    }
    return profile;
}

std::vector<double> CaliperTool::smoothProfile(const std::vector<double>& profile) const
{
    const double sigma = m_params.smoothingSigma;
    if (profile.empty() || sigma <= 0.0) {
        return profile;
    }

    const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<double> kernel(static_cast<size_t>(radius * 2 + 1), 0.0);
    double kernelSum = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        const double value = std::exp(-(i * i) / (2.0 * sigma * sigma));
        kernel[static_cast<size_t>(i + radius)] = value;
        kernelSum += value;
    }
    for (double& value : kernel) {
        value /= kernelSum;
    }

    std::vector<double> output(profile.size(), 0.0);
    const int last = static_cast<int>(profile.size()) - 1;
    for (int i = 0; i <= last; ++i) {
        double sum = 0.0;
        for (int k = -radius; k <= radius; ++k) {
            const int index = std::max(0, std::min(last, i + k));
            sum += profile[static_cast<size_t>(index)] * kernel[static_cast<size_t>(k + radius)];
        }
        output[static_cast<size_t>(i)] = sum;
    }
    return output;
}

std::vector<double> CaliperTool::computeGradient(const std::vector<double>& profile) const
{
    std::vector<double> gradient(profile.size(), 0.0);
    if (profile.size() < 2) {
        return gradient;
    }

    gradient.front() = profile[1] - profile[0];
    for (size_t i = 1; i + 1 < profile.size(); ++i) {
        gradient[i] = 0.5 * (profile[i + 1] - profile[i - 1]);
    }
    gradient.back() = profile.back() - profile[profile.size() - 2];
    return gradient;
}

std::vector<EdgePoint> CaliperTool::detectCandidates(const std::vector<double>& rawProfile,
                                                     const std::vector<double>& smoothedProfile,
                                                     const std::vector<double>& gradient,
                                                     const CaliperRegion& region) const
{
    const CaliperParams p = normalizedParams(m_params);
    std::vector<EdgePoint> candidates;
    const int count = static_cast<int>(gradient.size());
    if (count < 3 || rawProfile.size() != gradient.size() || smoothedProfile.size() != gradient.size()) {
        return candidates;
    }

    const double angleRad = region.angleDeg * pi / 180.0;
    const double dirX = std::cos(angleRad);
    const double dirY = std::sin(angleRad);
    const double step = region.length / static_cast<double>(count - 1);

    for (int i = 1; i + 1 < count; ++i) {
        const double r0 = responseAt(gradient[static_cast<size_t>(i - 1)], p.polarity);
        const double r1 = responseAt(gradient[static_cast<size_t>(i)], p.polarity);
        const double r2 = responseAt(gradient[static_cast<size_t>(i + 1)], p.polarity);
        if (r1 < p.minResponse || r1 < r0 || r1 < r2) {
            continue;
        }

        double delta = 0.0;
        if (p.enableSubpixel) {
            const double denominator = r0 - 2.0 * r1 + r2;
            if (std::abs(denominator) > std::numeric_limits<double>::epsilon()) {
                delta = clampDouble(0.5 * (r0 - r2) / denominator, -1.0, 1.0);
            }
        }

        double subIndex = static_cast<double>(i) + delta;
        if (p.enableSubpixel) {
            if (p.positionMode == EdgePositionMode::TransitionMidpoint) {
                subIndex = transitionMidpointSubIndex(smoothedProfile, gradient, i, p.polarity, subIndex);
            } else if (p.positionMode == EdgePositionMode::PostEdgeSample) {
                subIndex = postEdgeSampleSubIndex(rawProfile, smoothedProfile, gradient, i, p.polarity, p.postEdgeFraction, subIndex);
            }
        }
        const double position1D = -region.length * 0.5 + subIndex * step;

        EdgePoint edge;
        edge.x = region.centerX + position1D * dirX;
        edge.y = region.centerY + position1D * dirY;
        edge.nx = dirX;
        edge.ny = dirY;
        edge.response = r1;
        edge.position1D = position1D;
        edge.subIndex = subIndex;
        edge.valid = true;
        candidates.push_back(edge);
    }
    return candidates;
}

std::vector<EdgePoint> CaliperTool::selectEdges(const std::vector<EdgePoint>& candidates, bool* selectedByFallback) const
{
    if (selectedByFallback) {
        *selectedByFallback = false;
    }
    if (candidates.empty()) {
        return {};
    }

    const CaliperParams p = normalizedParams(m_params);
    if (p.selection == EdgeSelection::All) {
        return candidates;
    }

    auto selectByStrategy = [&candidates](EdgeSelection selection, double expectedPosition1D) {
        auto selected = candidates.begin();
        switch (selection) {
        case EdgeSelection::First:
            selected = std::min_element(candidates.begin(), candidates.end(), [](const EdgePoint& a, const EdgePoint& b) {
                return a.position1D < b.position1D;
            });
            break;
        case EdgeSelection::Last:
            selected = std::max_element(candidates.begin(), candidates.end(), [](const EdgePoint& a, const EdgePoint& b) {
                return a.position1D < b.position1D;
            });
            break;
        case EdgeSelection::Strongest:
            selected = std::max_element(candidates.begin(), candidates.end(), [](const EdgePoint& a, const EdgePoint& b) {
                return a.response < b.response;
            });
            break;
        case EdgeSelection::NearestToCenter:
            selected = std::min_element(candidates.begin(), candidates.end(), [](const EdgePoint& a, const EdgePoint& b) {
                return std::abs(a.position1D) < std::abs(b.position1D);
            });
            break;
        case EdgeSelection::NearestToExpected:
            selected = std::min_element(candidates.begin(), candidates.end(), [expectedPosition1D](const EdgePoint& a, const EdgePoint& b) {
                return std::abs(a.position1D - expectedPosition1D) < std::abs(b.position1D - expectedPosition1D);
            });
            break;
        case EdgeSelection::All:
            break;
        }
        return selected;
    };

    if (p.selection == EdgeSelection::NearestToExpected) {
        std::vector<EdgePoint> expectedCandidates;
        expectedCandidates.reserve(candidates.size());
        for (const EdgePoint& candidate : candidates) {
            if (std::abs(candidate.position1D - p.expectedPosition1D) <= p.maxPositionDeviation) {
                expectedCandidates.push_back(candidate);
            }
        }
        if (!expectedCandidates.empty()) {
            const auto selected = std::min_element(expectedCandidates.begin(), expectedCandidates.end(), [&p](const EdgePoint& a, const EdgePoint& b) {
                return std::abs(a.position1D - p.expectedPosition1D) < std::abs(b.position1D - p.expectedPosition1D);
            });
            return selected == expectedCandidates.end() ? std::vector<EdgePoint>() : singleEdgeResult(*selected);
        }

        if (!p.allowFallbackSelection) {
            return {};
        }

        EdgeSelection fallback = p.fallbackSelection;
        if (fallback == EdgeSelection::NearestToExpected || fallback == EdgeSelection::All) {
            fallback = EdgeSelection::Strongest;
        }
        const auto selected = selectByStrategy(fallback, p.expectedPosition1D);
        if (selected != candidates.end() && selectedByFallback) {
            *selectedByFallback = true;
        }
        return selected == candidates.end() ? std::vector<EdgePoint>() : singleEdgeResult(*selected);
    }

    auto selected = selectByStrategy(p.selection, p.expectedPosition1D);
    switch (p.selection) {
    case EdgeSelection::First:
    case EdgeSelection::Last:
    case EdgeSelection::Strongest:
    case EdgeSelection::NearestToCenter:
    case EdgeSelection::NearestToExpected:
    case EdgeSelection::All:
        break;
    }

    return selected == candidates.end() ? std::vector<EdgePoint>() : singleEdgeResult(*selected);
}

} // namespace VisionTools

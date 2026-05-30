#include "VisionTools/Matching/PoseRefiner.h"

#include "VisionTools/Matching/ShapeMatchGeometry.h"

#include <QElapsedTimer>
#include <QStringLiteral>

#include <ceres/ceres.h>
#include <Eigen/Dense>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <unordered_map>

namespace VisionTools::Matching::ShapeMatch {
namespace {

constexpr double eps = 1.0e-9;

bool finitePoint(const cv::Point2f& p)
{
    return std::isfinite(p.x) && std::isfinite(p.y);
}

double clamp01(double value)
{
    return std::isfinite(value) ? std::clamp(value, 0.0, 1.0) : 0.0;
}

float sampleBilinear32F(const cv::Mat& mat, float x, float y, float borderValue)
{
    if (mat.empty() || mat.type() != CV_32F || !std::isfinite(x) || !std::isfinite(y)
        || x < 0.0f || y < 0.0f
        || x > static_cast<float>(mat.cols - 1) || y > static_cast<float>(mat.rows - 1)) {
        return borderValue;
    }
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, mat.cols - 1);
    const int y1 = std::min(y0 + 1, mat.rows - 1);
    const float ax = x - static_cast<float>(x0);
    const float ay = y - static_cast<float>(y0);
    const float v00 = mat.at<float>(y0, x0);
    const float v10 = mat.at<float>(y0, x1);
    const float v01 = mat.at<float>(y1, x0);
    const float v11 = mat.at<float>(y1, x1);
    return (1.0f - ay) * ((1.0f - ax) * v00 + ax * v10)
        + ay * ((1.0f - ax) * v01 + ax * v11);
}

bool hasNearestMaps(const RoiEdgeMaps& maps)
{
    return !maps.nearestEdgeX.empty() && !maps.nearestEdgeY.empty()
        && !maps.nearestNormalX.empty() && !maps.nearestNormalY.empty()
        && maps.nearestEdgeX.type() == CV_32F && maps.nearestEdgeY.type() == CV_32F
        && maps.nearestNormalX.type() == CV_32F && maps.nearestNormalY.type() == CV_32F
        && maps.nearestEdgeX.size() == maps.distanceMap.size()
        && maps.nearestEdgeY.size() == maps.distanceMap.size()
        && maps.nearestNormalX.size() == maps.distanceMap.size()
        && maps.nearestNormalY.size() == maps.distanceMap.size();
}

bool hasDistanceGradient(const RoiEdgeMaps& maps)
{
    return !maps.distanceGradX.empty() && !maps.distanceGradY.empty()
        && maps.distanceGradX.type() == CV_32F && maps.distanceGradY.type() == CV_32F
        && maps.distanceGradX.size() == maps.distanceMap.size()
        && maps.distanceGradY.size() == maps.distanceMap.size();
}

cv::Point2f projectPointRad(const cv::Point2f& q, double tx, double ty, double thetaRad)
{
    const double c = std::cos(thetaRad);
    const double s = std::sin(thetaRad);
    return {
        static_cast<float>(tx + c * q.x + s * q.y),
        static_cast<float>(ty - s * q.x + c * q.y)
    };
}

cv::Point2f rotateVectorRad(const cv::Point2f& q, double thetaRad)
{
    const double c = std::cos(thetaRad);
    const double s = std::sin(thetaRad);
    return {
        static_cast<float>(c * q.x + s * q.y),
        static_cast<float>(-s * q.x + c * q.y)
    };
}

void projectionJacobianTheta(const cv::Point2f& q, double thetaRad, double* dx, double* dy)
{
    const double c = std::cos(thetaRad);
    const double s = std::sin(thetaRad);
    *dx = -s * q.x + c * q.y;
    *dy = -c * q.x - s * q.y;
}

bool inRoiWithMargin(const cv::Point2f& p, const cv::Size& size, int margin)
{
    const float m = static_cast<float>(std::max(0, margin));
    return finitePoint(p)
        && p.x >= m && p.y >= m
        && p.x <= static_cast<float>(size.width - 1) - m
        && p.y <= static_cast<float>(size.height - 1) - m;
}

std::vector<ShapePoint> prepareTemplatePoints(
    const TemplateModel& model,
    const PoseRefineOptions& options,
    const ShapeMatchParams& params)
{
    std::vector<ShapePoint> points;
    points.reserve(model.points.size());
    for (const ShapePoint& point : model.points) {
        if (!finitePoint(point.p) || !std::isfinite(point.weight) || point.weight <= 0.0f) {
            continue;
        }
        if ((options.useOrientationWeight || options.useOrientationResidual) && (Geometry::norm(point.n) <= 1.0e-6 || !finitePoint(point.n))) {
            continue;
        }
        ShapePoint copy = point;
        copy.normalizeDirections();
        points.push_back(copy);
    }

    int maxPoints = options.maxTemplatePoints > 0 ? options.maxTemplatePoints : params.lm.maxTemplatePointsForRefine;
    maxPoints = std::max(1, maxPoints);
    if (static_cast<int>(points.size()) <= maxPoints) {
        return points;
    }
    std::stable_sort(points.begin(), points.end(), [](const ShapePoint& a, const ShapePoint& b) {
        if (a.contourId != b.contourId) {
            return a.contourId < b.contourId;
        }
        if (a.arcLength != b.arcLength) {
            return a.arcLength < b.arcLength;
        }
        return a.weight > b.weight;
    });
    std::vector<ShapePoint> sampled;
    sampled.reserve(static_cast<size_t>(maxPoints));
    const double step = static_cast<double>(points.size()) / static_cast<double>(maxPoints);
    for (int i = 0; i < maxPoints; ++i) {
        const size_t index = std::min(points.size() - 1, static_cast<size_t>(std::floor(i * step)));
        sampled.push_back(points[index]);
    }
    return sampled;
}

cv::Mat ensureDistanceGradX(const RoiEdgeMaps& maps)
{
    if (hasDistanceGradient(maps)) {
        return maps.distanceGradX;
    }
    cv::Mat gx;
    cv::Sobel(maps.distanceMap, gx, CV_32F, 1, 0, 3, 1.0 / 8.0);
    return gx;
}

cv::Mat ensureDistanceGradY(const RoiEdgeMaps& maps)
{
    if (hasDistanceGradient(maps)) {
        return maps.distanceGradY;
    }
    cv::Mat gy;
    cv::Sobel(maps.distanceMap, gy, CV_32F, 0, 1, 3, 1.0 / 8.0);
    return gy;
}

struct RefineMaps
{
    const RoiEdgeMaps* source = nullptr;
    cv::Mat distanceGradX;
    cv::Mat distanceGradY;
    bool nearestValid = false;
};

double orientationWeightAt(
    const ShapePoint& point,
    const RoiEdgeMaps& maps,
    const cv::Point2f& projected,
    double thetaRad,
    const PoseRefineOptions& options,
    const ShapeMatchParams& params,
    double* consistency)
{
    if (!options.useOrientationWeight || !hasNearestMaps(maps) || Geometry::norm(point.n) <= 1.0e-6) {
        if (consistency) {
            *consistency = 1.0;
        }
        return 1.0;
    }
    const cv::Point2f roiNormal(
        sampleBilinear32F(maps.nearestNormalX, projected.x, projected.y, 0.0f),
        sampleBilinear32F(maps.nearestNormalY, projected.x, projected.y, 0.0f));
    if (Geometry::norm(roiNormal) <= 1.0e-6) {
        if (consistency) {
            *consistency = 0.0;
        }
        return 1.0;
    }
    const cv::Point2f tplNormal = Geometry::normalized(rotateVectorRad(point.n, thetaRad));
    const double d = Geometry::dot(tplNormal, Geometry::normalized(roiNormal));
    const double ori = params.response.normalMatchMode == NormalMatchMode::Undirected ? std::abs(d) : std::max(0.0, d);
    const double clamped = clamp01(ori);
    if (consistency) {
        *consistency = clamped;
    }
    return std::max(1.0e-4, std::pow(clamped, std::max(0.0, params.response.orientationGamma)));
}

struct ResidualEval
{
    bool valid = false;
    double residual = 0.0;
    double jac[3] = {0.0, 0.0, 0.0};
    cv::Point2f projected;
};

ResidualEval evaluateResidual(
    const ShapePoint& point,
    const RefineMaps& maps,
    const double* p,
    PoseResidualType type,
    const PoseRefineOptions& options,
    const ShapeMatchParams& params)
{
    ResidualEval eval;
    if (!maps.source || maps.source->distanceMap.empty()) {
        return eval;
    }

    const double tx = p[0];
    const double ty = p[1];
    const double theta = p[2];
    const cv::Mat& distanceMap = maps.source->distanceMap;
    const cv::Point2f projected = projectPointRad(point.p, tx, ty, theta);
    eval.projected = projected;
    if (!inRoiWithMargin(projected, distanceMap.size(), options.roiBorderMargin)) {
        eval.valid = true;
        eval.residual = params.response.maxDistance > 0.0 ? params.response.maxDistance : params.lm.maxRmsError;
        return eval;
    }

    const double baseWeight = std::max(1.0e-6, static_cast<double>(point.weight));
    const double oriWeight = orientationWeightAt(point, *maps.source, projected, theta, options, params, nullptr);
    const double sqrtWeight = std::sqrt(std::max(1.0e-6, baseWeight * oriWeight));

    double dxdTheta = 0.0;
    double dydTheta = 0.0;
    projectionJacobianTheta(point.p, theta, &dxdTheta, &dydTheta);

    const bool useLine = (type == PoseResidualType::PointToLine || type == PoseResidualType::Hybrid) && maps.nearestValid;
    if (useLine) {
        const cv::Point2f nearest(
            sampleBilinear32F(maps.source->nearestEdgeX, projected.x, projected.y, projected.x),
            sampleBilinear32F(maps.source->nearestEdgeY, projected.x, projected.y, projected.y));
        cv::Point2f normal(
            sampleBilinear32F(maps.source->nearestNormalX, projected.x, projected.y, 0.0f),
            sampleBilinear32F(maps.source->nearestNormalY, projected.x, projected.y, 0.0f));
        normal = Geometry::normalized(normal);
        if (Geometry::norm(normal) > 1.0e-6) {
            const cv::Point2f delta = projected - nearest;
            eval.valid = true;
            eval.residual = sqrtWeight * Geometry::dot(delta, normal);
            eval.jac[0] = sqrtWeight * normal.x;
            eval.jac[1] = sqrtWeight * normal.y;
            eval.jac[2] = sqrtWeight * (normal.x * dxdTheta + normal.y * dydTheta);
            return eval;
        }
    }

    const double maxDistance = std::max(params.lm.maxRmsError, params.response.maxDistance);
    const double distance = std::min<double>(std::max(0.0f, sampleBilinear32F(distanceMap, projected.x, projected.y, static_cast<float>(maxDistance))), maxDistance);
    const double gx = sampleBilinear32F(maps.distanceGradX, projected.x, projected.y, 0.0f);
    const double gy = sampleBilinear32F(maps.distanceGradY, projected.x, projected.y, 0.0f);
    eval.valid = true;
    eval.residual = sqrtWeight * distance;
    eval.jac[0] = sqrtWeight * gx;
    eval.jac[1] = sqrtWeight * gy;
    eval.jac[2] = sqrtWeight * (gx * dxdTheta + gy * dydTheta);
    return eval;
}

struct Evaluation
{
    PoseRefineMetrics metrics;
    std::vector<cv::Point2f> projected;
    std::vector<unsigned char> inliers;
    bool valid = false;
};

Evaluation evaluatePose(
    const std::vector<ShapePoint>& points,
    const RefineMaps& maps,
    const Pose2D& poseLocal,
    const PoseRefineOptions& options,
    const ShapeMatchParams& params)
{
    Evaluation out;
    out.metrics.usedTemplatePointCount = static_cast<int>(points.size());
    if (!maps.source || maps.source->distanceMap.empty()) {
        return out;
    }

    const double p[3] = {poseLocal.x, poseLocal.y, Geometry::degToRad(poseLocal.angleDeg)};
    double weightedSq = 0.0;
    double totalWeight = 0.0;
    double orientationSum = 0.0;
    double orientationWeightSum = 0.0;
    int validCount = 0;
    int inlierCount = 0;
    const double inlierThreshold = options.inlierDistanceThreshold > 0.0
        ? options.inlierDistanceThreshold
        : std::max(1.0, std::min(params.lm.maxRmsError, params.response.maxDistance));

    for (const ShapePoint& point : points) {
        const cv::Point2f projected = projectPointRad(point.p, p[0], p[1], p[2]);
        if (!inRoiWithMargin(projected, maps.source->distanceMap.size(), options.roiBorderMargin)) {
            continue;
        }
        const double d = std::max(0.0f, sampleBilinear32F(maps.source->distanceMap, projected.x, projected.y,
            static_cast<float>(std::max(params.lm.maxRmsError, params.response.maxDistance))));
        const double w = std::max(1.0e-6, static_cast<double>(point.weight));
        weightedSq += w * d * d;
        totalWeight += w;
        ++validCount;
        const bool isInlier = d <= inlierThreshold;
        if (isInlier) {
            ++inlierCount;
        }
        out.projected.push_back(projected);
        out.inliers.push_back(isInlier ? 1 : 0);
        double ori = 0.0;
        orientationWeightAt(point, *maps.source, projected, p[2], options, params, &ori);
        if (ori > 0.0 || hasNearestMaps(*maps.source)) {
            orientationSum += w * ori;
            orientationWeightSum += w;
        }
    }

    out.metrics.validProjectionCount = validCount;
    out.metrics.finalInlierCount = inlierCount;
    out.metrics.finalInlierRatio = validCount > 0 ? static_cast<double>(inlierCount) / validCount : 0.0;
    out.metrics.finalCost = totalWeight > eps ? weightedSq / totalWeight : std::numeric_limits<double>::infinity();
    out.metrics.finalRms = std::isfinite(out.metrics.finalCost) ? std::sqrt(std::max(0.0, out.metrics.finalCost)) : std::numeric_limits<double>::infinity();
    out.metrics.orientationConsistency = orientationWeightSum > eps ? clamp01(orientationSum / orientationWeightSum) : 0.0;
    out.metrics.polarityConsistency = 0.0;
    out.valid = validCount >= std::max(1, params.lm.minLmPoints) && totalWeight > eps && std::isfinite(out.metrics.finalRms);
    return out;
}

class PoseResidualCost final : public ceres::SizedCostFunction<1, 3>
{
public:
    PoseResidualCost(ShapePoint point,
                     const RefineMaps* maps,
                     PoseResidualType type,
                     PoseRefineOptions options,
                     ShapeMatchParams params)
        : point_(std::move(point))
        , maps_(maps)
        , type_(type)
        , options_(options)
        , params_(params)
    {
    }

    bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
    {
        const ResidualEval eval = evaluateResidual(point_, *maps_, parameters[0], type_, options_, params_);
        residuals[0] = eval.valid ? eval.residual : params_.response.maxDistance;
        if (jacobians && jacobians[0]) {
            jacobians[0][0] = eval.valid ? eval.jac[0] : 0.0;
            jacobians[0][1] = eval.valid ? eval.jac[1] : 0.0;
            jacobians[0][2] = eval.valid ? eval.jac[2] : 0.0;
        }
        return true;
    }

private:
    ShapePoint point_;
    const RefineMaps* maps_ = nullptr;
    PoseResidualType type_ = PoseResidualType::DistanceField;
    PoseRefineOptions options_;
    ShapeMatchParams params_;
};

bool solveWithCeres(const std::vector<ShapePoint>& points,
                    const RefineMaps& maps,
                    PoseResidualType type,
                    const PoseRefineOptions& options,
                    const ShapeMatchParams& params,
                    double variables[3],
                    PoseRefineMetrics* metrics)
{
    ceres::Problem::Options problemOptions;
    problemOptions.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem problem(problemOptions);
    std::unique_ptr<ceres::LossFunction> loss;
    if (options.useHuberLoss && params.lm.useRobustLoss) {
        loss = std::make_unique<ceres::HuberLoss>(params.lm.huberDelta);
    }
    for (const ShapePoint& point : points) {
        auto* cost = new PoseResidualCost(point, &maps, type, options, params);
        problem.AddResidualBlock(cost, loss.get(), variables);
    }
    ceres::Solver::Options solverOptions;
    solverOptions.max_num_iterations = params.lm.iterations;
    solverOptions.linear_solver_type = ceres::DENSE_QR;
    solverOptions.minimizer_progress_to_stdout = options.ceresVerbose;
    solverOptions.logging_type = options.ceresVerbose ? ceres::PER_MINIMIZER_ITERATION : ceres::SILENT;
    if (options.maxSolverTimeInSeconds > 0.0) {
        solverOptions.max_solver_time_in_seconds = options.maxSolverTimeInSeconds;
    }
    ceres::Solver::Summary summary;
    ceres::Solve(solverOptions, &problem, &summary);
    if (metrics) {
        metrics->iterationCount = static_cast<int>(summary.iterations.size());
        metrics->converged = summary.IsSolutionUsable();
        metrics->solverType = "Ceres";
        metrics->solverBriefReport = summary.BriefReport();
    }
    return std::isfinite(variables[0]) && std::isfinite(variables[1]) && std::isfinite(variables[2]);
}

double residualCost(const std::vector<ShapePoint>& points,
                    const RefineMaps& maps,
                    PoseResidualType type,
                    const PoseRefineOptions& options,
                    const ShapeMatchParams& params,
                    const double variables[3])
{
    double cost = 0.0;
    int count = 0;
    for (const ShapePoint& point : points) {
        const ResidualEval eval = evaluateResidual(point, maps, variables, type, options, params);
        if (!eval.valid) {
            continue;
        }
        const double r = eval.residual;
        const double a = std::abs(r);
        const double weighted = (options.useHuberLoss && params.lm.useRobustLoss && a > params.lm.huberDelta)
            ? params.lm.huberDelta * (2.0 * a - params.lm.huberDelta)
            : r * r;
        cost += weighted;
        ++count;
    }
    return count > 0 ? cost / count : std::numeric_limits<double>::infinity();
}

bool solveWithManualLm(const std::vector<ShapePoint>& points,
                       const RefineMaps& maps,
                       PoseResidualType type,
                       const PoseRefineOptions& options,
                       const ShapeMatchParams& params,
                       double variables[3],
                       PoseRefineMetrics* metrics)
{
    double lambda = params.lm.initialLambda;
    double currentCost = residualCost(points, maps, type, options, params, variables);
    if (!std::isfinite(currentCost)) {
        return false;
    }

    int accepted = 0;
    for (int iter = 0; iter < params.lm.iterations; ++iter) {
        Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
        Eigen::Vector3d g = Eigen::Vector3d::Zero();
        int validCount = 0;
        for (const ShapePoint& point : points) {
            const ResidualEval eval = evaluateResidual(point, maps, variables, type, options, params);
            if (!eval.valid) {
                continue;
            }
            Eigen::Vector3d J(eval.jac[0], eval.jac[1], eval.jac[2]);
            double robust = 1.0;
            const double absR = std::abs(eval.residual);
            if (options.useHuberLoss && params.lm.useRobustLoss && absR > params.lm.huberDelta && absR > eps) {
                robust = params.lm.huberDelta / absR;
            }
            H.noalias() += robust * J * J.transpose();
            g.noalias() += robust * J * eval.residual;
            ++validCount;
        }
        if (validCount < std::max(1, params.lm.minLmPoints)) {
            return false;
        }

        Eigen::Matrix3d Hlm = H;
        for (int i = 0; i < 3; ++i) {
            Hlm(i, i) += lambda * std::max(1.0, std::abs(H(i, i)));
        }
        Eigen::Vector3d delta = Hlm.ldlt().solve(-g);
        if (!delta.allFinite()) {
            delta = Hlm.completeOrthogonalDecomposition().solve(-g);
        }
        if (!delta.allFinite()) {
            return false;
        }
        const double maxDx = params.lm.maxDx > 0.0 ? params.lm.maxDx : params.lm.maxTranslationStep;
        const double maxDy = params.lm.maxDy > 0.0 ? params.lm.maxDy : params.lm.maxTranslationStep;
        const double maxDt = Geometry::degToRad(params.lm.maxDthetaDeg > 0.0 ? params.lm.maxDthetaDeg : params.lm.maxAngleStepDeg);
        delta[0] = std::clamp(delta[0], -maxDx, maxDx);
        delta[1] = std::clamp(delta[1], -maxDy, maxDy);
        delta[2] = std::clamp(delta[2], -maxDt, maxDt);

        double trial[3] = {variables[0] + delta[0], variables[1] + delta[1], variables[2] + delta[2]};
        const double trialCost = residualCost(points, maps, type, options, params, trial);
        if (std::isfinite(trialCost) && trialCost <= currentCost) {
            variables[0] = trial[0];
            variables[1] = trial[1];
            variables[2] = trial[2];
            currentCost = trialCost;
            lambda = std::max(1.0e-12, lambda * 0.5);
            ++accepted;
        } else {
            lambda *= 10.0;
        }
    }
    if (metrics) {
        metrics->iterationCount = params.lm.iterations;
        metrics->converged = accepted > 0;
        metrics->solverType = "ManualLm";
        metrics->solverBriefReport = accepted > 0 ? "ManualLm accepted steps" : "ManualLm no accepted step";
    }
    return true;
}

Candidate& appendCandidateCopy(std::vector<Candidate>* output, const Candidate& input)
{
    output->emplace_back();
    Candidate& c = output->back();
    c.id = input.id;
    c.rectL2 = input.rectL2;
    c.centerL2 = input.centerL2;
    c.rect0 = input.rect0;
    c.center0 = input.center0;
    c.roi0 = input.roi0;
    c.area0 = input.area0;
    c.bboxArea0 = input.bboxArea0;
    c.aspectRatio = input.aspectRatio;
    c.fillRatio = input.fillRatio;
    c.coarseScore = input.coarseScore;
    c.responseScore = input.responseScore;
    c.refineScore = input.refineScore;
    c.finalScore = input.finalScore;
    c.rmsError = input.rmsError;
    c.inlierRatio = input.inlierRatio;
    c.orientationConsistency = input.orientationConsistency;
    c.polarityConsistency = input.polarityConsistency;
    c.initPose0 = input.initPose0;
    c.refinedPose0 = input.refinedPose0;
    c.rejectReason = input.rejectReason;
    c.rejected = input.rejected;
    return c;
}

void rejectCandidate(const Candidate& input,
                     const std::string& reason,
                     const PoseRefineOptions& options,
                     std::vector<Candidate>* rejected)
{
    if (!options.keepRejectedCandidates || !rejected) {
        return;
    }
    Candidate& c = appendCandidateCopy(rejected, input);
    c.refinedPose0.valid = false;
    c.refineScore = 0.0;
    c.finalScore = 0.0;
    c.rejected = true;
    c.rejectReason = QString::fromStdString(reason);
}

double refineScoreFromMetrics(const PoseRefineMetrics& metrics, const ShapeMatchParams& params, const PoseRefineOptions& options)
{
    if (!std::isfinite(metrics.finalRms) || metrics.finalRms < 0.0) {
        return 0.0;
    }
    const double rmsScore = std::exp(-metrics.finalRms / std::max(1.0e-6, params.lm.maxRmsError));
    double score = rmsScore * clamp01(metrics.finalInlierRatio);
    if (options.useOrientationWeight && metrics.orientationConsistency > 0.0) {
        score *= clamp01(metrics.orientationConsistency);
    }
    return clamp01(score);
}

bool validOptions(const PoseRefineOptions& options)
{
    return options.maxTemplatePoints >= 0
        && options.roiBorderMargin >= 0
        && options.maxPoseShiftFromInit >= 0.0
        && options.maxAngleShiftFromInitDeg >= 0.0
        && options.maxSolverTimeInSeconds >= 0.0;
}

} // namespace

void PoseRefineCandidateData::clear()
{
    candidateId = -1;
    roi0 = {};
    ok = false;
    message.clear();
    initPose0 = {};
    initPoseLocal = {};
    refinedPose0 = {};
    refinedPoseLocal = {};
    metrics = {};
    projectedTemplatePointsLocal.clear();
    projectedInliers.clear();
}

void PoseRefineDebugData::clear()
{
    inputCandidates.clear();
    refinedCandidates.clear();
    rejectedCandidates.clear();
    refineData.clear();
}

PoseRefiner::PoseRefiner()
    : params_(ShapeMatchParams::defaultParams())
{
}

PoseRefiner::PoseRefiner(const ShapeMatchParams& params)
    : params_(params)
{
    params_.normalize();
}

void PoseRefiner::setParams(const ShapeMatchParams& params)
{
    params_ = params;
    params_.normalize();
}

const ShapeMatchParams& PoseRefiner::params() const
{
    return params_;
}

PoseRefineResult PoseRefiner::refineFromResponseResult(
    const TemplateModel& templateModel,
    const ResponseSearchResult& responseResult,
    const std::vector<RoiEdgeData>& roiEdges,
    const PoseRefineOptions& options) const
{
    if (!responseResult.ok) {
        PoseRefineResult result;
        result.ok = false;
        result.message = "response result is not ok";
        result.validation.addError(QStringLiteral("response result is not ok"));
        return result;
    }
    return refine(templateModel, responseResult.candidatesWithInitPose, roiEdges, options);
}

PoseRefineResult PoseRefiner::refineFromRoiEdgeAndResponseResult(
    const TemplateModel& templateModel,
    const RoiEdgeExtractionResult& roiEdgeResult,
    const ResponseSearchResult& responseResult,
    const PoseRefineOptions& options) const
{
    if (!roiEdgeResult.ok) {
        PoseRefineResult result;
        result.ok = false;
        result.message = "roi edge extraction result is not ok";
        result.validation.addError(QStringLiteral("roi edge extraction result is not ok"));
        return result;
    }
    return refineFromResponseResult(templateModel, responseResult, roiEdgeResult.roiEdges, options);
}

PoseRefineResult PoseRefiner::refine(
    const TemplateModel& templateModel,
    const std::vector<Candidate>& candidatesWithInitPose,
    const std::vector<RoiEdgeData>& roiEdges,
    const PoseRefineOptions& options) const
{
    QElapsedTimer timer;
    timer.start();

    PoseRefineResult result;

    ShapeMatchParams params = params_;
    params.normalize();

    auto fail = [&](const std::string& message) {
        result.ok = false;
        result.message = message;
        result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
        return result;
    };

    if (!templateModel.isValid() || !templateModel.valid) {
        result.validation.addError(QStringLiteral("invalid template model"));
        return fail("invalid template model");
    }
    if (!params.lm.isValid()) {
        const QString message = QStringLiteral("invalid lm parameters: iterations=%1 lambda=%2 maxStep=%3 maxDx=%4 maxDy=%5 maxAngle=%6 maxDtheta=%7 huber=%8 minInlier=%9 maxRms=%10 minPoints=%11 maxTemplatePoints=%12")
            .arg(params.lm.iterations)
            .arg(params.lm.initialLambda)
            .arg(params.lm.maxTranslationStep)
            .arg(params.lm.maxDx)
            .arg(params.lm.maxDy)
            .arg(params.lm.maxAngleStepDeg)
            .arg(params.lm.maxDthetaDeg)
            .arg(params.lm.huberDelta)
            .arg(params.lm.minInlierRatio)
            .arg(params.lm.maxRmsError)
            .arg(params.lm.minLmPoints)
            .arg(params.lm.maxTemplatePointsForRefine);
        result.validation.addError(message);
        return fail(message.toStdString());
    }
    if (!validOptions(options)) {
        result.validation.addError(QStringLiteral("invalid pose refine options"));
        return fail("invalid pose refine options");
    }

    PoseRefineOptions effectiveOptions = options;
    if (effectiveOptions.inlierDistanceThreshold <= 0.0 || !std::isfinite(effectiveOptions.inlierDistanceThreshold)) {
        effectiveOptions.inlierDistanceThreshold = std::max(1.0, std::min(params.lm.maxRmsError, params.response.maxDistance));
    }
    effectiveOptions.useOrientationResidual = effectiveOptions.useOrientationResidual || params.lm.useOrientationResidual;
    if (effectiveOptions.useOrientationResidual) {
        result.validation.addWarning(QStringLiteral("orientation residual not implemented; using orientation weight only"));
    }
    if (effectiveOptions.usePolarityWeight) {
        result.validation.addWarning(QStringLiteral("nearest polarity map is unavailable; polarity weight ignored"));
    }

    if (candidatesWithInitPose.empty()) {
        result.ok = true;
        result.message = "no candidates";
        result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
        return result;
    }

    const std::vector<ShapePoint> templatePoints = prepareTemplatePoints(templateModel, effectiveOptions, params);
    if (static_cast<int>(templatePoints.size()) < std::max(1, params.lm.minLmPoints)) {
        result.validation.addError(QStringLiteral("not enough valid template points for pose refine"));
        return fail("not enough valid template points for pose refine");
    }

    std::unordered_map<int, const RoiEdgeData*> roiById;
    for (const RoiEdgeData& edge : roiEdges) {
        roiById[edge.candidateId] = &edge;
    }

    const size_t candidateCount = candidatesWithInitPose.size();
    for (size_t candidateIndex = 0; candidateIndex < candidateCount; ++candidateIndex) {
        const Candidate& candidate = candidatesWithInitPose[candidateIndex];
        PoseRefineCandidateData data;
        data.candidateId = candidate.id;
        data.initPose0 = candidate.initPose0;

        const auto roiIt = roiById.find(candidate.id);
        if (roiIt == roiById.end()) {
            data.message = "missing roi edge data";
            result.refineData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }
        const RoiEdgeData& roiEdge = *roiIt->second;
        data.roi0 = roiEdge.roi0;
        if (!roiEdge.ok) {
            data.message = roiEdge.message.empty() ? "invalid roi edge data" : roiEdge.message;
            result.refineData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }
        if (!candidate.initPose0.valid || !candidate.initPose0.isFinite()) {
            data.message = "init pose invalid";
            result.refineData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }
        if (roiEdge.roi0.empty() || roiEdge.roiSize.width <= 0 || roiEdge.roiSize.height <= 0) {
            data.message = "invalid roi edge data";
            result.refineData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }
        if (roiEdge.maps.distanceMap.empty() || roiEdge.maps.distanceMap.type() != CV_32F
            || roiEdge.maps.distanceMap.size() != roiEdge.roiSize) {
            data.message = "missing roi distance map";
            result.refineData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }

        data.initPoseLocal = candidate.initPose0;
        data.initPoseLocal.x = candidate.initPose0.x - roiEdge.roi0.x;
        data.initPoseLocal.y = candidate.initPose0.y - roiEdge.roi0.y;
        data.initPoseLocal.normalizeAngle();
        data.initPoseLocal.valid = true;
        if (data.initPoseLocal.x < -params.lm.maxTranslationStep
            || data.initPoseLocal.y < -params.lm.maxTranslationStep
            || data.initPoseLocal.x > roiEdge.roiSize.width + params.lm.maxTranslationStep
            || data.initPoseLocal.y > roiEdge.roiSize.height + params.lm.maxTranslationStep) {
            data.message = "init pose outside roi";
            result.refineData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }

        RefineMaps maps;
        maps.source = &roiEdge.maps;
        maps.distanceGradX = ensureDistanceGradX(roiEdge.maps);
        maps.distanceGradY = ensureDistanceGradY(roiEdge.maps);
        maps.nearestValid = hasNearestMaps(roiEdge.maps);

        PoseResidualType residualType = effectiveOptions.residualType;
        if ((residualType == PoseResidualType::PointToLine || residualType == PoseResidualType::Hybrid) && !maps.nearestValid) {
            result.validation.addWarning(QStringLiteral("missing nearest maps; fallback to distance field"));
            residualType = PoseResidualType::DistanceField;
        }

        Evaluation initialEval = evaluatePose(templatePoints, maps, data.initPoseLocal, effectiveOptions, params);
        data.metrics.initialCost = initialEval.metrics.finalCost;
        data.metrics.initialRms = initialEval.metrics.finalRms;
        data.metrics.initialInlierCount = initialEval.metrics.finalInlierCount;
        data.metrics.initialInlierRatio = initialEval.metrics.finalInlierRatio;
        data.metrics.usedTemplatePointCount = initialEval.metrics.usedTemplatePointCount;
        if (!initialEval.valid) {
            data.message = "not enough valid projected points";
            result.refineData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }

        double variables[3] = {
            data.initPoseLocal.x,
            data.initPoseLocal.y,
            Geometry::degToRad(data.initPoseLocal.angleDeg)
        };
        PoseRefineMetrics solverMetrics;
        bool solved = false;
        bool usedCeres = false;
        try {
            if (effectiveOptions.backend == PoseRefineBackend::Ceres || effectiveOptions.backend == PoseRefineBackend::Auto) {
                solved = solveWithCeres(templatePoints, maps, residualType, effectiveOptions, params, variables, &solverMetrics);
                usedCeres = true;
            }
        } catch (const std::exception& e) {
            result.validation.addWarning(QStringLiteral("ceres solve failed: %1").arg(QString::fromUtf8(e.what())));
            solved = false;
        } catch (...) {
            result.validation.addWarning(QStringLiteral("ceres solve failed"));
            solved = false;
        }
        if (!solved && effectiveOptions.backend == PoseRefineBackend::Ceres && !effectiveOptions.fallbackToManualLmOnCeresFailure) {
            data.message = "ceres solve failed";
            result.refineData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }
        if (!solved && (effectiveOptions.backend == PoseRefineBackend::ManualLm
            || effectiveOptions.backend == PoseRefineBackend::Auto
            || effectiveOptions.fallbackToManualLmOnCeresFailure)) {
            variables[0] = data.initPoseLocal.x;
            variables[1] = data.initPoseLocal.y;
            variables[2] = Geometry::degToRad(data.initPoseLocal.angleDeg);
            solved = solveWithManualLm(templatePoints, maps, residualType, effectiveOptions, params, variables, &solverMetrics);
            usedCeres = false;
        }
        if (!solved) {
            data.message = usedCeres ? "ceres solve failed" : "manual lm failed";
            result.refineData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }

        data.refinedPoseLocal.x = variables[0];
        data.refinedPoseLocal.y = variables[1];
        data.refinedPoseLocal.angleDeg = Geometry::normalizeAngleDeg(Geometry::radToDeg(variables[2]));
        data.refinedPoseLocal.valid = true;
        Evaluation finalEval = evaluatePose(templatePoints, maps, data.refinedPoseLocal, effectiveOptions, params);
        data.metrics = finalEval.metrics;
        data.metrics.initialCost = initialEval.metrics.finalCost;
        data.metrics.initialRms = initialEval.metrics.finalRms;
        data.metrics.initialInlierCount = initialEval.metrics.finalInlierCount;
        data.metrics.initialInlierRatio = initialEval.metrics.finalInlierRatio;
        data.metrics.iterationCount = solverMetrics.iterationCount;
        data.metrics.converged = solverMetrics.converged;
        data.metrics.solverType = solverMetrics.solverType;
        data.metrics.solverBriefReport = solverMetrics.solverBriefReport;
        data.projectedTemplatePointsLocal = std::move(finalEval.projected);
        data.projectedInliers = std::move(finalEval.inliers);

        if (!finalEval.valid) {
            data.message = "not enough valid projected points";
        } else {
            const double shift = std::hypot(data.refinedPoseLocal.x - data.initPoseLocal.x,
                                            data.refinedPoseLocal.y - data.initPoseLocal.y);
            const double angleShift = std::abs(Geometry::angleDiffDeg(data.refinedPoseLocal.angleDeg, data.initPoseLocal.angleDeg));
            if (effectiveOptions.maxPoseShiftFromInit > 0.0 && shift > effectiveOptions.maxPoseShiftFromInit) {
                data.message = "refined pose shifted too far from init";
            } else if (effectiveOptions.maxAngleShiftFromInitDeg > 0.0 && angleShift > effectiveOptions.maxAngleShiftFromInitDeg) {
                data.message = "refined angle shifted too far from init";
            } else if (data.metrics.finalRms > params.lm.maxRmsError) {
                data.message = "rms error too high";
            } else if (data.metrics.finalInlierRatio < params.lm.minInlierRatio) {
                data.message = "inlier ratio too low";
            } else if (!std::isfinite(data.metrics.finalRms)) {
                data.message = "metrics invalid";
            }
        }
        if (!data.message.empty()) {
            result.refineData.push_back(data);
            rejectCandidate(candidate, data.message, effectiveOptions, &result.rejectedCandidates);
            continue;
        }

        const double refineScore = refineScoreFromMetrics(data.metrics, params, effectiveOptions);
        data.refinedPoseLocal.score = refineScore;
        data.refinedPose0 = data.refinedPoseLocal;
        data.refinedPose0.x = roiEdge.roi0.x + data.refinedPoseLocal.x;
        data.refinedPose0.y = roiEdge.roi0.y + data.refinedPoseLocal.y;
        data.refinedPose0.valid = true;
        data.refinedPose0.score = refineScore;
        data.ok = true;
        data.message = "ok";

        Candidate& accepted = appendCandidateCopy(&result.refinedCandidates, candidate);
        accepted.refinedPose0 = data.refinedPose0;
        accepted.refineScore = refineScore;
        accepted.rmsError = data.metrics.finalRms;
        accepted.inlierRatio = data.metrics.finalInlierRatio;
        accepted.orientationConsistency = data.metrics.orientationConsistency;
        accepted.polarityConsistency = data.metrics.polarityConsistency;
        const double combined = std::max(0.0, accepted.coarseScore)
            * std::max(0.0, accepted.responseScore)
            * std::max(0.0, refineScore);
        accepted.finalScore = combined > 0.0 ? combined : refineScore;
        accepted.rejected = false;

        result.refineData.push_back(data);
    }

    result.ok = true;
    result.message = result.refinedCandidates.empty() ? "no candidates refined" : "ok";
    result.elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1.0e6;
    if (effectiveOptions.enableDebug || params.enableDebug) {
        result.debug.inputCandidates.reserve(candidatesWithInitPose.size());
        for (const Candidate& candidate : candidatesWithInitPose) {
            appendCandidateCopy(&result.debug.inputCandidates, candidate);
        }
        result.debug.refinedCandidates.reserve(result.refinedCandidates.size());
        for (const Candidate& candidate : result.refinedCandidates) {
            appendCandidateCopy(&result.debug.refinedCandidates, candidate);
        }
        result.debug.rejectedCandidates.reserve(result.rejectedCandidates.size());
        for (const Candidate& candidate : result.rejectedCandidates) {
            appendCandidateCopy(&result.debug.rejectedCandidates, candidate);
        }
        result.debug.refineData = result.refineData;
    }
    return result;
}

} // namespace VisionTools::Matching::ShapeMatch

#include "registration.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/gicp.h>
#include <pcl/registration/icp.h>
#include <stdexcept>
namespace lio_sc_pgo {
const char *registrationMethodName(RegistrationMethod method) noexcept {
  return method == RegistrationMethod::kGeneralizedIcp ? "gicp" : "point_to_point";
}
bool parseRegistrationMethod(const std::string &name, RegistrationMethod &method) noexcept {
  std::string normalized;
  normalized.reserve(name.size());
  for (const char character : name) {
    if (character != '-' && character != ' ') {
      normalized.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(character))));
    }
  }
  if (normalized == "gicp" || normalized == "generalizedicp" || normalized == "vgicp") {
    method = RegistrationMethod::kGeneralizedIcp;
    return true;
  }
  if (normalized == "icp" || normalized == "pointtopoint" || normalized == "point_to_point") {
    method = RegistrationMethod::kPointToPoint;
    return true;
  }
  return false;
}
std::vector<gtsam::Pose3> alignmentSeeds(const gtsam::Pose3 &predicted, double yaw) {
  return {predicted, gtsam::Pose3(gtsam::Rot3::Rz(yaw), gtsam::Point3::Zero()),
          gtsam::Pose3(gtsam::Rot3::Rz(-yaw), gtsam::Point3::Zero()), gtsam::Pose3()};
}

namespace {
template <typename Registration>
void configureRegistration(Registration &registration, const IcpRegistrationConfig &config) {
  registration.setMaxCorrespondenceDistance(config.max_correspondence_distance);
  registration.setMaximumIterations(config.max_iterations);
  registration.setTransformationEpsilon(config.transformation_epsilon);
  registration.setEuclideanFitnessEpsilon(config.euclidean_fitness_epsilon);
  registration.setRANSACIterations(0);
}

template <>
void configureRegistration<pcl::GeneralizedIterativeClosestPoint<SCPointType, SCPointType>>(
    pcl::GeneralizedIterativeClosestPoint<SCPointType, SCPointType> &registration,
    const IcpRegistrationConfig &config) {
  configureRegistration<pcl::IterativeClosestPoint<SCPointType, SCPointType>>(registration, config);
  registration.setCorrespondenceRandomness(config.gicp_correspondence_randomness);
  registration.setMaximumOptimizerIterations(config.gicp_max_inner_iterations);
}

IcpAlignment evaluateAlignment(const PointCloudPtr &source, const PointCloudPtr &target,
                               pcl::KdTreeFLANN<SCPointType> &target_tree,
                               const pcl::PointCloud<SCPointType> &aligned,
                               const Eigen::Matrix4f &transform, const IcpRegistrationConfig &config,
                               double fitness_threshold, double minimum_inlier_ratio, RegistrationMethod method) {
  IcpAlignment candidate;
  candidate.method = method;
  const std::string method_name = registrationMethodName(method);
  if (!transform.allFinite()) {
    candidate.decision = method_name + "-non-finite";
    return candidate;
  }
  const Eigen::Matrix3d rotation = transform.block<3, 3>(0, 0).cast<double>();
  const double determinant = rotation.determinant();
  if (!std::isfinite(determinant) || std::abs(determinant - 1.0) > 1e-2 ||
      (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm() > 1e-2) {
    candidate.decision = method_name + "-invalid-rigid-transform";
    return candidate;
  }
  const double max_squared = config.max_correspondence_distance * config.max_correspondence_distance;
  std::size_t inliers = 0;
  double error_sum = 0.0;
  Eigen::Matrix<double, 6, 6> information = Eigen::Matrix<double, 6, 6>::Zero();
  std::vector<int> indices(1);
  std::vector<float> distances(1);
  for (std::size_t index = 0; index < aligned.points.size(); ++index) {
    if (target_tree.nearestKSearch(aligned.points[index], 1, indices, distances) < 1) { continue; }
    const double distance = distances[0];
    if (distance > max_squared) { continue; }
    ++inliers;
    error_sum += distance;
    const auto &point = source->points[index];
    Eigen::Matrix3d skew = Eigen::Matrix3d::Zero();
    skew(0, 1) = -point.z;
    skew(0, 2) = point.y;
    skew(1, 0) = point.z;
    skew(1, 2) = -point.x;
    skew(2, 0) = -point.y;
    skew(2, 1) = point.x;
    Eigen::Matrix<double, 3, 6> jacobian;
    jacobian.block<3, 3>(0, 0) = -rotation * skew;
    jacobian.block<3, 3>(0, 3) = rotation;
    information.noalias() += jacobian.transpose() * jacobian;
  }
  const double inlier_ratio = aligned.empty() ? 0.0 : static_cast<double>(inliers) / aligned.points.size();
  const double fitness = inliers > 0 ? error_sum / inliers : std::numeric_limits<double>::infinity();
  candidate.fitness = fitness;
  candidate.inlier_ratio = inlier_ratio;
  const bool fitness_rejected = !std::isfinite(fitness) || fitness > fitness_threshold;
  if (fitness_rejected || inlier_ratio < minimum_inlier_ratio) {
    candidate.decision = method_name + (fitness_rejected ? "-fitness-rejected" : "-inlier-rejected");
    return candidate;
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(information);
  if (solver.info() != Eigen::Success) {
    candidate.decision = method_name + "-information-failed";
    return candidate;
  }
  const Eigen::Matrix<double, 6, 1> eigenvalues = solver.eigenvalues().cwiseMax(0.0);
  const double largest = eigenvalues.maxCoeff();
  if (!std::isfinite(largest) || largest <= 1e-9) {
    candidate.decision = method_name + "-information-degenerate";
    return candidate;
  }
  const Eigen::Matrix<double, 6, 1> variances =
      eigenvalues.cwiseMax(std::max(1e-9, largest * 1e-6)).cwiseInverse() * (std::max(fitness, 0.0) / 3.0);
  const Eigen::Matrix<double, 6, 6> covariance =
      solver.eigenvectors() * variances.asDiagonal() * solver.eigenvectors().transpose();
  if (!covariance.allFinite()) {
    candidate.decision = method_name + "-covariance-non-finite";
    return candidate;
  }
  const Eigen::Matrix4d matrix = transform.cast<double>();
  candidate.relative_pose =
      gtsam::Pose3(gtsam::Rot3(matrix.block<3, 3>(0, 0)), gtsam::Point3(matrix(0, 3), matrix(1, 3), matrix(2, 3)));
  candidate.covariance = covariance;
  candidate.decision = method_name + "-accepted";
  candidate.accepted = true;
  return candidate;
}

template <typename Registration>
IcpAlignment runMethod(const PointCloudPtr &source, const PointCloudPtr &target,
                       pcl::KdTreeFLANN<SCPointType> &target_tree,
                       const std::vector<gtsam::Pose3> &seeds, const IcpRegistrationConfig &config,
                       double fitness_threshold, double minimum_inlier_ratio, RegistrationMethod method) {
  IcpAlignment best;
  best.method = method;
  const std::string method_name = registrationMethodName(method);
  double rejected_fitness = std::numeric_limits<double>::infinity();
  double rejected_inlier_ratio = 0.0;
  std::string rejected_decision = method_name + "-not-converged";
  try {
    for (const auto &seed : seeds) {
      Registration registration;
      configureRegistration(registration, config);
      registration.setInputSource(source);
      registration.setInputTarget(target);
      PointCloud aligned;
      registration.align(aligned, seed.matrix().cast<float>());
      if (!registration.hasConverged()) {
        rejected_decision = method_name + "-not-converged";
        continue;
      }
      IcpAlignment candidate =
          evaluateAlignment(source, target, target_tree, aligned, registration.getFinalTransformation(), config,
                            fitness_threshold, minimum_inlier_ratio, method);
      if (!candidate.accepted) {
        if (candidate.fitness < rejected_fitness) {
          rejected_fitness = candidate.fitness;
          rejected_inlier_ratio = candidate.inlier_ratio;
          rejected_decision = candidate.decision;
        }
        continue;
      }
      if (!best.accepted || candidate.fitness < best.fitness) { best = candidate; }
    }
  } catch (const std::exception &error) {
    rejected_decision = method_name + "-exception";
  }
  if (!best.accepted) {
    best.decision = rejected_decision;
    best.fitness = rejected_fitness;
    best.inlier_ratio = rejected_inlier_ratio;
  }
  return best;
}
} // namespace

IcpAlignment alignCloudPair(const PointCloudPtr &source, const PointCloudPtr &target,
                            const std::vector<gtsam::Pose3> &seeds, const IcpRegistrationConfig &config,
                            double fitness_threshold, double minimum_inlier_ratio) {
  IcpAlignment best;
  best.method = config.method;
  if (!source || !target || source->empty() || target->empty()) {
    best.decision = "empty-cloud";
    return best;
  }
  std::vector<gtsam::Pose3> unique_seeds;
  for (const auto &seed : seeds) {
    const bool duplicate = std::any_of(unique_seeds.begin(), unique_seeds.end(), [&](const auto &current) {
      const PoseDelta delta = poseDelta(current, seed);
      return delta.translation < 1e-3 && delta.rotation < 1e-3;
    });
    if (!duplicate) unique_seeds.push_back(seed);
  }
  pcl::KdTreeFLANN<SCPointType> target_tree;
  target_tree.setInputCloud(target);
  if (config.method == RegistrationMethod::kGeneralizedIcp && source->size() >= 16 && target->size() >= 16) {
    best = runMethod<pcl::GeneralizedIterativeClosestPoint<SCPointType, SCPointType>>(
        source, target, target_tree, unique_seeds, config, fitness_threshold, minimum_inlier_ratio,
        RegistrationMethod::kGeneralizedIcp);
    if (best.accepted || !config.point_to_point_fallback) { return best; }
  }
  IcpAlignment fallback = runMethod<pcl::IterativeClosestPoint<SCPointType, SCPointType>>(
      source, target, target_tree, unique_seeds, config, fitness_threshold, minimum_inlier_ratio,
      RegistrationMethod::kPointToPoint);
  if (fallback.accepted || !best.accepted) { return fallback; }
  return best;
}
} // namespace lio_sc_pgo

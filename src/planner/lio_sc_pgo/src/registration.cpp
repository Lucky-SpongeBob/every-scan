#include "registration.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/icp.h>
namespace lio_sc_pgo {
std::vector<gtsam::Pose3> alignmentSeeds(const gtsam::Pose3 &predicted, double yaw) {
  return {predicted, gtsam::Pose3(gtsam::Rot3::Rz(yaw), gtsam::Point3::Zero()),
          gtsam::Pose3(gtsam::Rot3::Rz(-yaw), gtsam::Point3::Zero()), gtsam::Pose3()};
}
IcpAlignment alignCloudPair(const PointCloudPtr &source, const PointCloudPtr &target,
                            const std::vector<gtsam::Pose3> &seeds, const IcpRegistrationConfig &config,
                            double fitness_threshold, double minimum_inlier_ratio) {
  IcpAlignment best;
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
  double rejected_fitness = std::numeric_limits<double>::infinity();
  double rejected_inlier_ratio = 0.0;
  std::string rejected_decision{"not-converged"};
  for (const auto &seed : unique_seeds) {
    pcl::IterativeClosestPoint<SCPointType, SCPointType> icp;
    icp.setMaxCorrespondenceDistance(config.max_correspondence_distance);
    icp.setMaximumIterations(config.max_iterations);
    icp.setTransformationEpsilon(config.transformation_epsilon);
    icp.setEuclideanFitnessEpsilon(config.euclidean_fitness_epsilon);
    icp.setRANSACIterations(0);
    icp.setInputSource(source);
    icp.setInputTarget(target);
    PointCloud aligned;
    icp.align(aligned, seed.matrix().cast<float>());
    if (!icp.hasConverged()) {
      rejected_decision = "icp-not-converged";
      continue;
    }
    const Eigen::Matrix4f transform = icp.getFinalTransformation();
    if (!transform.allFinite()) {
      rejected_decision = "icp-non-finite";
      continue;
    }
    const double max_squared = config.max_correspondence_distance * config.max_correspondence_distance;
    std::size_t inliers = 0;
    double error_sum = 0.0;
    Eigen::Matrix<double, 6, 6> information = Eigen::Matrix<double, 6, 6>::Zero();
    const Eigen::Matrix3d rotation = transform.block<3, 3>(0, 0).cast<double>();
    std::vector<int> indices(1);
    std::vector<float> distances(1);
    for (std::size_t index = 0; index < aligned.points.size(); ++index) {
      if (target_tree.nearestKSearch(aligned.points[index], 1, indices, distances) < 1) { continue; }
      const double distance = distances[0];
      if (distance > max_squared) continue;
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
    const double inlier_ratio = static_cast<double>(inliers) / aligned.points.size();
    const double fitness = inliers > 0 ? error_sum / inliers : std::numeric_limits<double>::infinity();
    const bool fitness_rejected = !std::isfinite(fitness) || fitness > fitness_threshold;
    if (fitness_rejected || inlier_ratio < minimum_inlier_ratio) {
      if (fitness < rejected_fitness) {
        rejected_fitness = fitness;
        rejected_inlier_ratio = inlier_ratio;
      }
      rejected_decision = fitness_rejected ? "icp-fitness-rejected" : "icp-inlier-rejected";
      continue;
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> solver(information);
    if (solver.info() != Eigen::Success) {
      rejected_decision = "icp-information-failed";
      continue;
    }
    const Eigen::Matrix<double, 6, 1> eigenvalues = solver.eigenvalues().cwiseMax(0.0);
    const double largest = eigenvalues.maxCoeff();
    if (!std::isfinite(largest) || largest <= 1e-9) {
      rejected_decision = "icp-information-degenerate";
      continue;
    }
    const Eigen::Matrix<double, 6, 1> variances =
        eigenvalues.cwiseMax(std::max(1e-9, largest * 1e-6)).cwiseInverse() * (std::max(fitness, 0.0) / 3.0);
    const Eigen::Matrix<double, 6, 6> covariance =
        solver.eigenvectors() * variances.asDiagonal() * solver.eigenvectors().transpose();
    if (!covariance.allFinite()) {
      rejected_decision = "icp-covariance-non-finite";
      continue;
    }
    if (!best.accepted || fitness < best.fitness) {
      const Eigen::Matrix4d matrix = transform.cast<double>();
      best = IcpAlignment{
          true,
          gtsam::Pose3(gtsam::Rot3(matrix.block<3, 3>(0, 0)), gtsam::Point3(matrix(0, 3), matrix(1, 3), matrix(2, 3))),
          fitness,
          inlier_ratio,
          covariance,
          "accepted"};
    }
  }
  if (!best.accepted) {
    best.decision = rejected_decision;
    best.fitness = rejected_fitness;
    best.inlier_ratio = rejected_inlier_ratio;
  }
  return best;
}
} // namespace lio_sc_pgo

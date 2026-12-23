#pragma once
#include "lio_sc_pgo/scancontext/Scancontext.h"
#include "pose_geometry.hpp"
#include <Eigen/Core>
#include <limits>
#include <string>
#include <vector>
namespace lio_sc_pgo {
using PointCloud = pcl::PointCloud<SCPointType>;
using PointCloudPtr = PointCloud::Ptr;
struct IcpRegistrationConfig {
  double max_correspondence_distance{1.0};
  int max_iterations{100};
  double transformation_epsilon{1e-6};
  double euclidean_fitness_epsilon{1e-6};
};
struct IcpAlignment {
  bool accepted{false};
  gtsam::Pose3 relative_pose;
  double fitness{std::numeric_limits<double>::infinity()};
  double inlier_ratio{0.0};
  Eigen::Matrix<double, 6, 6> covariance{Eigen::Matrix<double, 6, 6>::Identity()};
  std::string decision{"not-run"};
};
std::vector<gtsam::Pose3> alignmentSeeds(const gtsam::Pose3 &predicted, double yaw);
IcpAlignment alignCloudPair(const PointCloudPtr &source, const PointCloudPtr &target,
                            const std::vector<gtsam::Pose3> &seeds, const IcpRegistrationConfig &config,
                            double fitness_threshold, double minimum_inlier_ratio);
} // namespace lio_sc_pgo

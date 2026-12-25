#include "registration.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {
void require(bool condition, const char *message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

lio_sc_pgo::PointCloudPtr makeAsymmetricScene() {
  auto cloud = boost::make_shared<lio_sc_pgo::PointCloud>();
  lio_sc_pgo::SCPointType point;
  for (int x = 0; x <= 18; ++x) {
    for (int y = 0; y <= 12; ++y) {
      point.x = 0.10F * static_cast<float>(x);
      point.y = 0.10F * static_cast<float>(y);
      point.z = 0.0F;
      cloud->push_back(point);
    }
  }
  for (int x = 0; x <= 18; ++x) {
    for (int z = 1; z <= 14; ++z) {
      point.x = 0.10F * static_cast<float>(x);
      point.y = 0.0F;
      point.z = 0.10F * static_cast<float>(z);
      cloud->push_back(point);
    }
  }
  for (int y = 0; y <= 12; ++y) {
    for (int z = 1; z <= 14; ++z) {
      point.x = 0.0F;
      point.y = 0.10F * static_cast<float>(y);
      point.z = 0.10F * static_cast<float>(z);
      cloud->push_back(point);
    }
  }
  cloud->width = cloud->size();
  cloud->height = 1;
  cloud->is_dense = true;
  return cloud;
}

lio_sc_pgo::PointCloudPtr transformedCloud(const lio_sc_pgo::PointCloudPtr &cloud, const gtsam::Pose3 &pose) {
  auto output = boost::make_shared<lio_sc_pgo::PointCloud>();
  const Eigen::Matrix4f transform = pose.matrix().cast<float>();
  for (const auto &point : cloud->points) {
    const Eigen::Vector4f homogeneous(point.x, point.y, point.z, 1.0F);
    const Eigen::Vector4f transformed = transform * homogeneous;
    lio_sc_pgo::SCPointType result = point;
    result.x = transformed.x();
    result.y = transformed.y();
    result.z = transformed.z();
    output->push_back(result);
  }
  output->width = output->size();
  output->height = 1;
  output->is_dense = true;
  return output;
}
} // namespace

int main() {
  using namespace lio_sc_pgo;
  RegistrationMethod parsed{RegistrationMethod::kPointToPoint};
  require(parseRegistrationMethod("GICP", parsed) && parsed == RegistrationMethod::kGeneralizedIcp,
          "GICP must be selectable");
  require(parseRegistrationMethod("point-to-point", parsed) && parsed == RegistrationMethod::kPointToPoint,
          "point-to-point registration must be selectable");
  require(!parseRegistrationMethod("unknown", parsed), "unknown registration method must be rejected");

  const PointCloudPtr source = makeAsymmetricScene();
  const gtsam::Pose3 expected(gtsam::Rot3::Rz(0.12), gtsam::Point3(0.15, -0.08, 0.03));
  const PointCloudPtr target = transformedCloud(source, expected);
  const gtsam::Pose3 predicted(gtsam::Rot3::Rz(0.08), gtsam::Point3(0.10, -0.05, 0.0));
  IcpRegistrationConfig config;
  config.method = RegistrationMethod::kGeneralizedIcp;
  config.point_to_point_fallback = true;
  config.max_correspondence_distance = 0.60;
  config.max_iterations = 80;
  config.gicp_correspondence_randomness = 12;
  config.gicp_max_inner_iterations = 20;
  const IcpAlignment alignment = alignCloudPair(source, target, {predicted}, config, 0.01, 0.70);
  require(alignment.accepted, "GICP must accept a valid transformed scene");
  const PoseDelta error = poseDelta(expected, alignment.relative_pose);
  require(error.translation < 0.08 && error.rotation < 0.08,
          "GICP result must stay close to the known transform");
  require(alignment.method == RegistrationMethod::kGeneralizedIcp,
          "valid scene should be solved by GICP without fallback");

  config.method = RegistrationMethod::kPointToPoint;
  config.point_to_point_fallback = false;
  const IcpAlignment icp = alignCloudPair(source, target, {predicted}, config, 0.01, 0.70);
  require(icp.accepted && icp.method == RegistrationMethod::kPointToPoint,
          "explicit point-to-point mode must remain available");
  return 0;
}

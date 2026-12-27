#pragma once
#include "builtin_interfaces/msg/time.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2/LinearMath/Vector3.h"
#include <array>
#include <cstdint>
#include <deque>
#include <optional>
namespace lio_bridge {
double stampSeconds(const builtin_interfaces::msg::Time &stamp);
struct VelocityEstimatorConfig {
  double window_sec{1.0};
  double max_speed{2.0};
  double max_gap_sec{0.25};
  double deadband{0.12};
};
class VelocityEstimator {
public:
  VelocityEstimator() = default;
  explicit VelocityEstimator(VelocityEstimatorConfig config);
  const VelocityEstimatorConfig &config() const { return config_; }
  void update(double stamp_sec, double x, double y, double z);
  void reset();
  double windowSpan() const;
  double speedNorm() const;
  const std::array<double, 3> &velocity() const;
  const std::array<double, 3> &rawVelocity() const;

private:
  struct Sample {
    double stamp;
    double x;
    double y;
    double z;
  };
  VelocityEstimatorConfig config_;
  std::deque<Sample> samples_;
  std::array<double, 3> raw_velocity_{0.0, 0.0, 0.0};
  std::array<double, 3> velocity_{0.0, 0.0, 0.0};
};
struct VelocityDriftConfig {
  double leak_time_constant_sec{6.0};
  double confirm_distance_m{0.35};
  double max_update_gap_sec{0.5};
};
class VelocityDriftGuard {
public:
  VelocityDriftGuard() = default;
  explicit VelocityDriftGuard(VelocityDriftConfig config);
  const VelocityDriftConfig &config() const { return config_; }
  void reset();
  bool update(double stamp_sec, const std::array<double, 3> &lio_velocity,
              const std::array<double, 3> &reference_velocity);
  double disagreement() const;

private:
  VelocityDriftConfig config_;
  std::optional<double> last_stamp_sec_;
  std::array<double, 2> disagreement_m_{0.0, 0.0};
};
std::array<double, 3> rotateVector(const tf2::Quaternion &rotation, const std::array<double, 3> &vector);
struct CloudTransform {
  tf2::Quaternion rotation;
  tf2::Vector3 translation;
};
bool mergeClouds(const sensor_msgs::msg::PointCloud2 &primary, const sensor_msgs::msg::PointCloud2 &secondary,
                 const CloudTransform &secondary_transform, sensor_msgs::msg::PointCloud2 &output,
                 std::uint64_t &secondary_point_count);
struct CloudFilterConfig {
  double min_range_m{0.20};
  double max_range_m{20.0};
  double min_z_m{-0.45};
  double max_z_m{1.0};
};
sensor_msgs::msg::PointCloud2 filterCloud(
    const sensor_msgs::msg::PointCloud2 &input,
    const CloudFilterConfig &config);
sensor_msgs::msg::PointCloud2 filterCloudByZ(const sensor_msgs::msg::PointCloud2 &input, double min_z, double max_z);
} // namespace lio_bridge

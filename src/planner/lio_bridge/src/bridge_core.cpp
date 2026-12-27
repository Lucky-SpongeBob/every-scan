#include "bridge_core.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <string>
#include <utility>
#include <vector>
namespace lio_bridge {
namespace {
bool hasField(const sensor_msgs::msg::PointCloud2 &message, const std::string &name) {
  return std::any_of(message.fields.begin(), message.fields.end(),
                     [&name](const sensor_msgs::msg::PointField &field) { return field.name == name; });
}
bool hasXyz(const sensor_msgs::msg::PointCloud2 &message) {
  return hasField(message, "x") && hasField(message, "y") && hasField(message, "z");
}
template <typename Visit> void forEachXyzIntensity(const sensor_msgs::msg::PointCloud2 &cloud, Visit visit) {
  sensor_msgs::PointCloud2ConstIterator<float> x(cloud, "x");
  sensor_msgs::PointCloud2ConstIterator<float> y(cloud, "y");
  sensor_msgs::PointCloud2ConstIterator<float> z(cloud, "z");
  if (hasField(cloud, "intensity")) {
    sensor_msgs::PointCloud2ConstIterator<float> intensity(cloud, "intensity");
    for (; x != x.end(); ++x, ++y, ++z, ++intensity)
      visit(*x, *y, *z, *intensity);
  } else {
    for (; x != x.end(); ++x, ++y, ++z)
      visit(*x, *y, *z, 0.0f);
  }
}
void writeXyzIntensityCloud(const std_msgs::msg::Header &header, const std::vector<std::array<float, 4>> &points,
                            sensor_msgs::msg::PointCloud2 &output) {
  output.header = header;
  sensor_msgs::PointCloud2Modifier modifier(output);
  modifier.setPointCloud2Fields(4, "x", 1, sensor_msgs::msg::PointField::FLOAT32, "y", 1,
                                sensor_msgs::msg::PointField::FLOAT32, "z", 1, sensor_msgs::msg::PointField::FLOAT32,
                                "intensity", 1, sensor_msgs::msg::PointField::FLOAT32);
  modifier.resize(points.size());
  sensor_msgs::PointCloud2Iterator<float> ox(output, "x");
  sensor_msgs::PointCloud2Iterator<float> oy(output, "y");
  sensor_msgs::PointCloud2Iterator<float> oz(output, "z");
  sensor_msgs::PointCloud2Iterator<float> oi(output, "intensity");
  for (const auto &point : points) {
    *ox = point[0];
    *oy = point[1];
    *oz = point[2];
    *oi = point[3];
    ++ox;
    ++oy;
    ++oz;
    ++oi;
  }
}
} // namespace
double stampSeconds(const builtin_interfaces::msg::Time &stamp) {
  return static_cast<double>(stamp.sec) + static_cast<double>(stamp.nanosec) * 1e-9;
}
VelocityEstimator::VelocityEstimator(VelocityEstimatorConfig config) : config_(std::move(config)) {}
void VelocityEstimator::update(double stamp_sec, double x, double y, double z) {
  if (!samples_.empty()) {
    const double dt = stamp_sec - samples_.back().stamp;
    const double dx = x - samples_.back().x;
    const double dy = y - samples_.back().y;
    const double dz = z - samples_.back().z;
    const double displacement = std::sqrt(dx * dx + dy * dy + dz * dz);
    // A gap or impossible per-sample speed usually means a LIO reset.
    if (dt <= 0.0 || dt > config_.max_gap_sec || displacement / dt > config_.max_speed) { reset(); }
  }
  samples_.push_back({stamp_sec, x, y, z});
  while (samples_.size() > 2 && samples_[1].stamp <= stamp_sec - config_.window_sec) {
    samples_.pop_front();
  }
  const double span = windowSpan();
  if (span < 0.02) {
    raw_velocity_ = {0.0, 0.0, 0.0};
    velocity_ = {0.0, 0.0, 0.0};
    return;
  }
  velocity_[0] = (samples_.back().x - samples_.front().x) / span;
  velocity_[1] = (samples_.back().y - samples_.front().y) / span;
  velocity_[2] = (samples_.back().z - samples_.front().z) / span;
  raw_velocity_ = velocity_;
  const double speed = speedNorm();
  if (speed < config_.deadband) {
    velocity_ = {0.0, 0.0, 0.0};
  } else if (speed > config_.max_speed) {
    const double scale = config_.max_speed / speed;
    std::transform(velocity_.begin(), velocity_.end(), velocity_.begin(),
                   [scale](double value) { return value * scale; });
  }
}
void VelocityEstimator::reset() {
  samples_.clear();
  raw_velocity_ = {0.0, 0.0, 0.0};
  velocity_ = {0.0, 0.0, 0.0};
}
double VelocityEstimator::windowSpan() const {
  return samples_.size() < 2 ? 0.0 : samples_.back().stamp - samples_.front().stamp;
}
double VelocityEstimator::speedNorm() const {
  return std::sqrt(velocity_[0] * velocity_[0] + velocity_[1] * velocity_[1] + velocity_[2] * velocity_[2]);
}
const std::array<double, 3> &VelocityEstimator::velocity() const { return velocity_; }
const std::array<double, 3> &VelocityEstimator::rawVelocity() const { return raw_velocity_; }
VelocityDriftGuard::VelocityDriftGuard(VelocityDriftConfig config) : config_(std::move(config)) {}
void VelocityDriftGuard::reset() {
  last_stamp_sec_.reset();
  disagreement_m_ = {0.0, 0.0};
}
bool VelocityDriftGuard::update(double stamp_sec, const std::array<double, 3> &lio_velocity,
                                const std::array<double, 3> &reference_velocity) {
  const std::array<double, 2> residual{lio_velocity[0] - reference_velocity[0],
                                       lio_velocity[1] - reference_velocity[1]};
  if (!last_stamp_sec_) {
    last_stamp_sec_ = stamp_sec;
    disagreement_m_ = {0.0, 0.0};
    return false;
  }
  const double dt = stamp_sec - *last_stamp_sec_;
  last_stamp_sec_ = stamp_sec;
  if (!std::isfinite(dt) || dt <= 0.0 || dt > config_.max_update_gap_sec) {
    disagreement_m_ = {0.0, 0.0};
    return false;
  }
  const double decay = std::exp(-dt / config_.leak_time_constant_sec);
  disagreement_m_[0] = disagreement_m_[0] * decay + residual[0] * dt;
  disagreement_m_[1] = disagreement_m_[1] * decay + residual[1] * dt;
  return disagreement() >= config_.confirm_distance_m;
}
double VelocityDriftGuard::disagreement() const { return std::hypot(disagreement_m_[0], disagreement_m_[1]); }
std::array<double, 3> rotateVector(const tf2::Quaternion &rotation, const std::array<double, 3> &vector) {
  const tf2::Vector3 rotated = tf2::quatRotate(rotation, tf2::Vector3(vector[0], vector[1], vector[2]));
  return {rotated.x(), rotated.y(), rotated.z()};
}
bool mergeClouds(const sensor_msgs::msg::PointCloud2 &primary, const sensor_msgs::msg::PointCloud2 &secondary,
                 const CloudTransform &secondary_transform, sensor_msgs::msg::PointCloud2 &output,
                 std::uint64_t &secondary_point_count) {
  if (!hasXyz(primary) || !hasXyz(secondary)) { return false; }
  std::vector<std::array<float, 4>> points;
  points.reserve(static_cast<std::size_t>(primary.width) * primary.height +
                 static_cast<std::size_t>(secondary.width) * secondary.height);
  try {
    const auto append_cloud = [&](const sensor_msgs::msg::PointCloud2 &cloud, bool transform) {
      forEachXyzIntensity(cloud, [&](float x, float y, float z, float intensity) {
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) { return; }
        if (transform) {
          const tf2::Vector3 point =
              tf2::quatRotate(secondary_transform.rotation, tf2::Vector3(x, y, z)) + secondary_transform.translation;
          points.push_back(
              {static_cast<float>(point.x()), static_cast<float>(point.y()), static_cast<float>(point.z()), intensity});
        } else {
          points.push_back({x, y, z, intensity});
        }
      });
    };
    append_cloud(primary, false);
    const std::size_t primary_size = points.size();
    append_cloud(secondary, true);
    secondary_point_count = points.size() - primary_size;
  } catch (const std::exception &) {
    secondary_point_count = 0;
    return false;
  }
  writeXyzIntensityCloud(primary.header, points, output);
  return true;
}
sensor_msgs::msg::PointCloud2 filterCloud(
    const sensor_msgs::msg::PointCloud2 &input,
    const CloudFilterConfig &config) {
  if (!hasXyz(input)) { return input; }
  std::vector<std::array<float, 4>> points;
  points.reserve(static_cast<std::size_t>(input.width) * input.height);
  const double min_range_squared =
      config.min_range_m * config.min_range_m;
  const double max_range_squared =
      config.max_range_m * config.max_range_m;
  try {
    forEachXyzIntensity(input, [&](float x, float y, float z, float intensity) {
      const double range_squared =
          static_cast<double>(x) * x + static_cast<double>(y) * y;
      if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z) &&
          range_squared >= min_range_squared &&
          range_squared <= max_range_squared &&
          z >= config.min_z_m && z <= config.max_z_m) {
        points.push_back({x, y, z, intensity});
      }
    });
  } catch (const std::exception &) { return input; }
  sensor_msgs::msg::PointCloud2 output;
  writeXyzIntensityCloud(input.header, points, output);
  return output;
}

sensor_msgs::msg::PointCloud2 filterCloudByZ(
    const sensor_msgs::msg::PointCloud2 &input,
    double min_z,
    double max_z) {
  CloudFilterConfig config;
  config.min_range_m = 0.0;
  config.max_range_m = std::numeric_limits<double>::infinity();
  config.min_z_m = min_z;
  config.max_z_m = max_z;
  return filterCloud(input, config);
}
} // namespace lio_bridge

#include "scan_filter.hpp"

#include <cmath>
#include <vector>

namespace lio_sc_pgo {
namespace {
constexpr double kPi = 3.14159265358979323846;
}  // namespace

MappingScanFilterResult filterMappingScan(
    const PointCloud &cloud,
    const MappingScanFilterConfig &config) {
  MappingScanFilterResult result;
  result.cloud = boost::make_shared<PointCloud>();
  result.input_points = cloud.points.size();
  if (config.min_range_m <= 0.0 ||
      config.max_range_m <= config.min_range_m ||
      config.max_z_m <= config.min_z_m ||
      config.azimuth_bins < 8 ||
      config.min_occupied_azimuth_bins < 1) {
    result.reason = "invalid-filter-config";
    return result;
  }

  const double min_range_squared =
      config.min_range_m * config.min_range_m;
  const double max_range_squared =
      config.max_range_m * config.max_range_m;
  std::vector<bool> occupied_bins(
      static_cast<std::size_t>(config.azimuth_bins), false);
  result.cloud->points.reserve(cloud.points.size());
  for (const auto &point : cloud.points) {
    if (!std::isfinite(point.x) ||
        !std::isfinite(point.y) ||
        !std::isfinite(point.z)) {
      continue;
    }
    const double range_squared =
        static_cast<double>(point.x) * point.x +
        static_cast<double>(point.y) * point.y;
    if (range_squared < min_range_squared ||
        range_squared > max_range_squared ||
        point.z < config.min_z_m ||
        point.z > config.max_z_m) {
      continue;
    }
    result.cloud->points.push_back(point);
    const double angle = std::atan2(
        static_cast<double>(point.y),
        static_cast<double>(point.x));
    int bin = static_cast<int>(
        std::floor(
            (angle + kPi) / (2.0 * kPi) *
            static_cast<double>(config.azimuth_bins)));
    if (bin >= config.azimuth_bins) {
      bin = config.azimuth_bins - 1;
    }
    if (bin >= 0) {
      occupied_bins[static_cast<std::size_t>(bin)] = true;
    }
    if (static_cast<double>(point.z) +
            config.scan_context_lidar_height >=
        config.min_elevated_height_m) {
      ++result.elevated_points;
    }
  }
  result.cloud->width =
      static_cast<std::uint32_t>(result.cloud->points.size());
  result.cloud->height = 1;
  result.cloud->is_dense = true;
  for (const bool occupied : occupied_bins) {
    if (occupied) {
      ++result.occupied_azimuth_bins;
    }
  }

  if (result.cloud->points.size() < config.min_points) {
    result.reason = "too-few-points";
    return result;
  }
  if (result.occupied_azimuth_bins <
      config.min_occupied_azimuth_bins) {
    result.reason = "insufficient-angular-support";
    return result;
  }
  if (result.elevated_points < config.min_elevated_points) {
    result.reason = "insufficient-structural-points";
    return result;
  }
  result.accepted = true;
  result.reason = "accepted";
  return result;
}

}  // namespace lio_sc_pgo

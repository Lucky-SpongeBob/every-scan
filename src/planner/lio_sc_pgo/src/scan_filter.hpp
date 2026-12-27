#pragma once

#include "registration.hpp"

#include <cstddef>
#include <string>

namespace lio_sc_pgo {

struct MappingScanFilterConfig {
  double min_range_m{0.25};
  double max_range_m{25.0};
  double min_z_m{-0.55};
  double max_z_m{2.5};
  std::size_t min_points{100};
  int azimuth_bins{60};
  int min_occupied_azimuth_bins{12};
  double scan_context_lidar_height{0.22};
  double min_elevated_height_m{0.25};
  std::size_t min_elevated_points{30};
};

struct MappingScanFilterResult {
  bool accepted{false};
  PointCloudPtr cloud;
  std::size_t input_points{0};
  int occupied_azimuth_bins{0};
  std::size_t elevated_points{0};
  std::string reason{"not-run"};
};

MappingScanFilterResult filterMappingScan(
    const PointCloud &cloud,
    const MappingScanFilterConfig &config);

}  // namespace lio_sc_pgo

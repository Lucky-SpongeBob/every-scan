#include "scan_filter.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>

namespace {
void require(bool condition, const char *message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

lio_sc_pgo::SCPointType point(float x, float y, float z) {
  lio_sc_pgo::SCPointType output;
  output.x = x;
  output.y = y;
  output.z = z;
  output.intensity = 0.0F;
  return output;
}
}  // namespace

int main() {
  using namespace lio_sc_pgo;
  auto scan = boost::make_shared<PointCloud>();
  for (int wall = 0; wall < 4; ++wall) {
    for (int sample = 0; sample < 32; ++sample) {
      const float along = -3.0F + 0.2F * static_cast<float>(sample);
      if (wall == 0) {
        scan->push_back(point(along, 2.0F, 0.5F));
      } else if (wall == 1) {
        scan->push_back(point(along, -2.0F, 0.5F));
      } else if (wall == 2) {
        scan->push_back(point(2.0F, along, 0.5F));
      } else {
        scan->push_back(point(-2.0F, along, 0.5F));
      }
    }
  }
  scan->push_back(point(0.05F, 0.0F, 0.5F));
  scan->push_back(point(30.0F, 0.0F, 0.5F));
  scan->push_back(point(2.0F, 2.0F, 5.0F));

  MappingScanFilterConfig config;
  config.min_points = 80;
  config.min_occupied_azimuth_bins = 16;
  config.min_elevated_points = 40;
  const MappingScanFilterResult filtered =
      filterMappingScan(*scan, config);
  require(filtered.accepted, "a supported room scan must pass filtering");
  require(filtered.cloud->size() == 128,
          "range and height outliers must be removed");
  require(filtered.occupied_azimuth_bins >= 40,
          "all four angular directions must be retained");

  auto flat = boost::make_shared<PointCloud>();
  for (int sample = 0; sample < 160; ++sample) {
    flat->push_back(point(
        3.0F * std::cos(static_cast<float>(sample) * 0.08F),
        3.0F * std::sin(static_cast<float>(sample) * 0.08F),
        -0.22F));
  }
  const MappingScanFilterResult rejected =
      filterMappingScan(*flat, config);
  require(!rejected.accepted &&
              rejected.reason == "insufficient-structural-points",
          "ground-only scans must not create pose-graph keyframes");
  return 0;
}

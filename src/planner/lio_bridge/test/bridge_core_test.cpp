#include "bridge_core.hpp"
#include <sensor_msgs/point_cloud2_iterator.hpp>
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
} // namespace
int main() {
  using namespace lio_bridge;
  VelocityEstimator velocity(VelocityEstimatorConfig{1.0, 2.0, 0.75, 0.1});
  velocity.update(0.0, 0.0, 0.0, 0.0);
  velocity.update(0.5, 1.0, 0.0, 0.0);
  require(std::abs(velocity.velocity()[0] - 2.0) < 1e-9, "velocity must use the sample window");
  velocity.update(1.0, 2.0, 0.0, 0.0);
  require(velocity.windowSpan() == 1.0, "window span must retain the configured duration");
  VelocityDriftGuard guard(VelocityDriftConfig{6.0, 0.35, 0.5});
  const std::array<double, 3> lio{0.5, 0.0, 0.0};
  const std::array<double, 3> reference{0.0, 0.0, 0.0};
  require(!guard.update(0.5, lio, reference), "first drift sample initializes");
  require(!guard.update(1.0, lio, reference), "drift needs accumulation");
  require(guard.update(1.5, lio, reference), "persistent drift must confirm");
  sensor_msgs::msg::PointCloud2 cloud;
  sensor_msgs::PointCloud2Modifier modifier(cloud);
  modifier.setPointCloud2FieldsByString(1, "xyz");
  modifier.resize(2);
  sensor_msgs::PointCloud2Iterator<float> x(cloud, "x");
  sensor_msgs::PointCloud2Iterator<float> y(cloud, "y");
  sensor_msgs::PointCloud2Iterator<float> z(cloud, "z");
  *x = 1.0f;
  *y = 2.0f;
  *z = -1.0f;
  ++x;
  ++y;
  ++z;
  *x = 3.0f;
  *y = 4.0f;
  *z = 1.0f;
  const auto filtered = filterCloudByZ(cloud, 0.0, 2.0);
  require(filtered.width == 1 && filtered.height == 1, "Z filtering must remove points outside the range");
  sensor_msgs::PointCloud2ConstIterator<float> filtered_x(filtered, "x");
  sensor_msgs::PointCloud2ConstIterator<float> filtered_y(filtered, "y");
  sensor_msgs::PointCloud2ConstIterator<float> filtered_z(filtered, "z");
  require(*filtered_x == 3.0f && *filtered_y == 4.0f && *filtered_z == 1.0f,
          "filtered cloud must preserve exact XYZ coordinates");
  CloudFilterConfig range_filter;
  range_filter.min_range_m = 0.5;
  range_filter.max_range_m = 6.0;
  range_filter.min_z_m = 0.0;
  range_filter.max_z_m = 2.0;
  const auto range_filtered = filterCloud(cloud, range_filter);
  require(range_filtered.width == 1 && range_filtered.height == 1,
          "metric range filter must remove points outside the configured annulus");
  return 0;
}

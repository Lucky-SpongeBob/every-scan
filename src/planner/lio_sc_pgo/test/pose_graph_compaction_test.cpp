#include "pose_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {
void require(bool condition, const char *message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}
} // namespace

int main(int argc, char **argv) {
  using namespace lio_sc_pgo;

  const std::size_t active_keyframes =
      argc > 1 ? static_cast<std::size_t>(std::strtoull(argv[1], nullptr, 10)) : 8;
  const std::size_t keyframe_count =
      argc > 2 ? static_cast<std::size_t>(std::strtoull(argv[2], nullptr, 10)) : 48;
  require(active_keyframes > 1 && keyframe_count > active_keyframes,
          "test requires at least two active keyframes and extra keyframes");

  PoseGraphConfig config;
  config.max_active_keyframes = active_keyframes;
  config.max_global_keyframes = keyframe_count;
  config.scan_context_exclude_recent = 2;
  config.loop_history_search_radius = 8;
  config.loop_noise_variance = 1e-3;

  PoseGraph graph(config);
  std::vector<gtsam::Pose3> raw_poses;
  bool saw_extra_solver_keys = false;
  bool rebuilt_window = false;
  const std::size_t headroom = config.max_active_keyframes / 4;

  for (std::size_t index = 0; index < keyframe_count; ++index) {
    const double distance = static_cast<double>(index) * 0.4;
    const gtsam::Pose3 raw_pose(
        gtsam::Rot3::Rz(0.03 * static_cast<double>(index)),
        gtsam::Point3(distance, 0.08 * std::sin(static_cast<double>(index) * 0.4), 0.0));
    raw_poses.push_back(raw_pose);

    auto cloud = boost::make_shared<PointCloud>();
    SCPointType point;
    point.x = static_cast<float>(std::cos(static_cast<double>(index) * 0.2));
    point.y = static_cast<float>(std::sin(static_cast<double>(index) * 0.2));
    point.z = 0.2F;
    cloud->push_back(point);
    require(graph.addKeyframe(raw_pose, cloud), "keyframe insertion should succeed");

    if (index >= 6) {
      const std::size_t from = index - 6;
      graph.queueLoop(from, index, raw_poses[from].between(raw_pose),
                      Eigen::Matrix<double, 6, 6>::Identity());
    }

    graph.optimize();
    require(graph.activeCount() <= config.max_active_keyframes, "active window exceeded its bound");
    require(graph.estimateSize() <= config.max_active_keyframes + headroom,
            "solver window grew beyond its rebuild headroom");
    require(graph.factorSlots() <= (config.max_active_keyframes + headroom) * 3,
            "factor graph grew beyond the bounded window");
    require(graph.estimateSize() >= graph.activeCount(), "estimate lost an active keyframe");
    saw_extra_solver_keys = saw_extra_solver_keys || graph.estimateSize() > graph.activeCount();
    rebuilt_window =
        rebuilt_window || (saw_extra_solver_keys && graph.estimateSize() == graph.activeCount());
  }

  require(rebuilt_window, "test did not rebuild the bounded solver window");
  return 0;
}

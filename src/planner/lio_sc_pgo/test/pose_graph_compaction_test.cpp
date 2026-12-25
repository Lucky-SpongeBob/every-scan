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

  PoseGraphConfig short_history_config;
  short_history_config.max_active_keyframes = 8;
  short_history_config.max_global_keyframes = 16;
  short_history_config.scan_context_exclude_recent = 30;
  PoseGraph short_history_graph(short_history_config);
  auto small_cloud = boost::make_shared<PointCloud>();
  for (int row = 0; row < 4; ++row) {
    for (int column = 0; column < 4; ++column) {
      SCPointType point;
      point.x = 0.25F * static_cast<float>(column);
      point.y = 0.25F * static_cast<float>(row);
      point.z = 0.2F;
      point.intensity = 1.0F;
      small_cloud->push_back(point);
    }
  }
  small_cloud->width = small_cloud->size();
  small_cloud->height = 1;
  small_cloud->is_dense = true;
  for (std::size_t index = 0; index < 3; ++index) {
    const gtsam::Pose3 pose(
        gtsam::Rot3::Rz(0.1 * static_cast<double>(index)),
        gtsam::Point3(0.5 * static_cast<double>(index), 0.0, 0.0));
    require(short_history_graph.addKeyframe(pose, small_cloud),
            "short-history keyframe insertion should succeed");
  }
  const ScanCandidate recovery_candidate =
      short_history_graph.findRelocalizationCandidate(small_cloud);
  require(recovery_candidate.valid,
          "recovery must retain a candidate when history is shorter than exclude_recent");

  return 0;
}

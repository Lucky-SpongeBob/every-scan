#pragma once
#include <builtin_interfaces/msg/time.hpp>
#include <cstddef>
#include <cstdint>
#include <gtsam/geometry/Pose3.h>
#include <string>
#include <utility>
#include <vector>
#include <visualization_msgs/msg/marker.hpp>
namespace lio_sc_pgo {
struct PgoStatusSnapshot {
  bool healthy{false};
  std::size_t active_keyframes{0};
  std::size_t max_active_keyframes{0};
  std::size_t global_keyframes{0};
  std::size_t max_global_keyframes{0};
  std::size_t keyframes_total{0};
  std::size_t graph_variables{0};
  std::size_t graph_factors{0};
  std::size_t graph_factor_slots{0};
  std::size_t accepted_loops{0};
  std::size_t active_loop_records{0};
  std::uint64_t reset_epoch{0};
  std::size_t sc_candidates{0};
  std::size_t icp_attempts{0};
  std::size_t loop_consensus_pending{0};
  std::int64_t last_sc_candidate{-1};
  double last_sc_yaw_deg{0.0};
  double last_icp_fitness{0.0};
  double last_loop_inlier_ratio{0.0};
  double last_loop_residual_translation_m{0.0};
  double last_loop_residual_rotation_deg{0.0};
  std::string last_loop_decision;
  std::string last_loop_registration_method{"none"};
  double last_loop_yaw_deg{0.0};
  double correction_translation_m{0.0};
  double correction_rotation_deg{0.0};
  double last_correction_change_translation_m{0.0};
  double last_correction_change_rotation_deg{0.0};
  int recovery_stage{0};
  std::uint64_t fastlio_reset_epoch{0};
  std::size_t relocalization_attempts{0};
  std::size_t relocalization_accepted{0};
  std::int64_t last_relocalization_candidate{-1};
  double last_relocalization_fitness{0.0};
  double last_relocalization_inlier_ratio{0.0};
  double last_relocalization_translation_m{0.0};
  double last_relocalization_rotation_deg{0.0};
  std::string last_relocalization_decision;
  std::string last_relocalization_registration_method{"none"};
};
std::string formatPgoStatus(const PgoStatusSnapshot &status);
visualization_msgs::msg::Marker buildLoopMarker(const std::vector<std::pair<gtsam::Pose3, gtsam::Pose3>> &segments,
                                                const std::string &frame_id,
                                                const builtin_interfaces::msg::Time &stamp);
} // namespace lio_sc_pgo

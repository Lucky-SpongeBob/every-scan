#include "reporting.hpp"
#include <cmath>
#include <geometry_msgs/msg/point.hpp>
#include <iomanip>
#include <sstream>
namespace lio_sc_pgo {
namespace {
double jsonMetric(double value) { return std::isfinite(value) ? value : -1.0; }
} // namespace
std::string formatPgoStatus(const PgoStatusSnapshot &status) {
  std::ostringstream payload;
  payload << std::setprecision(6) << "{\"healthy\":" << (status.healthy ? "true" : "false")
          << ",\"keyframes\":" << status.active_keyframes << ",\"max_keyframes\":" << status.max_active_keyframes
          << ",\"global_keyframes\":" << status.global_keyframes
          << ",\"max_global_keyframes\":" << status.max_global_keyframes
          << ",\"keyframes_total\":" << status.keyframes_total << ",\"graph_variables\":" << status.graph_variables
          << ",\"graph_factors\":" << status.graph_factors << ",\"graph_factor_slots\":" << status.graph_factor_slots
          << ",\"accepted_loops\":" << status.accepted_loops
          << ",\"active_loop_records\":" << status.active_loop_records << ",\"reset_epoch\":" << status.reset_epoch
          << ",\"sc_candidates\":" << status.sc_candidates << ",\"icp_attempts\":" << status.icp_attempts
          << ",\"loop_consensus_pending\":" << status.loop_consensus_pending
          << ",\"last_sc_candidate\":" << status.last_sc_candidate
          << ",\"last_sc_yaw_deg\":" << jsonMetric(status.last_sc_yaw_deg)
          << ",\"last_icp_fitness\":" << jsonMetric(status.last_icp_fitness)
          << ",\"last_loop_inlier_ratio\":" << jsonMetric(status.last_loop_inlier_ratio)
          << ",\"last_loop_residual_translation_m\":" << jsonMetric(status.last_loop_residual_translation_m)
          << ",\"last_loop_residual_rotation_deg\":" << jsonMetric(status.last_loop_residual_rotation_deg)
          << ",\"last_loop_decision\":\"" << status.last_loop_decision << "\""
          << ",\"last_loop_registration_method\":\"" << status.last_loop_registration_method << "\""
          << ",\"last_loop_yaw_deg\":" << jsonMetric(status.last_loop_yaw_deg)
          << ",\"correction_translation_m\":" << jsonMetric(status.correction_translation_m)
          << ",\"correction_rotation_deg\":" << jsonMetric(status.correction_rotation_deg)
          << ",\"last_correction_change_translation_m\":" << jsonMetric(status.last_correction_change_translation_m)
          << ",\"last_correction_change_rotation_deg\":" << jsonMetric(status.last_correction_change_rotation_deg)
          << ",\"recovery_stage\":" << status.recovery_stage
          << ",\"fastlio_reset_epoch\":" << status.fastlio_reset_epoch
          << ",\"relocalization_attempts\":" << status.relocalization_attempts
          << ",\"relocalization_accepted\":" << status.relocalization_accepted
          << ",\"last_relocalization_candidate\":" << status.last_relocalization_candidate
          << ",\"last_relocalization_fitness\":" << jsonMetric(status.last_relocalization_fitness)
          << ",\"last_relocalization_inlier_ratio\":" << jsonMetric(status.last_relocalization_inlier_ratio)
          << ",\"last_relocalization_translation_m\":" << jsonMetric(status.last_relocalization_translation_m)
          << ",\"last_relocalization_rotation_deg\":" << jsonMetric(status.last_relocalization_rotation_deg)
          << ",\"last_relocalization_decision\":\"" << status.last_relocalization_decision << "\""
          << ",\"last_relocalization_registration_method\":\""
          << status.last_relocalization_registration_method << "\"}";
  return payload.str();
}
visualization_msgs::msg::Marker buildLoopMarker(const std::vector<std::pair<gtsam::Pose3, gtsam::Pose3>> &segments,
                                                const std::string &frame_id,
                                                const builtin_interfaces::msg::Time &stamp) {
  visualization_msgs::msg::Marker lines;
  lines.header.stamp = stamp;
  lines.header.frame_id = frame_id;
  lines.ns = "sc_pgo_loops";
  lines.id = 0;
  lines.type = visualization_msgs::msg::Marker::LINE_LIST;
  lines.pose.orientation.w = 1.0;
  lines.scale.x = 0.04;
  lines.color.r = 0.1f;
  lines.color.g = 0.9f;
  lines.color.b = 0.2f;
  lines.color.a = 0.9f;
  lines.points.reserve(2 * segments.size());
  for (const auto &segment : segments) {
    const gtsam::Point3 &from = segment.first.translation();
    const gtsam::Point3 &to = segment.second.translation();
    geometry_msgs::msg::Point from_point;
    from_point.x = from.x();
    from_point.y = from.y();
    from_point.z = from.z() + 0.8;
    lines.points.push_back(from_point);
    geometry_msgs::msg::Point to_point;
    to_point.x = to.x();
    to_point.y = to.y();
    to_point.z = to.z() + 0.8;
    lines.points.push_back(to_point);
  }
  // ADD replaces the line list for the same namespace and ID.
  lines.action =
      lines.points.empty() ? visualization_msgs::msg::Marker::DELETEALL : visualization_msgs::msg::Marker::ADD;
  return lines;
}
} // namespace lio_sc_pgo

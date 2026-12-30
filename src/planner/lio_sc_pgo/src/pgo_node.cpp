#include "lio_sc_pgo/scancontext/Scancontext.h"
#include "loop_consistency.hpp"
#include "map_store.hpp"
#include "pose_geometry.hpp"
#include "pose_graph.hpp"
#include "recovery.hpp"
#include "registration.hpp"
#include "reporting.hpp"
#include "scan_filter.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <gtsam/geometry/Pose3.h>
#include <iterator>
#include <limits>
#include <memory>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <mutex>
#include <nav_msgs/msg/odometry.hpp>
#include <optional>
#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl_conversions/pcl_conversions.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <set>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/u_int64.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
namespace lio_sc_pgo {
namespace {
constexpr double kPi = 3.14159265358979323846;
using ApproximateTimePolicy =
    message_filters::sync_policies::ApproximateTime<nav_msgs::msg::Odometry, sensor_msgs::msg::PointCloud2>;
using MotionSample = RelocalizationMotionSample;
using ChassisSpeedSample = RelocalizationChassisSample;
struct RawObservation {
  gtsam::Pose3 pose;
  double stamp_sec{0.0};
  double cloud_stamp_sec{0.0};
  double receive_sec{0.0};
  PointCloud::Ptr cloud;
};
struct FastlioResetRequest {
  gtsam::Pose3 anchor_pose;
  gtsam::Pose3 map_correction;
  std::uint64_t epoch_base{0};
  bool service_accepted{false};
};
double steadySeconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
double stampSeconds(const builtin_interfaces::msg::Time &stamp) {
  return static_cast<double>(stamp.sec) + static_cast<double>(stamp.nanosec) * 1e-9;
}
bool poseFromOdometry(const nav_msgs::msg::Odometry &message, gtsam::Pose3 &pose) {
  const auto &position = message.pose.pose.position;
  const auto &orientation = message.pose.pose.orientation;
  if (!std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z) ||
      !std::isfinite(orientation.x) || !std::isfinite(orientation.y) || !std::isfinite(orientation.z) ||
      !std::isfinite(orientation.w)) {
    return false;
  }
  Eigen::Quaterniond rotation(orientation.w, orientation.x, orientation.y, orientation.z);
  const double rotation_norm = rotation.norm();
  if (!std::isfinite(rotation_norm) || rotation_norm < 1e-9) { return false; }
  rotation.normalize();
  pose = gtsam::Pose3(gtsam::Rot3::Quaternion(rotation.w(), rotation.x(), rotation.y(), rotation.z()),
                      gtsam::Point3(position.x, position.y, position.z));
  return pose.translation().array().isFinite().all();
}
void writePose(const gtsam::Pose3 &pose, geometry_msgs::msg::Pose &output) {
  const gtsam::Point3 &translation = pose.translation();
  output.position.x = translation.x();
  output.position.y = translation.y();
  output.position.z = translation.z();
  const auto quaternion = pose.rotation().toQuaternion();
  output.orientation.x = quaternion.x();
  output.orientation.y = quaternion.y();
  output.orientation.z = quaternion.z();
  output.orientation.w = quaternion.w();
}
PointCloud::Ptr transformCloud(const PointCloud &cloud, const gtsam::Pose3 &pose) {
  PointCloud::Ptr transformed(new PointCloud);
  const Eigen::Matrix4f transform = pose.matrix().cast<float>();
  pcl::transformPointCloud(cloud, *transformed, transform);
  return transformed;
}
PointCloud::Ptr voxelFilter(const PointCloud::Ptr &cloud, double leaf_size) {
  if (!cloud) { return PointCloud::Ptr(new PointCloud); }
  PointCloud::Ptr output(new PointCloud);
  if (leaf_size <= 0.0 || cloud->empty()) { return cloud; }
  pcl::VoxelGrid<SCPointType> filter;
  filter.setLeafSize(static_cast<float>(leaf_size), static_cast<float>(leaf_size), static_cast<float>(leaf_size));
  filter.setInputCloud(cloud);
  filter.filter(*output);
  return output;
}
PointCloud::Ptr cropRange(const PointCloud &cloud, double max_range) {
  PointCloud::Ptr output(new PointCloud);
  output->points.reserve(cloud.points.size());
  const double max_range_squared = max_range * max_range;
  for (const auto &point : cloud.points) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) { continue; }
    const double range_squared = point.x * point.x + point.y * point.y + point.z * point.z;
    if (range_squared <= max_range_squared) { output->points.push_back(point); }
  }
  output->width = static_cast<std::uint32_t>(output->points.size());
  output->height = 1;
  output->is_dense = true;
  return output;
}
} // namespace
class LioScPgoNode : public rclcpp::Node {
public:
  LioScPgoNode() : Node("lio_sc_pgo") {
    PoseGraphConfig graph_config;
    loadParameters(graph_config);
    validateParameters(graph_config);
    initializeGraph(std::move(graph_config));
    loadPersistentMapAtStartup();
    initializeRosInterfaces();
    if (startup_relocalization_required_) {
      recovery_.requestRelocalization();
      RCLCPP_WARN(get_logger(),
                  "Loaded persistent global map with %zu keyframes; waiting for "
                  "stationary live-scan relocalization",
                  graph_->globalCount());
    }
    initializeWorkers();
    RCLCPP_INFO(get_logger(),
                "SC-PGO ready: keyframe %.2f m / %.1f deg, voxel %.2f m, "
                "SC threshold %.3f, exclude_recent %d, registration %s, "
                "loop consensus %zu, GTSAM ISAM2",
                keyframe_distance_, keyframe_angle_deg_, keyframe_voxel_size_,
                graph_->config().scan_context_distance_threshold, graph_->config().scan_context_exclude_recent,
                registrationMethodName(icp_config_.method), loop_consensus_.config().confirmations);
  }
  ~LioScPgoNode() override {
    stop_.store(true, std::memory_order_release);
    loop_wake_cv_.notify_all();
    optimization_cv_.notify_all();
    if (loop_thread_.joinable()) { loop_thread_.join(); }
    if (optimization_thread_.joinable()) { optimization_thread_.join(); }
    savePersistentMapIfDirty("shutdown");
  }

private:
  void loadParameters(PoseGraphConfig &graph_config) {
    input_odom_topic_ = declare_parameter<std::string>("input_odom_topic", "/Odometry");
    input_cloud_topic_ = declare_parameter<std::string>("input_cloud_topic", "/cloud_registered_body");
    input_health_topic_ = declare_parameter<std::string>("input_health_topic", "/fastlio/valid");
    drift_signal_topic_ = declare_parameter<std::string>("drift_signal_topic", "/LIO/bridge/drift");
    drift_magnitude_topic_ =
        declare_parameter<std::string>("drift_magnitude_topic", "/LIO/bridge/drift_disagreement_m");
    chassis_speed_topic_ = declare_parameter<std::string>("chassis_speed_topic", "/LIO/bridge/chassis_speed");
    fastlio_reset_service_ = declare_parameter<std::string>("fastlio_reset_service", "/fastlio/reset_localization");
    fastlio_reset_epoch_topic_ = declare_parameter<std::string>("fastlio_reset_epoch_topic", "/fastlio/reset_epoch");
    output_odom_topic_ = declare_parameter<std::string>("output_odom_topic", "/LIO/pgo/odom");
    reset_epoch_topic_ = declare_parameter<std::string>("reset_epoch_topic", "/LIO/pgo/pose_reset_epoch");
    map_correction_topic_ =
        declare_parameter<std::string>("map_correction_topic", "/LIO/pgo/map_correction");
    health_topic_ = declare_parameter<std::string>("health_topic", "/LIO/pgo/health");
    status_topic_ = declare_parameter<std::string>("status_topic", "/LIO/pgo/status");
    loop_marker_topic_ = declare_parameter<std::string>("loop_marker_topic", "/LIO/pgo/loop_markers");
    save_map_service_ = declare_parameter<std::string>("save_map_service", "/lio_sc_pgo/save_map");
    persistent_map_path_ = declare_parameter<std::string>(
        "persistent_map_path", "/home/unitree/SCAN-Planner/maps/lio_sc_pgo_global.map");
    const bool persistent_map_load_enabled =
        declare_parameter<bool>("persistent_map_load_enabled", true);
    const bool persistent_map_save_enabled =
        declare_parameter<bool>("persistent_map_save_enabled", true);
    persistent_map_load_enabled_ = persistent_map_load_enabled && !persistent_map_path_.empty();
    persistent_map_save_enabled_ = persistent_map_save_enabled && !persistent_map_path_.empty();
    map_frame_ = declare_parameter<std::string>("map_frame", "camera_init");
    output_child_frame_ = declare_parameter<std::string>("output_child_frame", "body");
    keyframe_distance_ = declare_parameter<double>("keyframe_distance", 0.5);
    keyframe_angle_deg_ = declare_parameter<double>("keyframe_angle_deg", 10.0);
    keyframe_voxel_size_ = declare_parameter<double>("keyframe_voxel_size", 0.4);
    max_cloud_range_ = declare_parameter<double>("max_cloud_range", 25.0);
    const int max_keyframes = declare_parameter<int>("max_keyframes", 500);
    graph_config.max_active_keyframes = max_keyframes > 0 ? static_cast<std::size_t>(max_keyframes) : 0;
    const int max_global_keyframes = declare_parameter<int>("max_global_keyframes", 2000);
    graph_config.max_global_keyframes = max_global_keyframes > 0 ? static_cast<std::size_t>(max_global_keyframes) : 0;
    graph_config.scan_context_lidar_height = declare_parameter<double>("scan_context_lidar_height", 0.22);
    graph_config.scan_context_max_radius = declare_parameter<double>("scan_context_max_radius", 25.0);
    graph_config.scan_context_distance_threshold = declare_parameter<double>("scan_context_distance_threshold", 0.30);
    graph_config.scan_context_exclude_recent = declare_parameter<int>("scan_context_exclude_recent", 30);
    graph_config.loop_history_search_radius = declare_parameter<int>("loop_history_search_radius", 25);
    graph_config.loop_max_predicted_distance_m =
        declare_parameter<double>("loop_max_predicted_distance_m", 4.0);
    icp_voxel_size_ = declare_parameter<double>("icp_voxel_size", 0.4);
    const std::string registration_method = declare_parameter<std::string>("registration_method", "gicp");
    if (!parseRegistrationMethod(registration_method, icp_config_.method)) {
      throw std::invalid_argument("unsupported registration_method: " + registration_method);
    }
    icp_config_.point_to_point_fallback =
        declare_parameter<bool>("icp_point_to_point_fallback", true);
    icp_config_.max_correspondence_distance = declare_parameter<double>("icp_max_correspondence_distance", 1.0);
    icp_config_.max_iterations = declare_parameter<int>("icp_max_iterations", 100);
    icp_config_.transformation_epsilon = declare_parameter<double>("icp_transformation_epsilon", 1e-6);
    icp_config_.euclidean_fitness_epsilon = declare_parameter<double>("icp_euclidean_fitness_epsilon", 1e-6);
    icp_config_.gicp_correspondence_randomness =
        declare_parameter<int>("gicp_correspondence_randomness", 20);
    icp_config_.gicp_max_inner_iterations =
        declare_parameter<int>("gicp_max_inner_iterations", 20);
    loop_fitness_score_threshold_ = declare_parameter<double>("loop_fitness_score_threshold", 0.05);
    loop_min_inlier_ratio_ = declare_parameter<double>("loop_min_inlier_ratio", 0.45);
    loop_max_correction_translation_m_ =
        declare_parameter<double>("loop_max_correction_translation_m", 2.0);
    loop_max_correction_rotation_deg_ =
        declare_parameter<double>("loop_max_correction_rotation_deg", 20.0);
    loop_detection_period_sec_ = declare_parameter<double>("loop_detection_period_sec", 1.0);
    LoopConsensusConfig loop_consensus_config;
    const int loop_consensus_count = declare_parameter<int>("loop_consensus_count", 2);
    loop_consensus_config.confirmations =
        loop_consensus_count > 0 ? static_cast<std::size_t>(loop_consensus_count) : 0;
    loop_consensus_config.max_translation_m =
        declare_parameter<double>("loop_consensus_translation_m", 0.20);
    loop_consensus_config.max_rotation_rad =
        declare_parameter<double>("loop_consensus_rotation_deg", 3.0) * kPi / 180.0;
    loop_consensus_config.candidate_position_translation_m =
        declare_parameter<double>("loop_consensus_candidate_distance_m", 1.0);
    loop_consensus_config.candidate_position_rotation_rad =
        declare_parameter<double>("loop_consensus_candidate_angle_deg", 20.0) *
        kPi / 180.0;
    loop_consensus_.configure(loop_consensus_config);
    graph_config.prior_variance = declare_parameter<double>("prior_variance", 1e-12);
    graph_config.odom_translation_variance = declare_parameter<double>("odom_translation_variance", 1e-4);
    graph_config.odom_rotation_variance = declare_parameter<double>("odom_rotation_variance", 1e-4);
    graph_config.odom_translation_variance_per_m2 =
        declare_parameter<double>("odom_translation_variance_per_m2", 2.5e-3);
    graph_config.odom_rotation_variance_per_rad2 = declare_parameter<double>("odom_rotation_variance_per_rad2", 2.5e-3);
    graph_config.loop_noise_variance = declare_parameter<double>("loop_noise_variance", 1e-4);
    graph_config.loop_cauchy_scale = declare_parameter<double>("loop_cauchy_scale", 1.0);
    mapping_scan_filter_config_.min_range_m =
        declare_parameter<double>("mapping_min_range_m", 0.25);
    mapping_scan_filter_config_.max_range_m = max_cloud_range_;
    mapping_scan_filter_config_.min_z_m =
        declare_parameter<double>("mapping_min_z_m", -0.55);
    mapping_scan_filter_config_.max_z_m =
        declare_parameter<double>("mapping_max_z_m", 2.5);
    mapping_scan_filter_config_.min_points =
        static_cast<std::size_t>(
            declare_parameter<int>("mapping_min_points", 100));
    mapping_scan_filter_config_.azimuth_bins =
        declare_parameter<int>("mapping_azimuth_bins", 60);
    mapping_scan_filter_config_.min_occupied_azimuth_bins =
        declare_parameter<int>(
            "mapping_min_occupied_azimuth_bins", 12);
    mapping_scan_filter_config_.scan_context_lidar_height =
        graph_config.scan_context_lidar_height;
    mapping_scan_filter_config_.min_elevated_height_m =
        declare_parameter<double>(
            "mapping_min_elevated_height_m", 0.25);
    mapping_scan_filter_config_.min_elevated_points =
        static_cast<std::size_t>(
            declare_parameter<int>("mapping_min_elevated_points", 30));
    input_timeout_sec_ = declare_parameter<double>("input_timeout_sec", 0.6);
    max_input_position_m_ = declare_parameter<double>("max_input_position_m", 1000.0);
    max_input_step_m_ = declare_parameter<double>("max_input_step_m", 3.0);
    max_input_gap_sec_ = declare_parameter<double>("max_input_gap_sec", 2.0);
    pose_reset_translation_m_ = declare_parameter<double>("pose_reset_translation_m", 0.25);
    pose_reset_rotation_deg_ = declare_parameter<double>("pose_reset_rotation_deg", 5.0);
    relocalization_enabled_ = declare_parameter<bool>("relocalization_enabled", true);
    relocalization_fitness_threshold_ = declare_parameter<double>("relocalization_fitness_threshold", 0.04);
    relocalization_min_inlier_ratio_ = declare_parameter<double>("relocalization_min_inlier_ratio", 0.55);
    relocalization_consensus_count_ = declare_parameter<int>("relocalization_consensus_count", 2);
    relocalization_consensus_translation_m_ = declare_parameter<double>("relocalization_consensus_translation_m", 0.20);
    relocalization_consensus_rotation_deg_ = declare_parameter<double>("relocalization_consensus_rotation_deg", 3.0);
    relocalization_consensus_min_span_sec_ =
        declare_parameter<double>("relocalization_consensus_min_span_sec", 1.5);
    const int relocalization_consensus_candidate_index_delta =
        declare_parameter<int>("relocalization_consensus_candidate_index_delta", 2);
    relocalization_consensus_candidate_index_delta_ =
        relocalization_consensus_candidate_index_delta >= 0
            ? static_cast<std::size_t>(relocalization_consensus_candidate_index_delta)
            : 0;
    relocalization_runtime_max_correction_translation_m_ =
        declare_parameter<double>("relocalization_runtime_max_correction_translation_m", 1.20);
    relocalization_runtime_max_correction_rotation_deg_ =
        declare_parameter<double>("relocalization_runtime_max_correction_rotation_deg", 10.0);
    relocalization_drift_consistency_factor_ =
        declare_parameter<double>("relocalization_drift_consistency_factor", 1.50);
    relocalization_drift_consistency_margin_m_ =
        declare_parameter<double>("relocalization_drift_consistency_margin_m", 0.35);
    relocalization_drift_evidence_max_age_sec_ =
        declare_parameter<double>("relocalization_drift_evidence_max_age_sec", 1.0);
    relocalization_stationary_window_sec_ = declare_parameter<double>("relocalization_stationary_window_sec", 0.8);
    relocalization_stationary_translation_m_ =
        declare_parameter<double>("relocalization_stationary_translation_m", 0.03);
    relocalization_stationary_rotation_deg_ = declare_parameter<double>("relocalization_stationary_rotation_deg", 1.5);
    relocalization_stationary_chassis_speed_mps_ =
        declare_parameter<double>("relocalization_stationary_chassis_speed_mps", 0.05);
    chassis_speed_max_age_sec_ = declare_parameter<double>("chassis_speed_max_age_sec", 0.30);
  }
  void validateParameters(const PoseGraphConfig &graph_config) const {
    if (keyframe_distance_ <= 0.0 || keyframe_angle_deg_ <= 0.0 || keyframe_voxel_size_ <= 0.0 ||
        max_cloud_range_ <= 0.0) {
      throw std::invalid_argument("invalid keyframe or cloud parameters");
    }
    if (graph_config.max_active_keyframes == 0 ||
        graph_config.max_global_keyframes < graph_config.max_active_keyframes ||
        graph_config.max_active_keyframes < static_cast<std::size_t>(graph_config.scan_context_exclude_recent + 2)) {
      throw std::invalid_argument("max_global_keyframes must cover max_keyframes, which must exceed "
                                  "scan_context_exclude_recent");
    }
    if (!std::isfinite(graph_config.scan_context_lidar_height) || graph_config.scan_context_max_radius <= 0.0 ||
        graph_config.scan_context_distance_threshold < 0.0 || graph_config.scan_context_exclude_recent < 1) {
      throw std::invalid_argument("invalid Scan Context parameters");
    }
    if (graph_config.loop_history_search_radius < 0 || icp_voxel_size_ <= 0.0 ||
        icp_config_.max_correspondence_distance <= 0.0 || icp_config_.max_iterations <= 0 ||
        icp_config_.transformation_epsilon <= 0.0 || icp_config_.euclidean_fitness_epsilon <= 0.0 ||
        icp_config_.gicp_correspondence_randomness < 2 || icp_config_.gicp_max_inner_iterations <= 0 ||
        loop_fitness_score_threshold_ <= 0.0 || loop_min_inlier_ratio_ < 0.0 || loop_min_inlier_ratio_ > 1.0 ||
        graph_config.loop_max_predicted_distance_m < 0.0 ||
        loop_max_correction_translation_m_ <= 0.0 || loop_max_correction_rotation_deg_ <= 0.0 ||
        loop_detection_period_sec_ <= 0.0) {
      throw std::invalid_argument("invalid ICP or loop parameters");
    }
    if (mapping_scan_filter_config_.min_range_m <= 0.0 ||
        mapping_scan_filter_config_.max_range_m <= mapping_scan_filter_config_.min_range_m ||
        mapping_scan_filter_config_.max_z_m <= mapping_scan_filter_config_.min_z_m ||
        mapping_scan_filter_config_.min_points == 0 ||
        mapping_scan_filter_config_.min_occupied_azimuth_bins < 1 ||
        mapping_scan_filter_config_.min_elevated_points == 0) {
      throw std::invalid_argument("invalid raw mapping scan filter parameters");
    }
    if (graph_config.prior_variance <= 0.0 || graph_config.odom_translation_variance <= 0.0 ||
        graph_config.odom_rotation_variance <= 0.0 || graph_config.odom_translation_variance_per_m2 < 0.0 ||
        graph_config.odom_rotation_variance_per_rad2 < 0.0 || graph_config.loop_noise_variance <= 0.0 ||
        graph_config.loop_cauchy_scale <= 0.0) {
      throw std::invalid_argument("invalid GTSAM noise parameters");
    }
    if (input_timeout_sec_ <= 0.0 || max_input_position_m_ <= 0.0 || max_input_step_m_ <= 0.0 ||
        max_input_gap_sec_ <= 0.0) {
      throw std::invalid_argument("invalid input health parameters");
    }
    if (pose_reset_translation_m_ <= 0.0 || pose_reset_rotation_deg_ <= 0.0) {
      throw std::invalid_argument("invalid pose reset parameters");
    }
    if (relocalization_fitness_threshold_ <= 0.0 || relocalization_min_inlier_ratio_ < 0.0 ||
        relocalization_min_inlier_ratio_ > 1.0 || relocalization_consensus_count_ < 1 ||
        relocalization_consensus_translation_m_ <= 0.0 || relocalization_consensus_rotation_deg_ <= 0.0 ||
        !std::isfinite(relocalization_consensus_min_span_sec_) ||
        relocalization_consensus_min_span_sec_ < 0.0 ||
        !std::isfinite(
            relocalization_runtime_max_correction_translation_m_) ||
        relocalization_runtime_max_correction_translation_m_ <= 0.0 ||
        !std::isfinite(relocalization_runtime_max_correction_rotation_deg_) ||
        relocalization_runtime_max_correction_rotation_deg_ <= 0.0 ||
        !std::isfinite(relocalization_drift_consistency_factor_) ||
        relocalization_drift_consistency_factor_ <= 0.0 ||
        !std::isfinite(relocalization_drift_consistency_margin_m_) ||
        relocalization_drift_consistency_margin_m_ < 0.0 ||
        !std::isfinite(relocalization_drift_evidence_max_age_sec_) ||
        relocalization_drift_evidence_max_age_sec_ <= 0.0 ||
        relocalization_stationary_window_sec_ <= 0.0 || relocalization_stationary_translation_m_ <= 0.0 ||
        relocalization_stationary_rotation_deg_ <= 0.0 || relocalization_stationary_chassis_speed_mps_ <= 0.0 ||
        chassis_speed_max_age_sec_ <= 0.0) {
      throw std::invalid_argument("invalid relocalization parameters");
    }
  }
  void initializeGraph(PoseGraphConfig graph_config) { graph_ = std::make_unique<PoseGraph>(std::move(graph_config)); }
  void loadPersistentMapAtStartup() {
    if (!persistent_map_load_enabled_) { return; }
    std::error_code filesystem_error;
    const bool path_exists = std::filesystem::exists(persistent_map_path_, filesystem_error);
    if (filesystem_error) {
      RCLCPP_ERROR(get_logger(), "Cannot inspect persistent SC-PGO map %s: %s; map saving disabled",
                   persistent_map_path_.c_str(), filesystem_error.message().c_str());
      persistent_map_save_enabled_ = false;
      return;
    }
    if (!path_exists) {
      RCLCPP_INFO(get_logger(), "No persistent SC-PGO map at %s; starting a new map",
                  persistent_map_path_.c_str());
      return;
    }
    PersistentMap map;
    std::string error;
    if (!loadPersistentMap(persistent_map_path_, map, error)) {
      RCLCPP_ERROR(get_logger(), "Rejected persistent SC-PGO map %s: %s; "
                                 "the existing file will be preserved",
                   persistent_map_path_.c_str(), error.c_str());
      persistent_map_save_enabled_ = false;
      return;
    }
    if (map.map_frame != map_frame_) {
      RCLCPP_ERROR(get_logger(), "Rejected persistent SC-PGO map %s: stored frame '%s' "
                                 "does not match configured frame '%s'",
                   persistent_map_path_.c_str(), map.map_frame.c_str(), map_frame_.c_str());
      persistent_map_save_enabled_ = false;
      return;
    }
    if (!graph_->importPersistentMap(map, error)) {
      RCLCPP_ERROR(get_logger(), "Failed to import persistent SC-PGO map %s: %s; "
                                 "the existing file will be preserved",
                   persistent_map_path_.c_str(), error.c_str());
      persistent_map_save_enabled_ = false;
      return;
    }
    startup_relocalization_required_ = true;
    map_revision_ = 0;
    saved_map_revision_ = 0;
    RCLCPP_INFO(get_logger(),
                "Loaded persistent SC-PGO map %s: %zu keyframes, next index %zu",
                persistent_map_path_.c_str(), graph_->globalCount(), graph_->keyframeTotal());
  }
  bool savePersistentMapIfDirty(const char *reason) {
    PersistentMap map;
    std::uint64_t revision = 0;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (!persistent_map_save_enabled_ || !graph_ || graph_->empty() ||
          map_revision_ <= saved_map_revision_) {
        return true;
      }
      if (!inputHealthyLocked(steadySeconds())) {
        RCLCPP_WARN(get_logger(),
                    "Skipping persistent SC-PGO map save during %s: localization is not healthy",
                    reason);
        return true;
      }
      revision = map_revision_;
      map = graph_->exportPersistentMap(map_frame_);
    }
    std::string error;
    if (!savePersistentMap(persistent_map_path_, map, error)) {
      RCLCPP_ERROR(get_logger(), "Failed to save persistent SC-PGO map during %s: %s", reason, error.c_str());
      return false;
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    saved_map_revision_ = std::max(saved_map_revision_, revision);
    RCLCPP_INFO(get_logger(), "Saved persistent SC-PGO map during %s: %zu keyframes, revision %llu",
                reason, map.keyframes.size(), static_cast<unsigned long long>(revision));
    return true;
  }
  void saveMapService(const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
                      std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
    (void)request;
    if (!persistent_map_save_enabled_ || persistent_map_path_.empty()) {
      response->success = false;
      response->message = "persistent SC-PGO map saving is disabled or the loaded file was rejected";
      return;
    }
    PersistentMap map;
    std::uint64_t revision = 0;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (!graph_ || graph_->empty()) {
        response->success = false;
        response->message = "SC-PGO global map is empty";
        return;
      }
      if (!inputHealthyLocked(steadySeconds())) {
        response->success = false;
        response->message = "SC-PGO localization is not healthy; refusing to overwrite persistent map";
        return;
      }
      revision = map_revision_;
      map = graph_->exportPersistentMap(map_frame_);
    }
    std::string error;
    response->success = savePersistentMap(persistent_map_path_, map, error);
    if (!response->success) {
      response->message = "failed to save SC-PGO global map: " + error;
      return;
    }
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      saved_map_revision_ = std::max(saved_map_revision_, revision);
    }
    response->message = "saved " + std::to_string(map.keyframes.size()) + " keyframes to " +
                        persistent_map_path_;
  }
  void initializeRosInterfaces() {
    const auto sync_qos = rclcpp::QoS(20).best_effort();
    const auto latched_qos = rclcpp::QoS(1).reliable().transient_local();
    odom_sub_.subscribe(this, input_odom_topic_, sync_qos.get_rmw_qos_profile());
    cloud_sub_.subscribe(this, input_cloud_topic_, sync_qos.get_rmw_qos_profile());
    synchronizer_ = std::make_shared<message_filters::Synchronizer<ApproximateTimePolicy>>(ApproximateTimePolicy(20),
                                                                                           odom_sub_, cloud_sub_);
    synchronizer_->setAgePenalty(0.1);
    synchronizer_->registerCallback(
        std::bind(&LioScPgoNode::synchronizedCallback, this, std::placeholders::_1, std::placeholders::_2));
    if (!input_health_topic_.empty()) {
      input_health_sub_ = create_subscription<std_msgs::msg::Bool>(
          input_health_topic_, latched_qos,
          [this](std_msgs::msg::Bool::ConstSharedPtr message) { onFastlioHealth(message); });
    }
    drift_signal_sub_ = create_subscription<std_msgs::msg::Bool>(
        drift_signal_topic_, latched_qos,
        [this](std_msgs::msg::Bool::ConstSharedPtr message) { onDriftSignal(message); });
    drift_magnitude_sub_ = create_subscription<std_msgs::msg::Float32>(
        drift_magnitude_topic_, latched_qos,
        [this](std_msgs::msg::Float32::ConstSharedPtr message) {
          onDriftMagnitude(message);
        });
    chassis_speed_sub_ = create_subscription<std_msgs::msg::Float32>(
        chassis_speed_topic_, rclcpp::QoS(5).reliable(),
        [this](std_msgs::msg::Float32::ConstSharedPtr message) { onChassisSpeed(message); });
    fastlio_reset_epoch_sub_ = create_subscription<std_msgs::msg::UInt64>(
        fastlio_reset_epoch_topic_, latched_qos,
        [this](std_msgs::msg::UInt64::ConstSharedPtr message) { onFastlioResetEpoch(message); });
    fastlio_reset_client_ = create_client<std_srvs::srv::Trigger>(fastlio_reset_service_);
    odom_pub_ = create_publisher<nav_msgs::msg::Odometry>(output_odom_topic_, rclcpp::QoS(20).reliable());
    reset_epoch_pub_ = create_publisher<std_msgs::msg::UInt64>(reset_epoch_topic_, latched_qos);
    map_correction_pub_ =
        create_publisher<geometry_msgs::msg::TransformStamped>(map_correction_topic_, latched_qos);
    health_pub_ = create_publisher<std_msgs::msg::Bool>(health_topic_, latched_qos);
    status_pub_ = create_publisher<std_msgs::msg::String>(status_topic_, rclcpp::QoS(5).reliable());
    loop_marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(loop_marker_topic_, latched_qos);
    if (!save_map_service_.empty()) {
      save_map_service_server_ = create_service<std_srvs::srv::Trigger>(
          save_map_service_,
          std::bind(&LioScPgoNode::saveMapService, this, std::placeholders::_1,
                    std::placeholders::_2));
    }
    std_msgs::msg::Bool initial_health;
    initial_health.data = false;
    health_pub_->publish(initial_health);
    visualization_msgs::msg::MarkerArray initial_markers;
    initial_markers.markers.push_back(buildLoopMarker({}, map_frame_, now()));
    loop_marker_pub_->publish(initial_markers);
    publishResetEpoch();
    health_timer_ = create_wall_timer(std::chrono::milliseconds(100), [this]() { healthTimerCallback(); });
    status_timer_ = create_wall_timer(std::chrono::seconds(1), [this]() { statusTimerCallback(); });
  }
  void initializeWorkers() {
    loop_thread_ = std::thread(&LioScPgoNode::loopWorker, this);
    optimization_thread_ = std::thread(&LioScPgoNode::optimizationWorker, this);
  }
  void onChassisSpeed(const std_msgs::msg::Float32::ConstSharedPtr &message) {
    if (!message || !std::isfinite(message->data) || message->data < 0.0f) { return; }
    std::lock_guard<std::mutex> lock(state_mutex_);
    const double now_sec = steadySeconds();
    chassis_speed_samples_.push_back(ChassisSpeedSample{now_sec, static_cast<double>(message->data)});
    const double cutoff = now_sec - 2.0 * relocalization_stationary_window_sec_;
    while (chassis_speed_samples_.size() > 2 && chassis_speed_samples_.front().steady_sec < cutoff) {
      chassis_speed_samples_.pop_front();
    }
  }
  RelocalizationStationaryResult stationaryResultLocked(double now_sec) const {
    RelocalizationStationaryResult result;
    if (!inputFreshLocked(now_sec) || resume_after_gap_ ||
        (fastlio_valid_ && !*fastlio_valid_)) {
      result.reason = "input-unhealthy";
      return result;
    }
    return evaluateRelocalizationStationary(
        stationaryConfigLocked(), now_sec, motion_samples_,
        chassis_speed_samples_);
  }
  RelocalizationStationaryConfig stationaryConfigLocked() const {
    RelocalizationStationaryConfig config;
    config.window_sec = relocalization_stationary_window_sec_;
    config.max_raw_translation_m = relocalization_stationary_translation_m_;
    config.max_raw_rotation_rad =
        relocalization_stationary_rotation_deg_ * kPi / 180.0;
    config.max_chassis_speed_mps =
        relocalization_stationary_chassis_speed_mps_;
    config.chassis_max_age_sec = chassis_speed_max_age_sec_;
    return config;
  }
  void recordMotionSampleLocked(double steady_sec, const gtsam::Pose3 &raw_pose) {
    motion_samples_.push_back(MotionSample{steady_sec, raw_pose});
    const double cutoff = steady_sec - 2.0 * relocalization_stationary_window_sec_;
    while (motion_samples_.size() > 2 && motion_samples_.front().steady_sec < cutoff) {
      motion_samples_.pop_front();
    }
  }
  bool addKeyframeLocked(const gtsam::Pose3 &raw_pose, const PointCloud::Ptr &cloud,
                         const gtsam::Pose3 *map_pose = nullptr) {
    const bool added = graph_->addKeyframe(raw_pose, cloud, map_pose);
    if (added) { ++map_revision_; }
    return added;
  }
  void invalidateTrackingLocked(bool clear_recovery_hypotheses = true) {
    ++graph_generation_;
    loop_consensus_.reset();
    motion_samples_.clear();
    if (clear_recovery_hypotheses) { recovery_.clearHypotheses(); }
  }
  void resetGraphLocked(const std::string &reason) {
    invalidateTrackingLocked(/*clear_recovery_hypotheses=*/false);
    graph_->resetActive();
    publishLoopMarkersLocked();
    recovery_.markRunning();
    // Keep the last trusted correction for recovery against the global map.
    last_observation_.reset();
    RCLCPP_WARN(get_logger(), "Reset SC-PGO active graph (global keyframes preserved: %zu): %s", graph_->globalCount(),
                reason.c_str());
  }
  void bumpResetEpochLocked() {
    ++reset_epoch_;
    publishResetEpoch();
  }
  void publishResetEpoch() {
    std_msgs::msg::UInt64 message;
    message.data = reset_epoch_;
    reset_epoch_pub_->publish(message);
  }
  void publishMapCorrection(const gtsam::Pose3 &correction, std::uint64_t source_epoch) {
    if (!correction.matrix().allFinite()) {
      RCLCPP_ERROR(get_logger(), "Ignoring non-finite BEV map correction");
      return;
    }
    const PoseDelta delta = poseDelta(gtsam::Pose3(), correction);
    if (!std::isfinite(delta.translation) || !std::isfinite(delta.rotation) ||
        (delta.translation < 1e-4 && delta.rotation < 1e-4)) {
      return;
    }
    geometry_msgs::msg::TransformStamped message;
    message.header.stamp = now();
    message.header.frame_id = map_frame_;
    // A standard TransformStamped carries the correction while the child
    // frame identifies which raw-pose session the transform belongs to.
    message.child_frame_id = "epoch:" + std::to_string(source_epoch);
    message.transform.translation.x = correction.x();
    message.transform.translation.y = correction.y();
    message.transform.translation.z = correction.z();
    const auto rotation = correction.rotation().toQuaternion();
    message.transform.rotation.x = rotation.x();
    message.transform.rotation.y = rotation.y();
    message.transform.rotation.z = rotation.z();
    message.transform.rotation.w = rotation.w();
    map_correction_pub_->publish(message);
    RCLCPP_INFO(
        get_logger(),
        "Published map correction for pose epoch %llu: "
        "translation %.3f m, rotation %.2f deg",
        static_cast<unsigned long long>(source_epoch),
        delta.translation,
        delta.rotation * 180.0 / kPi);
  }
  void publishHealth(bool healthy) {
    if (healthy == last_reported_health_) { return; }
    last_reported_health_ = healthy;
    RCLCPP_INFO(get_logger(), "SC-PGO health is %s", healthy ? "healthy" : "paused");
    std_msgs::msg::Bool message;
    message.data = healthy;
    health_pub_->publish(message);
  }
  void publishLoopMarkersLocked() {
    const auto segments = graph_->loopSegments();
    if (segments.empty() && !loop_marker_visible_) { return; }
    loop_marker_visible_ = !segments.empty();
    visualization_msgs::msg::MarkerArray markers;
    markers.markers.push_back(buildLoopMarker(segments, map_frame_, now()));
    loop_marker_pub_->publish(markers);
  }
  bool inputFreshLocked(double now_sec) const {
    return last_observation_ && now_sec - last_observation_->receive_sec <= input_timeout_sec_;
  }
  void recordScanCandidateLocked(std::int64_t candidate_index, double yaw_radians) {
    last_scan_candidate_ = candidate_index;
    last_scan_yaw_deg_ = yaw_radians * 180.0 / kPi;
  }
  bool inputHealthyLocked(double now_sec) const {
    return inputFreshLocked(now_sec) && !resume_after_gap_ && (!fastlio_valid_ || *fastlio_valid_) &&
           recovery_.outputReady();
  }
  bool requestRecoveryLocked(const std::string &reason) {
    if (!recovery_.isRunning()) { return false; }
    if (graph_->empty()) { return false; }
    runtime_recovery_requested_ = true;
    recovery_.requestRelocalization();
    publishHealth(false);
    RCLCPP_WARN(get_logger(), "SC-PGO recovery requested: %s", reason.c_str());
    return true;
  }
  void onDriftMagnitude(const std_msgs::msg::Float32::ConstSharedPtr &message) {
    if (!message || !std::isfinite(message->data) || message->data < 0.0f) {
      return;
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    bridge_drift_disagreement_m_ = static_cast<double>(message->data);
    bridge_drift_magnitude_steady_sec_ = steadySeconds();
  }
  void onDriftSignal(const std_msgs::msg::Bool::ConstSharedPtr &message) {
    if (!message || !message->data) { return; }
    bool should_wake = false;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      should_wake = requestRecoveryLocked("bridge velocity drift guard");
      if (should_wake ||
          (recovery_.needsRelocalization() && runtime_recovery_requested_)) {
        bridge_drift_triggered_ = true;
      }
    }
    if (should_wake) { wakeLoopWorker(); }
  }
  void onFastlioResetEpoch(const std_msgs::msg::UInt64::ConstSharedPtr &message) {
    if (!message) { return; }
    std::lock_guard<std::mutex> lock(state_mutex_);
    fastlio_reset_epoch_ = message->data;
    if (reset_request_ && *fastlio_reset_epoch_ != reset_request_->epoch_base && recovery_.observeFastlioReset()) {
      // A health sample from before the reset cannot authorize its anchor.
      fastlio_valid_ = false;
    }
  }
  void markFastlioResetFailedLocked() {
    reset_request_.reset();
    recovery_.markResetFailed();
  }
  void onFastlioResetResponse(rclcpp::Client<std_srvs::srv::Trigger>::SharedFuture future) {
    std::string message;
    bool success = false;
    try {
      const auto response = future.get();
      success = response && response->success;
      if (response) { message = response->message; }
    } catch (const std::exception &error) { message = error.what(); }
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (!reset_request_ || (!recovery_.waitingForFastlioReset() && !recovery_.waitingForFastlioReady())) { return; }
      if (success) {
        reset_request_->service_accepted = true;
      } else {
        markFastlioResetFailedLocked();
      }
    }
    if (success) {
      RCLCPP_INFO(get_logger(), "FAST-LIO reset request accepted: %s", message.c_str());
    } else {
      RCLCPP_ERROR(get_logger(), "FAST-LIO reset request failed: %s", message.c_str());
      wakeLoopWorker();
    }
  }
  void synchronizedCallback(const nav_msgs::msg::Odometry::ConstSharedPtr &odom_message,
                            const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud_message) {
    const double stamp_sec = stampSeconds(odom_message->header.stamp);
    const double cloud_stamp_sec = stampSeconds(cloud_message->header.stamp);
    gtsam::Pose3 raw_pose;
    if (odom_message->header.stamp.nanosec >= 1000000000u || cloud_message->header.stamp.nanosec >= 1000000000u ||
        std::abs(stamp_sec - cloud_stamp_sec) > input_timeout_sec_ || !poseFromOdometry(*odom_message, raw_pose) ||
        raw_pose.translation().norm() > max_input_position_m_) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "Ignoring invalid FAST-LIO odometry");
      return;
    }
    for (const char *coordinate : {"x", "y", "z"}) {
      const auto field = std::find_if(cloud_message->fields.begin(), cloud_message->fields.end(),
                                      [coordinate](const sensor_msgs::msg::PointField &candidate) {
                                        return candidate.name == coordinate && candidate.count == 1 &&
                                               candidate.datatype == sensor_msgs::msg::PointField::FLOAT32;
                                      });
      if (field == cloud_message->fields.end()) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "Ignoring point cloud without readable XYZ fields");
        return;
      }
    }
    pcl::PointCloud<pcl::PointXYZ> parsed_xyz;
    try {
      pcl::fromROSMsg(*cloud_message, parsed_xyz);
    } catch (const std::exception &error) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "Ignoring unreadable point cloud: %s", error.what());
      return;
    }
    PointCloud::Ptr parsed(new PointCloud);
    parsed->points.reserve(parsed_xyz.points.size());
    for (const auto &point : parsed_xyz.points) {
      SCPointType converted;
      converted.x = point.x;
      converted.y = point.y;
      converted.z = point.z;
      converted.intensity = 0.0f;
      parsed->points.push_back(converted);
    }
    parsed->width = static_cast<std::uint32_t>(parsed->points.size());
    parsed->height = 1;
    parsed->is_dense = parsed_xyz.is_dense;
    const MappingScanFilterResult mapping_filter =
        filterMappingScan(*parsed, mapping_scan_filter_config_);
    const bool mapping_scan_informative = mapping_filter.accepted;
    PointCloud::Ptr observation_cloud =
        mapping_scan_informative
            ? mapping_filter.cloud
            : cropRange(*parsed, max_cloud_range_);
    if (!observation_cloud || observation_cloud->empty()) { return; }
    parsed = observation_cloud;
    bool keyframe_added = false;
    bool relocalization_required = false;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      bool anchored_new_session = false;
      if (fastlio_valid_ && !*fastlio_valid_) { return; }
      if (last_observation_ &&
          (stamp_sec == last_observation_->stamp_sec || cloud_stamp_sec == last_observation_->cloud_stamp_sec)) {
        return;
      }
      const double steady_now = steadySeconds();
      if (recovery_.waitingForFastlioReset()) { return; }
      if (recovery_.waitingForFastlioReady()) {
        if (!reset_request_ || !fastlio_valid_.value_or(false) || !reset_request_->service_accepted ||
            !last_observation_ || stamp_sec <= last_observation_->stamp_sec ||
            cloud_stamp_sec <= last_observation_->cloud_stamp_sec) {
          return;
        }
        if (!mapping_scan_informative) { return; }
        const PointCloud::Ptr anchor_cloud = voxelFilter(parsed, keyframe_voxel_size_);
        if (anchor_cloud->empty()) { return; }
        const gtsam::Pose3 anchor_pose = reset_request_->anchor_pose;
        const gtsam::Pose3 map_correction = reset_request_->map_correction;
        const std::uint64_t source_epoch = reset_epoch_;
        resetGraphLocked("FAST-LIO local map rebuilt after relocalization");
        keyframe_added = addKeyframeLocked(raw_pose, anchor_cloud, &anchor_pose);
        reset_request_.reset();
        bridge_drift_triggered_ = false;
        runtime_recovery_requested_ = false;
        bridge_drift_disagreement_m_ = 0.0;
        bridge_drift_magnitude_steady_sec_ = 0.0;
        recovery_.markOutputPending();
        // Move the already-built BEV for the old pose session before the epoch
        // discontinuity is announced. The new session is then anchored
        // directly in the corrected global map.
        publishMapCorrection(map_correction, source_epoch);
        bumpResetEpochLocked();
        anchored_new_session = true;
        RCLCPP_INFO(get_logger(),
                    "FAST-LIO local map anchored at global pose %.3f, %.3f, %.3f m; "
                    "published reset epoch %llu",
                    anchor_pose.x(), anchor_pose.y(), anchor_pose.z(),
                    static_cast<unsigned long long>(reset_epoch_));
      }
      if (!anchored_new_session && recovery_.waitingForOutput()) { recovery_.markRunning(); }
      if (resume_after_gap_ || (last_observation_ && !inputFreshLocked(steady_now))) {
        resume_after_gap_ = false;
        invalidateTrackingLocked();
      }
      if (!anchored_new_session) {
        bool should_make_keyframe =
            graph_->activeEmpty() && mapping_scan_informative;
        if (last_observation_) {
          const double dt = stamp_sec - last_observation_->stamp_sec;
          const PoseDelta step = poseDelta(last_observation_->pose, raw_pose);
          const bool timestamp_gap = dt < 0.0 || dt > max_input_gap_sec_;
          const bool pose_jump = step.translation > max_input_step_m_;
          if (timestamp_gap || pose_jump) {
            invalidateTrackingLocked();
            if (recovery_.isRunning()) {
              const std::string reason = "FAST-LIO input discontinuity: dt=" + std::to_string(dt) +
                                         " s, step=" + std::to_string(step.translation) + " m";
              if (!requestRecoveryLocked(reason)) {
                resetGraphLocked(reason);
                bumpResetEpochLocked();
                should_make_keyframe = true;
              }
            }
          } else if (recovery_.isRunning() && !should_make_keyframe) {
            const PoseDelta from_last_keyframe =
                poseDelta(graph_->newestRawPose(), raw_pose);
            should_make_keyframe =
                from_last_keyframe.translation >= keyframe_distance_ ||
                from_last_keyframe.rotation >= keyframe_angle_deg_ * kPi / 180.0;
          }
          if (!mapping_scan_informative) { should_make_keyframe = false; }
        }
        if (recovery_.isRunning()) {
          if (should_make_keyframe) {
            const PointCloud::Ptr keyframe_cloud = voxelFilter(parsed, keyframe_voxel_size_);
            keyframe_added = addKeyframeLocked(raw_pose, keyframe_cloud);
          }
        }
      }
      last_observation_.emplace(RawObservation{raw_pose, stamp_sec, cloud_stamp_sec, steady_now, parsed});
      recordMotionSampleLocked(steady_now, raw_pose);
      if (recovery_.needsRelocalization() && !motion_samples_.empty()) {
        RCLCPP_INFO_THROTTLE(
            get_logger(), *get_clock(), 1000,
            "Relocalization input window: samples=%zu span=%.3f s "
            "age=%.3f s",
            motion_samples_.size(),
            motion_samples_.back().steady_sec -
                motion_samples_.front().steady_sec,
            steady_now - last_observation_->receive_sec);
      }
      relocalization_required = recovery_.needsRelocalization();
      publishHealth(inputHealthyLocked(steady_now));
      if (!relocalization_required && !anchored_new_session) {
        nav_msgs::msg::Odometry output = *odom_message;
        output.header.frame_id = map_frame_;
        output.child_frame_id = output_child_frame_;
        const auto &correction = graph_->correction();
        writePose((correction ? *correction : gtsam::Pose3()) * raw_pose, output.pose.pose);
        // Serialize output with recovery and coordinate-epoch publication.
        odom_pub_->publish(output);
      }
    }
    if (relocalization_required) {
      wakeLoopWorker();
      return;
    }
    if (keyframe_added) {
      requestOptimization();
      wakeLoopWorker();
    }
  }
  bool pauseInputLocked() {
    if (resume_after_gap_) { return false; }
    resume_after_gap_ = true;
    invalidateTrackingLocked();
    return true;
  }
  void onFastlioHealth(const std_msgs::msg::Bool::ConstSharedPtr &message) {
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      fastlio_valid_ = message->data;
      if (!*fastlio_valid_) { pauseInputLocked(); }
      publishHealth(inputHealthyLocked(steadySeconds()));
    }
    if (!message->data) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                           "FAST-LIO reported invalid localization; SC-PGO health is paused");
    }
  }
  void healthTimerCallback() {
    bool timed_out = false;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      const double now_sec = steadySeconds();
      if (last_observation_ && !inputFreshLocked(now_sec)) { timed_out = pauseInputLocked(); }
      publishHealth(inputHealthyLocked(now_sec));
    }
    if (timed_out) {
      RCLCPP_WARN(get_logger(), "No synchronized LIO input for %.2f s; SC-PGO output paused", input_timeout_sec_);
    }
  }
  void statusTimerCallback() {
    if (status_pub_->get_subscription_count() == 0) { return; }
    std::string payload;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      PgoStatusSnapshot status;
      status.healthy = inputHealthyLocked(steadySeconds());
      status.active_keyframes = graph_->activeCount();
      status.max_active_keyframes = graph_->config().max_active_keyframes;
      status.global_keyframes = graph_->globalCount();
      status.max_global_keyframes = graph_->config().max_global_keyframes;
      status.keyframes_total = graph_->keyframeTotal();
      status.graph_variables = graph_->estimateSize();
      status.graph_factors = graph_->factorCount();
      status.graph_factor_slots = graph_->factorSlots();
      status.accepted_loops = accepted_loops_total_;
      status.active_loop_records = graph_->loopCount();
      status.reset_epoch = reset_epoch_;
      status.sc_candidates = scan_context_candidates_;
      status.icp_attempts = icp_attempts_;
      status.loop_consensus_pending = loop_consensus_.pendingCount();
      status.last_sc_candidate = last_scan_candidate_;
      status.last_sc_yaw_deg = last_scan_yaw_deg_;
      status.last_icp_fitness = last_loop_fitness_;
      status.last_loop_inlier_ratio = last_loop_inlier_ratio_;
      status.last_loop_residual_translation_m = last_loop_residual_translation_m_;
      status.last_loop_residual_rotation_deg = last_loop_residual_rotation_deg_;
      status.last_loop_decision = last_loop_decision_;
      status.last_loop_registration_method = last_loop_registration_method_;
      status.last_loop_yaw_deg = last_loop_yaw_deg_;
      if (!graph_->activeEmpty()) {
        const gtsam::Pose3 raw = graph_->newestRawPose();
        const auto &trusted_correction = graph_->correction();
        const gtsam::Pose3 corrected =
            (trusted_correction ? *trusted_correction : gtsam::Pose3()) * raw;
        const PoseDelta correction = poseDelta(raw, corrected);
        status.correction_translation_m = correction.translation;
        status.correction_rotation_deg = correction.rotation * 180.0 / kPi;
      }
      status.last_correction_change_translation_m = last_correction_change_translation_m_;
      status.last_correction_change_rotation_deg = last_correction_change_rotation_deg_;
      status.recovery_stage = static_cast<int>(recovery_.stage());
      status.fastlio_reset_epoch = fastlio_reset_epoch_.value_or(0);
      status.relocalization_attempts = relocalization_attempts_;
      status.relocalization_accepted = relocalization_accepted_;
      status.last_relocalization_candidate = last_relocalization_candidate_;
      status.last_relocalization_fitness = last_relocalization_fitness_;
      status.last_relocalization_inlier_ratio = last_relocalization_inlier_ratio_;
      status.last_relocalization_translation_m = last_relocalization_translation_m_;
      status.last_relocalization_rotation_deg = last_relocalization_rotation_deg_;
      status.last_relocalization_decision = recovery_.lastDecision();
      status.last_relocalization_registration_method =
          last_relocalization_registration_method_;
      payload = formatPgoStatus(status);
    }
    std_msgs::msg::String message;
    message.data = payload;
    status_pub_->publish(message);
  }
  void wakeLoopWorker() {
    {
      std::lock_guard<std::mutex> lock(loop_wake_mutex_);
      ++keyframe_serial_;
    }
    loop_wake_cv_.notify_one();
  }
  void requestOptimization() {
    {
      std::lock_guard<std::mutex> lock(optimization_mutex_);
      graph_dirty_ = true;
    }
    optimization_cv_.notify_one();
  }
  void loopWorker() {
    std::chrono::steady_clock::time_point next_detection = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point next_relocalization = std::chrono::steady_clock::now();
    while (!stop_.load(std::memory_order_acquire)) {
      if (recovery_.needsRelocalization()) {
        if (std::chrono::steady_clock::now() < next_relocalization) {
          std::this_thread::sleep_until(next_relocalization);
        }
        if (stop_.load(std::memory_order_acquire)) { return; }
        next_relocalization =
            std::chrono::steady_clock::now() +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(loop_detection_period_sec_));
        try {
          attemptRelocalization();
        } catch (const std::exception &error) {
          RCLCPP_ERROR(get_logger(),
                       "SC-PGO relocalization worker failed: %s",
                       error.what());
        }
        continue;
      }

      bool detect = false;
      {
        std::unique_lock<std::mutex> lock(loop_wake_mutex_);
        loop_wake_cv_.wait_for(
            lock, std::chrono::milliseconds(100), [this]() {
              return stop_.load(std::memory_order_acquire) ||
                     keyframe_serial_ > processed_keyframe_serial_ ||
                     recovery_.needsRelocalization();
            });
        if (stop_.load(std::memory_order_acquire)) { return; }
        if (recovery_.needsRelocalization()) {
          continue;
        }
        if (keyframe_serial_ <= processed_keyframe_serial_) {
          continue;
        }
        const auto now = std::chrono::steady_clock::now();
        if (next_detection > now) { continue; }
        detect = true;
        processed_keyframe_serial_ = keyframe_serial_;
      }
      try {
        const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(loop_detection_period_sec_));
        if (detect) {
          next_detection =
              std::chrono::steady_clock::now() + period;
          detectAndAddLoop();
        }
      } catch (const std::exception &error) {
        RCLCPP_ERROR(get_logger(),
                     "SC-PGO loop worker failed: %s", error.what());
      }
    }
  }
  void detectAndAddLoop() {
    std::size_t candidate_index = 0;
    std::size_t query_index = 0;
    std::uint64_t generation = 0;
    double yaw_radians = 0.0;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (graph_->activeEmpty() || resume_after_gap_ || !recovery_.isRunning()) { return; }
      query_index = graph_->newestKeyframeIndex();
      generation = graph_generation_;
      const ScanCandidate candidate = graph_->findLoopCandidate();
      if (candidate.failure == "history-mismatch") {
        RCLCPP_ERROR(get_logger(), "Scan Context history does not match global keyframe window");
        return;
      }
      if (candidate.failure == "scan-not-found") {
        loop_consensus_.reset();
        last_scan_candidate_ = -1;
        last_loop_decision_ = "scan-not-found";
        return;
      }
      if (!candidate.valid) {
        loop_consensus_.reset();
        last_loop_decision_ = candidate.failure.empty() ? "candidate-rejected" : candidate.failure;
        return;
      }
      candidate_index = candidate.keyframe_index;
      yaw_radians = candidate.yaw_radians;
      ++scan_context_candidates_;
      recordScanCandidateLocked(static_cast<std::int64_t>(candidate_index), yaw_radians);
      last_loop_decision_ = "icp-pending";
    }
    verifyAndAddLoop(generation, candidate_index, query_index, yaw_radians);
  }
  PointCloud::Ptr buildSubmapCloud(const SubmapView &view) const {
    PointCloud::Ptr combined(new PointCloud);
    for (const auto &item : view.clouds) {
      const PointCloud::Ptr transformed = transformCloud(*item.first, item.second);
      *combined += *transformed;
    }
    return voxelFilter(combined, icp_voxel_size_);
  }
  PointCloud::Ptr icpSource(const PointCloud::Ptr &keyframe_cloud) const {
    // The input has already been filtered at the keyframe resolution.
    if (!keyframe_cloud || keyframe_cloud->empty() || icp_voxel_size_ == keyframe_voxel_size_) return keyframe_cloud;
    return voxelFilter(keyframe_cloud, icp_voxel_size_);
  }
  bool snapshotLoopClouds(std::uint64_t generation, std::size_t candidate_index, std::size_t query_index,
                          gtsam::Pose3 &predicted_relative, gtsam::Pose3 &candidate_pose,
                          PointCloud::Ptr &source, PointCloud::Ptr &target) {
    SubmapView submap;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (generation != graph_generation_ || !recovery_.isRunning() ||
          graph_->hasAcceptedLoop(candidate_index, query_index) ||
          !graph_->snapshotLoop(candidate_index, query_index, predicted_relative, source, submap)) {
        return false;
      }
    }
    candidate_pose = submap.candidate_pose;
    source = icpSource(source);
    target = buildSubmapCloud(submap);
    return !source->empty() && !target->empty();
  }
  void verifyAndAddLoop(std::uint64_t generation, std::size_t candidate_index, std::size_t query_index,
                        double yaw_radians) {
    gtsam::Pose3 predicted_relative;
    gtsam::Pose3 candidate_pose;
    PointCloud::Ptr source;
    PointCloud::Ptr target;
    if (!snapshotLoopClouds(
            generation, candidate_index, query_index,
            predicted_relative, candidate_pose, source, target)) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      ++icp_attempts_;
    }
    const IcpAlignment alignment = alignCloudPair(source, target, alignmentSeeds(predicted_relative, yaw_radians),
                                                  icp_config_, loop_fitness_score_threshold_, loop_min_inlier_ratio_);
    const PoseDelta residual =
        alignment.accepted ? poseDelta(predicted_relative, alignment.relative_pose) : PoseDelta{};
    const gtsam::Pose3 consensus_residual =
        alignment.accepted ? predicted_relative.between(alignment.relative_pose) : gtsam::Pose3();
    const bool correction_too_large =
        alignment.accepted &&
        (residual.translation > loop_max_correction_translation_m_ ||
         residual.rotation >
             loop_max_correction_rotation_deg_ * kPi / 180.0);
    bool relocalization_requested = false;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (!recovery_.isRunning() || generation != graph_generation_ ||
          graph_->hasAcceptedLoop(candidate_index, query_index)) {
        return;
      }
      last_loop_fitness_ = alignment.fitness;
      last_loop_inlier_ratio_ = alignment.inlier_ratio;
      last_loop_decision_ = alignment.decision;
      last_loop_registration_method_ = registrationMethodName(alignment.method);
      if (!alignment.accepted) {
        loop_consensus_.reset();
        RCLCPP_DEBUG(get_logger(), "Rejected SC loop %zu <-> %zu: %s, fitness %.4f, inliers %.3f", candidate_index,
                     query_index, alignment.decision.c_str(), alignment.fitness, alignment.inlier_ratio);
        return;
      }
      const LoopConsensusResult consensus =
          loop_consensus_.observe(
              candidate_index, query_index, consensus_residual, candidate_pose);
      last_loop_decision_ = consensus.decision;
      if (!consensus.confirmed) {
        RCLCPP_DEBUG(get_logger(),
                     "Loop candidate %zu <-> %zu awaits consensus: %zu/%zu, "
                     "%s fitness %.4f, inliers %.3f",
                     candidate_index, query_index, consensus.observations,
                     loop_consensus_.config().confirmations, last_loop_registration_method_.c_str(),
                     alignment.fitness, alignment.inlier_ratio);
        return;
      }
      loop_consensus_.reset();
      last_loop_yaw_deg_ = yaw_radians * 180.0 / kPi;
      last_loop_residual_translation_m_ = residual.translation;
      last_loop_residual_rotation_deg_ = residual.rotation * 180.0 / kPi;
      if (correction_too_large) {
        last_loop_decision_ = "relocalization-required";
        relocalization_requested = requestRecoveryLocked(
            "consistent loop correction exceeded local bound: " +
            std::to_string(residual.translation) + " m / " +
            std::to_string(residual.rotation * 180.0 / kPi) + " deg");
        if (!relocalization_requested) { return; }
      } else {
        graph_->queueLoop(
            candidate_index, query_index, alignment.relative_pose,
            alignment.covariance);
        ++accepted_loops_total_;
      }
    }
    if (relocalization_requested) {
      RCLCPP_WARN(
          get_logger(),
          "Verified SC loop %zu <-> %zu requires global relocalization: "
          "residual %.3f m / %.1f deg",
          candidate_index, query_index, residual.translation,
          residual.rotation * 180.0 / kPi);
      wakeLoopWorker();
      return;
    }
    RCLCPP_INFO(get_logger(),
                "Accepted confirmed SC loop %zu <-> %zu: yaw shift %.1f deg, "
                "%s fitness %.4f, inliers %.3f, graph residual %.3f m / %.1f deg",
                candidate_index, query_index, yaw_radians * 180.0 / kPi,
                registrationMethodName(alignment.method), alignment.fitness, alignment.inlier_ratio,
                residual.translation, residual.rotation * 180.0 / kPi);
    requestOptimization();
  }
  void attemptRelocalization() {
    PointCloud::Ptr raw_cloud;
    gtsam::Pose3 raw_pose;
    double raw_stamp_sec = 0.0;
    std::uint64_t generation = 0;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (!recovery_.needsRelocalization() || !last_observation_) { return; }
      const RelocalizationStationaryResult stationary =
          stationaryResultLocked(steadySeconds());
      if (!stationary.ready) {
        recovery_.reject("not-stationary:" + stationary.reason);
        return;
      }
      if (recovery_.hasConsumedObservation(last_observation_->stamp_sec)) { return; }
      ++relocalization_attempts_;
      raw_cloud = last_observation_->cloud;
      raw_pose = last_observation_->pose;
      raw_stamp_sec = last_observation_->stamp_sec;
      generation = graph_generation_;
    }
    PointCloud::Ptr source = voxelFilter(raw_cloud, keyframe_voxel_size_);
    source = icpSource(source);
    if (!source || source->empty()) {
      std::lock_guard<std::mutex> lock(state_mutex_);
      recovery_.reject("empty-live-scan");
      return;
    }
    std::size_t candidate_index = 0;
    double yaw_radians = 0.0;
    gtsam::Pose3 predicted_global;
    SubmapView submap;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (!recovery_.needsRelocalization() || generation != graph_generation_ || graph_->empty()) { return; }
      const auto &correction = graph_->correction();
      predicted_global = (correction ? *correction : gtsam::Pose3()) * raw_pose;
      const ScanCandidate candidate = graph_->findRelocalizationCandidate(source);
      if (candidate.failure == "scan-not-found") {
        last_scan_candidate_ = -1;
        last_scan_yaw_deg_ = 0.0;
      }
      if (!candidate.valid) {
        recovery_.reject(candidate.failure == "out-of-window" ? "candidate-out-of-window" : candidate.failure);
        return;
      }
      candidate_index = candidate.keyframe_index;
      last_relocalization_candidate_ = static_cast<std::int64_t>(candidate_index);
      yaw_radians = candidate.yaw_radians;
      ++scan_context_candidates_;
      recordScanCandidateLocked(static_cast<std::int64_t>(candidate_index), yaw_radians);
      if (!graph_->snapshotHistory(candidate.offset, submap)) {
        recovery_.reject("empty-history-submap");
        return;
      }
    }
    PointCloud::Ptr target = buildSubmapCloud(submap);
    if (!target || target->empty()) {
      std::lock_guard<std::mutex> lock(state_mutex_);
      recovery_.reject("empty-history-submap");
      return;
    }
    const gtsam::Pose3 predicted_relative = submap.candidate_pose.between(predicted_global);
    const IcpAlignment alignment =
        alignCloudPair(source, target, alignmentSeeds(predicted_relative, yaw_radians), icp_config_,
                       relocalization_fitness_threshold_, relocalization_min_inlier_ratio_);
    gtsam::Pose3 map_current;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (!recovery_.needsRelocalization() || generation != graph_generation_) { return; }
      last_relocalization_fitness_ = alignment.fitness;
      last_relocalization_inlier_ratio_ = alignment.inlier_ratio;
      last_relocalization_registration_method_ = registrationMethodName(alignment.method);
      if (!alignment.accepted) {
        recovery_.reject(alignment.decision);
        return;
      }
      const double steady_now = steadySeconds();
      const RelocalizationStationaryResult stationary =
          stationaryResultLocked(steady_now);
      bool alignment_stationary = stationary.ready;
      std::string stationary_reason = stationary.reason;
      if (!alignment_stationary &&
          stationary.reason == "raw-window-too-short" &&
          last_observation_ && inputFreshLocked(steady_now) &&
          !resume_after_gap_ && (!fastlio_valid_ || *fastlio_valid_)) {
        const PoseDelta alignment_motion =
            poseDelta(raw_pose, last_observation_->pose);
        const RelocalizationChassisStationaryResult chassis =
            evaluateRelocalizationChassisStationary(
                stationaryConfigLocked(), steady_now,
                chassis_speed_samples_);
        alignment_stationary =
            alignment_motion.translation <=
                relocalization_stationary_translation_m_ &&
            alignment_motion.rotation <=
                relocalization_stationary_rotation_deg_ * kPi / 180.0 &&
            chassis.accepted;
        if (!alignment_stationary) {
          if (alignment_motion.translation >
                  relocalization_stationary_translation_m_ ||
              alignment_motion.rotation >
                  relocalization_stationary_rotation_deg_ * kPi / 180.0) {
            stationary_reason = "raw-pose-moving";
          } else {
            stationary_reason = chassis.reason;
          }
        }
      }
      if (!alignment_stationary) {
        recovery_.reject("stale-or-moving-during-alignment:" +
                         stationary_reason);
        return;
      }
      map_current = submap.candidate_pose * alignment.relative_pose;
      const bool consensus_reached = recovery_.appendHypothesis(
          raw_stamp_sec, map_current, static_cast<std::size_t>(relocalization_consensus_count_),
          relocalization_consensus_translation_m_,
          relocalization_consensus_rotation_deg_ * kPi / 180.0,
          static_cast<std::int64_t>(candidate_index),
          relocalization_consensus_min_span_sec_,
          relocalization_consensus_candidate_index_delta_);
      if (!consensus_reached) {
        recovery_.setDecision("consensus-pending");
        RCLCPP_DEBUG(get_logger(),
                     "Relocalization hypothesis accepted; waiting for %d consistent "
                     "stationary observations over at least %.2f s",
                     relocalization_consensus_count_,
                     relocalization_consensus_min_span_sec_);
        return;
      }
      const PoseDelta correction = poseDelta(predicted_global, map_current);
      last_relocalization_translation_m_ = correction.translation;
      last_relocalization_rotation_deg_ = correction.rotation * 180.0 / kPi;
      const bool drift_evidence_fresh =
          bridge_drift_magnitude_steady_sec_ > 0.0 &&
          steady_now >= bridge_drift_magnitude_steady_sec_ &&
          steady_now - bridge_drift_magnitude_steady_sec_ <=
              relocalization_drift_evidence_max_age_sec_;
      RelocalizationRuntimeGateConfig gate_config;
      gate_config.max_translation_m =
          relocalization_runtime_max_correction_translation_m_;
      gate_config.max_rotation_rad =
          relocalization_runtime_max_correction_rotation_deg_ * kPi / 180.0;
      gate_config.drift_consistency_factor =
          relocalization_drift_consistency_factor_;
      gate_config.drift_consistency_margin_m =
          relocalization_drift_consistency_margin_m_;
      const RelocalizationRuntimeGateResult gate =
          evaluateRuntimeRelocalizationCorrection(
              gate_config, correction, runtime_recovery_requested_,
              bridge_drift_triggered_, drift_evidence_fresh,
              bridge_drift_disagreement_m_);
      if (!gate.accepted) {
        recovery_.reject(gate.decision);
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 1000,
            "Rejected runtime relocalization correction %.3f m / %.1f deg "
            "at keyframe %zu: %s (allowed translation %.3f m, "
            "bridge disagreement %.3f m)",
            correction.translation,
            correction.rotation * 180.0 / kPi,
            candidate_index, gate.decision.c_str(),
            gate.allowed_translation_m, bridge_drift_disagreement_m_);
        return;
      }
      if (!fastlio_reset_client_->service_is_ready()) {
        recovery_.reject("reset-service-unavailable");
        return;
      }
      if (!fastlio_reset_epoch_.has_value()) {
        recovery_.reject("reset-epoch-unavailable");
        return;
      }
      const gtsam::Pose3 map_correction = map_current * predicted_global.inverse();
      reset_request_.emplace(
          FastlioResetRequest{map_current, map_correction, *fastlio_reset_epoch_, false});
      recovery_.markResetRequested();
      ++relocalization_accepted_;
    }
    auto request = std::make_shared<std_srvs::srv::Trigger::Request>();
    try {
      fastlio_reset_client_->async_send_request(
          request,
          [this](rclcpp::Client<std_srvs::srv::Trigger>::SharedFuture future) { onFastlioResetResponse(future); });
    } catch (const std::exception &) {
      std::lock_guard<std::mutex> lock(state_mutex_);
      markFastlioResetFailedLocked();
      throw;
    }
    RCLCPP_WARN(get_logger(),
                "Live-scan relocalization accepted at global keyframe %zu: "
                "pose %.3f, %.3f, %.3f m, fitness %.4f, inliers %.3f; "
                "requesting FAST-LIO local-map reset",
                candidate_index, map_current.x(), map_current.y(), map_current.z(), alignment.fitness,
                alignment.inlier_ratio);
  }
  void optimizationWorker() {
    while (!stop_.load(std::memory_order_acquire)) {
      {
        std::unique_lock<std::mutex> lock(optimization_mutex_);
        optimization_cv_.wait(lock, [this]() { return stop_.load(std::memory_order_acquire) || graph_dirty_; });
        if (stop_.load(std::memory_order_acquire)) { return; }
        graph_dirty_ = false;
      }
      try {
        runOptimization();
      } catch (const std::exception &error) {
        bool wake_recovery = false;
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          const std::string reason = std::string("GTSAM fixed-lag update failed: ") + error.what();
          resetGraphLocked(reason);
          wake_recovery = requestRecoveryLocked(reason);
          if (!wake_recovery) { bumpResetEpochLocked(); }
        }
        if (wake_recovery) { wakeLoopWorker(); }
        RCLCPP_ERROR(get_logger(), "GTSAM fixed-lag update failed: %s", error.what());
      }
    }
  }
  void runOptimization() {
    bool correction_changed = false;
    bool relocalization_requested = false;
    std::uint64_t published_reset_epoch = 0;
    std::optional<gtsam::Pose3> map_correction;
    std::uint64_t map_correction_epoch = 0;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (!recovery_.isRunning()) { return; }
      if (!graph_->hasPendingUpdate()) { return; }
      const gtsam::Pose3 new_correction = graph_->optimize();
      ++map_revision_;
      publishLoopMarkersLocked();
      const auto &previous_correction = graph_->correction();
      if (previous_correction) {
        const gtsam::Pose3 &reference_raw =
            last_observation_ ? last_observation_->pose : graph_->newestRawPose();
        const PoseDelta change =
            poseDelta(*previous_correction * reference_raw, new_correction * reference_raw);
        last_correction_change_translation_m_ = change.translation;
        last_correction_change_rotation_deg_ = change.rotation * 180.0 / kPi;
        const bool exceeds_gate = change.translation >= pose_reset_translation_m_ ||
                                  change.rotation >= pose_reset_rotation_deg_ * kPi / 180.0;
        if (exceeds_gate && relocalization_enabled_ &&
            requestRecoveryLocked(
                "loop correction exceeded the continuity gate: " + std::to_string(change.translation) + " m / " +
                std::to_string(change.rotation * 180.0 / kPi) + " deg")) {
          relocalization_requested = true;
        } else {
          graph_->commitCorrection(new_correction);
          map_correction = new_correction * previous_correction->inverse();
          map_correction_epoch = reset_epoch_;
          if (exceeds_gate) {
            correction_changed = true;
            bumpResetEpochLocked();
            published_reset_epoch = reset_epoch_;
          }
        }
      } else {
        graph_->commitCorrection(new_correction);
      }
    }
    if (relocalization_requested) { wakeLoopWorker(); }
    if (map_correction) {
      publishMapCorrection(*map_correction, map_correction_epoch);
    }
    if (correction_changed) {
      RCLCPP_INFO(get_logger(), "SC-PGO correction exceeded reset gate; published reset epoch %llu",
                  static_cast<unsigned long long>(published_reset_epoch));
    }
  }
  std::string input_odom_topic_;
  std::string input_cloud_topic_;
  std::string input_health_topic_;
  std::string drift_signal_topic_;
  std::string drift_magnitude_topic_;
  std::string chassis_speed_topic_;
  std::string fastlio_reset_service_;
  std::string fastlio_reset_epoch_topic_;
  std::string output_odom_topic_;
  std::string reset_epoch_topic_;
  std::string map_correction_topic_;
  std::string health_topic_;
  std::string status_topic_;
  std::string loop_marker_topic_;
  std::string save_map_service_;
  std::string persistent_map_path_;
  std::string map_frame_;
  std::string output_child_frame_;
  double keyframe_distance_{0.5};
  double keyframe_angle_deg_{10.0};
  double keyframe_voxel_size_{0.4};
  double max_cloud_range_{25.0};
  double icp_voxel_size_{0.4};
  IcpRegistrationConfig icp_config_;
  double loop_fitness_score_threshold_{0.05};
  double loop_min_inlier_ratio_{0.45};
  double loop_max_correction_translation_m_{2.0};
  double loop_max_correction_rotation_deg_{20.0};
  double loop_detection_period_sec_{1.0};
  MappingScanFilterConfig mapping_scan_filter_config_;
  LoopConsensusGate loop_consensus_;
  bool persistent_map_load_enabled_{false};
  bool persistent_map_save_enabled_{false};
  bool startup_relocalization_required_{false};
  double input_timeout_sec_{0.6};
  double max_input_position_m_{1000.0};
  double max_input_step_m_{3.0};
  double max_input_gap_sec_{2.0};
  double pose_reset_translation_m_{0.25};
  double pose_reset_rotation_deg_{5.0};
  bool relocalization_enabled_{true};
  double relocalization_fitness_threshold_{0.04};
  double relocalization_min_inlier_ratio_{0.55};
  int relocalization_consensus_count_{2};
  double relocalization_consensus_translation_m_{0.20};
  double relocalization_consensus_rotation_deg_{3.0};
  double relocalization_consensus_min_span_sec_{1.5};
  std::size_t relocalization_consensus_candidate_index_delta_{2};
  double relocalization_runtime_max_correction_translation_m_{1.20};
  double relocalization_runtime_max_correction_rotation_deg_{10.0};
  double relocalization_drift_consistency_factor_{1.50};
  double relocalization_drift_consistency_margin_m_{0.35};
  double relocalization_drift_evidence_max_age_sec_{1.0};
  double relocalization_stationary_window_sec_{0.8};
  double relocalization_stationary_translation_m_{0.03};
  double relocalization_stationary_rotation_deg_{1.5};
  double relocalization_stationary_chassis_speed_mps_{0.05};
  double chassis_speed_max_age_sec_{0.30};
  std::atomic<bool> stop_{false};
  mutable std::mutex state_mutex_;
  std::mutex loop_wake_mutex_;
  std::mutex optimization_mutex_;
  std::condition_variable loop_wake_cv_;
  std::condition_variable optimization_cv_;
  bool graph_dirty_{false};
  std::uint64_t keyframe_serial_{0};
  std::uint64_t processed_keyframe_serial_{0};
  std::unique_ptr<PoseGraph> graph_;
  bool loop_marker_visible_{false};
  std::size_t accepted_loops_total_{0};
  std::uint64_t map_revision_{0};
  std::uint64_t saved_map_revision_{0};
  std::uint64_t graph_generation_{0};
  std::optional<RawObservation> last_observation_;
  std::deque<MotionSample> motion_samples_;
  std::deque<ChassisSpeedSample> chassis_speed_samples_;
  double bridge_drift_disagreement_m_{0.0};
  double bridge_drift_magnitude_steady_sec_{0.0};
  bool bridge_drift_triggered_{false};
  bool runtime_recovery_requested_{false};
  std::optional<bool> fastlio_valid_;
  bool resume_after_gap_{false};
  bool last_reported_health_{false};
  std::uint64_t reset_epoch_{0};
  RelocalizationRecovery recovery_;
  std::optional<FastlioResetRequest> reset_request_;
  std::optional<std::uint64_t> fastlio_reset_epoch_;
  std::size_t relocalization_attempts_{0};
  std::size_t relocalization_accepted_{0};
  std::size_t scan_context_candidates_{0};
  std::size_t icp_attempts_{0};
  std::int64_t last_scan_candidate_{-1};
  std::int64_t last_relocalization_candidate_{-1};
  double last_scan_yaw_deg_{0.0};
  double last_loop_yaw_deg_{0.0};
  double last_loop_fitness_{0.0};
  double last_loop_inlier_ratio_{0.0};
  double last_loop_residual_translation_m_{0.0};
  double last_loop_residual_rotation_deg_{0.0};
  std::string last_loop_decision_{"waiting"};
  std::string last_loop_registration_method_{"none"};
  double last_correction_change_translation_m_{0.0};
  double last_correction_change_rotation_deg_{0.0};
  double last_relocalization_fitness_{0.0};
  double last_relocalization_inlier_ratio_{0.0};
  double last_relocalization_translation_m_{0.0};
  double last_relocalization_rotation_deg_{0.0};
  std::string last_relocalization_registration_method_{"none"};
  message_filters::Subscriber<nav_msgs::msg::Odometry> odom_sub_;
  message_filters::Subscriber<sensor_msgs::msg::PointCloud2> cloud_sub_;
  std::shared_ptr<message_filters::Synchronizer<ApproximateTimePolicy>> synchronizer_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr input_health_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr drift_signal_sub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr drift_magnitude_sub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr chassis_speed_sub_;
  rclcpp::Subscription<std_msgs::msg::UInt64>::SharedPtr fastlio_reset_epoch_sub_;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr fastlio_reset_client_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr save_map_service_server_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<std_msgs::msg::UInt64>::SharedPtr reset_epoch_pub_;
  rclcpp::Publisher<geometry_msgs::msg::TransformStamped>::SharedPtr map_correction_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr health_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr loop_marker_pub_;
  rclcpp::TimerBase::SharedPtr health_timer_;
  rclcpp::TimerBase::SharedPtr status_timer_;
  std::thread loop_thread_;
  std::thread optimization_thread_;
};
} // namespace lio_sc_pgo
int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<lio_sc_pgo::LioScPgoNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}

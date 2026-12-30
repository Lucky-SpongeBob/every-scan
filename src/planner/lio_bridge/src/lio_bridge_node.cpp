#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "bridge_core.hpp"
#include "builtin_interfaces/msg/time.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/float32.hpp"
#include "std_msgs/msg/u_int64.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2/LinearMath/Vector3.h"
#include "tf2_ros/transform_broadcaster.h"
#ifdef LIO_BRIDGE_HAS_UNITREE_GO
#include "unitree_go/msg/sport_mode_state.hpp"
#endif
namespace lio_bridge {
constexpr bool sportVelocitySupported() noexcept {
#ifdef LIO_BRIDGE_HAS_UNITREE_GO
  return true;
#else
  return false;
#endif
}
class LioBridge : public rclcpp::Node {
public:
  LioBridge() : Node("lio_bridge") {
    VelocityEstimatorConfig velocity_config;
    VelocityDriftConfig drift_config;
    odom_topic_ = declare_parameter<std::string>("odom_topic", "/Odometry");
    cloud_topic_ = declare_parameter<std::string>("cloud_topic", "/cloud_registered_body");
    input_health_topic_ = declare_parameter<std::string>("input_health_topic", "");
    input_pose_reset_topic_ = declare_parameter<std::string>("input_pose_reset_topic", "/LIO/pgo/pose_reset_epoch");
    output_health_topic_ = declare_parameter<std::string>("output_health_topic", "/LIO/health");
    output_pose_reset_topic_ = declare_parameter<std::string>("output_pose_reset_topic", "/LIO/pose_reset_epoch");
    drift_signal_topic_ = declare_parameter<std::string>("drift_signal_topic", "/LIO/bridge/drift");
    drift_magnitude_topic_ =
        declare_parameter<std::string>("drift_magnitude_topic", "/LIO/bridge/drift_disagreement_m");
    chassis_speed_topic_ = declare_parameter<std::string>("chassis_speed_topic", "/LIO/bridge/chassis_speed");
    secondary_cloud_enabled_ = declare_parameter<bool>("secondary_cloud_enabled", true);
    secondary_cloud_topic_ = declare_parameter<std::string>("secondary_cloud_topic", "/utlidar/cloud_base");
    secondary_cloud_max_age_ = declare_parameter<double>("secondary_cloud_max_age", 0.20);
    const auto secondary_transform_x = declare_parameter<double>("secondary_transform_x", 0.0);
    const auto secondary_transform_y = declare_parameter<double>("secondary_transform_y", 0.0);
    const auto secondary_transform_z = declare_parameter<double>("secondary_transform_z", 0.0);
    const auto secondary_transform_roll_deg = declare_parameter<double>("secondary_transform_roll_deg", 0.0);
    const auto secondary_transform_pitch_deg = declare_parameter<double>("secondary_transform_pitch_deg", 0.0);
    const auto secondary_transform_yaw_deg = declare_parameter<double>("secondary_transform_yaw_deg", 0.0);
    output_vehicle_topic_ = declare_parameter<std::string>("output_vehicle_topic", "/LIO/odom_vehicle");
    output_imu_topic_ = declare_parameter<std::string>("output_imu_topic", "/LIO/odom_imu");
    output_cloud_topic_ = declare_parameter<std::string>("output_cloud_topic", "/LIO/clouds_lidar");
    cloud_min_z_ = declare_parameter<double>("cloud_min_z", -std::numeric_limits<double>::infinity());
    cloud_max_z_ = declare_parameter<double>("cloud_max_z", std::numeric_limits<double>::infinity());
    cloud_min_range_m_ = declare_parameter<double>("cloud_min_range_m", 0.20);
    cloud_max_range_m_ = declare_parameter<double>("cloud_max_range_m", 20.0);
    output_frame_id_ = declare_parameter<std::string>("output_frame_id", "world");
    output_child_frame_id_ = declare_parameter<std::string>("output_child_frame_id", "base");
    velocity_config.window_sec = declare_parameter<double>("velocity_window_sec", 1.0);
    velocity_config.max_speed = declare_parameter<double>("max_velocity", 2.0);
    velocity_config.deadband = declare_parameter<double>("velocity_deadband", 0.12);
    velocity_config.max_gap_sec = declare_parameter<double>("max_timestamp_gap_sec", 0.25);
    health_timeout_sec_ = declare_parameter<double>("health_timeout_sec", 0.6);
    max_pose_magnitude_m_ = declare_parameter<double>("max_pose_magnitude_m", 1000.0);
    max_step_distance_m_ = declare_parameter<double>("max_step_distance_m", 3.0);
    max_step_speed_mps_ = declare_parameter<double>("max_step_speed_mps", 4.0);
    sport_velocity_enabled_ = declare_parameter<bool>("sport_velocity_enabled", true);
    sport_velocity_topic_ = declare_parameter<std::string>("sport_velocity_topic", "/sportmodestate");
    sport_velocity_max_age_sec_ = declare_parameter<double>("sport_velocity_max_age_sec", 0.30);
    drift_config.leak_time_constant_sec = declare_parameter<double>("drift_leak_time_constant_sec", 6.0);
    drift_config.confirm_distance_m = declare_parameter<double>("drift_confirm_distance_m", 0.35);
    drift_config.max_update_gap_sec = declare_parameter<double>("drift_max_update_gap_sec", 0.50);
    drift_settle_after_reset_sec_ = declare_parameter<double>("drift_settle_after_reset_sec", 4.0);
    const auto alignment_x = declare_parameter<double>("world_alignment_x", 0.0);
    const auto alignment_y = declare_parameter<double>("world_alignment_y", 0.0);
    const auto alignment_z = declare_parameter<double>("world_alignment_z", 0.0);
    const auto alignment_w = declare_parameter<double>("world_alignment_w", 1.0);
    const bool align_base_on_start = declare_parameter<bool>("align_base_on_start", true);
    const auto imu_to_base_x = declare_parameter<double>("imu_to_base_x", 0.0);
    const auto imu_to_base_y = declare_parameter<double>("imu_to_base_y", 0.0);
    const auto imu_to_base_z = declare_parameter<double>("imu_to_base_z", 0.0);
    const auto imu_to_base_w = declare_parameter<double>("imu_to_base_w", 1.0);
    if (velocity_config.window_sec <= 0.0 || velocity_config.max_speed <= 0.0 || velocity_config.deadband < 0.0 ||
        velocity_config.deadband >= velocity_config.max_speed || velocity_config.max_gap_sec <= 0.0) {
      throw std::invalid_argument("velocity and timestamp-gap parameters must be positive");
    }
    if (cloud_min_z_ >= cloud_max_z_) throw std::invalid_argument("cloud_min_z must be smaller than cloud_max_z");
    if (!std::isfinite(cloud_min_range_m_) || !std::isfinite(cloud_max_range_m_) ||
        cloud_min_range_m_ <= 0.0 || cloud_max_range_m_ <= cloud_min_range_m_) {
      throw std::invalid_argument("cloud range limits must be finite and ordered");
    }
    if (secondary_cloud_max_age_ <= 0.0) throw std::invalid_argument("secondary_cloud_max_age must be positive");
    if (health_timeout_sec_ <= 0.0 || max_pose_magnitude_m_ <= 0.0 || max_step_distance_m_ <= 0.0 ||
        max_step_speed_mps_ <= 0.0) {
      throw std::invalid_argument("LIO health and discontinuity limits must be positive");
    }
    if (sport_velocity_max_age_sec_ <= 0.0 || drift_config.leak_time_constant_sec <= 0.0 ||
        drift_config.confirm_distance_m <= 0.0 || drift_config.max_update_gap_sec <= 0.0 ||
        drift_settle_after_reset_sec_ < 0.0 ||
        !std::isfinite(sport_velocity_max_age_sec_) || !std::isfinite(drift_config.leak_time_constant_sec) ||
        !std::isfinite(drift_config.confirm_distance_m) || !std::isfinite(drift_config.max_update_gap_sec) ||
        !std::isfinite(drift_settle_after_reset_sec_)) {
      throw std::invalid_argument("sport velocity and drift guard parameters must be positive");
    }
    world_alignment_ = tf2::Quaternion(alignment_x, alignment_y, alignment_z, alignment_w);
    if (!std::isfinite(world_alignment_.length()) || world_alignment_.length() < 1e-9) {
      throw std::invalid_argument("world alignment quaternion must be finite and non-zero");
    }
    world_alignment_.normalize();
    const tf2::Quaternion configured_imu_to_base(imu_to_base_x, imu_to_base_y, imu_to_base_z, imu_to_base_w);
    if (!std::isfinite(configured_imu_to_base.length()) || configured_imu_to_base.length() < 1e-9) {
      throw std::invalid_argument("IMU-to-base quaternion must be finite and non-zero");
    }
    if (!align_base_on_start) {
      fixed_imu_to_base_ = configured_imu_to_base.normalized();
    }
    velocity_estimator_ = VelocityEstimator(std::move(velocity_config));
    velocity_drift_guard_ = VelocityDriftGuard(std::move(drift_config));
    constexpr double kPi = 3.14159265358979323846;
    secondary_transform_.translation =
        tf2::Vector3(secondary_transform_x, secondary_transform_y, secondary_transform_z);
    secondary_transform_.rotation.setRPY(secondary_transform_roll_deg * kPi / 180.0,
                                         secondary_transform_pitch_deg * kPi / 180.0,
                                         secondary_transform_yaw_deg * kPi / 180.0);
    // Keep the real-time bridge on the newest samples. Deep input queues
    // accumulate stale LIO data when the transport is busy.
    const auto odom_input_qos = rclcpp::QoS(rclcpp::KeepLast(2)).best_effort();
    const auto cloud_input_qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort();
    const auto secondary_cloud_input_qos = rclcpp::QoS(rclcpp::KeepLast(2)).reliable();
    const auto odom_output_qos = rclcpp::QoS(rclcpp::KeepLast(20)).best_effort();
    const auto cloud_output_qos = rclcpp::QoS(rclcpp::KeepLast(5)).best_effort();
    const auto latched_qos = rclcpp::QoS(1).reliable().transient_local();
    const auto speed_output_qos = rclcpp::QoS(5).reliable();
    const auto odom_callback_group = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    const auto cloud_callback_group = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    const auto secondary_cloud_callback_group = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    const auto sport_velocity_callback_group = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    rclcpp::SubscriptionOptions odom_options;
    odom_options.callback_group = odom_callback_group;
    rclcpp::SubscriptionOptions cloud_options;
    cloud_options.callback_group = cloud_callback_group;
    rclcpp::SubscriptionOptions secondary_cloud_options;
    secondary_cloud_options.callback_group = secondary_cloud_callback_group;
    rclcpp::SubscriptionOptions sport_velocity_options;
    sport_velocity_options.callback_group = sport_velocity_callback_group;
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        odom_topic_, odom_input_qos, [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) { onOdom(msg); },
        odom_options);
    if (!input_health_topic_.empty()) {
      input_health_ok_.store(false, std::memory_order_relaxed);
      input_health_sub_ = create_subscription<std_msgs::msg::Bool>(
          input_health_topic_, latched_qos, [this](std_msgs::msg::Bool::ConstSharedPtr msg) {
            input_health_ok_.store(msg->data, std::memory_order_relaxed);
            updateHealth();
          });
    }
    input_pose_reset_sub_ = create_subscription<std_msgs::msg::UInt64>(
        input_pose_reset_topic_, latched_qos,
        [this](std_msgs::msg::UInt64::ConstSharedPtr msg) { onInputPoseReset(msg); });
    cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        cloud_topic_, cloud_input_qos, [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) { onCloud(msg); },
        cloud_options);
    if (secondary_cloud_enabled_) {
      secondary_cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
          secondary_cloud_topic_, secondary_cloud_input_qos,
          [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) { onSecondaryCloud(msg); },
          secondary_cloud_options);
    }
#ifdef LIO_BRIDGE_HAS_UNITREE_GO
    if (sport_velocity_enabled_) {
      sport_velocity_sub_ = create_subscription<unitree_go::msg::SportModeState>(
          sport_velocity_topic_, rclcpp::QoS(rclcpp::KeepLast(1)).best_effort(),
          [this](unitree_go::msg::SportModeState::ConstSharedPtr message) { onSportVelocity(message); },
          sport_velocity_options);
    }
#endif
    vehicle_pub_ = create_publisher<nav_msgs::msg::Odometry>(output_vehicle_topic_, odom_output_qos);
    imu_pub_ = create_publisher<nav_msgs::msg::Odometry>(output_imu_topic_, odom_output_qos);
    cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(output_cloud_topic_, cloud_output_qos);
    output_health_pub_ = create_publisher<std_msgs::msg::Bool>(output_health_topic_, latched_qos);
    output_pose_reset_pub_ = create_publisher<std_msgs::msg::UInt64>(output_pose_reset_topic_, latched_qos);
    drift_pub_ = create_publisher<std_msgs::msg::Bool>(drift_signal_topic_, latched_qos);
    drift_magnitude_pub_ =
        create_publisher<std_msgs::msg::Float32>(drift_magnitude_topic_, latched_qos);
    chassis_speed_pub_ = create_publisher<std_msgs::msg::Float32>(chassis_speed_topic_, speed_output_qos);
    std_msgs::msg::Bool initial_false;
    initial_false.data = false;
    output_health_pub_->publish(initial_false);
    drift_pub_->publish(initial_false);
    publishDriftMagnitude();
    std_msgs::msg::UInt64 initial_reset;
    initial_reset.data = 0;
    output_pose_reset_pub_->publish(initial_reset);
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
    stats_timer_ = create_wall_timer(std::chrono::seconds(1), [this]() { logStats(); });
    health_timer_ = create_wall_timer(std::chrono::milliseconds(100), [this]() { updateHealth(); });
    drift_magnitude_timer_ =
        create_wall_timer(std::chrono::milliseconds(100),
                          [this]() { publishDriftMagnitude(); });
    RCLCPP_INFO(get_logger(),
                "LIO bridge ready: odom=%s, cloud=%s, secondary_cloud=%s, "
                "input health=%s, output frame=%s child=%s, "
                "world alignment=(%.6f, %.6f, %.6f, %.6f)",
                odom_topic_.c_str(), cloud_topic_.c_str(),
                secondary_cloud_enabled_ ? secondary_cloud_topic_.c_str() : "disabled",
                input_health_topic_.empty() ? "watchdog-only" : input_health_topic_.c_str(), output_frame_id_.c_str(),
                output_child_frame_id_.c_str(), world_alignment_.x(), world_alignment_.y(), world_alignment_.z(),
                world_alignment_.w());
    if (sport_velocity_enabled_) {
      if (sportVelocitySupported()) {
        RCLCPP_INFO(get_logger(),
                    "Drift guard ready: sport velocity=%s, max age=%.2f s, "
                    "leak tau=%.2f s, confirm displacement=%.2f m, "
                    "settle after reset=%.2f s",
                    sport_velocity_topic_.c_str(), sport_velocity_max_age_sec_,
                    velocity_drift_guard_.config().leak_time_constant_sec,
                    velocity_drift_guard_.config().confirm_distance_m,
                    drift_settle_after_reset_sec_);
      } else {
        RCLCPP_WARN(get_logger(), "Sport velocity drift guard disabled: this binary was built "
                                  "without unitree_go");
      }
    }
    if (secondary_cloud_enabled_) {
      RCLCPP_INFO(get_logger(),
                  "L1 transform: xyz=(%.6f, %.6f, %.6f) m, "
                  "rpy=(%.5f, %.5f, %.5f) deg",
                  secondary_transform_x, secondary_transform_y, secondary_transform_z, secondary_transform_roll_deg,
                  secondary_transform_pitch_deg, secondary_transform_yaw_deg);
    }
  }

private:
  bool sourceFresh() const {
    const double last = last_valid_odom_receive_sec_.load(std::memory_order_relaxed);
    return last > 0.0 && now().seconds() - last <= health_timeout_sec_;
  }
  bool outputHealthy() const {
    return !drift_latched_.load(std::memory_order_relaxed) && pose_quality_ok_.load(std::memory_order_relaxed) &&
           sourceFresh() && input_health_ok_.load(std::memory_order_relaxed);
  }
  void publishDriftMagnitude() {
    const double disagreement =
        drift_disagreement_m_.load(std::memory_order_relaxed);
    std_msgs::msg::Float32 message;
    message.data =
        std::isfinite(disagreement) && disagreement >= 0.0
            ? static_cast<float>(disagreement)
            : 0.0f;
    drift_magnitude_pub_->publish(message);
  }
  void updateHealth() {
    std::lock_guard<std::mutex> lock(health_mutex_);
    const bool healthy = outputHealthy();
    const bool previous = output_healthy_.exchange(healthy, std::memory_order_acq_rel);
    if (healthy == previous) { return; }
    std_msgs::msg::Bool message;
    message.data = healthy;
    output_health_pub_->publish(message);
    if (healthy) {
      RCLCPP_INFO(get_logger(), "LIO health restored");
    } else {
      RCLCPP_WARN(get_logger(), "LIO health lost; SCAN LIO outputs are paused");
    }
  }
  bool setDriftLatched(bool latched) {
    pose_quality_ok_.store(false, std::memory_order_relaxed);
    const bool previous = drift_latched_.exchange(latched, std::memory_order_relaxed);
    if (previous != latched) {
      std_msgs::msg::Bool message;
      message.data = latched;
      drift_pub_->publish(message);
    }
    updateHealth();
    return previous;
  }
  void onInputPoseReset(const std_msgs::msg::UInt64::ConstSharedPtr &msg) {
    std::lock_guard<std::mutex> lock(pose_state_mutex_);
    if (last_input_pose_reset_epoch_ && msg->data == *last_input_pose_reset_epoch_) { return; }
    const bool had_drift_fault = setDriftLatched(false);
    last_input_pose_reset_epoch_ = msg->data;
    velocity_estimator_.reset();
    velocity_drift_guard_.reset();
    drift_disagreement_m_.store(0.0, std::memory_order_relaxed);
    drift_lio_speed_mps_.store(0.0, std::memory_order_relaxed);
    drift_sport_speed_mps_.store(0.0, std::memory_order_relaxed);
    drift_settle_until_.store(now().seconds() + drift_settle_after_reset_sec_,
                              std::memory_order_relaxed);
    clearSportVelocityHistory();
    last_accepted_pose_.reset();
    const auto output_epoch = ++output_pose_reset_epoch_;
    std_msgs::msg::UInt64 output;
    output.data = output_epoch;
    output_pose_reset_pub_->publish(output);
    RCLCPP_INFO(get_logger(),
                "Accepted LIO pose reset epoch %llu -> output epoch %llu "
                "(drift_fault_cleared=%s)",
                static_cast<unsigned long long>(msg->data), static_cast<unsigned long long>(output_epoch),
                had_drift_fault ? "true" : "false");
  }
#ifdef LIO_BRIDGE_HAS_UNITREE_GO
  void onSportVelocity(const unitree_go::msg::SportModeState::ConstSharedPtr &message) {
    std::array<double, 3> body_velocity{static_cast<double>(message->velocity[0]),
                                        static_cast<double>(message->velocity[1]),
                                        static_cast<double>(message->velocity[2])};
    if (!std::isfinite(body_velocity[0]) || !std::isfinite(body_velocity[1]) || !std::isfinite(body_velocity[2])) {
      rejected_sport_velocities_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    // SC-PGO needs the orientation-independent speed magnitude to recognize a
    // stationary robot while it waits for relocalization. That startup path
    // runs before any LIO pose exists, so it cannot depend on IMU alignment.
    std_msgs::msg::Float32 chassis_speed;
    chassis_speed.data = static_cast<float>(std::hypot(body_velocity[0], body_velocity[1]));
    chassis_speed_pub_->publish(chassis_speed);
    sport_velocity_rx_.fetch_add(1, std::memory_order_relaxed);

    tf2::Quaternion base_rotation;
    bool has_base_alignment = false;
    {
      std::lock_guard<std::mutex> lock(base_alignment_mutex_);
      if (imu_to_base_) {
        base_rotation = latest_base_rotation_;
        has_base_alignment = true;
      }
    }
    if (!has_base_alignment) { return; }
    const auto world_velocity = rotateVector(base_rotation, body_velocity);
    // The SportModeState header clock can lag the ROS wall clock. Age frames
    // by local receipt time, as with the native L1 point cloud stream.
    const double receive_sec = now().seconds();
    {
      std::lock_guard<std::mutex> lock(sport_velocity_mutex_);
      sport_world_velocities_.push_back({receive_sec, world_velocity});
      const double cutoff = receive_sec - velocity_estimator_.config().window_sec - 0.25;
      while (!sport_world_velocities_.empty() && sport_world_velocities_.front().first < cutoff) {
        sport_world_velocities_.pop_front();
      }
    }
  }
#endif
  bool averageSportWorldVelocity(double now_sec, double window_sec, std::array<double, 3> &velocity) {
    std::lock_guard<std::mutex> lock(sport_velocity_mutex_);
    if (sport_world_velocities_.empty() || !std::isfinite(window_sec) || window_sec <= 0.0) { return false; }
    const double newest_stamp = sport_world_velocities_.back().first;
    const double age = now_sec - newest_stamp;
    if (!std::isfinite(age) || age < 0.0 || age > sport_velocity_max_age_sec_) {
      stale_sport_velocities_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    const double window_start = now_sec - window_sec;
    std::array<double, 3> sum{0.0, 0.0, 0.0};
    double oldest_stamp = 0.0;
    std::size_t sample_count = 0;
    for (auto sample = sport_world_velocities_.rbegin(); sample != sport_world_velocities_.rend(); ++sample) {
      if (sample->first < window_start) { break; }
      oldest_stamp = sample->first;
      sum[0] += sample->second[0];
      sum[1] += sample->second[1];
      sum[2] += sample->second[2];
      ++sample_count;
    }
    const double minimum_coverage = window_sec * 0.5;
    if (sample_count < 2 || newest_stamp - oldest_stamp < minimum_coverage) { return false; }
    const double scale = 1.0 / static_cast<double>(sample_count);
    velocity = {sum[0] * scale, sum[1] * scale, sum[2] * scale};
    return true;
  }
  void clearSportVelocityHistory() {
    std::lock_guard<std::mutex> lock(sport_velocity_mutex_);
    sport_world_velocities_.clear();
  }
  tf2::Quaternion alignedSensorRotation(tf2::Quaternion input_rotation) const {
    input_rotation.normalize();
    auto aligned_rotation = world_alignment_ * input_rotation;
    aligned_rotation.normalize();
    return aligned_rotation;
  }
  void fillOutputOdometry(const nav_msgs::msg::Odometry &input, const tf2::Quaternion &aligned_rotation,
                          nav_msgs::msg::Odometry &output) const {
    output = input;
    output.header.frame_id = output_frame_id_;
    output.child_frame_id = output_child_frame_id_;
    const tf2::Vector3 input_position(input.pose.pose.position.x, input.pose.pose.position.y,
                                      input.pose.pose.position.z);
    const auto aligned_position = tf2::quatRotate(world_alignment_, input_position);
    output.pose.pose.position.x = aligned_position.x();
    output.pose.pose.position.y = aligned_position.y();
    output.pose.pose.position.z = aligned_position.z();
    output.pose.pose.orientation.x = aligned_rotation.x();
    output.pose.pose.orientation.y = aligned_rotation.y();
    output.pose.pose.orientation.z = aligned_rotation.z();
    output.pose.pose.orientation.w = aligned_rotation.w();
    const auto &velocity = velocity_estimator_.velocity();
    const tf2::Vector3 aligned_velocity =
        tf2::quatRotate(world_alignment_, tf2::Vector3(velocity[0], velocity[1], velocity[2]));
    output.twist.twist.linear.x = aligned_velocity.x();
    output.twist.twist.linear.y = aligned_velocity.y();
    output.twist.twist.linear.z = aligned_velocity.z();
  }
  void onOdom(const nav_msgs::msg::Odometry::ConstSharedPtr &msg) {
    odom_rx_.fetch_add(1, std::memory_order_relaxed);
    RCLCPP_INFO_ONCE(get_logger(), "odom input frame=%s child=%s", msg->header.frame_id.c_str(),
                     msg->child_frame_id.c_str());
    if (!input_health_ok_.load(std::memory_order_relaxed)) {
      rejected_unhealthy_odom_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    std::lock_guard<std::mutex> pose_lock(pose_state_mutex_);
    if (drift_latched_.load(std::memory_order_relaxed)) {
      rejected_drift_odom_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    double stamp = stampSeconds(msg->header.stamp);
    if (stamp <= 0.0) stamp = now().seconds();
    const auto &orientation = msg->pose.pose.orientation;
    const tf2::Quaternion input_rotation(orientation.x, orientation.y, orientation.z, orientation.w);
    const double rotation_length = input_rotation.length();
    const double x = msg->pose.pose.position.x;
    const double y = msg->pose.pose.position.y;
    const double z = msg->pose.pose.position.z;
    const double magnitude = std::sqrt(x * x + y * y + z * z);
    if (!std::isfinite(magnitude) || magnitude > max_pose_magnitude_m_ || !std::isfinite(rotation_length) ||
        rotation_length < 1e-9) {
      pose_quality_ok_.store(false, std::memory_order_relaxed);
      rejected_invalid_odom_.fetch_add(1, std::memory_order_relaxed);
      updateHealth();
      return;
    }
    nav_msgs::msg::Odometry sensor_output;
    tf2::Quaternion imu_to_base;
    tf2::Quaternion base_rotation;
    {
      const double previous_receive = last_valid_odom_receive_sec_.load(std::memory_order_relaxed);
      const double current_receive = now().seconds();
      bool pose_state_reset = false;
      if (last_accepted_pose_ && previous_receive > 0.0 &&
          current_receive - previous_receive > health_timeout_sec_) {
        last_accepted_pose_.reset();
        velocity_estimator_.reset();
        velocity_drift_guard_.reset();
        pose_state_reset = true;
      }
      if (last_accepted_pose_) {
        const double dt = stamp - last_accepted_pose_->first;
        const double dx = x - last_accepted_pose_->second[0];
        const double dy = y - last_accepted_pose_->second[1];
        const double dz = z - last_accepted_pose_->second[2];
        const double step = std::sqrt(dx * dx + dy * dy + dz * dz);
        const double speed = dt > 1e-6 ? step / dt : std::numeric_limits<double>::infinity();
        if (step > max_step_distance_m_ || speed > max_step_speed_mps_) {
          rejected_pose_jumps_.fetch_add(1, std::memory_order_relaxed);
          drift_disagreement_m_.store(
              std::isfinite(step) ? step : 0.0, std::memory_order_relaxed);
          setDriftLatched(true);
          RCLCPP_WARN(get_logger(), "LIO pose jump latched: step=%.3f m, speed=%.3f m/s", step, speed);
          return;
        }
      }
      velocity_estimator_.update(stamp, x, y, z);
      last_accepted_pose_.emplace(stamp, std::array<double, 3>{x, y, z});
      const tf2::Quaternion aligned_rotation = alignedSensorRotation(input_rotation);
      {
        std::lock_guard<std::mutex> alignment_lock(base_alignment_mutex_);
        if (!imu_to_base_) {
          const bool use_fixed_alignment = fixed_imu_to_base_.has_value();
          imu_to_base_.emplace(use_fixed_alignment ? *fixed_imu_to_base_ : aligned_rotation.inverse());
          imu_to_base_->normalize();
          RCLCPP_INFO(get_logger(), "IMU-to-base alignment=(%.6f, %.6f, %.6f, %.6f), source=%s", imu_to_base_->x(),
                      imu_to_base_->y(), imu_to_base_->z(), imu_to_base_->w(),
                      use_fixed_alignment ? "fixed-calibration" : "startup-pose");
        }
        imu_to_base = *imu_to_base_;
        base_rotation = aligned_rotation * *imu_to_base_;
        base_rotation.normalize();
        latest_base_rotation_ = base_rotation;
      }
      if (pose_state_reset) { clearSportVelocityHistory(); }
      std::array<double, 3> sport_velocity_world{0.0, 0.0, 0.0};
      const double lio_window_sec = velocity_estimator_.windowSpan();
      const bool sport_velocity_ready =
          sport_velocity_enabled_ && sportVelocitySupported() && lio_window_sec >= 0.04 &&
          averageSportWorldVelocity(current_receive, lio_window_sec, sport_velocity_world);
      sport_guard_active_.store(sport_velocity_ready, std::memory_order_relaxed);
      if (!sport_velocity_ready) {
        velocity_drift_guard_.reset();
        drift_disagreement_m_.store(0.0, std::memory_order_relaxed);
        drift_lio_speed_mps_.store(0.0, std::memory_order_relaxed);
        drift_sport_speed_mps_.store(0.0, std::memory_order_relaxed);
      } else {
        const auto lio_velocity_world = rotateVector(world_alignment_, velocity_estimator_.rawVelocity());
        const bool drift_guard_settling =
            current_receive < drift_settle_until_.load(std::memory_order_relaxed);
        if (drift_guard_settling) {
          velocity_drift_guard_.reset();
        }
        const bool drift_fault =
            !drift_guard_settling &&
            velocity_drift_guard_.update(current_receive, lio_velocity_world, sport_velocity_world);
        const double disagreement = velocity_drift_guard_.disagreement();
        const double lio_speed = std::hypot(lio_velocity_world[0], lio_velocity_world[1]);
        const double sport_speed = std::hypot(sport_velocity_world[0], sport_velocity_world[1]);
        drift_disagreement_m_.store(disagreement, std::memory_order_relaxed);
        drift_lio_speed_mps_.store(lio_speed, std::memory_order_relaxed);
        drift_sport_speed_mps_.store(sport_speed, std::memory_order_relaxed);
        if (drift_fault) {
          rejected_drift_odom_.fetch_add(1, std::memory_order_relaxed);
          setDriftLatched(true);
          RCLCPP_WARN(get_logger(),
                      "LIO velocity drift latched: disagreement=%.3f m, "
                      "lio=%.3f m/s, sport=%.3f m/s; waiting for a trusted pose reset",
                      disagreement, lio_speed, sport_speed);
          return;
        }
      }
      fillOutputOdometry(*msg, aligned_rotation, sensor_output);
      auto vehicle_output = sensor_output;
      vehicle_output.pose.pose.orientation.x = base_rotation.x();
      vehicle_output.pose.pose.orientation.y = base_rotation.y();
      vehicle_output.pose.pose.orientation.z = base_rotation.z();
      vehicle_output.pose.pose.orientation.w = base_rotation.w();
      vehicle_pub_->publish(vehicle_output);
      imu_pub_->publish(sensor_output);
      pose_quality_ok_.store(true, std::memory_order_relaxed);
      last_valid_odom_receive_sec_.store(current_receive, std::memory_order_relaxed);
      updateHealth();
      velocity_norm_.store(velocity_estimator_.speedNorm());
      odom_pairs_tx_.fetch_add(1, std::memory_order_relaxed);
      broadcastOdometryTransform(vehicle_output, imu_to_base.inverse(), sensor_output.header.stamp, stamp);
    }
  }
  void broadcastOdometryTransform(const nav_msgs::msg::Odometry &odom, const tf2::Quaternion &base_to_body,
                                  const builtin_interfaces::msg::Time &header_stamp, double stamp_sec) {
    geometry_msgs::msg::TransformStamped transform;
    transform.header.frame_id = output_frame_id_;
    transform.child_frame_id = output_child_frame_id_;
    transform.header.stamp = header_stamp;
    if (stamp_sec <= 0.0) { transform.header.stamp = now(); }
    transform.transform.translation.x = odom.pose.pose.position.x;
    transform.transform.translation.y = odom.pose.pose.position.y;
    transform.transform.translation.z = odom.pose.pose.position.z;
    transform.transform.rotation = odom.pose.pose.orientation;
    std::vector<geometry_msgs::msg::TransformStamped> transforms{transform};
    if (output_child_frame_id_ != "body") {
      auto sensor_transform = transform;
      sensor_transform.header.frame_id = output_child_frame_id_;
      sensor_transform.child_frame_id = "body";
      sensor_transform.transform = geometry_msgs::msg::Transform();
      sensor_transform.transform.rotation.x = base_to_body.x();
      sensor_transform.transform.rotation.y = base_to_body.y();
      sensor_transform.transform.rotation.z = base_to_body.z();
      sensor_transform.transform.rotation.w = base_to_body.w();
      transforms.push_back(sensor_transform);
    }
    tf_broadcaster_->sendTransform(transforms);
  }
  void onCloud(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &msg) {
    if (!outputHealthy()) {
      rejected_unhealthy_clouds_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    sensor_msgs::msg::PointCloud2 fused;
    sensor_msgs::msg::PointCloud2 filtered;
    const sensor_msgs::msg::PointCloud2 *output = msg.get();
    uint64_t secondary_points = 0;
    if (secondary_cloud_enabled_ && mergeSecondaryCloud(*msg, fused, secondary_points)) { output = &fused; }
    if (std::isfinite(cloud_max_z_) || std::isfinite(cloud_min_z_)) {
      CloudFilterConfig filter_config;
      filter_config.min_range_m = cloud_min_range_m_;
      filter_config.max_range_m = cloud_max_range_m_;
      filter_config.min_z_m = cloud_min_z_;
      filter_config.max_z_m = cloud_max_z_;
      filtered = filterCloud(*output, filter_config);
      output = &filtered;
    }
    const uint64_t point_count = static_cast<uint64_t>(output->width) * output->height;
    cloud_rx_.fetch_add(1, std::memory_order_relaxed);
    secondary_points_merged_.store(secondary_points, std::memory_order_relaxed);
    RCLCPP_INFO_ONCE(get_logger(), "cloud input frame=%s points=%llu", output->header.frame_id.c_str(),
                     static_cast<unsigned long long>(point_count));
    cloud_pub_->publish(*output);
    cloud_tx_.fetch_add(1, std::memory_order_relaxed);
  }
  void onSecondaryCloud(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &msg) {
    secondary_cloud_rx_.fetch_add(1, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lock(secondary_cloud_mutex_);
      // The Go2 native LiDAR transport can expose a header clock that is
      // minutes behind ROS time even though frames arrive in real time.
      // Age the stream by its local receipt time so stale-data rejection
      // remains usable without requiring firmware clock synchronization.
      latest_secondary_cloud_.emplace(msg, now().seconds());
    }
    RCLCPP_INFO_ONCE(get_logger(), "secondary cloud input frame=%s points=%llu", msg->header.frame_id.c_str(),
                     static_cast<unsigned long long>(static_cast<uint64_t>(msg->width) * msg->height));
  }
  bool mergeSecondaryCloud(const sensor_msgs::msg::PointCloud2 &primary, sensor_msgs::msg::PointCloud2 &output,
                           uint64_t &secondary_point_count) {
    sensor_msgs::msg::PointCloud2::ConstSharedPtr secondary;
    double secondary_receive_sec = 0.0;
    {
      std::lock_guard<std::mutex> lock(secondary_cloud_mutex_);
      if (latest_secondary_cloud_) {
        secondary = latest_secondary_cloud_->first;
        secondary_receive_sec = latest_secondary_cloud_->second;
      }
    }
    if (!secondary) { return false; }
    if (secondary_receive_sec > 0.0 && now().seconds() - secondary_receive_sec > secondary_cloud_max_age_) {
      stale_secondary_clouds_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    return mergeClouds(primary, *secondary, secondary_transform_, output, secondary_point_count);
  }
  void logStats() {
    const auto odom = odom_rx_.exchange(0, std::memory_order_relaxed);
    const auto cloud = cloud_rx_.exchange(0, std::memory_order_relaxed);
    const auto secondary_cloud = secondary_cloud_rx_.exchange(0, std::memory_order_relaxed);
    const auto sport_velocity = sport_velocity_rx_.exchange(0, std::memory_order_relaxed);
    const auto odom_pairs = odom_pairs_tx_.exchange(0, std::memory_order_relaxed);
    const auto cloud_tx = cloud_tx_.exchange(0, std::memory_order_relaxed);
    double sport_velocity_age = -1.0;
    {
      std::lock_guard<std::mutex> lock(sport_velocity_mutex_);
      if (!sport_world_velocities_.empty()) {
        sport_velocity_age = now().seconds() - sport_world_velocities_.back().first;
      }
    }
    RCLCPP_INFO(get_logger(),
                "rx/s odom=%llu cloud=%llu secondary_cloud=%llu sport_velocity=%llu | "
                "tx/s odom_pairs=%llu cloud=%llu | "
                "healthy=%s accepted_resets=%llu rejected_unhealthy_odom=%llu "
                "rejected_invalid_odom=%llu rejected_pose_jumps=%llu "
                "rejected_drift_odom=%llu rejected_unhealthy_clouds=%llu | "
                "drift_latched=%s sport_guard=%s disagreement=%.3f m "
                "control_speed=%.3f m/s lio_speed=%.3f m/s sport_speed=%.3f m/s sport_age=%.3f s "
                "rejected_sport=%llu stale_sport=%llu | "
                "secondary_points=%llu stale_secondary=%llu",
                static_cast<unsigned long long>(odom), static_cast<unsigned long long>(cloud),
                static_cast<unsigned long long>(secondary_cloud), static_cast<unsigned long long>(sport_velocity),
                static_cast<unsigned long long>(odom_pairs), static_cast<unsigned long long>(cloud_tx),
                output_healthy_.load(std::memory_order_relaxed) ? "true" : "false",
                static_cast<unsigned long long>(output_pose_reset_epoch_.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(rejected_unhealthy_odom_.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(rejected_invalid_odom_.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(rejected_pose_jumps_.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(rejected_drift_odom_.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(rejected_unhealthy_clouds_.load(std::memory_order_relaxed)),
                drift_latched_.load(std::memory_order_relaxed) ? "true" : "false",
                sport_guard_active_.load(std::memory_order_relaxed) ? "true" : "false",
                drift_disagreement_m_.load(std::memory_order_relaxed), velocity_norm_.load(std::memory_order_relaxed),
                drift_lio_speed_mps_.load(std::memory_order_relaxed),
                drift_sport_speed_mps_.load(std::memory_order_relaxed), sport_velocity_age,
                static_cast<unsigned long long>(rejected_sport_velocities_.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(stale_sport_velocities_.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(secondary_points_merged_.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(stale_secondary_clouds_.load(std::memory_order_relaxed)));
  }
  std::string odom_topic_;
  std::string cloud_topic_;
  std::string input_health_topic_;
  std::string input_pose_reset_topic_;
  std::string output_health_topic_;
  std::string output_pose_reset_topic_;
  std::string drift_signal_topic_;
  std::string drift_magnitude_topic_;
  std::string chassis_speed_topic_;
  bool secondary_cloud_enabled_;
  std::string secondary_cloud_topic_;
  double secondary_cloud_max_age_;
  CloudTransform secondary_transform_;
  std::string output_vehicle_topic_;
  std::string output_imu_topic_;
  std::string output_cloud_topic_;
  double cloud_min_z_;
  double cloud_max_z_;
  double cloud_min_range_m_;
  double cloud_max_range_m_;
  std::string output_frame_id_;
  std::string output_child_frame_id_;
  double health_timeout_sec_;
  double max_pose_magnitude_m_;
  double max_step_distance_m_;
  double max_step_speed_mps_;
  bool sport_velocity_enabled_;
  std::string sport_velocity_topic_;
  double sport_velocity_max_age_sec_;
  double drift_settle_after_reset_sec_{4.0};
  tf2::Quaternion world_alignment_;
  std::optional<tf2::Quaternion> fixed_imu_to_base_;
  std::optional<tf2::Quaternion> imu_to_base_;
  tf2::Quaternion latest_base_rotation_{0.0, 0.0, 0.0, 1.0};
  std::mutex base_alignment_mutex_;
  VelocityEstimator velocity_estimator_;
  VelocityDriftGuard velocity_drift_guard_;
  std::mutex pose_state_mutex_;
  std::optional<std::pair<double, std::array<double, 3>>> last_accepted_pose_;
  std::optional<std::uint64_t> last_input_pose_reset_epoch_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr input_health_sub_;
  rclcpp::Subscription<std_msgs::msg::UInt64>::SharedPtr input_pose_reset_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr secondary_cloud_sub_;
#ifdef LIO_BRIDGE_HAS_UNITREE_GO
  rclcpp::Subscription<unitree_go::msg::SportModeState>::SharedPtr sport_velocity_sub_;
#endif
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr vehicle_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr imu_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr output_health_pub_;
  rclcpp::Publisher<std_msgs::msg::UInt64>::SharedPtr output_pose_reset_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr drift_pub_;
  rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr drift_magnitude_pub_;
  rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr chassis_speed_pub_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  rclcpp::TimerBase::SharedPtr stats_timer_;
  rclcpp::TimerBase::SharedPtr health_timer_;
  rclcpp::TimerBase::SharedPtr drift_magnitude_timer_;
  std::atomic<uint64_t> odom_rx_{0};
  std::atomic<uint64_t> cloud_rx_{0};
  std::atomic<uint64_t> secondary_cloud_rx_{0};
  std::atomic<uint64_t> sport_velocity_rx_{0};
  std::atomic<uint64_t> secondary_points_merged_{0};
  std::atomic<uint64_t> stale_secondary_clouds_{0};
  std::atomic<uint64_t> rejected_sport_velocities_{0};
  std::atomic<uint64_t> stale_sport_velocities_{0};
  std::atomic<uint64_t> odom_pairs_tx_{0};
  std::atomic<uint64_t> cloud_tx_{0};
  std::atomic<double> velocity_norm_{0.0};
  std::atomic<double> drift_disagreement_m_{0.0};
  std::atomic<double> drift_lio_speed_mps_{0.0};
  std::atomic<double> drift_sport_speed_mps_{0.0};
  std::atomic<double> last_valid_odom_receive_sec_{0.0};
  std::atomic<double> drift_settle_until_{0.0};
  // Without an upstream health topic, the local watchdog alone gates input.
  std::atomic<bool> input_health_ok_{true};
  std::atomic<bool> pose_quality_ok_{false};
  std::atomic<bool> output_healthy_{false};
  std::mutex health_mutex_;
  std::atomic<bool> drift_latched_{false};
  std::atomic<bool> sport_guard_active_{false};
  std::atomic<std::uint64_t> output_pose_reset_epoch_{0};
  std::atomic<std::uint64_t> rejected_unhealthy_odom_{0};
  std::atomic<std::uint64_t> rejected_invalid_odom_{0};
  std::atomic<std::uint64_t> rejected_pose_jumps_{0};
  std::atomic<std::uint64_t> rejected_drift_odom_{0};
  std::atomic<std::uint64_t> rejected_unhealthy_clouds_{0};
  mutable std::mutex secondary_cloud_mutex_;
  mutable std::mutex sport_velocity_mutex_;
  std::optional<std::pair<sensor_msgs::msg::PointCloud2::ConstSharedPtr, double>> latest_secondary_cloud_;
  std::deque<std::pair<double, std::array<double, 3>>> sport_world_velocities_;
};
} // namespace lio_bridge
int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<lio_bridge::LioBridge>();
  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);
  executor.spin();
  rclcpp::shutdown();
  return 0;
}

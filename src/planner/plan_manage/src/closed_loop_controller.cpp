#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include <Eigen/Eigen>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <scan_planner_msgs/msg/bspline.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/float32.hpp>
#if __has_include(<tf2_geometry_msgs/tf2_geometry_msgs.hpp>)
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#else
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#endif
#if __has_include(<tf2/utils.hpp>)
#include <tf2/utils.hpp>
#else
#include <tf2/utils.h>
#endif

#include "bspline_opt/uniform_bspline.h"

namespace scan_planner
{
class ClosedLoopController : public rclcpp::Node
{
public:
  ClosedLoopController() : Node("closed_loop_controller")
  {
    time_forward_ = declare_parameter<double>("time_forward", 0.8);
    heading_error_threshold_ = declare_parameter<double>("heading_error_threshold", 0.8);
    kp_pos_ = declare_parameter<double>("kp_pos", 0.6);
    kp_yaw_ = declare_parameter<double>("kp_yaw", 1.2);
    max_vx_ = declare_parameter<double>("max_vx", 0.40);
    max_vy_ = declare_parameter<double>("max_vy", 0.18);
    max_vyaw_ = std::min(declare_parameter<double>("max_vyaw", 0.65), kMaxVYawLimit);
    finish_dist_ = declare_parameter<double>("finish_dist", 0.15);
    recovery_speed_ = declare_parameter<double>("recovery_speed", 0.12);
    recovery_max_distance_ = declare_parameter<double>("recovery_max_distance", 0.6);
    if (recovery_speed_ <= 0.0 || recovery_max_distance_ <= 0.0)
      throw std::invalid_argument("recovery speed and distance must be positive");

    bspline_sub_ = create_subscription<scan_planner_msgs::msg::Bspline>(
        "planning/bspline", 10,
        std::bind(&ClosedLoopController::bsplineCallback, this, std::placeholders::_1));
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        "body_pose", rclcpp::SensorDataQoS(),
        std::bind(&ClosedLoopController::odomCallback, this, std::placeholders::_1));
    recovery_sub_ = create_subscription<std_msgs::msg::Float32>(
        "planning/recovery_backup", 10,
        std::bind(&ClosedLoopController::recoveryCallback, this, std::placeholders::_1));
    pause_sub_ = create_subscription<std_msgs::msg::Bool>(
        "planning/go2_execution_pause", 10,
        std::bind(&ClosedLoopController::pauseCallback, this, std::placeholders::_1));
    cancel_sub_ = create_subscription<std_msgs::msg::Bool>(
        "planning/cancel_execution", 10,
        [this](std_msgs::msg::Bool::ConstSharedPtr msg) {
          if (!msg || !msg->data)
            return;
          cancelExecution("LIO health or pose changed");
        });
    task_cancel_sub_ = create_subscription<std_msgs::msg::Bool>(
        "planning/task_cancel", 10,
        [this](std_msgs::msg::Bool::ConstSharedPtr msg) {
          if (!msg || !msg->data)
            return;
          cancelExecution("user ended the current task");
        });
    cmd_vel_pub_ = create_publisher<geometry_msgs::msg::Twist>("cmd_vel", 20);
    execution_frozen_pub_ = create_publisher<std_msgs::msg::Bool>("planning/go2_execution_frozen", 10);
    recovery_done_pub_ = create_publisher<std_msgs::msg::Bool>("planning/recovery_done", 10);
    cmd_timer_ = create_wall_timer(std::chrono::milliseconds(10),
                                   std::bind(&ClosedLoopController::cmdCallback, this));
    last_update_time_ = now();
    RCLCPP_INFO(get_logger(), "Closed-loop controller ready");
  }

private:
  static constexpr double kMaxVYawLimit = 1.0;

  static double normalizeAngle(double angle)
  {
    while (angle > M_PI) angle -= 2.0 * M_PI;
    while (angle < -M_PI) angle += 2.0 * M_PI;
    return angle;
  }

  static Eigen::Vector2d clampNorm(const Eigen::Vector2d &value, double max_norm)
  {
    const double norm = value.norm();
    return (norm <= max_norm || norm < 1e-6) ? value : value / norm * max_norm;
  }

  double estimateDesiredYaw(double t_cur, const Eigen::Vector3d &pos_des) const
  {
    const double t_look = std::min(traj_duration_, t_cur + time_forward_);
    Eigen::Vector3d direction = traj_[0].evaluateDeBoorT(t_look) - pos_des;
    if (direction.head<2>().squaredNorm() < 1e-4)
      direction = traj_[1].evaluateDeBoorT(t_cur);
    return direction.head<2>().squaredNorm() < 1e-4
        ? odom_yaw_ : std::atan2(direction.y(), direction.x());
  }

  void publishStop(double yaw_rate = 0.0)
  {
    geometry_msgs::msg::Twist cmd;
    cmd.angular.z = std::clamp(yaw_rate, -max_vyaw_, max_vyaw_);
    cmd_vel_pub_->publish(cmd);
  }

  void publishExecutionFrozen(bool frozen)
  {
    std_msgs::msg::Bool msg;
    msg.data = frozen;
    execution_frozen_pub_->publish(msg);
  }

  void publishRecoveryDone()
  {
    std_msgs::msg::Bool msg;
    msg.data = true;
    recovery_done_pub_->publish(msg);
  }

  void cancelExecution(const char * reason)
  {
    cancelled_at_ = now();
    receive_traj_ = false;
    recovery_active_ = false;
    paused_ = false;
    stop_hold_ticks_ = 10;
    publishStop();
    publishExecutionFrozen(false);
    RCLCPP_WARN(get_logger(), "Execution cancelled: %s", reason);
  }

  void recoveryCallback(const std_msgs::msg::Float32::ConstSharedPtr msg)
  {
    if (!std::isfinite(msg->data) || msg->data <= 0.0)
      return;
    const double distance = std::min(static_cast<double>(msg->data), recovery_max_distance_);
    receive_traj_ = false;
    recovery_active_ = true;
    recovery_end_time_ = now() + rclcpp::Duration::from_seconds(distance / recovery_speed_);
    stop_hold_ticks_ = 0;
    publishExecutionFrozen(false);
    RCLCPP_WARN(get_logger(), "Recovery backup: distance=%.3f m speed=%.3f m/s",
                distance, recovery_speed_);
  }

  void pauseCallback(const std_msgs::msg::Bool::ConstSharedPtr msg)
  {
    if (msg->data && !paused_)
    {
      receive_traj_ = false;
      recovery_active_ = false;
      stop_hold_ticks_ = 0;
      publishStop();
      RCLCPP_WARN(get_logger(), "Execution paused by VLM recovery control");
    }
    else if (!msg->data && paused_)
    {
      receive_traj_ = false;
      recovery_active_ = false;
      stop_hold_ticks_ = 0;
      RCLCPP_INFO(get_logger(), "Execution pause released");
    }
    paused_ = msg->data;
  }

  void bsplineCallback(const scan_planner_msgs::msg::Bspline::ConstSharedPtr msg)
  {
    if (rclcpp::Time(msg->start_time) <= cancelled_at_)
      return;
    if (msg->pos_pts.empty() || msg->knots.empty() || msg->order <= 0)
    {
      RCLCPP_WARN(get_logger(), "Ignoring invalid B-spline");
      return;
    }
    Eigen::MatrixXd points(3, msg->pos_pts.size());
    for (size_t i = 0; i < msg->pos_pts.size(); ++i)
      points.col(i) << msg->pos_pts[i].x, msg->pos_pts[i].y, msg->pos_pts[i].z;
    Eigen::VectorXd knots(msg->knots.size());
    for (size_t i = 0; i < msg->knots.size(); ++i) knots(i) = msg->knots[i];
    UniformBspline position(points, msg->order, 0.1);
    position.setKnot(knots);
    traj_ = {position, position.getDerivative()};
    traj_.push_back(traj_[1].getDerivative());
    traj_duration_ = traj_[0].getTimeSum();
    traj_id_ = msg->traj_id;
    exec_time_ = 0.0;
    last_update_time_ = now();
    receive_traj_ = true;
    recovery_active_ = false;
    stop_hold_ticks_ = 0;
    RCLCPP_INFO(get_logger(), "Received trajectory %lld, duration %.3fs",
                static_cast<long long>(traj_id_), traj_duration_);
  }

  void odomCallback(const nav_msgs::msg::Odometry::ConstSharedPtr msg)
  {
    odom_pos_ << msg->pose.pose.position.x, msg->pose.pose.position.y, msg->pose.pose.position.z;
    odom_yaw_ = tf2::getYaw(msg->pose.pose.orientation);
    have_odom_ = true;
  }

  void cmdCallback()
  {
    if (paused_)
    {
      return;
    }
    if (recovery_active_)
    {
      if (now() >= recovery_end_time_)
      {
        publishStop();
        recovery_active_ = false;
        stop_hold_ticks_ = 2;
        publishRecoveryDone();
        return;
      }
      geometry_msgs::msg::Twist command;
      command.linear.x = -recovery_speed_;
      cmd_vel_pub_->publish(command);
      return;
    }

    if (!receive_traj_ || !have_odom_)
    {
      if (stop_hold_ticks_ > 0)
      {
        publishStop();
        --stop_hold_ticks_;
      }
      return;
    }
    const auto current_time = now();
    double dt = (current_time - last_update_time_).seconds();
    if (dt < 0.0 || dt > 0.2) dt = 0.0;
    const double t_eval = std::min(exec_time_, traj_duration_);
    Eigen::Vector3d pos_des = traj_[0].evaluateDeBoorT(t_eval);
    const double yaw_error = normalizeAngle(estimateDesiredYaw(t_eval, pos_des) - odom_yaw_);
    const double yaw_command = std::clamp(kp_yaw_ * yaw_error, -max_vyaw_, max_vyaw_);
    if (std::abs(yaw_error) > heading_error_threshold_)
    {
      publishExecutionFrozen(true);
      publishStop(yaw_command);
      last_update_time_ = current_time;
      return;
    }

    publishExecutionFrozen(false);
    exec_time_ = std::min(traj_duration_, exec_time_ + dt);
    last_update_time_ = current_time;
    pos_des = traj_[0].evaluateDeBoorT(exec_time_);
    const Eigen::Vector3d vel_des = traj_[1].evaluateDeBoorT(exec_time_);
    const Eigen::Vector2d pos_error(pos_des.x() - odom_pos_.x(), pos_des.y() - odom_pos_.y());
    const Eigen::Vector2d vel_world = clampNorm(
        Eigen::Vector2d(vel_des.x(), vel_des.y()) + kp_pos_ * pos_error,
        std::max(max_vx_, max_vy_));
    const double c = std::cos(odom_yaw_);
    const double s = std::sin(odom_yaw_);
    geometry_msgs::msg::Twist command;
    command.linear.x = std::clamp(c * vel_world.x() + s * vel_world.y(), -max_vx_, max_vx_);
    command.linear.y = std::clamp(-s * vel_world.x() + c * vel_world.y(), -max_vy_, max_vy_);
    command.angular.z = yaw_command;
    if (exec_time_ >= traj_duration_ && pos_error.norm() < finish_dist_)
    {
      command = geometry_msgs::msg::Twist();
      receive_traj_ = false;
      stop_hold_ticks_ = 2;
      publishExecutionFrozen(false);
    }
    cmd_vel_pub_->publish(command);
  }

  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr execution_frozen_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr recovery_done_pub_;
  rclcpp::Subscription<scan_planner_msgs::msg::Bspline>::SharedPtr bspline_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr recovery_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr pause_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr cancel_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr task_cancel_sub_;
  rclcpp::TimerBase::SharedPtr cmd_timer_;
  bool receive_traj_{false};
  bool have_odom_{false};
  bool recovery_active_{false};
  bool paused_{false};
  std::vector<UniformBspline> traj_;
  double traj_duration_{0.0};
  std::int64_t traj_id_{0};
  Eigen::Vector3d odom_pos_{Eigen::Vector3d::Zero()};
  double odom_yaw_{0.0};
  double exec_time_{0.0};
  int stop_hold_ticks_{0};
  rclcpp::Time recovery_end_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_update_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time cancelled_at_{0, 0, RCL_ROS_TIME};
  double time_forward_, heading_error_threshold_, kp_pos_, kp_yaw_;
  double max_vx_, max_vy_, max_vyaw_, finish_dist_;
  double recovery_speed_, recovery_max_distance_;
};
}  // namespace scan_planner

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<scan_planner::ClosedLoopController>());
  rclcpp::shutdown();
  return 0;
}

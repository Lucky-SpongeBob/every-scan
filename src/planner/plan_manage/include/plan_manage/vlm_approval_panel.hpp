#pragma once

#include <chrono>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <QLabel>
#include <QByteArray>
#include <QCheckBox>
#include <QLineEdit>
#include <QComboBox>
#include <QProgressBar>
#include <QPushButton>
#include <QTextEdit>
#include <QTimer>
#include <QUrl>
#include <QWidget>
#include <QNetworkAccessManager>

#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rviz_common/panel.hpp>
#include <std_msgs/msg/float32.hpp>
#include <std_msgs/msg/string.hpp>

namespace scan_planner
{

class VlmApprovalPanel : public rviz_common::Panel
{
  Q_OBJECT

public:
  explicit VlmApprovalPanel(QWidget * parent = nullptr);
  void onInitialize() override;

private Q_SLOTS:
  void approveGoal();
  void requestReselect();
  void backupDistance();
  void rotateLeft30();
  void rotateRight30();
  void decomposeInstruction();
  void selectionModeChanged(int index);
  void startCruise();
  void stopCruise();
  void clearWaypoints();
  void clearBevClick();
  void requestVisualJev();
  void refreshVisualJevHealth();
  void startInstructionNavigation();
  void stopInstructionNavigation();
  void startAutoExecution();
  void stopAutoExecution();
  void refreshStatus();

private:
  void publishCommand(const std::string & command);
  void publishCruiseCommand(const std::string & command);
  void updateMotionLabel();
  void refreshAutoStatus();
  void refreshInstructionTasks();
  void refreshCruiseStatus();
  void refreshBevClickStatus();
  void refreshBattery();
  void refreshGpsStatus();
  void refreshBevPlanStatus();
  void setTaskStatusLabel(
    const QString & text, const std::string & style_class);
  bool bevTaskDisplay(
    QString & text, std::string & style_class);
  void updateBevNavigationDistance(double world_x, double world_y);
  void approveBevClick();
  void requestBevPlan();
  void publishBevGoal(double world_x, double world_y);
  void publishBevGoalMarker(double world_x, double world_y);
  void clearBevGoalMarker();
  void setVisualJevStatus(const QString & text, bool ready = false);
  void submitVisualJev(const QByteArray & image_jpeg);
  void odomCallback(
    const nav_msgs::msg::Odometry::ConstSharedPtr & message);
  void batteryCallback(
    const std_msgs::msg::Float32::ConstSharedPtr & message);
  void bevClickCallback(
    const geometry_msgs::msg::PoseStamped::ConstSharedPtr & message);

  struct MotionSample
  {
    std::chrono::steady_clock::time_point time;
    double x;
    double y;
    double yaw;
  };

  QLabel * motion_label_{nullptr};
  QLabel * auto_label_{nullptr};
  QLabel * gps_label_{nullptr};
  QProgressBar * battery_bar_{nullptr};
  QLabel * status_label_{nullptr};
  QPushButton * approve_button_{nullptr};
  QPushButton * reselect_button_{nullptr};
  QPushButton * backup_button_{nullptr};
  QPushButton * rotate_left_button_{nullptr};
  QPushButton * rotate_right_button_{nullptr};
  QLineEdit * instruction_input_{nullptr};
  QLabel * instruction_status_label_{nullptr};
  QPushButton * instruction_start_button_{nullptr};
  QPushButton * instruction_stop_button_{nullptr};
  QPushButton * instruction_decompose_button_{nullptr};
  QTextEdit * subtask_output_{nullptr};
  QLabel * subtask_progress_label_{nullptr};
  QLabel * cruise_label_{nullptr};
  QPushButton * cruise_start_button_{nullptr};
  QPushButton * cruise_stop_button_{nullptr};
  QPushButton * cruise_clear_button_{nullptr};
  QLabel * bev_click_label_{nullptr};
  QCheckBox * bev_waypoint_split_checkbox_{nullptr};
  QPushButton * bev_click_clear_button_{nullptr};
  QPushButton * visual_jev_toggle_button_{nullptr};
  QWidget * visual_jev_container_{nullptr};
  QLineEdit * visual_jev_question_edit_{nullptr};
  QLineEdit * visual_jev_options_edit_{nullptr};
  QLabel * visual_jev_status_label_{nullptr};
  QTextEdit * visual_jev_result_view_{nullptr};
  QPushButton * visual_jev_request_button_{nullptr};
  QTimer * visual_jev_health_timer_{nullptr};
  QNetworkAccessManager * visual_jev_network_{nullptr};
  const QUrl visual_jev_decide_url_;
  const QUrl front_camera_url_;
  bool visual_jev_request_active_{false};
  bool visual_jev_health_active_{false};
  QComboBox * selection_mode_combo_{nullptr};
  QPushButton * auto_start_button_{nullptr};
  QPushButton * auto_stop_button_{nullptr};
  QTimer * status_timer_{nullptr};
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr command_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr cruise_control_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr
    bev_click_goal_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr
    bev_click_marker_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr
    bev_plan_request_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr
    bev_plan_control_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr status_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr auto_status_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr
    instruction_tasks_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr cruise_status_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr battery_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr gps_status_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr
    bev_plan_status_sub_;
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr
    bev_plan_path_sub_;
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr
    bev_waypoint_path_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr
    bev_click_sub_;
  std::mutex status_mutex_;
  std::mutex motion_mutex_;
  std::mutex auto_status_mutex_;
  std::mutex instruction_tasks_mutex_;
  std::mutex cruise_status_mutex_;
  std::mutex bev_click_mutex_;
  std::mutex bev_plan_mutex_;
  std::mutex bev_path_mutex_;
  std::mutex battery_mutex_;
  std::mutex gps_status_mutex_;
  std::mutex bev_nav_mutex_;
  std::string latest_status_;
  std::string latest_auto_status_;
  std::string latest_instruction_tasks_;
  std::string last_rendered_instruction_tasks_;
  std::string latest_cruise_status_;
  bool has_pending_bev_click_{false};
  double pending_bev_x_{0.0};
  double pending_bev_y_{0.0};
  bool bev_planning_active_{false};
  bool bev_path_ready_{false};
  int bev_plan_points_{0};
  double bev_plan_length_m_{0.0};
  int bev_plan_waypoints_{0};
  std::string latest_bev_plan_status_;
  std::string last_rendered_bev_plan_status_;
  std::vector<std::pair<double, double>> latest_bev_path_points_;
  std::vector<std::pair<double, double>> latest_bev_waypoints_;
  bool has_battery_{false};
  double battery_percent_{0.0};
  std::chrono::steady_clock::time_point last_battery_time_;
  std::string latest_gps_status_;
  std::chrono::steady_clock::time_point last_gps_status_time_;
  bool bev_navigation_active_{false};
  bool bev_navigation_completed_{false};
  bool bev_waypoint_active_{false};
  std::vector<std::pair<double, double>> bev_nav_waypoints_;
  size_t bev_nav_waypoint_index_{0};
  std::chrono::steady_clock::time_point bev_waypoint_within_since_;
  std::chrono::steady_clock::time_point bev_last_waypoint_sent_;
  double bev_nav_goal_x_{0.0};
  double bev_nav_goal_y_{0.0};
  double bev_nav_distance_{0.0};
  int bev_nav_arrival_ticks_{0};
  std::chrono::steady_clock::time_point bev_nav_started_at_;
  std::chrono::steady_clock::time_point bev_nav_within_goal_since_;
  std::chrono::steady_clock::time_point bev_nav_completed_at_;
  std::string instruction_display_;
  std::deque<MotionSample> motion_samples_;
  std::chrono::steady_clock::time_point last_odom_time_;
  bool has_odom_{false};
  bool motion_ready_{false};
  bool is_moving_{false};
  int motion_state_candidate_ticks_{0};
  double motion_speed_{0.0};
  double motion_yaw_rate_{0.0};
  std::string motion_style_class_;
  std::string auto_style_class_;
  std::string battery_style_class_;
  std::string gps_style_class_;
  bool approve_is_rotation_{false};
  bool approve_is_backup_{false};
};

}  // namespace scan_planner

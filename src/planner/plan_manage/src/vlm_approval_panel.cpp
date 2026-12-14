#include "plan_manage/vlm_approval_panel.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

#include <QHBoxLayout>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QSignalBlocker>
#include <QStringList>
#include <QVBoxLayout>
#include <json/json.h>
#include <json/writer.h>
#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/display_context.hpp>

namespace scan_planner
{

namespace
{
double wrapAngle(double angle)
{
  while (angle > M_PI) {
    angle -= 2.0 * M_PI;
  }
  while (angle < -M_PI) {
    angle += 2.0 * M_PI;
  }
  return angle;
}

double yawFromQuaternion(const geometry_msgs::msg::Quaternion & q)
{
  return std::atan2(
    2.0 * (q.w * q.z + q.x * q.y),
    1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}
}  // namespace

VlmApprovalPanel::VlmApprovalPanel(QWidget * parent)
: rviz_common::Panel(parent),
  visual_jev_decide_url_(qEnvironmentVariable(
    "VISUAL_JEV_URL",
    QString("http://%1:%2/decide")
      .arg(
        qEnvironmentVariable("VISUAL_JEV_HOST", "10.126.56.7"),
        qEnvironmentVariable("VISUAL_JEV_PORT", "8771")))),
  front_camera_url_(qEnvironmentVariable(
    "SCAN_CAMERA_URL",
    QString("http://%1:8765/frame.jpg")
      .arg(qEnvironmentVariable("GO2_WIFI_HOST", "192.168.76.1"))))
{
  auto * layout = new QVBoxLayout(this);
  layout->setContentsMargins(4, 4, 4, 4);
  layout->setSpacing(4);
  visual_jev_network_ = new QNetworkAccessManager(this);

  auto * title = new QLabel("VLM 自然语言导航", this);
  QFont title_font = title->font();
  title_font.setBold(true);
  title->setFont(title_font);
  layout->addWidget(title);

  motion_label_ = new QLabel("机械狗状态：等待里程计", this);
  motion_label_->setAlignment(Qt::AlignCenter);
  motion_label_->setMinimumHeight(28);
  motion_label_->setWordWrap(true);
  motion_label_->setStyleSheet(
    "QLabel { background-color: #555555; color: white; "
    "font-weight: bold; padding: 4px; }");
  auto_label_ = new QLabel("任务状态：空闲", this);
  auto_label_->setAlignment(Qt::AlignCenter);
  auto_label_->setMinimumHeight(28);
  auto_label_->setWordWrap(true);
  auto_label_->setStyleSheet(
    "QLabel { background-color: #444444; color: white; "
    "font-weight: bold; padding: 4px; }");
  battery_bar_ = new QProgressBar(this);
  battery_bar_->setRange(0, 100);
  battery_bar_->setValue(0);
  battery_bar_->setFormat("电量 --");
  battery_bar_->setAlignment(Qt::AlignCenter);
  battery_bar_->setFixedWidth(126);
  battery_bar_->setMinimumHeight(28);
  battery_bar_->setToolTip("机械狗 BMS 电量");
  battery_bar_->setStyleSheet(
    "QProgressBar { background-color: #2b3036; color: white; "
    "border: 1px solid #666; border-radius: 4px; "
    "font-weight: bold; text-align: center; }"
    "QProgressBar::chunk { background-color: #555555; "
    "border-radius: 3px; }");
  auto * status_row = new QHBoxLayout();
  status_row->addWidget(motion_label_, 1);
  status_row->addWidget(auto_label_, 1);
  status_row->addWidget(battery_bar_);
  layout->addLayout(status_row);

  gps_label_ = new QLabel("GPS：等待 Go2 GNSS 数据", this);
  gps_label_->setWordWrap(false);
  gps_label_->setMinimumHeight(30);
  gps_label_->setStyleSheet(
    "QLabel { background-color: #444444; color: white; "
    "font-weight: bold; padding: 5px; }");
  layout->addWidget(gps_label_);

  auto * instruction_row = new QHBoxLayout();
  auto * mode_label = new QLabel("选点方式：", this);
  selection_mode_combo_ = new QComboBox(this);
  selection_mode_combo_->addItem("前视相机", "front");
  selection_mode_combo_->addItem("BEV 俯视图", "bev");
  selection_mode_combo_->setCurrentIndex(1);
  selection_mode_combo_->setMaximumWidth(116);
  instruction_input_ = new QLineEdit(this);
  instruction_input_->setPlaceholderText(
    "例如：沿走廊向前，到右侧房间门口停下");
  instruction_input_->setMaxLength(200);
  instruction_row->addWidget(mode_label);
  instruction_row->addWidget(selection_mode_combo_);
  instruction_row->addWidget(instruction_input_, 1);
  layout->addLayout(instruction_row);

  instruction_status_label_ = new QLabel("当前指令：无", this);
  instruction_status_label_->setWordWrap(true);
  layout->addWidget(instruction_status_label_);

  auto * instruction_button_layout = new QHBoxLayout();
  instruction_start_button_ = new QPushButton("开始指令导航", this);
  instruction_start_button_->setStyleSheet(
    "QPushButton { background-color: #1f7a5a; color: white; "
    "font-weight: bold; padding: 5px; }");
  instruction_decompose_button_ = new QPushButton("分解指令", this);
  instruction_decompose_button_->setStyleSheet(
    "QPushButton { background-color: #3b6b8a; color: white; "
    "font-weight: bold; padding: 5px; }");
  instruction_stop_button_ = new QPushButton("停止指令导航", this);
  instruction_stop_button_->setStyleSheet(
    "QPushButton { background-color: #9b2c2c; color: white; "
    "font-weight: bold; padding: 5px; }");
  instruction_stop_button_->setEnabled(false);
  instruction_button_layout->addWidget(instruction_start_button_);
  instruction_button_layout->addWidget(instruction_decompose_button_);
  instruction_button_layout->addWidget(instruction_stop_button_);
  layout->addLayout(instruction_button_layout);

  cruise_label_ = new QLabel("巡航：暂无航点", this);
  cruise_label_->setWordWrap(true);
  layout->addWidget(cruise_label_);

  auto * cruise_row = new QHBoxLayout();
  cruise_start_button_ = new QPushButton("开始巡航", this);
  cruise_start_button_->setStyleSheet(
    "QPushButton { background-color: #1f7a5a; color: white; "
    "font-weight: bold; padding: 5px; }");
  cruise_start_button_->setEnabled(false);
  cruise_stop_button_ = new QPushButton("停止巡航", this);
  cruise_stop_button_->setStyleSheet(
    "QPushButton { background-color: #9b2c2c; color: white; "
    "font-weight: bold; padding: 5px; }");
  cruise_stop_button_->setEnabled(false);
  cruise_clear_button_ = new QPushButton("清除航点", this);
  cruise_clear_button_->setStyleSheet(
    "QPushButton { background-color: #555b63; color: white; "
    "font-weight: bold; padding: 5px; }");
  cruise_clear_button_->setEnabled(false);
  cruise_row->addWidget(cruise_start_button_);
  cruise_row->addWidget(cruise_stop_button_);
  cruise_row->addWidget(cruise_clear_button_);
  layout->addLayout(cruise_row);

  bev_click_label_ = new QLabel("Global BEV 点击目标：无", this);
  bev_click_label_->setWordWrap(true);
  layout->addWidget(bev_click_label_);
  bev_waypoint_split_checkbox_ = new QCheckBox(
    "按前沿航点拆分执行", this);
  bev_waypoint_split_checkbox_->setChecked(true);
  bev_waypoint_split_checkbox_->setToolTip(
    "开启：按 A* 拐点和 BEV frontier 点逐段发送；"
    "关闭：只发送最终目标。");
  layout->addWidget(bev_waypoint_split_checkbox_);
  bev_click_clear_button_ = new QPushButton("取消 BEV 目标", this);
  bev_click_clear_button_->setStyleSheet(
    "QPushButton { background-color: #555b63; color: white; "
    "font-weight: bold; padding: 5px; }");
  bev_click_clear_button_->setEnabled(false);
  layout->addWidget(bev_click_clear_button_);

  subtask_output_ = new QTextEdit(this);
  subtask_output_->setReadOnly(true);
  subtask_output_->setPlaceholderText(
    "VLM 分解出的子任务会显示在这里");
  subtask_output_->setMinimumHeight(88);
  subtask_output_->setMaximumHeight(120);
  layout->addWidget(subtask_output_);

  subtask_progress_label_ = new QLabel("当前子任务：无", this);
  subtask_progress_label_->setWordWrap(true);
  subtask_progress_label_->setStyleSheet(
    "QLabel { background-color: #3b4f63; color: white; "
    "font-weight: bold; padding: 4px; }");
  layout->addWidget(subtask_progress_label_);

  status_label_ = new QLabel(
    "点击“VLM 选点 / 重选”按钮开始。候选生成后不会自动运动。",
    this);
  status_label_->setWordWrap(true);
  status_label_->setMinimumHeight(64);
  layout->addWidget(status_label_);

  approve_button_ = new QPushButton("批准并发送到 SCAN", this);
  approve_button_->setStyleSheet(
    "QPushButton { background-color: #218c3a; color: white; "
    "font-weight: bold; padding: 5px; }");
  approve_button_->setEnabled(false);

  reselect_button_ = new QPushButton("VLM 选点 / 重选", this);
  reselect_button_->setStyleSheet(
    "QPushButton { background-color: #b35c00; color: white; "
    "font-weight: bold; padding: 5px; }");

  backup_button_ = new QPushButton("后退 0.3 m", this);
  backup_button_->setStyleSheet(
    "QPushButton { background-color: #8a5a12; color: white; "
    "font-weight: bold; padding: 5px; }");
  backup_button_->setEnabled(false);

  rotate_left_button_ = new QPushButton("左转 30°", this);
  rotate_left_button_->setStyleSheet(
    "QPushButton { background-color: #4f6d8a; color: white; "
    "font-weight: bold; padding: 5px; }");
  rotate_right_button_ = new QPushButton("右转 30°", this);
  rotate_right_button_->setStyleSheet(
    "QPushButton { background-color: #6d4f8a; color: white; "
    "font-weight: bold; padding: 5px; }");

  auto_start_button_ = new QPushButton("开始自动执行", this);
  auto_start_button_->setStyleSheet(
    "QPushButton { background-color: #1769aa; color: white; "
    "font-weight: bold; padding: 5px; }");

  auto_stop_button_ = new QPushButton("结束自动执行", this);
  auto_stop_button_->setStyleSheet(
    "QPushButton { background-color: #9b2c2c; color: white; "
    "font-weight: bold; padding: 5px; }");
  auto_stop_button_->setEnabled(false);

  auto * approve_row = new QHBoxLayout();
  approve_row->addWidget(approve_button_);
  approve_row->addWidget(reselect_button_);
  layout->addLayout(approve_row);

  auto * recovery_row = new QHBoxLayout();
  recovery_row->addWidget(backup_button_);
  recovery_row->addWidget(rotate_left_button_);
  recovery_row->addWidget(rotate_right_button_);
  layout->addLayout(recovery_row);

  auto * auto_row = new QHBoxLayout();
  auto_row->addWidget(auto_start_button_);
  auto_row->addWidget(auto_stop_button_);
  layout->addLayout(auto_row);

  visual_jev_toggle_button_ = new QPushButton(
    "展开 Visual Jev 场景判断", this);
  visual_jev_toggle_button_->setCheckable(true);
  visual_jev_toggle_button_->setStyleSheet(
    "QPushButton { background-color: #315a91; color: white; "
    "font-weight: bold; padding: 5px; }");
  layout->addWidget(visual_jev_toggle_button_);

  visual_jev_container_ = new QWidget(this);
  auto * visual_jev_layout = new QVBoxLayout(visual_jev_container_);
  visual_jev_layout->setContentsMargins(0, 0, 0, 0);
  visual_jev_layout->setSpacing(4);
  visual_jev_status_label_ = new QLabel(
    "正在连接 A4000 上的 Visual Jev…",
    visual_jev_container_);
  visual_jev_status_label_->setWordWrap(true);
  visual_jev_layout->addWidget(visual_jev_status_label_);
  visual_jev_question_edit_ = new QLineEdit(visual_jev_container_);
  visual_jev_question_edit_->setText(
    "Which description best matches the scene ahead?");
  visual_jev_question_edit_->setPlaceholderText("输入场景判断问题");
  visual_jev_layout->addWidget(visual_jev_question_edit_);
  visual_jev_options_edit_ = new QLineEdit(visual_jev_container_);
  visual_jev_options_edit_->setText(
    "an office or workspace, a hallway or corridor, "
    "an outdoor area, another scene");
  visual_jev_options_edit_->setPlaceholderText(
    "候选答案用英文逗号分隔（2–16 项）");
  visual_jev_layout->addWidget(visual_jev_options_edit_);
  visual_jev_request_button_ = new QPushButton(
    "判断当前前置相机画面",
    visual_jev_container_);
  visual_jev_request_button_->setEnabled(false);
  visual_jev_request_button_->setStyleSheet(
    "QPushButton { background-color: #315a91; color: white; "
    "font-weight: bold; padding: 5px; }");
  visual_jev_layout->addWidget(visual_jev_request_button_);
  visual_jev_result_view_ = new QTextEdit(visual_jev_container_);
  visual_jev_result_view_->setReadOnly(true);
  visual_jev_result_view_->setMinimumHeight(80);
  visual_jev_result_view_->setMaximumHeight(140);
  visual_jev_result_view_->setPlaceholderText(
    "Visual Jev 判断结果和候选概率会显示在这里");
  visual_jev_layout->addWidget(visual_jev_result_view_);
  visual_jev_container_->hide();
  layout->addWidget(visual_jev_container_);
  layout->addStretch();

  connect(approve_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::approveGoal);
  connect(reselect_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::requestReselect);
  connect(backup_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::backupDistance);
  connect(rotate_left_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::rotateLeft30);
  connect(rotate_right_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::rotateRight30);
  connect(instruction_start_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::startInstructionNavigation);
  connect(instruction_decompose_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::decomposeInstruction);
  connect(selection_mode_combo_,
    QOverload<int>::of(&QComboBox::currentIndexChanged),
    this, &VlmApprovalPanel::selectionModeChanged);
  connect(cruise_start_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::startCruise);
  connect(cruise_stop_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::stopCruise);
  connect(cruise_clear_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::clearWaypoints);
  connect(bev_click_clear_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::clearBevClick);
  connect(instruction_stop_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::stopInstructionNavigation);
  connect(auto_start_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::startAutoExecution);
  connect(auto_stop_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::stopAutoExecution);
  connect(visual_jev_request_button_, &QPushButton::clicked,
    this, &VlmApprovalPanel::requestVisualJev);
  connect(visual_jev_toggle_button_, &QPushButton::toggled,
    this, [this](bool expanded) {
      visual_jev_container_->setVisible(expanded);
      visual_jev_toggle_button_->setText(
        expanded
        ? "收起 Visual Jev 场景判断"
        : "展开 Visual Jev 场景判断");
    });

  status_timer_ = new QTimer(this);
  status_timer_->setInterval(150);
  connect(status_timer_, &QTimer::timeout,
    this, &VlmApprovalPanel::refreshStatus);
  status_timer_->start();

  visual_jev_health_timer_ = new QTimer(this);
  visual_jev_health_timer_->setInterval(10000);
  connect(visual_jev_health_timer_, &QTimer::timeout,
    this, &VlmApprovalPanel::refreshVisualJevHealth);
  visual_jev_health_timer_->start();
}

void VlmApprovalPanel::onInitialize()
{
  refreshVisualJevHealth();
  auto ros_node = getDisplayContext()->getRosNodeAbstraction().lock();
  if (!ros_node) {
    status_label_->setText("错误：RViz ROS 节点不可用。");
    approve_button_->setEnabled(false);
    reselect_button_->setEnabled(false);
    backup_button_->setEnabled(false);
    rotate_left_button_->setEnabled(false);
    rotate_right_button_->setEnabled(false);
    instruction_input_->setEnabled(false);
    selection_mode_combo_->setEnabled(false);
    instruction_start_button_->setEnabled(false);
    instruction_decompose_button_->setEnabled(false);
    instruction_stop_button_->setEnabled(false);
    cruise_start_button_->setEnabled(false);
    cruise_stop_button_->setEnabled(false);
    cruise_clear_button_->setEnabled(false);
    bev_click_clear_button_->setEnabled(false);
    auto_start_button_->setEnabled(false);
    auto_stop_button_->setEnabled(false);
    return;
  }

  auto node = ros_node->get_raw_node();
  command_pub_ = node->create_publisher<std_msgs::msg::String>(
    "/go2/vlm_approval", 10);
  cruise_control_pub_ = node->create_publisher<std_msgs::msg::String>(
    "/clicked_waypoints/control", 10);
  bev_click_goal_pub_ = node->create_publisher<
    geometry_msgs::msg::PoseStamped>(
    "/move_base_simple/goal", 10);
  bev_plan_request_pub_ = node->create_publisher<
    geometry_msgs::msg::PoseStamped>(
    "/bev_map/plan_request", 10);
  bev_plan_control_pub_ = node->create_publisher<std_msgs::msg::String>(
    "/bev_map/plan_control", 10);
  rclcpp::QoS marker_qos(1);
  marker_qos.transient_local().reliable();
  bev_click_marker_pub_ = node->create_publisher<
    visualization_msgs::msg::MarkerArray>(
    "/bev_map/clicked_goal_marker", marker_qos);
  rclcpp::QoS status_qos(1);
  status_qos.transient_local().reliable();
  status_sub_ = node->create_subscription<std_msgs::msg::String>(
    "/vlm_pixel_shadow/status", status_qos,
    [this](std_msgs::msg::String::ConstSharedPtr message) {
      std::lock_guard<std::mutex> guard(status_mutex_);
      latest_status_ = message->data;
    });
  auto_status_sub_ = node->create_subscription<std_msgs::msg::String>(
    "/vlm_pixel_shadow/auto_status", status_qos,
    [this](std_msgs::msg::String::ConstSharedPtr message) {
      std::lock_guard<std::mutex> guard(auto_status_mutex_);
      latest_auto_status_ = message->data;
    });
  instruction_tasks_sub_ = node->create_subscription<std_msgs::msg::String>(
    "/vlm_pixel_shadow/instruction_tasks", status_qos,
    [this](std_msgs::msg::String::ConstSharedPtr message) {
      std::lock_guard<std::mutex> guard(instruction_tasks_mutex_);
      latest_instruction_tasks_ = message->data;
    });
  cruise_status_sub_ = node->create_subscription<std_msgs::msg::String>(
    "/clicked_waypoints/status", status_qos,
    [this](std_msgs::msg::String::ConstSharedPtr message) {
      std::lock_guard<std::mutex> guard(cruise_status_mutex_);
      latest_cruise_status_ = message->data;
    });
  bev_click_sub_ = node->create_subscription<
    geometry_msgs::msg::PoseStamped>(
    "/bev_map/clicked_goal", 10,
    [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr message) {
      bevClickCallback(message);
    });
  bev_plan_status_sub_ = node->create_subscription<std_msgs::msg::String>(
    "/bev_map/global_plan_status", 10,
    [this](std_msgs::msg::String::ConstSharedPtr message) {
      std::lock_guard<std::mutex> guard(bev_plan_mutex_);
      latest_bev_plan_status_ = message->data;
    });
  bev_plan_path_sub_ = node->create_subscription<nav_msgs::msg::Path>(
    "/bev_map/global_plan", 10,
    [this](nav_msgs::msg::Path::ConstSharedPtr message) {
      std::vector<std::pair<double, double>> points;
      points.reserve(message->poses.size());
      for (const auto & pose : message->poses) {
        points.emplace_back(
          pose.pose.position.x,
          pose.pose.position.y);
      }
      std::lock_guard<std::mutex> guard(bev_path_mutex_);
      latest_bev_path_points_ = std::move(points);
    });
  bev_waypoint_path_sub_ = node->create_subscription<nav_msgs::msg::Path>(
    "/bev_map/global_waypoints", 10,
    [this](nav_msgs::msg::Path::ConstSharedPtr message) {
      std::vector<std::pair<double, double>> points;
      points.reserve(message->poses.size());
      for (const auto & pose : message->poses) {
        points.emplace_back(
          pose.pose.position.x,
          pose.pose.position.y);
      }
      std::lock_guard<std::mutex> guard(bev_path_mutex_);
      latest_bev_waypoints_ = std::move(points);
    });
  rclcpp::QoS odom_qos(10);
  odom_qos.best_effort();
  odom_sub_ = node->create_subscription<nav_msgs::msg::Odometry>(
    "/LIO/odom_vehicle", odom_qos,
    [this](nav_msgs::msg::Odometry::ConstSharedPtr message) {
      odomCallback(message);
    });
  rclcpp::QoS battery_qos(5);
  battery_qos.best_effort();
  battery_sub_ = node->create_subscription<std_msgs::msg::Float32>(
    "/go2/battery_percent", battery_qos,
    [this](std_msgs::msg::Float32::ConstSharedPtr message) {
      batteryCallback(message);
    });
  gps_status_sub_ = node->create_subscription<std_msgs::msg::String>(
    "/go2/gps/status", status_qos,
    [this](std_msgs::msg::String::ConstSharedPtr message) {
      std::lock_guard<std::mutex> guard(gps_status_mutex_);
      latest_gps_status_ = message->data;
      last_gps_status_time_ = std::chrono::steady_clock::now();
    });
  backup_button_->setEnabled(true);
  rotate_left_button_->setEnabled(true);
  rotate_right_button_->setEnabled(true);
  instruction_input_->setEnabled(true);
  selection_mode_combo_->setEnabled(true);
  instruction_start_button_->setEnabled(true);
  instruction_decompose_button_->setEnabled(true);
  instruction_stop_button_->setEnabled(false);
  cruise_start_button_->setEnabled(false);
  cruise_stop_button_->setEnabled(false);
  cruise_clear_button_->setEnabled(false);
  bev_click_clear_button_->setEnabled(false);
  auto_start_button_->setEnabled(true);
}

void VlmApprovalPanel::publishCommand(const std::string & command)
{
  if (!command_pub_) {
    status_label_->setText("错误：审批命令发布器未初始化。");
    return;
  }
  std_msgs::msg::String message;
  message.data = command;
  command_pub_->publish(message);
}

void VlmApprovalPanel::publishCruiseCommand(const std::string & command)
{
  if (!cruise_control_pub_) {
    status_label_->setText("错误：巡航命令发布器未初始化。");
    return;
  }
  std_msgs::msg::String message;
  message.data = command;
  cruise_control_pub_->publish(message);
}

void VlmApprovalPanel::setVisualJevStatus(
  const QString & text,
  bool ready)
{
  visual_jev_status_label_->setText(text);
  visual_jev_request_button_->setEnabled(
    ready && !visual_jev_request_active_);
}

void VlmApprovalPanel::refreshVisualJevHealth()
{
  if (!visual_jev_network_ || visual_jev_health_active_) {
    return;
  }
  visual_jev_health_active_ = true;
  QUrl health_url = visual_jev_decide_url_;
  health_url.setPath("/health");
  health_url.setQuery(QString());
  auto * reply = visual_jev_network_->get(QNetworkRequest(health_url));
  QTimer::singleShot(5000, reply, &QNetworkReply::abort);
  connect(reply, &QNetworkReply::finished, this, [this, reply]() {
    visual_jev_health_active_ = false;
    const QByteArray payload = reply->readAll();
    const auto network_error = reply->error();
    const QString network_message = reply->errorString();
    reply->deleteLater();
    if (network_error != QNetworkReply::NoError) {
      setVisualJevStatus("Visual Jev 未连接：" + network_message);
      return;
    }
    Json::Value health;
    Json::CharReaderBuilder builder;
    std::string errors;
    std::istringstream stream(payload.toStdString());
    if (!Json::parseFromStream(builder, stream, &health, &errors)) {
      setVisualJevStatus("Visual Jev 返回了无法识别的状态。");
      return;
    }
    if (!health.get("ready", false).asBool()) {
      const std::string loading = health.get(
        "loading", "模型尚未就绪").asString();
      setVisualJevStatus(
        QString("Visual Jev 启动中：%1")
          .arg(QString::fromStdString(loading)));
      return;
    }
    const QString backend = QString::fromStdString(
      health.get("backend", "unknown").asString());
    if (backend != "tensorrt-w4a16-full-graph") {
      setVisualJevStatus(
        QString("Visual Jev 后端不可用，当前为 %1").arg(backend));
      return;
    }
    setVisualJevStatus(
      "Visual Jev 已就绪 · A4000 TensorRT 整图",
      true);
  });
}

void VlmApprovalPanel::requestVisualJev()
{
  if (!visual_jev_network_ || visual_jev_request_active_) {
    return;
  }
  const QString instruction =
    visual_jev_question_edit_->text().trimmed();
  if (instruction.isEmpty()) {
    visual_jev_status_label_->setText("请输入要判断的问题。");
    return;
  }
  QStringList options = visual_jev_options_edit_->text().split(
    ",", QString::SkipEmptyParts);
  for (QString & option : options) {
    option = option.trimmed();
  }
  options.removeAll(QString());
  if (options.size() < 2 || options.size() > 16) {
    visual_jev_status_label_->setText(
      "候选答案需要 2–16 项，用英文逗号分隔。");
    return;
  }

  visual_jev_request_active_ = true;
  visual_jev_request_button_->setEnabled(false);
  setVisualJevStatus("正在从 Go2 前置相机抓取画面…");
  auto * reply = visual_jev_network_->get(
    QNetworkRequest(front_camera_url_));
  QTimer::singleShot(10000, reply, &QNetworkReply::abort);
  connect(reply, &QNetworkReply::finished, this, [this, reply]() {
    const QByteArray image_jpeg = reply->readAll();
    const auto network_error = reply->error();
    const QString network_message = reply->errorString();
    reply->deleteLater();
    if (network_error != QNetworkReply::NoError ||
      image_jpeg.isEmpty())
    {
      visual_jev_request_active_ = false;
      visual_jev_result_view_->setPlainText(
        "读取 Go2 前置相机失败：" + network_message);
      refreshVisualJevHealth();
      return;
    }
    setVisualJevStatus("正在请求 A4000 TensorRT 整图判断…");
    submitVisualJev(image_jpeg);
  });
}

void VlmApprovalPanel::submitVisualJev(
  const QByteArray & image_jpeg)
{
  const QString instruction =
    visual_jev_question_edit_->text().trimmed();
  QStringList options = visual_jev_options_edit_->text().split(
    ",", QString::SkipEmptyParts);
  for (QString & option : options) {
    option = option.trimmed();
  }
  options.removeAll(QString());

  Json::Value request;
  request["state"] =
    "The image is the current view from a Go2 robot's front camera.";
  Json::Value question(Json::objectValue);
  question["name"] = "visual_jev_scene";
  question["type"] = "choice";
  question["instructions"] = instruction.toStdString();
  for (const QString & option : options) {
    question["options"].append(option.toStdString());
  }
  request["questions"].append(question);
  request["image_base64"] =
    QString::fromLatin1(image_jpeg.toBase64()).toStdString();
  Json::StreamWriterBuilder writer;
  writer["indentation"] = "";
  const QByteArray payload = QByteArray::fromStdString(
    Json::writeString(writer, request));
  QNetworkRequest network_request(visual_jev_decide_url_);
  network_request.setHeader(
    QNetworkRequest::ContentTypeHeader,
    "application/json");
  auto * reply = visual_jev_network_->post(
    network_request, payload);
  QTimer::singleShot(120000, reply, &QNetworkReply::abort);
  connect(reply, &QNetworkReply::finished, this, [this, reply]() {
    visual_jev_request_active_ = false;
    const QByteArray response = reply->readAll();
    const auto network_error = reply->error();
    const QString network_message = reply->errorString();
    reply->deleteLater();
    if (network_error != QNetworkReply::NoError) {
      visual_jev_result_view_->setPlainText(
        "Visual Jev 请求失败：" + network_message);
      refreshVisualJevHealth();
      return;
    }
    Json::Value result;
    Json::CharReaderBuilder builder;
    std::string errors;
    std::istringstream stream(response.toStdString());
    if (!Json::parseFromStream(builder, stream, &result, &errors)) {
      visual_jev_result_view_->setPlainText(
        "无法解析 Visual Jev 的判断结果。");
      refreshVisualJevHealth();
      return;
    }
    if (result.isMember("error")) {
      visual_jev_result_view_->setPlainText(
        QString("Visual Jev 请求失败：%1")
          .arg(QString::fromStdString(
            result["error"].asString())));
      refreshVisualJevHealth();
      return;
    }
    QStringList lines;
    const Json::Value answers = result["answers"];
    for (const Json::Value & answer : answers) {
      lines << QString("判断：%1")
        .arg(QString::fromStdString(
          answer.get("decision", "").asString()));
      const Json::Value answer_options = answer["options"];
      const Json::Value probabilities = answer["probabilities"];
      for (
        Json::ArrayIndex index = 0;
        index < answer_options.size();
        ++index)
      {
        const double probability =
          index < probabilities.size()
          ? probabilities[index].asDouble()
          : 0.0;
        lines << QString("  %1  %2%")
          .arg(QString::fromStdString(
            answer_options[index].asString()))
          .arg(probability * 100.0, 0, 'f', 1);
      }
    }
    const QString backend = QString::fromStdString(
      result.get("backend", "unknown").asString());
    const int elapsed_ms =
      result.get("end_to_end_ms", 0).asInt();
    lines << QString("后端：%1 · 耗时：%2 ms")
      .arg(backend)
      .arg(elapsed_ms);
    visual_jev_result_view_->setPlainText(lines.join("\n"));
    refreshVisualJevHealth();
  });
}

void VlmApprovalPanel::odomCallback(
  const nav_msgs::msg::Odometry::ConstSharedPtr & message)
{
  const auto now = std::chrono::steady_clock::now();
  const auto & pose = message->pose.pose;
  updateBevNavigationDistance(
    pose.position.x,
    pose.position.y);
  const MotionSample sample{
    now,
    pose.position.x,
    pose.position.y,
    yawFromQuaternion(pose.orientation),
  };

  std::lock_guard<std::mutex> guard(motion_mutex_);
  if (
    has_odom_ &&
    now - last_odom_time_ > std::chrono::milliseconds(2000))
  {
    motion_samples_.clear();
    motion_ready_ = false;
    motion_state_candidate_ticks_ = 0;
  }
  has_odom_ = true;
  last_odom_time_ = now;
  motion_samples_.push_back(sample);
  while (
    !motion_samples_.empty() &&
    now - motion_samples_.front().time > std::chrono::milliseconds(1000))
  {
    motion_samples_.pop_front();
  }
  if (motion_samples_.size() < 2) {
    return;
  }

  const auto & oldest = motion_samples_.front();
  const double span = std::chrono::duration<double>(
    now - oldest.time).count();
  if (span < 0.7) {
    return;
  }
  const double distance = std::hypot(
    sample.x - oldest.x,
    sample.y - oldest.y);
  const double yaw_change = std::abs(
    wrapAngle(sample.yaw - oldest.yaw));
  motion_speed_ = distance / span;
  motion_yaw_rate_ = yaw_change / span;
  const bool candidate_moving =
    motion_speed_ > 0.03 ||
    motion_yaw_rate_ > 0.05;
  if (candidate_moving == is_moving_) {
    motion_state_candidate_ticks_ = 0;
  } else if (++motion_state_candidate_ticks_ >= 2) {
    is_moving_ = candidate_moving;
    motion_state_candidate_ticks_ = 0;
  }
  motion_ready_ = true;
}

void VlmApprovalPanel::batteryCallback(
  const std_msgs::msg::Float32::ConstSharedPtr & message)
{
  if (!std::isfinite(message->data)) {
    return;
  }
  std::lock_guard<std::mutex> guard(battery_mutex_);
  battery_percent_ = std::max(
    0.0,
    std::min(100.0, static_cast<double>(message->data)));
  has_battery_ = true;
  last_battery_time_ = std::chrono::steady_clock::now();
}

void VlmApprovalPanel::refreshBattery()
{
  bool has_battery = false;
  double percent = 0.0;
  {
    std::lock_guard<std::mutex> guard(battery_mutex_);
    has_battery = has_battery_;
    percent = battery_percent_;
    if (
      has_battery &&
      std::chrono::steady_clock::now() - last_battery_time_ >
      std::chrono::seconds(5))
    {
      has_battery = false;
    }
  }
  if (!has_battery) {
    battery_bar_->setFormat("电量 --");
    battery_bar_->setValue(0);
    if (battery_style_class_ == "unknown") {
      return;
    }
    battery_style_class_ = "unknown";
    battery_bar_->setStyleSheet(
      "QProgressBar { background-color: #2b3036; color: white; "
      "border: 1px solid #666; border-radius: 4px; "
      "font-weight: bold; text-align: center; }"
      "QProgressBar::chunk { background-color: #555555; "
      "border-radius: 3px; }");
    battery_bar_->setToolTip("等待机械狗 BMS 电量数据");
    return;
  }

  const int value = static_cast<int>(std::lround(percent));
  battery_bar_->setValue(value);
  battery_bar_->setFormat("电量 %p%");
  battery_bar_->setToolTip(
    QString("机械狗 BMS 电量：%1%").arg(value));
  std::string style_class;
  const char * chunk_color = "#2e9e5b";
  if (value < 20) {
    style_class = "low";
    chunk_color = "#c73b3b";
  } else if (value < 50) {
    style_class = "medium";
    chunk_color = "#c88518";
  } else {
    style_class = "good";
  }
  if (style_class == battery_style_class_) {
    return;
  }
  battery_style_class_ = style_class;
  battery_bar_->setStyleSheet(
    QString(
      "QProgressBar { background-color: #2b3036; color: white; "
      "border: 1px solid #666; border-radius: 4px; "
      "font-weight: bold; text-align: center; }"
      "QProgressBar::chunk { background-color: %1; "
      "border-radius: 3px; }")
    .arg(chunk_color));
}

void VlmApprovalPanel::refreshGpsStatus()
{
  std::string status;
  std::chrono::steady_clock::time_point received_at;
  {
    std::lock_guard<std::mutex> guard(gps_status_mutex_);
    status = latest_gps_status_;
    received_at = last_gps_status_time_;
  }
  const auto now = std::chrono::steady_clock::now();
  if (
    status.empty() ||
    now - received_at > std::chrono::seconds(2))
  {
    gps_label_->setText(
      status.empty()
      ? "GPS：等待 Go2 GNSS 数据"
      : "GPS：定位状态节点无响应");
    if (gps_style_class_ != "unknown") {
      gps_style_class_ = "unknown";
      gps_label_->setStyleSheet(
        "QLabel { background-color: #444444; color: white; "
        "font-weight: bold; padding: 5px; }");
    }
    return;
  }

  Json::Value root;
  Json::CharReaderBuilder builder;
  std::string errors;
  std::istringstream stream(status);
  if (!Json::parseFromStream(builder, stream, &root, &errors)) {
    gps_label_->setText("GPS：定位状态数据解析失败");
    return;
  }

  const bool ok = root.get("ok", false).asBool();
  const double age_s =
    root.isMember("age_s") && root["age_s"].isNumeric()
    ? root["age_s"].asDouble()
    : 0.0;
  QString text;
  std::string style_class;
  if (ok) {
    const bool indoor_anchor =
      root.get("source", "").asString() == "slam_anchor";
    const double latitude = root.get("lat", 0.0).asDouble();
    const double longitude = root.get("lon", 0.0).asDouble();
    const int coordinate_decimals = indoor_anchor ? 5 : 6;
    const QString lat_hemisphere = latitude >= 0.0 ? "N" : "S";
    const QString lon_hemisphere = longitude >= 0.0 ? "E" : "W";
    text = QString(
      "%1 | %2°%3, %4°%5")
      .arg(indoor_anchor ? "室内推算" : "GPS")
      .arg(std::abs(latitude), 0, 'f', coordinate_decimals)
      .arg(lat_hemisphere)
      .arg(std::abs(longitude), 0, 'f', coordinate_decimals)
      .arg(lon_hemisphere);
    QStringList details;
    if (root.isMember("distance_from_anchor_m")) {
      details << QString("距锚点 %1m")
        .arg(root["distance_from_anchor_m"].asDouble(), 0, 'f', 2);
    }
    const int satellites = root.get("satellites", 0).asInt();
    if (satellites > 0) {
      details << QString("卫星 %1").arg(satellites);
    }
    details << QString("%1s前").arg(age_s, 0, 'f', 1);
    text += " | " + details.join(" | ");
    style_class = indoor_anchor ? "indoor" : "fix";
    if (root.isMember("anchor_source")) {
      gps_label_->setToolTip(QString::fromStdString(
        root["anchor_source"].asString()));
    } else {
      gps_label_->setToolTip(QString());
    }
  } else {
    const QString message = QString::fromStdString(
      root.get("message", "等待卫星定位").asString());
    text = "GPS：" + message;
    if (root.isMember("age_s") && !root["age_s"].isNull()) {
      text += QString(" · 更新 %1 s前").arg(age_s, 0, 'f', 1);
    }
    style_class = root.get("state", "").asString() == "waiting"
      ? "waiting"
      : "unknown";
  }
  gps_label_->setText(text);
  if (style_class == gps_style_class_) {
    return;
  }
  gps_style_class_ = style_class;
  if (style_class == "fix") {
    gps_label_->setStyleSheet(
      "QLabel { background-color: #1f7a5a; color: white; "
      "font-weight: bold; padding: 5px; }");
  } else if (style_class == "indoor") {
    gps_label_->setStyleSheet(
      "QLabel { background-color: #2f5f8f; color: white; "
      "font-weight: bold; padding: 5px; }");
  } else if (style_class == "waiting") {
    gps_label_->setStyleSheet(
      "QLabel { background-color: #8a6d1d; color: white; "
      "font-weight: bold; padding: 5px; }");
  } else {
    gps_label_->setStyleSheet(
      "QLabel { background-color: #444444; color: white; "
      "font-weight: bold; padding: 5px; }");
  }
}

void VlmApprovalPanel::updateBevNavigationDistance(
  double world_x,
  double world_y)
{
  bool send_next = false;
  double next_x = 0.0;
  double next_y = 0.0;
  std::lock_guard<std::mutex> guard(bev_nav_mutex_);
  if (!bev_navigation_active_) {
    return;
  }
  const auto now = std::chrono::steady_clock::now();
  if (
    bev_waypoint_active_ &&
    bev_nav_waypoint_index_ < bev_nav_waypoints_.size())
  {
    const auto & waypoint =
      bev_nav_waypoints_[bev_nav_waypoint_index_];
    const double waypoint_distance = std::hypot(
      world_x - waypoint.first,
      world_y - waypoint.second);
    if (waypoint_distance <= 0.35) {
      if (bev_waypoint_within_since_ ==
        std::chrono::steady_clock::time_point{})
      {
        bev_waypoint_within_since_ = now;
      } else if (
        now - bev_waypoint_within_since_ >=
        std::chrono::milliseconds(500) &&
        now - bev_last_waypoint_sent_ >=
        std::chrono::milliseconds(700))
      {
        ++bev_nav_waypoint_index_;
        bev_waypoint_within_since_ =
          std::chrono::steady_clock::time_point{};
        if (bev_nav_waypoint_index_ < bev_nav_waypoints_.size()) {
          next_x = bev_nav_waypoints_[bev_nav_waypoint_index_].first;
          next_y = bev_nav_waypoints_[bev_nav_waypoint_index_].second;
          bev_last_waypoint_sent_ = now;
          send_next = true;
        } else {
          bev_waypoint_active_ = false;
        }
      }
    } else {
      bev_waypoint_within_since_ =
        std::chrono::steady_clock::time_point{};
    }
  }
  bev_nav_distance_ = std::hypot(
    world_x - bev_nav_goal_x_,
    world_y - bev_nav_goal_y_);
  if (bev_nav_distance_ <= 0.45) {
    if (bev_nav_within_goal_since_ ==
      std::chrono::steady_clock::time_point{})
    {
      bev_nav_within_goal_since_ = now;
    } else if (
      now - bev_nav_within_goal_since_ >=
      std::chrono::milliseconds(1200) &&
      now - bev_nav_started_at_ >= std::chrono::seconds(2))
    {
      bev_navigation_active_ = false;
      bev_navigation_completed_ = true;
      bev_nav_completed_at_ = now;
      bev_nav_arrival_ticks_ = 0;
    }
  } else {
    bev_nav_within_goal_since_ =
      std::chrono::steady_clock::time_point{};
    bev_nav_arrival_ticks_ = 0;
  }
  if (send_next) {
    publishBevGoal(next_x, next_y);
  }
}

bool VlmApprovalPanel::bevTaskDisplay(
  QString & text,
  std::string & style_class)
{
  bool active = false;
  bool completed = false;
  double goal_x = 0.0;
  double goal_y = 0.0;
  double distance = 0.0;
  bool waypoint_active = false;
  size_t waypoint_index = 0;
  size_t waypoint_total = 0;
  {
    std::lock_guard<std::mutex> guard(bev_nav_mutex_);
    const auto now = std::chrono::steady_clock::now();
    if (
      bev_navigation_completed_ &&
      now - bev_nav_completed_at_ > std::chrono::seconds(5))
    {
      bev_navigation_completed_ = false;
    }
    active = bev_navigation_active_;
    completed = bev_navigation_completed_;
    goal_x = bev_nav_goal_x_;
    goal_y = bev_nav_goal_y_;
    distance = bev_nav_distance_;
    waypoint_active = bev_waypoint_active_;
    waypoint_index = bev_nav_waypoint_index_;
    waypoint_total = bev_nav_waypoints_.size();
  }
  if (active) {
    if (waypoint_active && waypoint_total > 0) {
      text = QString(
        "任务状态：正在执行基于 BEV 视图的全局导航 · 航点 %1/%2\n"
        "最终目标 [%3, %4] · 距目标 %5 m")
        .arg(std::min(waypoint_index + 1, waypoint_total))
        .arg(waypoint_total)
        .arg(goal_x, 0, 'f', 2)
        .arg(goal_y, 0, 'f', 2)
        .arg(distance, 0, 'f', 2);
    } else {
      text = QString(
        "任务状态：正在执行基于 BEV 视图的全局导航\n"
        "目标 [%1, %2] · 距目标 %3 m")
        .arg(goal_x, 0, 'f', 2)
        .arg(goal_y, 0, 'f', 2)
        .arg(distance, 0, 'f', 2);
    }
    style_class = "bev";
    return true;
  }
  if (completed) {
    text = "任务状态：BEV 全局导航已完成";
    style_class = "completed";
    return true;
  }
  return false;
}

void VlmApprovalPanel::setTaskStatusLabel(
  const QString & text,
  const std::string & style_class)
{
  auto_label_->setText(text);
  if (style_class == auto_style_class_) {
    return;
  }
  auto_style_class_ = style_class;
  if (style_class == "bev") {
    auto_label_->setStyleSheet(
      "QLabel { background-color: #b35c00; color: white; "
      "font-weight: bold; padding: 6px; }");
  } else if (style_class == "completed") {
    auto_label_->setStyleSheet(
      "QLabel { background-color: #218c3a; color: white; "
      "font-weight: bold; padding: 6px; }");
  } else if (style_class == "active") {
    auto_label_->setStyleSheet(
      "QLabel { background-color: #1769aa; color: white; "
      "font-weight: bold; padding: 6px; }");
  } else if (style_class == "stopping") {
    auto_label_->setStyleSheet(
      "QLabel { background-color: #8a6d1d; color: white; "
      "font-weight: bold; padding: 6px; }");
  } else {
    auto_label_->setStyleSheet(
      "QLabel { background-color: #444444; color: white; "
      "font-weight: bold; padding: 6px; }");
  }
}

void VlmApprovalPanel::bevClickCallback(
  const geometry_msgs::msg::PoseStamped::ConstSharedPtr & message)
{
  if (
    !message->header.frame_id.empty() &&
    message->header.frame_id != "world" &&
    message->header.frame_id != "map")
  {
    status_label_->setText(
      "Global BEV 点击目标坐标系不是 world/map，已拒绝。");
    return;
  }
  const double world_x = message->pose.position.x;
  const double world_y = message->pose.position.y;
  {
    std::lock_guard<std::mutex> guard(bev_plan_mutex_);
    latest_bev_plan_status_.clear();
    last_rendered_bev_plan_status_.clear();
  }
  {
    std::lock_guard<std::mutex> guard(bev_path_mutex_);
    latest_bev_path_points_.clear();
    latest_bev_waypoints_.clear();
  }
  {
    std::lock_guard<std::mutex> guard(bev_click_mutex_);
    has_pending_bev_click_ = true;
    pending_bev_x_ = world_x;
    pending_bev_y_ = world_y;
    bev_planning_active_ = false;
    bev_path_ready_ = false;
    bev_plan_points_ = 0;
    bev_plan_length_m_ = 0.0;
    bev_plan_waypoints_ = 0;
  }
  {
    std::lock_guard<std::mutex> guard(bev_nav_mutex_);
    bev_waypoint_active_ = false;
    bev_nav_waypoints_.clear();
    bev_nav_waypoint_index_ = 0;
  }
  if (bev_plan_control_pub_) {
    std_msgs::msg::String clear;
    clear.data = "clear";
    bev_plan_control_pub_->publish(clear);
  }
  publishBevGoalMarker(world_x, world_y);
  status_label_->setText(
    QString("已收到 Global BEV 点击目标 [%1, %2]，请点击“BEV 全局规划”。")
      .arg(world_x, 0, 'f', 3)
      .arg(world_y, 0, 'f', 3));
  refreshBevClickStatus();
}

void VlmApprovalPanel::updateMotionLabel()
{
  bool has_odom;
  bool motion_ready;
  bool is_moving;
  double speed;
  double yaw_rate;
  std::chrono::steady_clock::time_point last_odom_time;
  {
    std::lock_guard<std::mutex> guard(motion_mutex_);
    has_odom = has_odom_;
    motion_ready = motion_ready_;
    is_moving = is_moving_;
    speed = motion_speed_;
    yaw_rate = motion_yaw_rate_;
    last_odom_time = last_odom_time_;
  }

  const auto now = std::chrono::steady_clock::now();
  std::string style_class;
  QString text;
  if (
    !has_odom ||
    now - last_odom_time > std::chrono::milliseconds(2000))
  {
    style_class = "unknown";
    text = "机械狗状态：状态未知（里程计超时）";
  } else if (!motion_ready) {
    style_class = "settling";
    text = "机械狗状态：判定中…";
  } else if (is_moving) {
    style_class = "moving";
    text = QString("机械狗状态：运动中  v=%1 m/s  ω=%2 rad/s")
      .arg(speed, 0, 'f', 2)
      .arg(yaw_rate, 0, 'f', 2);
  } else {
    style_class = "stationary";
    text = QString("机械狗状态：停稳  v=%1 m/s  ω=%2 rad/s")
      .arg(speed, 0, 'f', 2)
      .arg(yaw_rate, 0, 'f', 2);
  }
  motion_label_->setText(text);
  if (style_class == motion_style_class_) {
    return;
  }
  motion_style_class_ = style_class;
  if (style_class == "stationary") {
    motion_label_->setStyleSheet(
      "QLabel { background-color: #218c3a; color: white; "
      "font-weight: bold; padding: 6px; }");
  } else if (style_class == "moving") {
    motion_label_->setStyleSheet(
      "QLabel { background-color: #b35c00; color: white; "
      "font-weight: bold; padding: 6px; }");
  } else if (style_class == "settling") {
    motion_label_->setStyleSheet(
      "QLabel { background-color: #8a6d1d; color: white; "
      "font-weight: bold; padding: 6px; }");
  } else {
    motion_label_->setStyleSheet(
      "QLabel { background-color: #555555; color: white; "
      "font-weight: bold; padding: 6px; }");
  }
}

void VlmApprovalPanel::approveGoal()
{
  bool has_bev_target = false;
  {
    std::lock_guard<std::mutex> guard(bev_click_mutex_);
    has_bev_target = has_pending_bev_click_;
  }
  if (has_bev_target) {
    bool path_ready = false;
    {
      std::lock_guard<std::mutex> guard(bev_click_mutex_);
      path_ready = bev_path_ready_;
    }
    if (path_ready) {
      approveBevClick();
    } else {
      requestBevPlan();
    }
    return;
  }
  if (!approve_button_->isEnabled()) {
    status_label_->setText("当前没有待批准的 VLM 候选点。");
    return;
  }
  publishCommand("approve");
  status_label_->setText(
    approve_is_backup_
    ? "已提交批准，等待 VLM 节点执行后退。"
    : (approve_is_rotation_
      ? "已提交批准，等待 VLM 节点执行旋转。"
      : "已提交批准，等待 VLM 节点发送 SCAN 目标。"));
}

void VlmApprovalPanel::requestReselect()
{
  publishCommand("reselect");
  status_label_->setText(
    "已请求 VLM 选点，正在等待新的候选点。");
}

void VlmApprovalPanel::backupDistance()
{
  publishCommand("backup");
  status_label_->setText(
    "已请求后退，正在按后方净距限制最大 0.3 m。");
}

void VlmApprovalPanel::rotateLeft30()
{
  publishCommand("rotate_left_30");
  status_label_->setText("已请求左转 30°。");
}

void VlmApprovalPanel::rotateRight30()
{
  publishCommand("rotate_right_30");
  status_label_->setText("已请求右转 30°。");
}

void VlmApprovalPanel::decomposeInstruction()
{
  const QString instruction = instruction_input_->text().trimmed();
  if (instruction.isEmpty()) {
    status_label_->setText("请先输入需要分解的自然语言导航指令。");
    return;
  }

  Json::Value payload;
  payload["command"] = "mission_decompose";
  payload["instruction"] = instruction.toStdString();
  Json::StreamWriterBuilder builder;
  builder["indentation"] = "";
  publishCommand(Json::writeString(builder, payload));

  instruction_display_ = instruction.toStdString();
  instruction_status_label_->setText(
    QString("当前指令：") + instruction);
  subtask_output_->setPlainText("正在让 VLM 分解指令，请稍候…");
  status_label_->setText(
    "正在分解指令。本阶段只输出子任务，不会启动机械狗。");
  instruction_decompose_button_->setEnabled(false);
}

void VlmApprovalPanel::selectionModeChanged(int index)
{
  if (!selection_mode_combo_ || index < 0) {
    return;
  }
  const QString mode = selection_mode_combo_->itemData(index).toString();
  if (mode.isEmpty()) {
    return;
  }
  Json::Value payload;
  payload["command"] = "selection_mode";
  payload["mode"] = mode.toStdString();
  Json::StreamWriterBuilder builder;
  builder["indentation"] = "";
  publishCommand(Json::writeString(builder, payload));
  status_label_->setText(
    mode == "bev"
    ? "选点方式已切换为 BEV 俯视图。"
    : "选点方式已切换为前视相机。");
}

void VlmApprovalPanel::startCruise()
{
  publishCruiseCommand("start");
  cruise_label_->setText("巡航：已请求开始");
  status_label_->setText(
    "已请求开始多航点巡航，SCAN-Planner 将逐段使用局部 A*/B-spline 规划。");
}

void VlmApprovalPanel::stopCruise()
{
  publishCruiseCommand("stop");
  cruise_label_->setText("巡航：已请求停止");
  status_label_->setText("已请求停止巡航。");
}

void VlmApprovalPanel::clearWaypoints()
{
  publishCruiseCommand("clear");
  cruise_label_->setText("巡航：航点已清除");
  status_label_->setText("已请求清除全部点击航点。");
}

void VlmApprovalPanel::publishBevGoalMarker(
  double world_x,
  double world_y)
{
  if (!bev_click_marker_pub_) {
    return;
  }
  const auto stamp = rclcpp::Clock(RCL_ROS_TIME).now();
  visualization_msgs::msg::MarkerArray markers;
  visualization_msgs::msg::Marker clear;
  clear.action = visualization_msgs::msg::Marker::DELETEALL;
  markers.markers.push_back(clear);

  visualization_msgs::msg::Marker base;
  base.header.frame_id = "world";
  base.header.stamp = stamp;
  base.ns = "bev_click_goal";
  base.id = 1;
  base.type = visualization_msgs::msg::Marker::CYLINDER;
  base.action = visualization_msgs::msg::Marker::ADD;
  base.pose.position.x = world_x;
  base.pose.position.y = world_y;
  base.pose.position.z = 0.025;
  base.pose.orientation.w = 1.0;
  base.scale.x = 0.32;
  base.scale.y = 0.32;
  base.scale.z = 0.04;
  base.color.r = 1.0;
  base.color.g = 0.42;
  base.color.b = 0.04;
  base.color.a = 0.95;
  markers.markers.push_back(base);

  visualization_msgs::msg::Marker stem;
  stem.header.frame_id = "world";
  stem.header.stamp = stamp;
  stem.ns = "bev_click_goal";
  stem.id = 2;
  stem.type = visualization_msgs::msg::Marker::CYLINDER;
  stem.action = visualization_msgs::msg::Marker::ADD;
  stem.pose.position.x = world_x;
  stem.pose.position.y = world_y;
  stem.pose.position.z = 0.44;
  stem.pose.orientation.w = 1.0;
  stem.scale.x = 0.07;
  stem.scale.y = 0.07;
  stem.scale.z = 0.82;
  stem.color.r = 1.0;
  stem.color.g = 0.42;
  stem.color.b = 0.04;
  stem.color.a = 0.95;
  markers.markers.push_back(stem);

  visualization_msgs::msg::Marker head;
  head.header.frame_id = "world";
  head.header.stamp = stamp;
  head.ns = "bev_click_goal";
  head.id = 3;
  head.type = visualization_msgs::msg::Marker::SPHERE;
  head.action = visualization_msgs::msg::Marker::ADD;
  head.pose.position.x = world_x;
  head.pose.position.y = world_y;
  head.pose.position.z = 0.92;
  head.pose.orientation.w = 1.0;
  head.scale.x = 0.24;
  head.scale.y = 0.24;
  head.scale.z = 0.24;
  head.color.r = 1.0;
  head.color.g = 0.42;
  head.color.b = 0.04;
  head.color.a = 0.98;
  markers.markers.push_back(head);

  visualization_msgs::msg::Marker label;
  label.header.frame_id = "world";
  label.header.stamp = stamp;
  label.ns = "bev_click_goal";
  label.id = 4;
  label.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
  label.action = visualization_msgs::msg::Marker::ADD;
  label.pose.position.x = world_x;
  label.pose.position.y = world_y;
  label.pose.position.z = 1.18;
  label.pose.orientation.w = 1.0;
  label.scale.z = 0.20;
  label.color.r = 1.0;
  label.color.g = 0.52;
  label.color.b = 0.08;
  label.color.a = 0.98;
  label.text = QString("BEV GOAL [%1, %2]")
    .arg(world_x, 0, 'f', 2)
    .arg(world_y, 0, 'f', 2)
    .toStdString();
  markers.markers.push_back(label);
  bev_click_marker_pub_->publish(markers);
}

void VlmApprovalPanel::clearBevGoalMarker()
{
  if (!bev_click_marker_pub_) {
    return;
  }
  visualization_msgs::msg::MarkerArray markers;
  visualization_msgs::msg::Marker clear;
  clear.action = visualization_msgs::msg::Marker::DELETEALL;
  markers.markers.push_back(clear);
  bev_click_marker_pub_->publish(markers);
}

void VlmApprovalPanel::publishBevGoal(double world_x, double world_y)
{
  if (!bev_click_goal_pub_) {
    return;
  }
  geometry_msgs::msg::PoseStamped goal;
  goal.header.frame_id = "world";
  goal.header.stamp = rclcpp::Clock(RCL_ROS_TIME).now();
  goal.pose.position.x = world_x;
  goal.pose.position.y = world_y;
  goal.pose.position.z = 0.0;
  goal.pose.orientation.w = 1.0;
  bev_click_goal_pub_->publish(goal);
}

void VlmApprovalPanel::approveBevClick()
{
  bool has_target = false;
  double world_x = 0.0;
  double world_y = 0.0;
  {
    std::lock_guard<std::mutex> guard(bev_click_mutex_);
    has_target = has_pending_bev_click_;
    world_x = pending_bev_x_;
    world_y = pending_bev_y_;
    has_pending_bev_click_ = false;
    bev_planning_active_ = false;
    bev_path_ready_ = false;
    bev_plan_points_ = 0;
    bev_plan_length_m_ = 0.0;
    bev_plan_waypoints_ = 0;
  }
  if (!has_target || !bev_click_goal_pub_) {
    refreshBevClickStatus();
    return;
  }
  const bool split_waypoints =
    bev_waypoint_split_checkbox_ &&
    bev_waypoint_split_checkbox_->isChecked();
  std::vector<std::pair<double, double>> path_points;
  std::vector<std::pair<double, double>> planned_waypoints;
  {
    std::lock_guard<std::mutex> guard(bev_path_mutex_);
    path_points = latest_bev_path_points_;
    planned_waypoints = latest_bev_waypoints_;
  }
  double current_x = world_x;
  double current_y = world_y;
  {
    std::lock_guard<std::mutex> guard(motion_mutex_);
    if (!motion_samples_.empty()) {
      current_x = motion_samples_.back().x;
      current_y = motion_samples_.back().y;
    }
  }
  std::vector<std::pair<double, double>> waypoints;
  if (split_waypoints) {
    const auto append_waypoint =
      [&waypoints, current_x, current_y](
        const std::pair<double, double> & point) {
        if (
          std::hypot(point.first - current_x, point.second - current_y) <
          0.25)
        {
          return;
        }
        if (
          !waypoints.empty() &&
          std::hypot(
            point.first - waypoints.back().first,
            point.second - waypoints.back().second) < 0.25)
        {
          return;
        }
        waypoints.push_back(point);
      };
    if (!planned_waypoints.empty()) {
      for (const auto & point : planned_waypoints) {
        append_waypoint(point);
      }
    } else {
      for (const auto & point : path_points) {
        append_waypoint(point);
      }
    }
    if (
      waypoints.empty() ||
      std::hypot(
        waypoints.back().first - world_x,
        waypoints.back().second - world_y) > 0.05)
    {
      waypoints.emplace_back(world_x, world_y);
    }
  } else {
    waypoints.emplace_back(world_x, world_y);
  }
  const auto waypoint_started_at = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> guard(bev_nav_mutex_);
    bev_navigation_active_ = true;
    bev_navigation_completed_ = false;
    bev_nav_goal_x_ = world_x;
    bev_nav_goal_y_ = world_y;
    bev_nav_waypoints_ = split_waypoints
      ? waypoints
      : std::vector<std::pair<double, double>>{};
    bev_nav_waypoint_index_ = 0;
    bev_waypoint_active_ = split_waypoints && !waypoints.empty();
    bev_last_waypoint_sent_ = waypoint_started_at;
    bev_waypoint_within_since_ =
      std::chrono::steady_clock::time_point{};
    bev_nav_distance_ = std::hypot(
      current_x - world_x,
      current_y - world_y);
    bev_nav_arrival_ticks_ = 0;
    bev_nav_started_at_ = waypoint_started_at;
    bev_nav_within_goal_since_ =
      std::chrono::steady_clock::time_point{};
  }
  publishBevGoal(waypoints.front().first, waypoints.front().second);
  clearBevGoalMarker();
  status_label_->setText(
    split_waypoints
    ? QString(
      "已批准 BEV 路径，将分 %1 个前沿/拐点航点发送给 SCAN，"
      "最终目标 [%2, %3]。")
      .arg(waypoints.size())
      .arg(world_x, 0, 'f', 3)
      .arg(world_y, 0, 'f', 3)
    : QString("已批准 BEV 路径，直接发送最终目标 [%1, %2] 给 SCAN。")
      .arg(world_x, 0, 'f', 3)
      .arg(world_y, 0, 'f', 3));
  refreshBevClickStatus();
}

void VlmApprovalPanel::clearBevClick()
{
  {
    std::lock_guard<std::mutex> guard(bev_plan_mutex_);
    latest_bev_plan_status_.clear();
    last_rendered_bev_plan_status_.clear();
  }
  {
    std::lock_guard<std::mutex> guard(bev_path_mutex_);
    latest_bev_path_points_.clear();
    latest_bev_waypoints_.clear();
  }
  {
    std::lock_guard<std::mutex> guard(bev_click_mutex_);
    has_pending_bev_click_ = false;
    bev_planning_active_ = false;
    bev_path_ready_ = false;
    bev_plan_points_ = 0;
    bev_plan_length_m_ = 0.0;
    bev_plan_waypoints_ = 0;
  }
  {
    std::lock_guard<std::mutex> guard(bev_nav_mutex_);
    bev_waypoint_active_ = false;
    bev_nav_waypoints_.clear();
    bev_nav_waypoint_index_ = 0;
  }
  if (bev_plan_control_pub_) {
    std_msgs::msg::String clear;
    clear.data = "clear";
    bev_plan_control_pub_->publish(clear);
  }
  clearBevGoalMarker();
  refreshBevClickStatus();
  status_label_->setText("已取消 Global BEV 点击目标。");
}

void VlmApprovalPanel::requestBevPlan()
{
  bool has_target = false;
  bool planning = false;
  double world_x = 0.0;
  double world_y = 0.0;
  {
    std::lock_guard<std::mutex> guard(bev_click_mutex_);
    has_target = has_pending_bev_click_;
    planning = bev_planning_active_;
    world_x = pending_bev_x_;
    world_y = pending_bev_y_;
  }
  if (!has_target || planning || !bev_plan_request_pub_) {
    return;
  }
  {
    std::lock_guard<std::mutex> guard(bev_plan_mutex_);
    latest_bev_plan_status_.clear();
    last_rendered_bev_plan_status_.clear();
  }
  {
    std::lock_guard<std::mutex> guard(bev_path_mutex_);
    latest_bev_path_points_.clear();
    latest_bev_waypoints_.clear();
  }
  {
    std::lock_guard<std::mutex> guard(bev_click_mutex_);
    bev_planning_active_ = true;
    bev_path_ready_ = false;
    bev_plan_points_ = 0;
    bev_plan_length_m_ = 0.0;
    bev_plan_waypoints_ = 0;
  }
  geometry_msgs::msg::PoseStamped goal;
  goal.header.frame_id = "world";
  goal.header.stamp = rclcpp::Clock(RCL_ROS_TIME).now();
  goal.pose.position.x = world_x;
  goal.pose.position.y = world_y;
  goal.pose.orientation.w = 1.0;
  bev_plan_request_pub_->publish(goal);
  status_label_->setText(
    QString("正在全局 BEV 地图上执行 A* 规划，目标 [%1, %2]。")
      .arg(world_x, 0, 'f', 3)
      .arg(world_y, 0, 'f', 3));
  refreshBevClickStatus();
}

void VlmApprovalPanel::refreshBevPlanStatus()
{
  std::string status;
  std::string last_status;
  {
    std::lock_guard<std::mutex> guard(bev_plan_mutex_);
    status = latest_bev_plan_status_;
    last_status = last_rendered_bev_plan_status_;
  }
  if (status.empty() || status == last_status) {
    return;
  }
  {
    std::lock_guard<std::mutex> guard(bev_plan_mutex_);
    last_rendered_bev_plan_status_ = status;
  }

  Json::Value root;
  Json::CharReaderBuilder builder;
  std::string errors;
  std::istringstream stream(status);
  if (!Json::parseFromStream(builder, stream, &root, &errors)) {
    return;
  }
  const bool ok = root.get("ok", false).asBool();
  const double goal_x = root.get("goal_x", 0.0).asDouble();
  const double goal_y = root.get("goal_y", 0.0).asDouble();
  bool matches_target = false;
  {
    std::lock_guard<std::mutex> guard(bev_click_mutex_);
    matches_target =
      has_pending_bev_click_ &&
      std::abs(pending_bev_x_ - goal_x) < 1e-3 &&
      std::abs(pending_bev_y_ - goal_y) < 1e-3;
    if (matches_target) {
      bev_planning_active_ = false;
      bev_path_ready_ = ok;
      bev_plan_points_ = ok ? root.get("points", 0).asInt() : 0;
      bev_plan_length_m_ =
        ok ? root.get("length_m", 0.0).asDouble() : 0.0;
      bev_plan_waypoints_ = ok ? root.get("waypoints", 0).asInt() : 0;
    }
  }
  if (!matches_target) {
    return;
  }

  const QString message = QString::fromStdString(
    root.get("message", ok ? "BEV A* 规划完成" : "BEV A* 规划失败").asString());
  if (ok) {
    status_label_->setText(
      message
      + QString(
        "\n路径点：%1，长度：%2 m，前沿航点：%3。"
        "确认后点击“批准 BEV 路径并导航”。")
        .arg(root.get("points", 0).asInt())
        .arg(root.get("length_m", 0.0).asDouble(), 0, 'f', 2)
        .arg(root.get("waypoints", 0).asInt()));
  } else {
    status_label_->setText(message);
  }
  refreshBevClickStatus();
}

void VlmApprovalPanel::startInstructionNavigation()
{
  const QString instruction = instruction_input_->text().trimmed();
  if (instruction.isEmpty()) {
    status_label_->setText("请先输入自然语言导航指令。");
    return;
  }

  Json::Value payload;
  payload["command"] = "mission_start";
  payload["instruction"] = instruction.toStdString();
  Json::StreamWriterBuilder builder;
  builder["indentation"] = "";
  publishCommand(Json::writeString(builder, payload));

  instruction_display_ = instruction.toStdString();
  instruction_status_label_->setText(
    QString("当前指令：") + instruction);
  status_label_->setText(
    "已提交指令导航，VLM 将结合前视相机和 BEV 逐步规划中间点。");
  instruction_input_->setEnabled(false);
  instruction_start_button_->setEnabled(false);
  instruction_stop_button_->setEnabled(true);
  setTaskStatusLabel(
    "任务状态：指令导航 · 已提交启动请求",
    "active");
}

void VlmApprovalPanel::stopInstructionNavigation()
{
  Json::Value payload;
  payload["command"] = "mission_stop";
  Json::StreamWriterBuilder builder;
  builder["indentation"] = "";
  publishCommand(Json::writeString(builder, payload));
  status_label_->setText(
    "已请求停止指令导航，当前动作完成后停止。");
  instruction_stop_button_->setEnabled(false);
}

void VlmApprovalPanel::startAutoExecution()
{
  instruction_display_.clear();
  publishCommand("auto_start");
  setTaskStatusLabel(
    "任务状态：自动执行 · 已提交启动请求",
    "active");
}

void VlmApprovalPanel::stopAutoExecution()
{
  publishCommand("auto_stop");
  setTaskStatusLabel(
    "任务状态：结束中 · 当前动作完成后停止",
    "stopping");
}

void VlmApprovalPanel::refreshAutoStatus()
{
  std::string status;
  {
    std::lock_guard<std::mutex> guard(auto_status_mutex_);
    status = latest_auto_status_;
  }
  if (status.empty()) {
    QString task_text = "任务状态：空闲";
    std::string task_style = "off";
    bevTaskDisplay(task_text, task_style);
    setTaskStatusLabel(task_text, task_style);
    auto_start_button_->setEnabled(true);
    auto_stop_button_->setEnabled(false);
    instruction_status_label_->setText(
      instruction_display_.empty()
      ? QString("当前指令：无")
      : QString("当前指令：")
        + QString::fromStdString(instruction_display_));
    instruction_input_->setEnabled(true);
    instruction_start_button_->setEnabled(true);
    instruction_stop_button_->setEnabled(false);
    subtask_progress_label_->setText("当前子任务：无");
    return;
  }

  Json::Value root;
  Json::CharReaderBuilder builder;
  std::string errors;
  std::istringstream stream(status);
  if (!Json::parseFromStream(builder, stream, &root, &errors)) {
    QString task_text = QString::fromStdString(status);
    std::string task_style = "off";
    bevTaskDisplay(task_text, task_style);
    setTaskStatusLabel(task_text, task_style);
    return;
  }

  const bool active = root.get("auto_active", false).asBool();
  const bool stop_requested =
    root.get("auto_stop_requested", false).asBool();
  const std::string instruction =
    root.get("navigation_instruction", "").asString();
  if (!instruction.empty()) {
    instruction_display_ = instruction;
  }
  const double mission_distance =
    root.get("mission_distance_m", 0.0).asDouble();
  const int subtask_index =
    root.get("subtask_index", -1).asInt();
  const int subtask_count =
    root.get("subtask_count", 0).asInt();
  const bool mission_complete =
    root.get("mission_complete", false).asBool();
  const bool verification_busy =
    root.get("subtask_verification_busy", false).asBool();
  const std::string current_subtask =
    root.get("current_subtask", "").asString();
  const std::string last_subtask_result =
    root.get("last_subtask_result", "").asString();
  const bool has_front_clearance =
    root.isMember("front_clearance_m") &&
    !root["front_clearance_m"].isNull();
  const double front_clearance =
    has_front_clearance
    ? root["front_clearance_m"].asDouble()
    : 0.0;
  const double front_wall_threshold =
    root.get("front_wall_stop_distance_m", 0.8).asDouble();
  const double front_min_safe_threshold =
    root.get("front_min_safe_distance_m", 0.4).asDouble();
  const bool front_too_close =
    root.get("front_too_close", false).asBool();
  const std::string selection_mode =
    root.get("selection_mode", "").asString();
  if (!selection_mode.empty()) {
    const int mode_index = selection_mode_combo_->findData(
      QString::fromStdString(selection_mode));
    if (mode_index >= 0 && mode_index != selection_mode_combo_->currentIndex()) {
      QSignalBlocker blocker(selection_mode_combo_);
      selection_mode_combo_->setCurrentIndex(mode_index);
    }
  }
  const std::string message =
    root.get("auto_message", "").asString();
  QString message_text = QString::fromStdString(message);
  if (message_text.startsWith("自动执行：")) {
    message_text = message_text.mid(5);
  } else if (message_text.startsWith("自动执行")) {
    message_text = message_text.mid(4);
  }
  if (message_text.startsWith("指令导航")) {
    message_text = message_text.mid(4);
  }
  message_text = message_text.trimmed();
  QString task_text;
  std::string style_class;
  if (!active) {
    style_class = "off";
    task_text = message.empty()
      ? QString("任务状态：空闲")
      : QString("任务状态：") + message_text;
  } else if (stop_requested) {
    style_class = "stopping";
    task_text = QString("任务状态：结束中 · ")
      + (message_text.isEmpty() ? QString("等待当前动作完成")
        : message_text);
  } else {
    style_class = "active";
    const QString task_message = message_text.isEmpty()
      ? QString("运行中")
      : message_text;
    if (!current_subtask.empty()) {
      task_text = QString("任务状态：指令导航 · 子任务 %1/%2 · %3")
        .arg(subtask_index + 1)
        .arg(subtask_count)
        .arg(task_message);
    } else if (!instruction.empty()) {
      task_text = QString("任务状态：指令导航 · ") + task_message;
    } else {
      task_text = QString("任务状态：自动执行 · ") + task_message;
    }
  }
  auto_start_button_->setEnabled(!active);
  auto_stop_button_->setEnabled(active && !stop_requested);
  instruction_input_->setEnabled(!active);
  selection_mode_combo_->setEnabled(!active);
  instruction_start_button_->setEnabled(!active);
  instruction_stop_button_->setEnabled(active && !stop_requested);
  if (instruction_display_.empty()) {
    instruction_status_label_->setText("当前指令：无");
  } else {
    instruction_status_label_->setText(
      QString("当前指令：")
      + QString::fromStdString(instruction_display_)
      + QString("（已移动 %1 m）").arg(mission_distance, 0, 'f', 2));
  }
  if (mission_complete) {
    subtask_progress_label_->setText("所有子任务已完成");
  } else if (
    subtask_index >= 0 &&
    subtask_index < subtask_count &&
    !current_subtask.empty())
  {
    QString progress = QString("当前子任务 %1/%2：%3")
      .arg(subtask_index + 1)
      .arg(subtask_count)
      .arg(QString::fromStdString(current_subtask));
    if (verification_busy) {
      progress += "\n状态：正在判定是否完成";
    } else if (!last_subtask_result.empty()) {
      progress += "\n上次判定："
        + QString::fromStdString(last_subtask_result);
    }
    if (has_front_clearance) {
      progress += QString(
        "\n前方净空：%1 m（近墙≤%2 m，最小安全 %3 m%4）")
        .arg(front_clearance, 0, 'f', 2)
        .arg(front_wall_threshold, 0, 'f', 2)
        .arg(front_min_safe_threshold, 0, 'f', 2)
        .arg(front_too_close ? "，过近" : "");
    }
    subtask_progress_label_->setText(progress);
  } else {
    subtask_progress_label_->setText("当前子任务：无");
  }

  QString bev_text;
  std::string bev_style;
  if (
    bevTaskDisplay(bev_text, bev_style) &&
    (bev_style == "bev" || !active))
  {
    task_text = bev_text;
    style_class = bev_style;
  }
  setTaskStatusLabel(task_text, style_class);
}

void VlmApprovalPanel::refreshInstructionTasks()
{
  std::string status;
  {
    std::lock_guard<std::mutex> guard(instruction_tasks_mutex_);
    status = latest_instruction_tasks_;
  }
  if (status.empty()) {
    return;
  }
  if (status == last_rendered_instruction_tasks_) {
    return;
  }
  last_rendered_instruction_tasks_ = status;

  Json::Value root;
  Json::CharReaderBuilder builder;
  std::string errors;
  std::istringstream stream(status);
  if (!Json::parseFromStream(builder, stream, &root, &errors)) {
    subtask_output_->setPlainText(QString::fromStdString(status));
    return;
  }

  const bool busy = root.get("busy", false).asBool();
  const std::string instruction =
    root.get("instruction", "").asString();
  if (!instruction.empty()) {
    instruction_display_ = instruction;
    instruction_status_label_->setText(
      QString("当前指令：")
      + QString::fromStdString(instruction_display_));
  }
  instruction_decompose_button_->setEnabled(!busy);
  if (busy) {
    subtask_output_->setPlainText("正在让 VLM 分解指令，请稍候…");
    return;
  }
  if (!root.get("ok", false).asBool()) {
    subtask_output_->setPlainText(
      QString("分解失败：")
      + QString::fromStdString(
        root.get("error", "unknown error").asString()));
    return;
  }

  const Json::Value tasks = root["subtasks"];
  if (!tasks.isArray() || tasks.empty()) {
    subtask_output_->setPlainText("VLM 未返回子任务。");
    return;
  }
  QStringList lines;
  lines << QString("子任务（共 %1 项）：").arg(tasks.size());
  for (Json::ArrayIndex index = 0; index < tasks.size(); ++index) {
    const Json::Value & item = tasks[index];
    const int id = item.get("id", index + 1).asInt();
    QString task = QString::fromStdString(
      item.get("task", "").asString());
    QString success = QString::fromStdString(
      item.get("success", "").asString());
    lines << QString("%1. %2").arg(id).arg(task);
    if (!success.isEmpty()) {
      lines << QString("   完成条件：%1").arg(success);
    }
  }
  subtask_output_->setPlainText(lines.join("\n"));
  status_label_->setText(
    QString("指令已分解为 %1 个子任务。").arg(tasks.size()));
}

void VlmApprovalPanel::refreshCruiseStatus()
{
  std::string status;
  {
    std::lock_guard<std::mutex> guard(cruise_status_mutex_);
    status = latest_cruise_status_;
  }
  if (status.empty()) {
    cruise_label_->setText("巡航：等待航点记录器");
    cruise_start_button_->setEnabled(false);
    cruise_stop_button_->setEnabled(false);
    cruise_clear_button_->setEnabled(false);
    return;
  }
  Json::Value root;
  Json::CharReaderBuilder builder;
  std::string errors;
  std::istringstream stream(status);
  if (!Json::parseFromStream(builder, stream, &root, &errors)) {
    cruise_label_->setText(QString::fromStdString(status));
    return;
  }
  const bool active = root.get("active", false).asBool();
  const int index = root.get("index", 0).asInt();
  const int total = root.get("total", 0).asInt();
  const std::string message =
    root.get("message", "").asString();
  cruise_label_->setText(
    QString("巡航：")
    + QString::fromStdString(message)
    + (active
      ? QString("（%1/%2）").arg(index + 1).arg(total)
      : QString()));
  cruise_start_button_->setEnabled(!active && total > 0);
  cruise_stop_button_->setEnabled(active);
  cruise_clear_button_->setEnabled(total > 0);
}

void VlmApprovalPanel::refreshBevClickStatus()
{
  bool has_target = false;
  bool planning = false;
  bool path_ready = false;
  int plan_points = 0;
  double plan_length_m = 0.0;
  int plan_waypoints = 0;
  double world_x = 0.0;
  double world_y = 0.0;
  {
    std::lock_guard<std::mutex> guard(bev_click_mutex_);
    has_target = has_pending_bev_click_;
    planning = bev_planning_active_;
    path_ready = bev_path_ready_;
    plan_points = bev_plan_points_;
    plan_length_m = bev_plan_length_m_;
    plan_waypoints = bev_plan_waypoints_;
    world_x = pending_bev_x_;
    world_y = pending_bev_y_;
  }
  if (has_target) {
    QString text = QString("Global BEV 点击目标：世界坐标 [%1, %2]")
        .arg(world_x, 0, 'f', 3)
        .arg(world_y, 0, 'f', 3);
    if (planning) {
      text += " · A* 规划中";
    } else if (path_ready) {
      text += QString(" · A* 路径已规划（%1 点，%2 m）")
        .arg(plan_points)
        .arg(plan_length_m, 0, 'f', 2);
      if (plan_waypoints > 0) {
        text += QString(" · %1 个前沿航点").arg(plan_waypoints);
      }
    }
    bev_click_label_->setText(text);
  } else {
    bev_click_label_->setText("Global BEV 点击目标：无");
  }
  if (has_target) {
    if (planning) {
      approve_button_->setText("BEV 全局规划中…");
      approve_button_->setEnabled(false);
    } else if (path_ready) {
      approve_button_->setText("批准 BEV 路径并导航");
      approve_button_->setEnabled(true);
    } else {
      approve_button_->setText("BEV 全局规划");
      approve_button_->setEnabled(true);
    }
  }
  bev_click_clear_button_->setEnabled(has_target);
}

void VlmApprovalPanel::refreshStatus()
{
  updateMotionLabel();
  refreshBattery();
  refreshGpsStatus();
  refreshBevPlanStatus();
  refreshAutoStatus();
  refreshInstructionTasks();
  refreshCruiseStatus();

  std::string status;
  {
    std::lock_guard<std::mutex> guard(status_mutex_);
    status = latest_status_;
  }
  if (status.empty()) {
    refreshBevClickStatus();
    return;
  }

  Json::Value root;
  Json::CharReaderBuilder builder;
  std::string errors;
  std::istringstream stream(status);
  if (!Json::parseFromStream(builder, stream, &root, &errors)) {
    approve_button_->setEnabled(false);
    status_label_->setText(QString::fromStdString(status));
    refreshBevClickStatus();
    return;
  }

  const bool approval_required =
    root.get("approval_required", false).asBool();
  const bool rotation_request =
    approval_required &&
    root.get("action", "").asString() == "rotate";
  const bool backup_request =
    approval_required &&
    root.get("action", "").asString() == "backup";
  approve_is_rotation_ = rotation_request;
  approve_is_backup_ = backup_request;
  approve_button_->setEnabled(approval_required);
  approve_button_->setText(
    backup_request
    ? "批准并执行后退"
    : (rotation_request
      ? "批准并执行旋转"
      : "批准并发送到 SCAN"));
  std::ostringstream display;
  if (root.get("backup_started", false).asBool()) {
    display << "正在后退 "
            << root.get("backup_distance_m", 0.0).asFloat()
            << " m（后方净距 "
            << root.get("backup_rear_clearance_m", 0.0).asFloat()
            << " m）。\n";
  } else if (root.isMember("backup_complete")) {
    display << (root["backup_complete"].asBool()
      ? "后退完成，等待下一次 VLM 选点。\n"
      : "后退未完成。\n");
  }
  if (approval_required) {
    if (backup_request) {
      display << "已计算可后退距离: "
              << root.get("backup_distance_m", 0.0).asFloat()
              << " m\n后方净距: "
              << root.get("backup_rear_clearance_m", 0.0).asFloat()
              << " m\n点击批准执行后退。\n";
    } else if (rotation_request) {
      display << "VLM 判定当前视角无候选点。\n";
      const double angle = root.get("rotate_deg", 0.0).asFloat();
      display << "建议原地"
              << (angle >= 0.0 ? "左转 " : "右转 ")
              << std::abs(angle) << "°\n";
    } else {
      display << "等待审批，狗保持停止。\n";
    }
    if (root.isMember("pixel") && root["pixel"].isArray()) {
      display << "像素: [";
      for (Json::ArrayIndex index = 0; index < root["pixel"].size(); ++index) {
        if (index > 0) {
          display << ", ";
        }
        display << root["pixel"][index].asInt();
      }
      display << "]\n";
    }
    if (
      root.isMember("bev_pixel_normalized") &&
      root["bev_pixel_normalized"].isArray())
    {
      display << "BEV点: [";
      for (
        Json::ArrayIndex index = 0;
        index < root["bev_pixel_normalized"].size();
        ++index)
      {
        if (index > 0) {
          display << ", ";
        }
        display << root["bev_pixel_normalized"][index].asFloat();
      }
      display << "]\n";
    }
    if (root.isMember("target_xyz") && root["target_xyz"].isArray()) {
      display << "世界点: [";
      for (Json::ArrayIndex index = 0;
        index < root["target_xyz"].size() && index < 2; ++index)
      {
        if (index > 0) {
          display << ", ";
        }
        display << root["target_xyz"][index].asFloat();
      }
      display << "]\n";
    }
    if (root.isMember("reason")) {
      display << "理由: " << root["reason"].asString();
    }
  } else if (root.get("goal_publishing", false).asBool()) {
    display << "已批准，目标已发送给 SCAN。\n";
    if (root.isMember("target_xyz") && root["target_xyz"].isArray()) {
      display << "目标: [";
      for (Json::ArrayIndex index = 0;
        index < root["target_xyz"].size() && index < 2; ++index)
      {
        if (index > 0) {
          display << ", ";
        }
        display << root["target_xyz"][index].asFloat();
      }
      display << "]";
    }
  } else if (root.get("selection_waiting", false).asBool()) {
    display << "等待点击“VLM 选点 / 重选”按钮。";
  } else if (root.get("reselecting", false).asBool()) {
    display << "已解除锁定，VLM 正在重新选点。";
  } else if (root.get("rotation_started", false).asBool()) {
    display << "正在原地旋转 "
            << std::abs(root.get("rotate_deg", 0.0).asFloat())
            << "°。";
  } else if (root.get("action", "").asString() == "rotate_done") {
    display << "旋转完成，等待下一次 VLM 选点。";
  } else if (!root.get("ok", true).asBool()) {
    display << "VLM 查询失败: "
            << root.get("error", "unknown error").asString();
  } else if (!root.get("walkable", true).asBool()) {
    display << "VLM 判定当前不可走，等待下次重试。";
  } else {
    display << "VLM 正在生成候选点。";
  }
  status_label_->setText(QString::fromStdString(display.str()));
  refreshBevClickStatus();
}

}  // namespace scan_planner

PLUGINLIB_EXPORT_CLASS(scan_planner::VlmApprovalPanel, rviz_common::Panel)

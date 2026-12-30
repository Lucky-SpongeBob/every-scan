<div align="center">
  <h1>SCAN-Planner ROS 2</h1>
  <h2>面向路线引导四足长程导航的空间碰撞感知局部规划器</h2>
  <a href="https://arxiv.org/abs/2606.19555"><img alt="论文" src="https://img.shields.io/badge/论文-arXiv-b31b1b?logo=arxiv&logoColor=white"/></a>
  <a href="https://www.bilibili.com/video/BV15a7P6UEXb/"><img alt="视频" src="https://img.shields.io/badge/视频-Bilibili-FB7299?logo=bilibili&logoColor=white"/></a>
  <a href="https://wuyi2121.github.io/SCAN-Planner/"><img alt="项目主页" src="https://img.shields.io/badge/项目主页-Website-4A90E2?logo=googlechrome&logoColor=white"/></a>
</div>

<p align="center">
  <img src="assets/images/abstract_real.jpg" width="100%"/>
</p>

SCAN-Planner 是一款面向四足机器人导航的空间碰撞感知局部规划器。本分支是原生 ROS 2 自移植版本，支持 Ubuntu 22.04 / ROS 2 Humble，并已在 Ubuntu 20.04 / ROS 2 Foxy（Go2 平台）上完成兼容迁移和本机编译验证。构建系统为 C++17 与 `colcon`。

本仓库是 [wuyi2121/SCAN-Planner](https://github.com/wuyi2121/SCAN-Planner) 的衍生 ROS 2 移植版。核心算法、项目设计与原始研究工作归功于 Han Zheng、Zhe Chen、Yiwen Fu、Ming Yang 和 Tong Qin；ROS 2 适配由本仓库维护者完成，不代表原作者的官方发布或认可。

## 构建

### ROS 2 Foxy（Ubuntu 20.04 / Go2）

```bash
source /opt/ros/foxy/setup.bash
sudo apt install libarmadillo-dev libeigen3-dev libglm-dev \
  libglew-dev libglfw3-dev libgl1-mesa-dev libglu1-mesa-dev \
  libopencv-dev libcurl4-openssl-dev libjsoncpp-dev \
  ros-foxy-compressed-image-transport

rosdep install --from-paths src --ignore-src -r -y \
  --skip-keys "ros_gz_sim ros_gz_bridge ros_gz_interfaces gz_ros2_control controller_manager"
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

`ros_gz_*` 与 Gazebo Fortress 仅用于可选的物理仿真，SCAN-Planner 自带的 CPU 点云仿真不依赖它们。

Go2 实机部署、构建、启动和排障见 [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md)，
DDS/TCP 桥接及脚本细节见 [`tools/README.md`](tools/README.md)。首次部署可直接运行
`./run_project.sh --help` 查看入口和配置。

完整启动后可在浏览器打开 `http://127.0.0.1:8080` 使用自主导航任务舱。
页面只提供自主导航指令输入、开始任务和结束任务；首屏突出当前任务状态、
当前执行阶段和七步 Workflow，右侧只保留 VLM 决策输入与输出。前置相机、
全景相机和几何地图以只读方式显示：左侧上下排列全景与前置相机，右侧显示
几何地图。系统不构建独立几何-语义地图；页面也不显示电量、位姿、子任务列表或历史任务
时间线，也不直接发布速度控制。桌面端采用参考 Astra 的单屏双栏布局：左侧
任务流程与三路实时观测，右侧 VLM 决策输入/输出，底部固定指令输入，整页
不需要上下滚动。只启动该页面使用 `./tools/start_navigation_dashboard.sh`。

### ROS 2 Humble（Ubuntu 22.04）

安装 ROS 2 Humble 及包依赖后，在工作空间根目录下执行构建：

```bash
sudo apt update
rosdep update
rosdep install --from-paths src --ignore-src -r -y
sudo apt install libarmadillo-dev libglew-dev libglfw3-dev libgl1-mesa-dev libglu1-mesa-dev

colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

默认构建 CPU 端本地感知后端，如需构建 OpenGL 后端可执行：

```bash
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release -DUSE_GPU=ON
```
仓库不再链接自带的 x86_64 架构 GLFW 动态库，GPU 构建依赖系统安装的 GLFW、GLEW 和 OpenGL 相关包。

## 快速启动

启动自定义确定性仿真器与规划器：

```bash
source install/setup.bash
ros2 launch scan_planner run.launch.py \
  is_real_world:=false navi_mode:=1 sensor_type:=lidar \
  controller_mode:=closed_loop use_gpu:=false
```


```bash
source install/setup.bash
ros2 launch scan_planner run.launch.py \
  is_real_world:=false navi_mode:=1 sensor_type:=lidar \
  controller_mode:=closed_loop use_gpu:=false \
  use_pcd_map:=true pcd_map_file:=$PWD/map.pcd
```



在另一个终端启动 RViz2：

```bash
source install/setup.bash
ros2 launch scan_planner rviz.launch.py
```

实机使用真实传感器话题和 `world -> base -> body` TF 时改用：

```bash
ros2 launch scan_planner rviz.launch.py rviz_config:=real
```

RViz2 配置兼容 ROS 2 Humble 和 Foxy：Go2 的 RobotModel 使用现有的 `meshes/base.dae`，Sliding Map Bounds 订阅 `/grid_map/sliding_map_bbox`，Goal 订阅 `/goal_point`。



导航模式说明：
- `navi_mode:=1`：使用 RViz2 的 2D 目标点工具选择导航目标
- `navi_mode:=2`：按照 ROS 2 参数文件中预设的 `fsm.waypoints` 路径点序列导航
- `navi_mode:=3`：订阅 `initial_path` 话题获取全局路径，并在局部范围内进行避障

控制器模式分为 `open_loop`（开环）和 `closed_loop`（闭环）两种。本次移植保留的核心启动参数包括：`is_real_world`、`navi_mode`、`sensor_type`、`controller_mode`、`use_gpu`、`use_pcd_map` 和 `pcd_map_file`。

当 `use_pcd_map:=true` 时，必须提供已有的 PCD 点云地图文件：

```bash
ros2 launch scan_planner run.launch.py \
  use_pcd_map:=true pcd_map_file:=/absolute/path/to/map.pcd
```

实际硬件部署时，激光惯导里程计（LIO）、相机和宇树（Unitree）驱动均为外部依赖，默认启动会将规划器输入映射到 `/LIO/odom_vehicle`、`/LIO/odom_imu`、`/LIO/clouds_lidar` 话题以及 RealSense 对齐深度图话题，可根据实际安装的驱动栈修改话题重映射配置。

## 配置与接口

规划器、控制器和仿真器的参数分别位于：
- `src/planner/plan_manage/config/planner.yaml`
- `src/planner/plan_manage/config/controllers.yaml`
- `src/planner/plan_manage/config/simulator.yaml`

Go2 前置鱼眼相机的内参、畸变和 LiDAR 外参位于
`src/go2_camera_calibration/config/go2_front_camera.yaml`。该包发布标准
`/go2/front_camera/camera_info` 以及 `body -> go2_front_camera_optical_frame`
静态 TF；相机启动脚本会自动加载该包。标定方法、坐标系约定和验证图见
[`src/go2_camera_calibration/README.md`](src/go2_camera_calibration/README.md)。

ROS 2 参数名称使用点号分隔，例如 `grid_map.resolution`。预设路径点是由 xyz 三元组组成的浮点数组：

```yaml
scan_planner_node:
  ros__parameters:
    fsm.navi_mode: 2
    fsm.waypoints: [0.0, 0.0, 0.3, 5.0, 1.0, 0.3]
```

自定义消息类型为 `scan_planner_msgs/msg/Bspline` 和 `scan_planner_msgs/msg/DataDisp`。规划器相关话题均为相对话题，支持重映射，核心输出话题包括 `planning/bspline`、`planning/data_display` 和 `planning/go2_execution_frozen`。

点击式路径点记录器使用 RViz 的 `Publish Point` 工具，并把路径点保存为
`navi_mode=2` 可直接读取的参数文件：

```bash
ros2 run scan_planner clicked_waypoint_recorder.py \
  --output maps/clicked_waypoints.yaml \
  --z 0.4
```

## 开发与维护

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)：Go2 实机、SCAN 规划、
  双 LiDAR、BEV、全景相机与 VLM 的模块边界和数据流。
- [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md)：离线构建、测试、启动、
  日志、调试产物和提交前检查流程。
- [`CURRENT_CONSTRUCTION.md`](CURRENT_CONSTRUCTION.md)：按日期记录当前
  功能变更、参数和现场验证结果。
- [`tools/README.md`](tools/README.md)：部署、网络桥接、常驻服务与脚本
  排障说明。

机械狗充电或关机时可以做不依赖真机的源码、文档和回归测试工作，但不要在
没有现场验证的情况下大范围重构 `vlm_pixel_shadow.py` 的决策状态机。

## Gazebo Fortress / Go2 仿真

Go2 四足机器人物理模型基于 Gazebo Fortress、`ros_gz_sim` 和 `gz_ros2_control` 构建，对外提供 12 关节的 `joint_trajectory_controller`、`/joint_states` 话题、IMU 数据、四个足端接触力话题以及 `/clock` 时钟话题：

```bash
ros2 launch go2_description go2_sim.launch.py
```

如需在不启动物理仿真时查看模型，可运行：

```bash
ros2 launch go2_description go2_rviz.launch.py
```
旧版 Gazebo Classic 的轨迹/力可视化插件、外力插件以及宇树 ROS 1 专用插件已不在本 ROS 2 仿真版本中提供。


## 致谢

首先感谢原项目 [SCAN-Planner](https://github.com/wuyi2121/SCAN-Planner) 的作者 Han Zheng、Zhe Chen、Yiwen Fu、Ming Yang 和 Tong Qin 开源其研究成果与实现。本仓库在保留原项目 Apache-2.0 许可证的前提下完成 ROS 2 移植，完整署名见 [NOTICE](NOTICE)。

SCAN-Planner 的实现借鉴了 EGO-Planner、ROG-Map、MARSIM、Mockamap 和 Leg-KILO 的算法思路与开源代码，真实机器人定位方案基于 Elevator-LIO / FAST-LIO2 实现。

## 许可证

本仓库遵循 [Apache License 2.0](LICENSE)。分发或派生本项目时，请保留 [NOTICE](NOTICE) 中的原项目署名与许可证信息。

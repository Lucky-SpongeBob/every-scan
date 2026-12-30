# 开发指南

## 基线与环境

- 分支：`ros2-community`
- 机械狗：Ubuntu 20.04、ROS 2 Foxy、Go2 EDU、CycloneDDS
- 工作站：ROS 2 Foxy、CycloneDDS、Python 3.8
- 默认 DDS Domain：`0`
- 工作站到 Go2：`GO2_HOST=unitree@192.168.76.1`（可由环境变量覆盖）

不要在机械狗充电或他人正在使用机械狗时重启 Go2 服务。纯离线开发和单元
测试不需要启动机器人。

## 目录约定

- 正式启动、停止、控制和网络入口：`tools/`
- 按需诊断和标定入口：`debug/tools/`
- 现场生成图片和概率图：`debug/geometry/`、`debug/*_debug/`，均不提交
- 运行时模型和虚拟环境：`perception/models/`、`perception/.venv/`，均不提交
- `build/`、`install/`、`log/` 是 colcon 产物，不提交，也不要为了普通代码
  整理随意删除
- 当前架构边界：`docs/ARCHITECTURE.md`
- 施工记录：`CURRENT_CONSTRUCTION.md`

## 离线构建

只改 Python 脚本或配置时通常无需重新编译。修改 C++、消息或 `CMakeLists.txt`
后，重新构建受影响包；不确定时可构建整个工作空间：

```bash
source /opt/ros/foxy/setup.bash
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
```

只开发和验证 `scan_planner` 时：

```bash
source /opt/ros/foxy/setup.bash
colcon build --packages-select scan_planner \
  --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
```

修改 `go2_camera_calibration` 的 launch 文件、配置或 C++ 后也应构建该包。

修改 `lio_sc_pgo` 的 C++ 逻辑后需要 GTSAM 4.x。本工作站可选安装位置为
`~/.local/calib_deps`，并应同时编译测试：

```bash
source /opt/ros/foxy/setup.bash
colcon build --packages-select lio_sc_pgo --symlink-install \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_PREFIX_PATH="$HOME/.local/calib_deps"

(cd "$PWD/build/lio_sc_pgo" && ctest --output-on-failure)
```

`tools/stop_scan_stack.sh --stop-go2` 会先调用
`/lio_sc_pgo/save_map`，确认持久化回环地图写完后再停止 SC-PGO。默认的
工作站停止流程不影响共享 Go2 服务。

## 单元测试与静态检查

测试不要求机械狗在线：

```bash
cd /home/syw/SCAN-Planner
source /opt/ros/foxy/setup.bash
source /home/syw/SCAN-Planner/install/setup.bash

/usr/bin/python3 -m pytest -q src/planner/plan_manage/test
```

聚焦单模块时直接把测试文件传给 pytest。提交前再运行：

```bash
/usr/bin/python3 -m py_compile \
  src/planner/plan_manage/scripts/*.py \
  tools/*.py

/usr/bin/python3 -m pyflakes \
  src/planner/plan_manage/scripts/*.py \
  tools/*.py

for script in run_project.sh tools/*.sh; do
  bash -n "$script" || exit 1
done

git diff --check
```

当前开发重点是几何地图、全景投影、候选稳定和 VLM 选点。相关回归至少覆盖：

```bash
/usr/bin/python3 -m pytest -q \
  src/planner/plan_manage/test/test_hsgm_bev.py \
  src/planner/plan_manage/test/test_bev_local_coordinate.py \
  src/planner/plan_manage/test/test_panorama_candidates.py \
  src/planner/plan_manage/test/test_panorama_road_segmentation.py \
  src/planner/plan_manage/test/test_panorama_input.py
```

## 启动和停止

完整部署并启动工作站项目：

```bash
./run_project.sh
```

完整启动默认同时开启 `http://127.0.0.1:8080` 的自主导航任务舱。页面只保留
自然语言指令输入、开始/结束自主导航；主体放大显示当前执行阶段和七步
Workflow，右侧只保留 VLM 决策输入与输出，并用只读方式显示三路观测：左侧
上下排列全景与前置相机，右侧为几何地图。几何-语义地图、电量、位姿、子任务
列表和历史任务时间线不再出现在页面上。桌面端参考 Astra 的固定单屏布局：
左侧为当前阶段、Workflow 和三路实时观测，右侧为 VLM 输入/输出和固定输入
栏。所有运动指令仍进入现有 VLM 与 SCAN 校验链路，页面不直接发布
`/cmd_vel`。只启动或重启这个页面使用：

```bash
./tools/start_navigation_dashboard.sh
```

只启动工作站侧组件：

```bash
./tools/start_scan_stack.sh --restart
./tools/start_vlm_pixel_shadow.sh
```

停止工作站侧组件：

```bash
./tools/stop_scan_stack.sh
```

默认停止流程必须在机械狗离线时也能完成。它先停止本地进程，再以短超时、
非交互 SSH 尝试清理 Go2 语义服务；不可达时跳过。只有明确需要停止 Go2
常驻服务时才使用：

```bash
./tools/stop_scan_stack.sh --stop-go2
```

停止 Go2 服务会影响共享机械狗的其他使用者，默认不要执行。

## 日志与在线诊断

- 工作站启动日志：`/tmp/scan_planner_local_logs/`
- Go2 启动日志：`/tmp/scan_planner_logs/`
- VLM 服务、全景、相机、桥接和 BEV 节点分别写入对应日志文件
- 先检查进程和日志，再检查 ROS 图和话题频率；不要默认给桥接加
  `--topics all`，它会显著增加 Go2 CPU 和 Wi-Fi 负担

常用只读检查：

```bash
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ros2 topic list
ros2 topic hz /LIO/odom_vehicle
ros2 topic hz /LIO/clouds_lidar
```

现场问题需要留图时，写入 `debug/` 下的临时捕获目录，不要覆盖
`debug/maps/map.pcd` 或已有诊断源码。临时图片不会进入 Git。

## 修改规则

1. 修改前先看 `AGENTS.md`、`CURRENT_CONSTRUCTION.md` 和当前
   `git status`，保留与本次工作无关的未提交修改。
2. 地图约束和坐标变换先补 ROS 无关纯函数测试，再接入 ROS 回调。
3. 全景路面、候选点和地图标记只作视觉/决策信息，不得改写 SCAN 安全掩膜。
4. VLM 结果必须经过程序侧范围、连通、障碍和净空校验；失败时不发送目标。
5. 不要一次重构 `vlm_pixel_shadow.py`。它仍包含大量稳定的任务状态逻辑，
   拆分应按纯函数、状态机、ROS I/O 三层逐步进行，每步都需要现场回归。
6. 每次修改接口、参数、验证结果或已知限制时，更新
   `CURRENT_CONSTRUCTION.md`。

## 文档入口

- 快速构建与通用 ROS 2 用法：`README.md`
- Go2 实机启动、停止和排障：`run_project.sh --help`、`tools/start_scan_stack.sh --help`
- 脚本、网络、桥接和部署细节：`tools/README.md`
- 感知模型与运行环境：`perception/README.md`
- 当前架构：`docs/ARCHITECTURE.md`
- 调试资料约定：`debug/README.md`

# lio_bridge

FAST-LIO2/SC-PGO 到 SCAN-Planner 的 C++ ROS 2 适配器。

## 输入

- `/LIO/pgo/odom`（兼容直接输入 `/Odometry`）
- `/cloud_registered_body`
- `/utlidar/cloud_base`（Go2 原生 LiDAR，默认融合）
- `/LIO/pgo/health`（SC-PGO 模式）
- `/LIO/pgo/pose_reset_epoch`

## 输出

- `/LIO/odom_vehicle`
- `/LIO/odom_imu`
- `/LIO/clouds_lidar`
- `/LIO/health`
- `/LIO/pose_reset_epoch`
- `/LIO/bridge/drift`（锁存的漂移恢复请求）
- `/LIO/bridge/drift_disagreement_m`（恢复期间持续发布的漂移不符量）
- `/LIO/bridge/chassis_speed`（底盘水平速度参考）

```bash
source /opt/ros/foxy/setup.bash
source /home/unitree/fastlio_ws/install/local_setup.bash
source install/local_setup.bash

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///home/unitree/.config/ros2/cyclonedds.xml

ros2 launch lio_bridge fastlio_bridge.launch.py \
  odom_topic:=/LIO/pgo/odom \
  input_health_topic:=/LIO/pgo/health
```

FAST-LIO 的 `/Odometry` 只有约 10 Hz，且原始 twist 不适合作为控制反馈。bridge 会保留连续位姿，从位置差分重新估计线速度，并设置速度窗口、死区、跳变检测和最大速度保护。

`lio_bridge` 只在上游健康、输入新鲜、位姿有限且没有超限跳变时发布
`/LIO/odom_vehicle`、`/LIO/odom_imu` 和 `/LIO/clouds_lidar`。连续
`health_timeout_sec`（默认 0.6 s）没有有效里程计时发布
`/LIO/health=false`，SCAN 会立即取消当前目标。

SC-PGO 回环修正先通过 `/LIO/pgo/pose_reset_epoch` 通知 bridge。bridge
清空速度估计和上一帧位姿，发布递增的 `/LIO/pose_reset_epoch` 后才接受
新坐标系下的里程计。SCAN 收到纪元变化后先停车，确认稳定，再清空局部地图。
直接使用原始 `/Odometry` 时可以不传 `input_health_topic`，但 watchdog 仍然
生效。

bridge 启动时在 `/LIO/bridge/drift` 锁存一次 `false`，此后只发布状态变化。
bridge 在同一时间窗口内比较 SportModeState 底盘速度与 LIO 位姿差分速度。
持续同向偏差或单步位姿跳变会触发 `true`，暂停两路里程计和点云输出。
SC-PGO 确认停稳后执行全局重定位和 FAST-LIO 局部地图重建。收到新的
reset epoch 时，bridge 清除漂移锁存。即使漂移值已是 `false`，仍会重置
速度历史并递增下游纪元。普通输入超时恢复不会触发纪元变化。
漂移锁存后 bridge 仍以约 10 Hz 发布
`/LIO/bridge/drift_disagreement_m`，SC-PGO 用它拒绝与实测漂移量不一致的
运行期重定位修正；收到 reset 后发布值归零。

`/Odometry` 只订阅一次；bridge 从同一位姿生成传感器系的 `/LIO/odom_imu` 和底盘系的 `/LIO/odom_vehicle`，不再为已经废弃的 LIO-SAM 双话题路径保留重复订阅和估计器。

`/LIO/odom_imu` 是经过世界校准的 IMU-body 位姿，和 `/cloud_registered_body` 同属 `body` 系。`/LIO/odom_vehicle` 是用于底盘控制的 `base` 位姿。`align_base_on_start: false` 时使用 `imu_to_base_*` 固定安装外参，它不会因 bridge 重启而重新定义地图 yaw。`align_base_on_start: true` 仅用于没有既有地图时的首次标定启动：第一帧会建立旋转，使 `base` 从水平且 yaw 为零开始；重定位恢复场景不要启用该模式。

FAST-LIO 的 `mapping.extrinsic_est_en` 必须保持 `false`，使用已标定的
`extrinsic_T/extrinsic_R`。该参数若改为 `true`，会在线修改 MID-360 到
IMU 的外参，使移动中的注册点云持续旋转或平移，表现为雷达点云漂移；
`bridge_configuration` 离线回归会同时检查运行时 YAML 和固定版本补丁。

默认把 `/utlidar/cloud_base` 与 MID-360 的 `/cloud_registered_body` 合并后再发布到 `/LIO/clouds_lidar`。`/utlidar/cloud_base` 已经由 Unitree 变换到 Go2 的 `base_link`，L1 的物理安装原点仍在 `base_link` 的 `x=0.28945 m、y=0、z=-0.046825 m`。`secondary_transform_*` 只负责固定的 `base_link -> body` 变换：平移 `x=0.068127 m、y=-0.025234 m、z=-0.076623 m` 来自相机-LiDAR 标定得到的 `body` 原点在 `base_link` 中的位置，旋转沿用已经验证过地面水平的 `roll=0.70759 deg、pitch=-13.25043 deg、yaw=-2.02099 deg`。不要再用自由 ICP 的平移量吸收平面配准误差，那会把 L1 感知原点整体拉离真实安装位置。变换后 L1 原点位于 `body` 约 `x=0.360 m、y=-0.035 m、z=-0.056 m`，落在前圆柱偏前的位置。该校正只作用于 L1，不改变 MID-360 链路。第二雷达用于补 MID-360 的盲区和机器人脚下近场；超过 `secondary_cloud_max_age` 的旧帧不会被融合。若需要恢复单 MID-360，设置 `secondary_cloud_enabled:=false`。

L1 约 15 Hz，`secondary_cloud_max_age` 已收紧到 `0.12 s`，避免运动中的旧
L1 帧套用新的 MID-360 位姿后产生重影。融合后的原始点云统一执行
`0.20–20.0 m` 径向过滤和 `-0.45–1.0 m` 高度过滤；过滤后的点云才进入
`/LIO/clouds_lidar`、SCAN 和几何 BEV。

bridge 将里程计坐标系改写为 `world` / `base`，并在 `/tf` 上随每帧发布 `base -> body` 安装旋转（不在 `/tf_static`，不是单位四元数）。FAST-LIO 启动时必须设置 `tf_topic:=/fastlio/tf`，否则其 `camera_init -> body` 会和 `base -> body` 冲突，使 `body` 有两个父节点并破坏 TF 树。`/cloud_registered_body` 在 C++ 中与第二雷达合并、按 z 过滤后以 `PointCloud2` 转发，不进入 Python 反序列化；SCAN 侧使用 `/LIO/odom_imu` 做 `body -> world` 变换，因此实机启动参数为 `lidar_need_extrinsic:=false`。

`config/fastlio_bridge.yaml` 的 `world_alignment_*` 把 FAST-LIO 世界系左乘旋转到地面水平。当前 Go2 + Mid-360 的实测量约为 roll `-0.89°`、pitch `-1.83°`。重新标定时，先把四元数设为 `(0, 0, 0, 1)`，重启并在地面静止建图，然后在工作站运行：

```bash
python3 debug/tools/calibrate_world_alignment.py
```

把输出的四元数写回配置并重启。校准后近机器人地面法向残差应小于 `0.2°`。不要用 `ground_height`、障碍膨胀半径或加速度容差去补地面倾斜。

点云使用独立 callback group 与 `MultiThreadedExecutor`。点云和两路里程计均使用 best effort。健康状态、重置纪元和漂移锁存使用 reliable 与 transient local。Go2 上的 `CYCLONEDDS_URI` 必须只绑定 `eth0`，工作站 RViz 所需的跨机数据由 `tools/scan_wifi_bridge.py` 经 Wi-Fi TCP 转发。

# 当前施工：相机选点、贴墙判定与原地转向

更新日期：2026-12-18

## 2026-12-18 Go2 断电自恢复与校园网一键启动

- Wi-Fi TCP 桥默认改为 `rviz` 话题配置；启动与 RViz 重启脚本显式传
  `--topics rviz`，不再默认订阅全部话题。Go2 服务端根据多客户端联合订阅
  动态创建/销毁 ROS subscription，所有上行订阅直接接收 raw bytes（含
  Marker），每个编码帧只生成一次并在服务器端按快/慢队列调度；工作站按
  PointCloud2 与其他话题分两个有界队列发布。
- HSGM Global BEV 只保留物体实例，过滤 `person`；过滤同时作用于图像标记、
  候选点避让和发送给 VLM 的 HSGM 元数据，前方局部 BEV 的原始检测不变。
- `./run_project.sh` 部署并验证 Go2 校园网认证 timer；凭据只保存在 Go2
  本机权限 `0600` 的文件中。NetworkManager 的 `go2-uplink` 保持开机自动连接，
  timer 每 60 秒检测并在会话失效时续登。
- Go2 的 Livox、L1 开关、FAST-LIO2、`lio_bridge`、SCAN-Planner、速度桥、
  Wi-Fi TCP 桥、前置相机、电量/低状态、YOLO 检测器和检测 JSON 服务由
  systemd 用户服务托管，并启用 linger，机械狗断电重启后自动恢复。
- L1 开关在开机阶段带重试，避免机器人底层 DDS 尚未就绪时出现一次失败后
  长期缺失 L1 点云。
- 工作站 `start_scan_stack.sh` 自动检测 Go2 开机常驻服务；检测到后只启动
  本地 TCP 客户端、相机、BEV、VLM 和 RViz，不再重复拉起 Go2 节点。
- `stop_scan_stack.sh` 默认只停止工作站侧组件；传入 `--stop-go2` 才完整
  停止 Go2 导航服务。关闭或重启工作站不会破坏 Go2 的校园网与开机常驻配置。
- RViz 审批面板已移除 Visual Jev 场景判断入口、前置相机抓取请求、A4000
  后端调用和 `/health` 定时轮询；VLM 选点、审批和原生转向功能保持不变。

## 2026-12-15 双 LiDAR 融合

- 参考 `AnyaCoder/SCAN-Planner` 的 `ros2-community` 实现，在 `lio_bridge`
  中把 Mid-360 的 `/cloud_registered_body` 与 Go2 L1 的
  `/utlidar/cloud_base` 合并后发布到 `/LIO/clouds_lidar`。
- L1 点云使用固定 SE(3) 外参 `secondary_transform_*` 转换到 Mid-360 的
  `body` 系，并使用接收时间过滤超过 `secondary_cloud_max_age` 的旧帧。
- FAST-LIO 仍只以 Mid-360 做定位，L1 作为后融合感知输入补足近场和盲区，
  不改变定位前端与外参在线估计。
- `start_scan_stack.sh` 启动时通过 Unitree SDK 向 `rt/utlidar/switch`
  发送 `ON`，确保 L1 扫描已开启后再启动 LIO bridge。

## 2026-12-15 Cartographer 风格 BEV 建图

- 新增 `cartographer_bev_map.py`，使用对数概率占据栅格、命中/未命中更新、
  自由空间射线清理和概率上下限，替代 BEV 原先按次数累加地面/障碍分数的方法。
- 局部 BEV 使用 5 cm 分辨率的 24 m 滚动子图；机器人接近边界时创建新活动
  子图并复制重叠区概率，保留已经建好的历史道路和障碍。
- 全局 BEV 不再独立读取原始扫描，而是由已完成的历史局部子图与当前活动子图
  按时间顺序合成。重叠区采用置信度感知融合：未知/低置信度格不会覆盖历史；
  同号证据只保留更强值；只有达到确认障碍阈值的新障碍才能覆盖历史自由空间，
  历史障碍则必须由更强的连续自由观测确认后才能清除。离开区域的历史子图继续
  保留。
- 局部/全局 BEV 继续沿用原有图像、RViz Marker、全局 A* 规划接口；概率建图
  未就绪时保留原占据栅格回退路径。

## 当前目标

保留现有的局部导航闭环：Go2 前置相机是普通场景的路径落点来源，双 LiDAR
生成 10 m x 10 m、5 cm 分辨率的局部俯视图。相机贴近墙面或看不到地面时，
VLM 结合前置相机和俯视图估计一个相对狗当前朝向的原地转角。操作员批准后，
Go2 通过原生 Unitree Sport 接口原地转向；转完立即清除旧目标，重新抓取相机
和俯视图并回到正常选路。普通前进落点仍由 SCAN-Planner 负责碰撞检查和运动
执行。

本次已回退 Mission/B2D3D 相关改动，不再启动 Mission Manager，也不维护 Visit
队列、子任务拆解、完成确认或跨 Visit 上下文。相机与俯视图使用当前帧，历史只
保留已审批的世界点和转角，避免图像上下文膨胀。

## 固定边界

1. SCAN-Planner 是碰撞检查、路径规划和运动执行的唯一安全层。
2. VLM 优先从相机选择地面点，不判断机器人是否能通过。
3. 相机贴近墙面、玻璃或找不到地面时，VLM 返回 `topdown`。第二次请求只
   看俯视图，估计原地转向角，不再从俯视图选落点。
4. 所有目标点都复用原有鱼眼去畸变、相机 TF、地面拟合和 LiDAR 射线落点代码。
5. 俯视图固定为机器人 IMU 附近的 10 m x 10 m 局部窗口，不使用全局地图替代。
6. 点云持续在 Go2 内存中滚动；只有 VLM 请求或重选时才生成一张新截图。
7. 原地转向复用已验证的 Unitree Sport 直通接口，默认 `1.0 rad/s`、
   100 Hz；不发布 SCAN goal，也不使用 `/cmd_vel` 代替原生转向。
8. 历史不保存旧相机图和旧俯视图，只保存已审批落点的时间、世界坐标，以及
   已审批转向的时间与转角。

## 当前流程

1. `start_scan_stack.sh` 启动 LIO、双 LiDAR、SCAN、前置相机、YOLO-World
   检测器和 RViz。
2. `start_vlm_pixel_shadow.sh` 启动滚动点云视图与 VLM 落点节点；VLM
   节点轮询检测 JSON，只在显示副本上绘制物体类别、置信度和 RGB 检测框。
   启动后默认不选点，操作员点击 RViz 的 `VLM 选点 / 重选` 后才发起
   一次候选点查询。
3. 第一段只发送带归一化坐标网格的前置相机图。相机可见地面时返回
   `point: x y`；贴墙、玻璃或没有可见地面时返回 `topdown`。
4. 收到相机点时，程序复用原有反投影：
   `cv2.fisheye.undistortPoints`、相机到世界 TF、`ground_plane()` 地面求交、
   `lidar_target_for_ray()` 邻域 LiDAR 落点，以及 `distance-frame` 下的距离
   限制。
5. 相机选点反投影失败时也自动进入贴墙分支。该请求只把 10 m x 10 m
   俯视图发送给 VLM，要求它找出最近的连续灰色通道，并只返回：

   ```text
   turn: angle_deg
   ```

   正角为相对狗头方向的左转，负角为右转，`±180` 为调头。
6. 程序把角度规范到 `[-180, 180]`，拒绝小于 5° 的无意义动作。结果显示为
   相机图提示、俯视图橙色转角和 RViz 圆弧，操作员批准前狗保持停止。
7. 批准后异步调用 `tools/run_sport_turn.sh`。执行期间不发起新的 VLM
   请求，重复批准和重选会被拒绝；执行完成或失败都会解除锁定，旧目标清空，
   随即重新抓取相机图。
8. 转向后的相机图仍按正常流程选择地面前进点，由 SCAN-Planner 规划并执行。
9. 已批准前进世界点继续写入简短历史和轨迹叠加；已批准转角也写入文字历史，
   但不写入世界轨迹点。“清空记忆”同时清除两者。
10. “让 VLM 重选”会立即取消旧生成并重新截取相机与俯视图，旧结果不能覆盖
    新结果。若用户在流式早期坐标出现后批准，后台剩余生成也会失效，不能再次
    覆盖已批准动作。

## 当前已有

- 双 LiDAR 时间同步、外参转换和 IMU 中心坐标。
- 地面灰色、障碍绿色/青色、无回波黑色显示。
- 相机世界点会投影回俯视图，仅用于可视化、审批和轨迹记忆。
- 天花板过滤、自遮挡双圆柱、前进箭头和 10 m 范围裁剪。
- VLM 流式坐标快速显示和 RViz 审批面板。
- RViz 审批面板区分普通 SCAN 落点和原地转向，并显示转向执行结果。
- 已审批世界点历史与对应轨迹、转角历史可视化。
- USB Wi-Fi、热点模式和远程 VLM 启动链路。
- 相机选点、贴墙后俯视转角的独立提示词和实际请求图像记录。
- Go2 机载 YOLO-World TensorRT 室内 18 类检测；RViz 前置相机显示物体框，
  原始相机图不写入检测标注，避免干扰 VLM 对地面目标的推理。
- 高置信度检测框的底部中心通过鱼眼畸变校正、TF、地面平面和 LiDAR 地面
  支撑投影到机器人中心局部 BEV，绘制编号、类别和置信度，并将同一语义
  实例列表写入 VLM 提示词。
- 语义投影在独立线程中默认限制为 1 Hz，RViz 相机显示默认缩放到 960 像素
  宽；VLM 查询仍使用原始高分辨率图像，避免显示链路阻塞模型输入。
- YOLO-World 默认以 2.5 Hz 更新且不再写未使用的标注 JPEG；相机与 RViz
  显示仍为 5 Hz，以降低 Orin CPU 占用而不牺牲画面刷新率。
- Unitree Sport 原生原地转向，支持 100–300 Hz 指令和完整 360° 连续角度。
- 调试脚本集中在 `debug/tools/`，按需截图和标定输出分别写入
  `debug/pointcloud_views/`、`debug/calibration/`，正式的启动和控制入口仍
  保留在 `tools/`。

## 已知限制

通用视觉语言模型没有针对本项目的俯视图染色、尺度和双圆柱表示进行训练。
实机近墙场景中，转角可能偏大或偏小，因此仍保留人工审批，不自动闭环。当前
版本只解决平地贴墙后的朝向修正，不平滑处理斜坡、台阶或崎岖地形；这些场景
应继续由几何层和后续局部 2.5D 高程图处理。

## 接口

| 名称 | 类型 | 用途 |
| --- | --- | --- |
| `/vlm_pixel_shadow/status` | `std_msgs/String` | 落点、审批和运动状态 |
| `/vlm_pixel_shadow` | `visualization_msgs/MarkerArray` | 世界坐标目标、轨迹和状态标记 |
| `/go2/front_camera/vlm_point_overlay` | `sensor_msgs/Image` | 相机落点叠加图 |
| `/move_base_simple/goal` | `geometry_msgs/PoseStamped` | 审批后发送给 SCAN 的地图目标 |
| `/go2/vlm_approval` | `std_msgs/String` | `approve`、`reselect`（启动或重选一次）、`clear_memory` |

## 回归要求

```bash
source /opt/ros/foxy/setup.bash
/usr/bin/python3 -m py_compile \
  src/planner/plan_manage/scripts/vlm_common.py \
  src/planner/plan_manage/scripts/vlm_pixel_shadow.py
colcon build --packages-select scan_planner --symlink-install
/usr/bin/python3 -m pytest -q src/planner/plan_manage/test
```

真机启动与停止使用：

```bash
./tools/start_scan_stack.sh
./tools/start_vlm_pixel_shadow.sh
./tools/stop_scan_stack.sh
```

## 后续工作

- 在真实办公室贴墙场景中验证 VLM 转角方向、俯视图朝向和 Sport 实转结果；
  不做主动碰撞测试。
- 原地转向后验证旧目标清理、相机重抓和 SCAN 新目标的时序。
- 普通前进、后退和 SCAN 路径仍全部交给 SCAN-Planner，不由 VLM 接管路径
  规划和碰撞安全。
- 长程任务结构尚未接入；如后续重新设计，应作为独立任务层评审，不能混入当前
  局部落点选择流程。

# 当前施工：相机选点、贴墙判定与原地转向

更新日期：2026-12-20

## 2026-12-20 全景相机输入断流与自动选路

- 现场确认 A4000 拼接进程仍运行，但 Go2 的 `insta360-camera-net` 发送端
  指向校园网直连 `10.126.56.7:9998`，而 Go2 校园网未认证，TCP 停在
  `SYN-SENT`，因此 A4000 的 `/health` 为 `waiting/streaming=false`，全景
  时间戳停在约 14 小时前。
- 新增 `configure_go2_panorama_sender.sh`。启动时先在 Go2 上检查 A4000
  输入端口：校园网直连可达时保持低延迟直连，否则自动切换到已有的
  `Go2:19998 -> 工作站 -> A4000:9998` 反向 SSH 通道。
- 发送端配置改变时脚本会保留旧容器为停止状态，并用同一镜像重建
  `insta360-camera-net`；新容器启动失败会自动恢复旧容器，避免全景链路
  重启时丢失发送端。
- `start_scan_stack.sh` 与 `restart_rviz.sh` 都会在启动全景前自动选路。
  当前运行时已切到反向通道，A4000 恢复 `status=ok/streaming=true`，
  `/go2/panorama/image_raw` 实测约 5.8 Hz、帧龄 0 秒，图像内容持续变化。

## 2026-12-20 校园网自动连接与手动登录页兜底

- Go2 的 `go2-uplink` 继续使用 NetworkManager 持久自动连接；校园网认证脚本
  在 `wlan1` 尚无 IPv4 时会先等待或尽力拉起该连接，再探测门户状态。
- 新增 `ensure_go2_campus_login.sh`，由 `start_scan_stack.sh` 在启动前调用。
  它先用 Go2 上保存的凭据执行自动认证；成功或已经在线时直接继续启动。
- 自动认证失败、凭据被拒或缺少凭据时，工作站临时建立一条只监听
  `127.0.0.1` 的 SSH SOCKS5 隧道。浏览器使用独立临时配置和该代理打开真实
  的北京交大认证页面，不改工作站系统代理，也不会用工作站自己的校园网 IP
  代替 Go2 登录。Firefox 配置强制 SOCKS5 远程 DNS，并禁止直连回退。
- 登录窗口打开后，启动流程继续轮询 Go2 `wlan1` 的真实认证状态；用户完成
  登录后自动关闭临时隧道并继续启动，不需要重新执行启动脚本。默认最多等待
  `900 s`，可用 `SCAN_CAMPUS_LOGIN_TIMEOUT` 修改。
- 保存凭据仍是可选能力：`./run_project.sh --configure-campus` 会把账号和
  密码写入 Go2 本机权限 `0600` 的文件。没有保存凭据或凭据失效时，不阻塞在
  终端密码提示，而是直接打开浏览器登录页。

## 2026-12-19 当前帧三源融合局部 BEV

- 新增 `local_bev_fusion.py`。每次调用都只使用同一时刻的全景 RGB、
  `/LIO/clouds_lidar` 当前点云、`/bev_map/image` 当前局部 BEV 和定位位姿，
  在机器人坐标中重新创建一张局部 BEV；不读取或保留上一张融合图。
- 明确 `/LIO/clouds_lidar` 的 FAST-LIO `cloud_registered_body` 坐标契约，
  默认直接使用其机器人局部前向/左侧坐标；融合图做点云投影时不再把世界
  `odom` 重复减到局部点云上。局部 BEV 节点只有当前点云时间戳未变化时才
  允许复用干净图像；机器人静止但新点云到达时仍重算，避免移动物体以旧图
  形式进入三源融合。
- 天气光照自适应地面模型继续拒绝玻璃、墙面和贯穿地平线的垂直表面。
  全景只提供“可见地面”的正向自由证据，不把看不到地面误判成障碍。
  稳定道路形状由干净局部 BEV 与当前全景连续地面共同决定；稀疏激光地面
  回波只作为候选置信度，不再单独逐帧推拉二值道路边界。
- 为避免机器狗机身遮住正后方近景时漏掉后方道路，全景在连续地面走廊之外
  还输出经过地面颜色、纹理、垂直面和邻域支持过滤的地面补片。补片先进入
  地图结构，只有与机器人当前道路连通时才允许形成候选点。
- 显示障碍主要采用当前局部 BEV 的稳定障碍骨架。全部当前激光障碍点和
  孤立高分回波都进入独立的 `safety_obstacle_mask`：它们不会让红块逐帧
  闪烁，但候选自由区和障碍净空检查始终将其视为不可穿越。
- 融合自由区只保留与机器人连通的区域。候选点对融合自由区执行距离变换、
  通道净宽和稳定展示障碍/独立安全障碍检查，再按固定 12 个方向扇区生成
  稀疏代表点；每个扇区保留多个不同距离的备选后再统一筛选，避免相邻方向
  因单点评分过近而消失。最终候选满足 `0.24 m` 净空和 `0.8 m` 最小间距，
  不沿道路边缘密集铺点，编号绑定固定方向扇区。
- 静止时，当前连通自由区和净空仍能确认的候选保持原位置，不因单帧评分
  变化而跳动；当前帧暂时丢失支持时最多保留 `3.0 s`，检测到障碍或安全
  障碍立即删除，机械狗运动时关闭保持。保持器不保存历史融合地图，所有点
  仍由当前帧安全区域和障碍掩码重新验证。
- 全景地面投影使用当前 Insta360 安装的地平线比例 `0.60`，并继续按
  `0.45 m` 相机高度标定；投影候选与融合 BEV 使用同一组固定方向编号。
- 候选点先保存在融合 BEV 像素和机器人前向/左侧米制坐标中，再按 Insta360
  标定投影回全景，左侧到右侧连续编号。融合 BEV 与全景使用同一组编号；
  选中后继续经 TF 还原世界坐标，仍由 RViz 人工批准和 SCAN-Planner 最终
  规划、碰撞检查负责执行。
- 融合所需四路（全景、局部 BEV、激光、定位）分别检查当前帧龄，默认最大
  `0.85 s`。任一路缺失或过期时立即清空候选并重置稳定器，同时在融合图
  显示缺失源；不会沿用历史融合地图或未经当前帧验证的候选。
- VLM 节点持续发布 `/vlm_pixel_shadow/fused_local_bev`，HSGM 持续发布
  `/bev_map/hsgm_image`。独立 `bev_viewer.py` 窗口在同一画布默认显示
  当前帧融合局部 BEV，按 `M` 在两个主视图间切到 HSGM Global BEV，再按
  一次切回；数字键 `1`–`3` 只保留融合局部 BEV、HSGM Global BEV 和
  几何全局 BEV。旧的独立 `Global BEV`、`Local BEV` 视图入口及相应订阅
  已删除，`/vlm_pixel_shadow/bev_target_image` 也不再发布；本地/全局占据
  观测仅作为融合局部 BEV 和 HSGM 的后端输入继续运行。
  `Panorama Candidates` 继续显示当前全景上的融合候选投影。手动点击 VLM
  选点时立即重新抓取同一批当前源，不读取后台候选历史。
- Geometric Global BEV 改由 VLM 节点使用当前几何全局占据图渲染，候选点
  只来自同一时刻的融合局部 BEV：先按机器人位姿将候选的前向/左侧坐标变换
  到世界坐标，再投影到几何全局图，并保留原候选编号。世界范围外的候选不
  绘制，几何全局图不再自行采样候选；HSGM Global BEV 的 `H#` 候选逻辑保持
  独立不变。
- 自然语言导航启动前由 VLM 先判断是否需要任务分解。单一目标指令（例如
  “找到白色的大门”）不会强制拆成子任务，而是直接让 Agent 在每轮根据完整
  指令、当前 HSGM 和全景候选决定下一步，并在目标到达后自行结束；只有包含
  两个以上明确阶段的任务才分解并逐项验证。分解结果少于两个有效子任务、
  显式返回 `decompose=false` 或格式不完整时，回退到完整指令直接执行。
- 已删除 GPS 室内经纬度推算：不再读取 `maps/indoor_anchor.env`，不再订阅
  里程计生成 `slam_anchor` 坐标，也不在 RViz 显示“室内推算”。GPS 状态节点
  现在只展示真实 GNSS/NavSatFix 定位；无卫星定位时只显示等待或超时状态。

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
- RViz 新增“全景相机”选点模式。该模式最初只读取全景 RGB；2026-12-19
  已按融合要求改为由当前全景、双雷达点云和当前局部 BEV 共同生成候选。
  RGB 地面分析仍独立提取可见通道并拒绝墙面/玻璃，但现在只向融合图提供
  正向地面证据，最终可达性还由激光、局部 BEV、机器人连通性和净空共同
  约束，详见顶部 2026-12-19 条目。
- 后台持续更新上述当前帧融合图和全景投影，不依赖点击 VLM；RViz 的
  `Panorama Candidates` 显示 `/go2/panorama/vlm_candidate_overlay`，
  手动 VLM 查询立即重新融合并使用同一组编号。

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
| `/vlm_pixel_shadow/fused_local_bev` | `sensor_msgs/Image` | 当前帧全景、LiDAR、局部 BEV 三源融合图及编号候选 |
| `/go2/panorama/vlm_candidate_overlay` | `sensor_msgs/Image` | 当前全景及融合可达候选投影 |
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

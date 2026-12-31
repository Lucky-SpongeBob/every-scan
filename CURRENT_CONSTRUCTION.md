# SCAN-Planner 开发与施工记录

更新日期：2026-12-31

当前有效架构和模块边界见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)，
日常构建、测试和排障入口见 [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md)。
本文按时间倒序保留现场改动与验证记录；旧日期条目用于追溯，不再代表当前
接口或流程。

## 2026-12-31 优化语义拓扑诊断图清晰度和标签避让

- 重写 `semantic_topology/renderer.py` 的绘制顺序：先把三色几何栅格按最近
  邻放大到目标宽度，再把走廊、边、节点、门、物体、`F#` 和文字直接绘制在
  最终分辨率上。此前先在低分辨率图绘制再整图放大，会把文字和 3 px 线条
  放大成模糊粗块。
- 只给 active 节点显示标签；candidate/stale 节点降为小号空心轮廓。普通
  走廊只给当前走廊和少量最长走廊标 `C#`，其余仍保留锚点，避免每个节点都
  抢文字空间。房间使用 `R#`、门 `D#`、路口 `J#`、物体 `O#`。
- 新增标签避让布局：按当前节点/房间/门/物体/`F#` 优先级依次尝试六个位置，
  检测标签框相互重叠及遮挡其他节点；找不到安全位置时宁可不显示标签，
  不再把文字堆在一起。当前节点额外绘制双层高亮环，候选先验边使用虚线，
  直接连接使用深色描边加浅色实线。
- 调整诊断色彩层级：走廊为高对比蓝色，房间为低饱和暖色填充，门为紫色、
  路口为橙色、物体为绿色、`F#` 为橙蓝色；未知/可通行/障碍背景保持中性，
  避免道路结构与语义节点混成同一颜色。
- 新增同位置多标签的避让回归。分层语义拓扑专项 `42 passed`，加载
  ROS Foxy 与工作区后 `plan_manage` 全量回归 `342 passed`；观察节点已重启，
  浏览器当前预览为 `768×863`，标签无重叠、几何边界清晰，仍无运动发布接口。

## 2026-12-31 完成分层语义拓扑第一轮可靠性加固

- 观察节点新增 `/LIO/pgo/map_correction` 订阅。收到 SC-PGO 重定位修正后，
  对同一个刚性变换执行按时间戳去重，并同时移动 `SessionGlobalBEV` 画布、
  已确认计数、机器人位姿和语义拓扑节点；导航先验边全部退出查询等待当前
  BEV 再确认。修正前缓存的 BEV 图像、元数据和语义物体立即清空，避免旧
  坐标系数据再次合入新画布；观察器重启时忽略启动前的历史 retained 修正。
- 路线验证拆为两层。`verify_topology_plan()` 只判断会话记忆中的高层路线；
  新增 `verify_next_topology_leg()`，仅取当前实时视口内、距机器人不超过
  `6 m` 的高层路线前缀交给生产 BEV A*。当前视口里未知、被障碍占据或超距
  的第一个入口不会用历史自由空间放行；保底 `F#` 也改为从最新实时视口生成。
- 拓扑提取增加图简化：短于 `0.8 m` 的走廊折叠为相邻关键节点之间的直接边，
  度为 2 的路口按同样规则收缩；单侧门、度为 1 的路口在固定点循环中清理。
  加固前的现场帧约含 24 个走廊、11 个路口；简化后当前帧通常输出约
  10–12 个节点。当前会话记忆含 16 个节点、12 个 active，其中包含按
  `12` 轮漏检迟滞保留的旧节点，避免单帧闪烁。
- 未知目标规划不再因存在孤立房间而忽略所有可达走廊：优先使用可达房间，
  房间候选全部不可达时继续评估走廊。会话 BEV 未知到已知仍为 2 次确认，
  已确认通行类型反转提高为 3 次确认，减少静止场景的反复改写。
- 新增真机地图回放夹具
  `src/planner/plan_manage/test/fixtures/topology_live_map_20261231.npz`。回归
  覆盖短走廊折叠、无效门/路口清理、地图修正同步移动画布与位姿、修正消息
  四元数转换、只验证当前实时视口下一段、当前障碍否决历史路线、孤立房间
  不遮住可达走廊，以及同一真机帧连续 30 轮静止和慢速移动回放的节点
  ID/路线稳定。
- 分层语义拓扑专项 `41 passed`；加载 ROS Foxy 与工作区后 `plan_manage`
  全量回归 `341 passed`。只读观察节点已重启并核对订阅。
  `ros2 node info` 确认它订阅 `/LIO/pgo/map_correction`，仍只发布 status、
  summary 和 overlay，没有任何运动发布器。
- 现场连续约 60 轮观测中，除启动首轮外拓扑路线和当前视口下一段均持续
  验证成功，`F#` 保底只在启动首轮触发 1 次；节点 ID 保持率
  均值约 `0.970`（包含启动确认窗口），处理耗时中位约 `0.10 s`、p95 约
  `0.28 s`、启动首轮约 `0.55 s`。当前
  物理环境和全局 BEV
  仍在变化时，旧节点按漏检迟滞逐步退场，但高层路线和实际验证均使用当前帧。

## 2026-12-31 修复全景 UDP 突发队列导致的高延迟

- 现场复测确认 ROS 转发没有积压，瓶颈位于 Go2 到 A4000 的 Insta360 UDP
  发送器。现网发送器虽然按协议包限制了 30 Mbit/s，但每个新包都会重新开始
  一段限速窗口；实际全景平均发送约 4.4 Mbit/s，小视频包和陀螺/时钟包仍会
  成簇发出。A4000 约 1 MB 接收队列偶发积压，修复前 16 秒观测中
  `UdpRcvbufErrors` 增加约 4.7 万次，拼出的全景帧间隔最高接近 2 秒。
- 将发送器改为所有 UDP 分片共享同一个发送时钟，默认平滑到 8 Mbit/s，
  原有 512 KiB、溢出后等待关键帧恢复的有界队列保持不变。新增
  `CAMERA_NET_UDP_BITRATE_BPS`（1–30 Mbit/s）和
  `CAMERA_NET_QUEUE_BYTES`（64 KiB–8 MiB），
  `configure_go2_panorama_sender.sh` 通过
  `SCAN_PANORAMA_UDP_BITRATE_BPS`、`SCAN_PANORAMA_UDP_QUEUE_BYTES`
  向前传递。
- 源码补丁已更新为匹配现网 UDP 协议、基于 SuperMap `b820dac` 的
  `tools/patches/supermap_camera_queue_latency.patch`；此前的 TCP 版本补丁
  已替换，不能再用于当前镜像。修复后 ARM64 镜像已在 Go2 本机用现有
  CameraSDK 编译并部署为 `insta360-camera-net:aarch64`，原发送端镜像保留为
  `insta360-camera-net:aarch64-original-20261231`，旧容器也保留备份以便秒级
  回滚。
- 连续 31 秒实测：A4000 UDP 入包 15,546 个，`UdpRcvbufErrors` 和
  `InErrors` 增量均为 0，9998 接收队列最大值为 0；拼接器保持
  `status=ok/streaming=true/panorama_output_fps=7`。工作站 ROS 端采样
  106 帧，全景源间隔离散指标从修复前的 p95 约 1.65 秒、最大约 2.02 秒
  降到中位 `0.169 s`、p95 `0.323 s`、最大 `0.391 s`；画面年龄中位
  `0.122 s`、p95 `0.201 s`、最大 `0.333 s`，有效约 5.9 Hz。
- 未改动相机码率、拼接质量、分辨率或 ROS 全景发布逻辑；修复只消除发送端
  突发脉冲，因此不牺牲接缝质量和导航带宽。当前项目、定位、里程计、双雷达、
  SCAN、VLM 和浏览器诊断台均保持运行。

## 2026-12-31 语义拓扑升级为会话级全局记忆并增加真实前沿保底

- 新增 `semantic_topology/global_bev.py`。只读观察节点不再把机器人中心
  15 米视口直接当成拓扑全集，而是把每帧 `walkable/blocked` 增量合并到
  世界坐标对齐的 `SessionGlobalBEV`。默认 `0.08 m/像素`、最大 `320 px`；
  画布随行驶范围扩展，超过上限时整体重采样并保持世界坐标。
- 累计规则明确区分“当前没看到”和“确实变成障碍”：`unknown` 不擦除
  历史，`walkable/blocked` 改变需要连续两次确认；地图 epoch 改变时清空
  旧画布。拓扑提取改为遍历会话画布中的所有连通区域，不再只处理当前
  机器人连通域；因此机械狗离开某区域后，历史房间、门、走廊和路线仍可
  留在同一会话记忆中。
- 每个拓扑节点增加 `evidence.viewport_observation`，区分
  `in_view_walkable / in_view_unknown / in_view_blocked / out_of_view`。
  离开当前视口只影响诊断标签，不增加漏检或删除倒计时。
- 新增 `semantic_topology/fallback.py`。主拓扑计划无路线或未通过 BEV A*
  时，从会话级全局 BEV 的机器人局部窗口生成几何 `F#`，逐个调用生产
  BEV A*，并按净空、未知区接近程度、距离和实际路径长度选择保底点。
  结果写入 `fallback_plan` 并在拓扑诊断图用橙色 `F#` 标记，仍不发布
  运动目标。
- 观察记录增加 `runtime_stability`，累计拓扑路线可用率、验证成功率、
  保底成功率和相邻周期的节点 ID 保持率；`source.global_memory` 记录
  画布尺寸、分辨率、扩展/重采样、确认和反转次数。
- 语义拓扑仍通过 BEV 查看器 `3` 号视图查看，不在 RViz 中显示；RViz
  只保留原有相机与地图显示。诊断网页增加已验证安全前沿 `F#` 的状态
  展示，接口仍是只读。
- 新增 `test_semantic_topology_global.py`，覆盖视口外历史保留、unknown
  不擦历史、障碍变化迟滞、epoch 清理、当前视口分类、全局窗口采样、
  跨多个移动视口累计后的“房间—门—走廊—门—房间”路线，以及 `F#`
  经过生产 BEV A* 验证。语义拓扑、影子观察、诊断台和查看器专项
  `60 passed`；加载 ROS Foxy 与工作区后，`plan_manage` 全量回归
  `331 passed`。Python 编译、`pyflakes`、Node 语法、Shell 语法和
  `git diff --check` 均通过。
- 已重启只读观察节点和诊断台后端。现场记录保持
  `mode=shadow_observation`、`control_impact=none`、
  `motion_commands_published=false`；画布从零累计并成功输出已验证拓扑
  路线，未增加任何 `/cmd_vel`、SCAN 或 BEV 目标发布接口。

## 2026-12-31 将只读语义拓扑加入 RViz 和诊断网页

- `default_real.rviz` 新增默认启用的 `Semantic Topology` Image 显示项，
  订阅 `/semantic_topology/overlay`。重开 RViz 后已通过 `ros2 node info`
  确认 `/rviz2` 同时订阅前置相机叠加、全景叠加和语义拓扑叠加三个图像话题。
- 诊断台新增 `topology_overlay` 第四路只读图像，并订阅
  `/semantic_topology/summary`。页面把四路观测固定为双行双列：全景和前置
  位于左列，几何地图和语义拓扑分别位于右列上下两格；不增加任何点击或
  运动控制入口。
- 拓扑面板底部显示房间/走廊/门/物体数量、当前区域、探索路线节点顺序和
  当前 BEV A* 验证状态。后端先将完整状态压缩为有界网页数据，明确保留
  `mode=shadow_observation`、`control_impact=none` 和
  `motion_commands_published=false`。
- 网页后端图片轮询加入 `topology_overlay`，默认 8 秒新鲜度阈值；图像
  编码公平队列加入一个拓扑槽位。`/api/image/topology_overlay` 已验证返回
  JPEG，网页静态资源和 `/api/snapshot.topology` 均返回实时数据。
- 重新安装 RViz 配置并只重启 RViz/BEV viewer 与诊断网页，没有重启定位、
  SCAN、VLM、相机或运动桥。RViz 日志、网页日志、JavaScript 语法和页面
  接口均无错误。
- 语义拓扑专项增加到 `22 passed`；诊断网页、拓扑和影子观察相关回归
  `48 passed`；加载 ROS Foxy 与工作区后，`plan_manage` 全量回归
  `321 passed`。Python 编译、`pyflakes`、Node 语法、Shell 语法和
  `git diff --check` 均通过。

## 2026-12-31 接入实时几何 BEV 的只读拓扑并行观察

- 新增纯函数 `semantic_topology/shadow.py` 和独立 ROS 节点
  `scripts/semantic_topology_observer.py`。观察节点订阅无机器狗/路径叠加的
  `/bev_map/global_safety_image`、`/bev_map/global_meta` 以及现有
  `/vlm_pixel_shadow/semantic_objects`；根据全局元数据恢复 center、地图范围、
  revision、位姿和重置 epoch，默认把 640 px 实时安全图按最近邻降到 256 px
  后交给拓扑 MVP。
- 并行观察默认每 `3.0 s` 更新一次，业务发布接口只有
  `/semantic_topology/shadow_status`、`/semantic_topology/summary` 和
  `/semantic_topology/overlay`。节点没有任何 `/cmd_vel`、SCAN 目标、BEV
  plan request 或运动 Action 发布器；记录中固定写入
  `mode=shadow_observation`、`control_impact=none` 和
  `motion_commands_published=false`。
- 新增只读诊断话题 `/semantic_topology/shadow_query`。输入自然语言目标只改变
  影子记录中的目标查询和探索排序，不发送导航目标。记录包含完整拓扑、
  紧凑摘要、未知探索候选、已知目标候选，以及二者分别经当前 BEV A*
  重新验证的路径/结果。
- 观察结果写入
  `/tmp/scan_planner_local_logs/semantic_topology_shadow.jsonl`，单文件默认达到
  `5 MB` 后轮换为 `.1`；最新记录原子更新到
  `/tmp/scan_planner_local_logs/semantic_topology_shadow_latest.json`。
- 新增 `tools/start_semantic_topology_shadow.sh`，并接入
  `start_scan_stack.sh` 和 `stop_scan_stack.sh`。完整启动默认启用；
  `SCAN_SEMANTIC_TOPOLOGY_ENABLE=0` 可关闭。周期和栅格尺寸可通过
  `SCAN_SEMANTIC_TOPOLOGY_INTERVAL`、`SCAN_SEMANTIC_TOPOLOGY_SIZE` 调整。
- 在不重启原有定位、SCAN、相机、BEV 或 VLM 的情况下完成现场只读接入。
  实测输入安全图为 `640×640`，处理栅格 `256×256`、分辨率
  `0.0586 m/格`；单轮拓扑、规划、当前 BEV A* 和叠层总耗时约
  `164～235 ms`，3 秒周期下进程均值约 `7.6%` 单核。`ros2 node info` 确认
  三个业务发布器均为拓扑状态/摘要/图像；观察运行期间没有运动目标发布。
- 新增 `test_semantic_topology_shadow.py` 5 项回归，覆盖安全三色栅格解码、
  中心/范围/revision/epoch 恢复、只读安全声明、JSONL 轮换与原子最新记录、
  语义对象摘要；已有拓扑专项合计 `21 passed`。加载 ROS Foxy 和工作区后，
  `plan_manage` 全量回归 `319 passed`。Python 编译、`pyflakes`、Shell
  语法和 `git diff --check` 均通过。

## 2026-12-31 完成第一轮离线语义拓扑记忆 MVP

- 新增独立、无 ROS 依赖的 `scripts/semantic_topology/` 包，不向已经很大
  的 `vlm_pixel_shadow.py` 增加图逻辑，也不订阅或发布任何运动控制话题。
  模块拆分为 schema、extractor、memory、planner、verification、renderer
  和现有 BEV 观察 adapter。
- 从几何全局 BEV 清洗后的机器人可达自由空间提取稳定几何节点：
  `room`、`corridor`、`junction` 和 `portal`。房间使用距离变换 clearance
  basin、形态开运算、面积/纵横比/凸包实心率过滤，避免把 T 形或十字路口
  误认成房间；走廊使用稀疏骨架分段，度为 2 的内部点不保留为节点；门在
  房间边界和通行瓶颈附近提取，记录估计宽度、方向及访问状态。
- 新几何节点先标为 `candidate`，跨地图 revision 连续确认后才进入
  `active`。短时漏检累计到阈值后只标 `stale`；节点 ID 依据类型、中心、
  房间包围盒或走廊端点跨 revision 继承。某条导航边在最新 revision 未
  再次观察到时立即要求重新验证，不继续参与查询。
- 物体沿用现有 `world_xyz/target_xyz/position` 和类别、置信度、来源字段。
  同帧同类且空间接近的重复检测先合并；单个低置信度结果不建稳定节点，
  VLM 确认或重复观测后才激活。物体经房间区域或小邻域吸附建立
  `contains` 关系，保存安全观察点，不把物体实体中心当运动目标。
- 已知目标查询沿目标物体所属房间生成
  `room → portal → corridor → … → room` 高层路线；机器人已经在目标房间时
  直接返回 `already_in_target_room`。未知目标查询综合未知空间邻接比例、
  探索状态、访问次数、拓扑距离和可配置/累计的物体共现先验，最多返回
  安全上限内的候选区域，并保留安全前沿作为后续接入兜底。
- 新增 `verify_topology_plan()`：把机器人当前连通 BEV 转回生产
  `bev_astar.plan_bev_path()` 的坐标约定，对高层路线中的每段锚点和目标
  安全观察点重新运行 A*。符号图本身不授予可通行权；当前 BEV 改变后，旧
  拓扑路线会被拒绝并返回具体失败节点。
- 新增地图修正接口：刚性变换世界锚点、轮廓和物体观察点，保留稳定 ID，
  同时撤销所有需要重新验证的导航边。门被外部标记为 `blocked` 时也会使
  关联边退出查询。
- 新增诊断叠层、紧凑 VLM 摘要、严格 JSON 序列化和
  `geometric_masks/geometric_meta` adapter。第一轮只完成数据闭环、当前
  BEV 复核和离线测试，尚未接入 VLM 提示词、网页、ROS 节点或 SCAN 控制。
- 新增 `test_semantic_topology.py` 16 项回归，覆盖房间—门—走廊—门—房间、
  T 形路口、长走廊、稳定 ID、物体合并、已知目标和未知探索、未知空间
  信息增益、临时堵路后的立即撤销与恢复、门阻塞、地图修正、当前 BEV A*
  拒绝过期路线、adapter、渲染和严格 JSON。专项 `16 passed`；加载 ROS
  Foxy 与本项目 `install/setup.bash` 后，`plan_manage` 全量回归
  `314 passed`。详细接口与使用方式见
  [`docs/SEMANTIC_TOPOLOGY.md`](docs/SEMANTIC_TOPOLOGY.md)。

## 2026-12-30 修复 VLM 决策消失并精简网页决策面板

- 定位到网页输出选择逻辑会优先取时间上最新的通用 `query_result`。任务
  结束后该事件是“用户结束当前任务”，即使没有 VLM 选点内容也会覆盖前面
  的 `decision_result`；关闭模型思考后，旧面板还会显示空思考占位，因此
  看起来像没有 VLM 决策。
- `tools/dashboard/app.js` 改为只从真实 VLM 事件选择最近一轮输出：
  `reasoning`、`decision_result`、`selection_rejected` 和模型/观测错误事件。
  通用执行结果、任务取消、航点发送等后续事件不再覆盖最近一次判断。
- 网页决策输出简化并固定为四项：
  - 判断：未发现目标继续探索、前往安全观察点、任务完成、旋转或后退等；
  - 选点类型：几何点、候选点 `P#`、前沿点 `F#` 或全景道路映射几何点；
  - 选点位置：候选编号、几何图归一化坐标和世界坐标，按实际存在字段精简显示；
  - 选择理由：模型返回的简短理由。
- 删除“思考过程”“解析决策”和逐字段技术卡片，只保留一个默认折叠的
  “查看完整输出”，便于排障但不占据主要空间。
- 新增 Node 侧回归，验证后续任务取消事件不会覆盖最近 VLM 决策，并覆盖
  前沿点、几何点和候选点的类型及位置摘要。`plan_manage` 全量回归
  `294 passed`；JavaScript 语法、Python 编译、CSS 括号和差异检查通过。
  任务舱已重启，并从常驻 VLM 推理话题重新收到最近一次决策；网页刷新后
  即可按精简格式显示，后续新任务的完整 `decision_result` 还会补充几何图
  和世界坐标。

## 2026-12-30 删除语义-几何全局地图并迁移 F# 前沿探索点

- 删除独立的语义-几何全局地图链路：`vlm_pixel_shadow.py` 不再维护语义
  全局地图、生成语义-几何图、保存其快照或发布
  `/bev_map/hsgm_image`、`/bev_map/hsgm_meta`。BEV Viewer 移除该模式，
  只保留 Fused Local BEV 与 Geometric Global BEV；dashboard 状态和参数中
  的语义地图键同步删除。C++ 审批面板文案统一为 Geometric Global BEV。
- 原语义-几何地图的扇区聚合候选构建方法迁移到几何全局 BEV，新增
  `build_geometric_frontier_candidates()`。前沿点只取机器人连通、满足
  净空与间隔约束的确认可通行格，并优先靠近确认可通行区与未知区的边界；
  最多沿用 12 个方向的聚合上限。
- 几何全局 BEV 现在同时包含两组独立编号和独立样式的点：
  - 青色圆 `P#`：当前融合局部 BEV 投影到全局几何后的候选；
  - 橙色菱形 `F#`：用于探索未知区域的几何前沿点。
- VLM 提示词明确区分两组点。当前已探索区域和全景没有发现目标时，VLM
  可选择 `route_source="frontier"` 与 `F#`；程序仍执行机器人连通性、
  障碍净空、全局 BEV A* 和 SCAN 局部碰撞规划。`P#` 继续只作为跨图核对
  和连续选点失败后的临时安全恢复集合。
- `plan_manage` 全量回归 `293 passed`；相关 Python 文件通过
  `py_compile`，并已通过工作区差异检查。旧日期记录保留作追溯，不再代表
  当前是否存在语义-几何全局地图。

## 2026-12-28 收敛为自主导航任务舱

- 新增独立节点 `tools/navigation_dashboard.py` 和纯 Python 状态层
  `tools/navigation_dashboard_state.py`，默认随完整栈监听
  `http://127.0.0.1:8080`，不写磁盘。页面只保留自主导航一个操作入口：
  输入自然语言指令、开始任务和结束任务；不再显示 VLM 人工审批、恢复动作、
  BEV 点选、A* 规划、2D Goal 或 Publish Point。
- 页面只显示前置相机、全景相机和几何全局 BEV；两路相机自动优先显示新鲜
  的诊断叠加图，失败时回退原图；几何 BEV 以只读方式叠加当前目标、A* 路径、
  航点与机械狗位姿，不接收点击控制。dashboard 不再订阅、编码或渲染语义-
  几何地图。图像编码总量默认限制为 15 fps、单线程 OpenCV；前置和全景各占
  两份调度槽，几何地图占一份。
- 首屏用更大的字号突出当前执行阶段、当前任务和七步 Workflow。流程覆盖
  接收任务、拆解指令、停稳观测、VLM 决策、路径执行、子任务验证和任务完成，
  根据实时状态与事件时间线标记已到达步骤及当前步骤。
- 桌面端参考 Astra 网页改为固定单屏双栏工作区：左侧为任务摘要、七阶段
  流程和三路观测，其中全景相机在上、前置相机在下，右侧是跨两行显示且更高
  的几何地图；最右列只保留 VLM 决策输入、模型输出以及固定在底部的指令
  输入栏。1600×1000 浏览器视口实测文档尺寸与视口完全一致，整页无上下滚动；
  窄屏时自动回落为单列。
- “VLM 决策”面板明确区分输入和输出：输入区只列出任务指令、执行上下文，
  以及本轮实际送入模型的全景相机、前置相机、几何全局 BEV 和任务上下文；
  输出区显示最近一轮决策、可见推理（如有）、程序解析字段、严重级别、轮次/
  尝试/校验状态和可展开的模型原始输出。模型未返回可见思维链时明确提示，
  不伪造推理内容。
- 页面删除电量、位姿、运动状态、子任务独立列表、历史任务时间线和重复的
  技术话题名；原先右侧的流程记录区也一并移除。当前进展由放大的阶段标题与
  七步 Workflow 表达，避免同一条状态在多处重复。
- 图像编码使用加权公平轮询：15 fps 总量下，两路相机可分别接近源端 5 Hz，
  几何地图约 3 Hz。网页以固定 150ms 周期拉取元数据，并用双图片缓冲完成
  帧交换；旧帧保持可见直到新帧解码完成，不再先消失再淡入。
- 页面写接口要求 `application/json`，浏览器跨站 `Origin` 在进入 ROS 前
  返回 403；跨站表单或普通文本请求不能触发导航动作。
- 新增结构化 `/vlm_pixel_shadow/decision_events`，覆盖任务启动、指令拆解、
  停稳门控后的模型请求、选点拒绝及具体原因、VLM 请求/后处理异常、
  BEV A* 航点、SCAN 目标发布、子任务验证、任务完成和取消。页面同时读取
  既有 `vlm_reasoning`、`status`、`auto_status` 与 `instruction_tasks`，
  可显示原始模型决策并兼容尚未重启的旧 VLM 进程。
- 新增 `tools/start_navigation_dashboard.sh`，并接入
  `start_scan_stack.sh` 与 `stop_scan_stack.sh`。可用
  `SCAN_DASHBOARD_ENABLE=0` 关闭，默认绑定 `127.0.0.1`，需要局域网访问时
  显式设置 `SCAN_DASHBOARD_HOST=0.0.0.0`。
- 页面相关回归保持 21 项，删除人工控制入口断言并新增当前阶段、七阶段
  Workflow、VLM 输入/输出分区、只读三路观测和无手工导航入口断言；原有事件
  协议、地图坐标、BEV 航点状态、控制白名单与写接口安全边界继续覆盖。
- 验证：`plan_manage` 全量回归 `284 passed`；新增/修改 Python 的
  `py_compile`、`pyflakes`，Shell `bash -n`，前端 `node --check` 和
  `git diff --check` 全部通过。独立 Firefox 无头浏览器实测页面连接、三路
  图像、只读地图叠层和 1600×1000 单屏无滚动布局；阶段主标题为 27px，
  Workflow 当前步骤 14px 并明确高亮，VLM 输入与输出同时可见。另在浏览器
  内存中注入“VLM 决策”模拟事件，确认输入来源、模型输出和解析字段联动；
  未向机器人发送控制。热重启 dashboard 后五个图像源全部实时，浏览器控制台
  无错误；没有重启 Go2 桥、双雷达、定位、SCAN、相机、VLM 或 RViz。现场
  频率复测中，前置叠加图由约 `1.65 Hz` 提升到 `5 Hz`，全景叠加图由约
  `0.9 Hz` 提升到 `4–5 Hz`；浏览器连续采样没有出现空白帧。

## 2026-12-28 修复运行期重定位的停稳与候选一致性门限

- 现场卡在桌脚时，底盘速度为 `0.003 m/s`，FAST-LIO 仍估计
  `0.36 m/s`；旧停稳逻辑只要拿到新鲜底盘速度，就完全跳过原始位姿窗口，
  随后错误接受全局关键帧 `2047`，造成 `2.849 m / 15.44 deg` 跳变。现在
  重定位要求 FAST-LIO 原始位姿在完整窗口内静止，同时由新鲜底盘速度二次
  确认；只有底盘数据确实过期时才回退到原始位姿判断。
- 重定位一致确认由“连续两次结果相近”收紧为：至少两次、观测时间跨度
  不少于 `1.5 s`、全局候选索引差不超过 `2`，且位姿差继续满足
  `0.20 m / 3 deg`。记录相同错误候选的瞬时重复不再能够确认重定位。
- bridge 新增约 10 Hz 的 `/LIO/bridge/drift_disagreement_m` 证据流，即使
  漂移锁存后暂停里程计和点云输出仍持续发布。运行期重定位新增
  `1.20 m / 10 deg` 最大修正门限；由 bridge 漂移触发时，平移修正还必须
  满足 `1.5 * disagreement + 0.35 m` 且证据新鲜。现场
  `0.723 m -> 2.849 m` 的错误修正会在申请 FAST-LIO reset 前被拒绝。
- 启动时的持久化地图重定位继续豁免运行期修正上限，避免破坏首次加载旧地图
  的合法大范围对齐。
- 真机启动复核补充修正：静止 FAST-LIO 的相邻差路径累计可达
  `0.1308 m`，但首尾净位移只有 `0.0079 m`；原始位姿门限改为窗口内最大
  相对首样本偏移，不再把零均值抖动累加成运动。`5 Hz` 注册扫描在
  `0.8 s` 边界内可能只有 4 帧、跨度为 `0.6 s`，因此最低时间覆盖取
  `70%`；底盘 100 Hz 检查保持严格。长 ICP 对齐结束时检查当前输入、
  对齐首尾位姿和新鲜底盘速度，不再误用对齐前旧帧接收时间。重定位重试
  改为独立周期线程路径，避免同步通知打断调度。
- 远端以原持久化地图校验和不变的方式完成部署和重启，启动重定位连续确认
  `14` 次并接受相邻候选 `1627`（`0.254 m / 12.74 deg`，fitness
  `0.0336`，inlier `1.000`），FAST-LIO reset epoch `1` 后 PGO
  `healthy=true`。工作站 RViz、VLM、BEV、前置相机、全景和路径点记录器
  均正常运行。
- 离线构建通过；`lio_bridge` 2 项和 `lio_sc_pgo` 6 项回归全部通过，新增
  用例覆盖假停稳、新鲜底盘否决、零均值抖动、5 Hz 稀疏窗口、时间/候选
  一致性以及现场漂移量回归。

## 2026-12-28 删除安全观察点旧格式化与失效候选实现

- 锁定目标日志不再请求历史 `bev_pixel_normalized` 字段，只输出当前结果中
  实际存在的 `target_source`、`target_xyz`、全景像素或前置相机像素；BEV
  结果中的同名状态字段仅为现有几何点显示逻辑保留，不进入安全观察点的
  VLM 后处理路径。
- 删除 VLM 节点中五个只写不读的全景叠加修订缓存字段，删除不存在的
  `backup_03` 旧命令兼容分支，并移除全景候选绘制接口中已无调用意义的
  `label_prefix` 参数。
- 删除没有生产调用方的旧候选链路：`build_local_bev_candidates`、
  `aggregate_candidates_by_branch`、`FusedBranchStabilizer`、
  `FusedCandidateStabilizer` 和 `build_panorama_candidates`，以及只服务
  于这些实现的角度区间、旧 K-means 辅助和旧颜色常量。当前流程继续使用
  Astra 候选栅格、`AstraCandidateStabilizer`、融合局部 BEV、全景道路
  投影和共享标定投影，不改变任何运行路径。
- 同步删除仅测试被删除旧实现的 27 项专属回归。受影响模块回归
  `199 passed`，完整 `plan_manage` 回归 `263 passed`；`py_compile`、
  `pyflakes`、全部脚本 AST 解析和 `git diff --check` 通过。

## 2026-12-28 修复 A4000 全景输入丢包花屏并保持里程计实时

- 现场抓帧确认全景右半持续拖影，而 A4000 原始单镜头画面正常；A4000
  GPU 0 仅占用约 `9%`。端口 `9998` 的 UDP 队列约 `380～510 KB`，
  8 秒内成功收包约 `1445` 个、`RcvbufErrors` 增加约 `2594` 次，
  说明 Linux 默认约 425 KB 接收缓冲在突发时大量丢 H.264 分片。
  拼接日志的 `media_backlog_ms` 从正常数百毫秒升至 `1～4.7 秒`，并反复
  记录 `sync stitch too slow`。
- `tools/panorama_udp_buffer_shim.c` 从固定 4 MB 改为可由
  `PANORAMA_UDP_RCVBUF_BYTES` 配置的有界缓冲，允许 `512 KB～4 MB`，
  默认请求 `512 KB`（Linux 内核实际约 `1 MB`）。这样既不恢复旧的 4 MB
  请求/8 MB 内核缓冲及数秒延迟，也不再使用会大量丢包的默认小缓冲。
- A4000 `run-gpu0.sh` 现在默认启用
  `PANORAMA_UDP_BUFFER_SHIM=1` 并传递
  `PANORAMA_UDP_RCVBUF_BYTES=524288`，仍保持 `7 Hz`、JPEG 90 输出；
  部署补丁同步更新于
  `tools/patches/a4000_panorama_udp_buffer_opt_in.patch`。修改前的库、脚本和
  拼接启动代码备份在
  `/data/AnyaCoder/MediaSDK-3.2.0-amd64/backups/panorama-udp-buffer-20261228-1056`。
- 联合稳定测试连续 45 秒：A4000 `RcvbufErrors` 零增长，`Recv-Q` 从启动
  阶段约 447 KB 回落到 `0`，`media_backlog_ms` 稳定在约
  `0.5～0.6 秒`，抓取的三帧全景均无拖影或错位。与此同时，Go2 热点 UDP
  `9002` 里程计 45 秒收到 `226` 帧，保持 `4.99 Hz`，平均帧龄
  `119.1 ms`、最大 `243.5 ms`、最大消息间隔约 `346 ms`，没有重新触发
  里程计超时。
- 全景输入使用 Go2 校园网接口 `wlan1 -> 10.126.56.7:9998`，运动姿态继续
  使用热点接口 `wlan0 -> UDP 9002`；两层 socket、内核缓冲和网络接口均
  独立。此次只重建 A4000 全景拼接容器，没有重启定位、SCAN、VLM 或热点桥，
  也没有发送运动命令。

## 2026-12-28 修复远距离热点退化导致的里程计超时

- 现场复现确认：工作站刚连接 Go2 热点时状态正常，移动到约 `3～4 m` 后，
  热点 RTT 上升到 `1～2.7 s`并出现丢包；桥接上行从约 `52 帧/s`降到
  `2.4～9.6 帧/s`，Go2 的 TCP `9000/9001` 发送队列积压约
  `330～455 KB` 和 `148 KB`。旧设计把持续刷新的里程计、TF 放在可靠
  TCP 上，队列中的历史帧会经历多次重传，超过 RViz 的 2 秒健康阈值。
- Wi-Fi 桥协议升级为 v4。`/LIO/odom_vehicle` 和 `/tf` 现在通过独立 UDP
  `9002` 传输，只保留最新帧；丢包时直接跳过当前帧并由下一条刷新，不再
  等待 TCP 重传。静态 TF、重置 epoch、地图修正、电量、导航状态和路径等
  稀疏或必须可靠的数据继续走 TCP `9000/9001`。
- 点云 UDP `9001` 与实时姿态 UDP `9002` 使用分离的服务端 socket 和队列。
  UDP/TCP 内核发送缓冲改为有界值，TCP 同时设置 `TCP_NOTSENT_LOWAT`，
  防止热点变差后积累数秒旧数据；点云队列拥塞只会丢当前点云帧，不会堵住
  里程计和 TF。
- 启动脚本会比较 Go2 部署前后的桥脚本哈希；检测到桥代码升级时自动重启
  `go2-wifi-bridge.service`，避免机械狗继续运行旧协议。工作站启动检查
  新增 `/LIO/odom_vehicle` 就绪门槛。
- 现场热更新只重启共享桥及工作站桥客户端，没有重启定位、SCAN、VLM，
  也没有发送运动命令。连续测量 60 条里程计：`4.98 Hz`，平均帧龄
  `5.6 ms`、最大 `150 ms`，最大消息间隔 `377 ms`；热点 ping 恢复为
  `0%` 丢包，Go2 TCP 队列降至 `0～1.8 KB`，本地 TF 与点云持续恢复发布。
- 桥接模块回归 `7 passed`；完整 `plan_manage` 回归 `290 passed`，
  Python 编译、`pyflakes`、脚本语法和 `git diff --check` 均通过。协议 v4
  要求 Go2 与工作站一起更新，启动脚本会完成两端同步。

## 2026-12-28 修复安全观察点锁定日志异常并区分失败阶段

- 自主查找“饮水机”时，高分辨率全景复核已经成功识别目标并生成安全观察点，
  但 `query_worker` 记录锁定目标时直接读取可选的
  `bev_pixel_normalized`，对只包含 `target_source`、`target_xyz` 的
  安全观察点触发 `KeyError`。外层随后把该本地异常误报为 VLM 查询失败并
  停止自动执行。
- 锁定日志现优先显示 `target_source` 与 `target_xyz`，再按需显示全景像素、
  前置像素或归一化 BEV 坐标；所有字段都按可选值安全读取，不再假定安全
  观察点包含某一种地图投影字段。
- `query_worker` 现在以 `self.query()` 返回为分界，在状态与日志中分别报告
  `vlm_request_error` 和 `postprocessing_error`。模型请求失败仍提示
  “VLM 查询异常”，收到模型结果后的本地处理失败则明确提示
  “本地后处理异常”，避免误判 VLM 服务状态。
- 新增安全观察点锁定、字段优先级以及模型请求/本地后处理失败分类回归；
  改动不改变候选目标的安全校验、RViz 审批或 SCAN 最终规划边界。

## 2026-12-27 修复 A4000 全景输入 UDP 队列累积

- 现场确认 Go2 发送端已经通过校园网直连 A4000，工作站中继也直连
  `10.126.56.7:9997`，当前多秒延迟不是 SSH 隧道或工作站转发造成的。
  A4000 拼接服务健康、GPU/CPU 没有饱和，但输入端口 `9998` 的 UDP
  `Recv-Q` 长期停在约 `6～8 MB`；输出端口 `9997` 队列为 0。
- 根因是 A4000 的 `post_process_http_with_stream.py` 无条件
  `LD_PRELOAD` `libpanorama_udp_buffer.so`，该库把 UDP
  `SO_RCVBUF` 强制提升到至少 4 MB（内核实际约 8 MB）。拼接进程消费速度
  低于发送端时，旧包长期留在接收队列中，导致数秒前的帧继续进入拼接。
- 已将 A4000 预加载改为显式可选：
  `PANORAMA_UDP_BUFFER_SHIM` 默认 `0`，只有设为 `1/true/yes/on` 才加载
  缓冲库；`run-gpu0.sh` 同步传递该环境变量，保留原库文件和一次性完整备份
  用于排障回滚。服务端改动补丁保存在
  `tools/patches/a4000_panorama_udp_buffer_opt_in.patch`。
- 回归现场将库恢复原名但默认不预加载，并单独重启
  `insta360-mediasdk-gpu0`。复核 `/proc/9/maps` 不再映射该缓冲库，
  `9998` 的 `Recv-Q` 从约 `6～8 MB` 降到通常为 `0`（偶发约
  `13 KB` 突发），队列没有再次增长或积压；`/health` 保持
  `status=ok, streaming=true`，拼接日志的 `media_backlog_ms` 稳定在约
  0.4～0.6 秒，没有新的大面积丢包或花屏。
- 工作站实测 A4000 最新帧到端约 `95～110 ms`，源帧龄约 `0.10 s`，
  当前帧持续更新。时间戳中约 1 秒的 `host-go2` 差值来自 Go2 相机采集/
  编码与 A4000 内部同步缓冲，不再随运行时间增长到数秒；原 6～8 MB
  内核输入队列已经消失。
- 服务端备份位于
  `/data/AnyaCoder/MediaSDK-3.2.0-amd64/backups/panorama-udp-buffer-20261227-1045`。
  本次仅调整全景服务端缓冲策略并恢复 Go2 发送容器；未重启导航、雷达、
  定位或运动节点，未发送任何运动命令。

## 2026-12-27 精简已失效入口、重复构建目标和历史文档

- Visual Jev 已从 RViz 删除，但启动流程仍残留 131 行 A4000 部署脚本、
  环境变量校验、帮助文本、启动分支、停止分支和 RViz 重启导出。现已全部
  删除，正常启动不再携带这套不可达服务配置。
- 删除旧 C++ `yolo_overlay_node`。前置相机物体框已由 VLM 节点发布到
  `/go2/front_camera/vlm_point_overlay`，Go2 YOLO 检测及 JSON 服务继续保留；
  `start_yolo_overlay.sh` 现在只管理检测服务，不再启动本地组合画面节点。
  同步移除 `scan_planner` 已不再使用的 curl/OpenCV 构建依赖、目标及
  `package.xml` 依赖。
- 删除全景候选模块中无调用的 `_draw_wrapped_label`、地图类中无调用的
  `tile_size_m` 属性，并修正两个无意义日志回调参数名。保留仍被 VLM 包装层
  调用的 `label_prefix` 兼容参数，没有破坏现有候选绘制接口。
- 删除已经过期的根目录历史手册 `必看.md`、`启动命令.md`、
  `FOXY_MIGRATION.md`、`性能排查_Python点云订阅.md` 和
  `2026-10-Go2开发提交总结.md`。当前入口统一收敛为 `README.md`、
  `docs/ARCHITECTURE.md`、`docs/DEVELOPMENT.md`、`tools/README.md` 与本文；
  `run_project.sh --help` 和启动脚本帮助提供现场参数。
- 验证：`scan_planner` Release 重新构建成功；`plan_manage` Python 回归
  `285 passed`；`scan_planner` launch 测试 `2/2` 通过；全部 Python
  `py_compile`/`pyflakes`、全部 shell `bash -n` 与 `git diff --check` 通过。
  本轮没有重启机器人服务或工作站项目，也没有发送运动命令。

## 2026-12-26 删除 RViz 独立寻找物体功能

- 从 `VlmApprovalPanel` 删除“寻找物体”分组、输入框、“开始寻找”按钮、
  结果标签、`findObject()` 槽函数、信号连接、成员指针及启停控制逻辑。
- 从 `vlm_pixel_shadow.py` 删除 `find_object` 命令入口、独立物体搜索任务
  线程、第二阶段探索选点和人工审批流程、到达后自动复查定时器以及专用地图
  Marker。自主导航、目标框选、高分辨率目标确认、安全观察点和空间记忆保持
  不变。
- 全景目标存在性判断和响应解析仍由自主导航使用，相关共享函数改为
  `panorama_target_prompt()` 与 `parse_panorama_target_response()`，避免
  继续携带已删除的独立搜索功能语义。
- `scan_planner` Release 构建成功，`plan_manage` 全量 `275 passed`；VLM
  节点与 RViz 已重启，RViz 仅保留自主导航和 BEV 点选等现有功能。

## 2026-12-26 停稳候选预热与高分辨率目标复核

- 自主导航此前只等待停稳后的全景新帧，然后立即发起 VLM 请求；道路分割和
  融合候选仍可能处于预热阶段，导致同一静止位置首次得到 `P=0`，数秒后
  才出现 `P>0`。现在程序额外记录当前停稳窗口内连续完成的融合帧，只有达到
  `fused_stability_confirm_frames`（默认 4 帧）才允许发起自主查询。运动、
  停稳时刻变化或融合源中断都会清空预热计数；等待过程不终止任务，并持续
  上报 `候选点完成稳定预热（n/N）`。
- 单目标查找指令（如“找到饮水机”“靠近有编号的椅子”）现在无论主 VLM
  是否返回 `detected_target`，都必须再执行一次只含当前全景的独立目标
  复核。主决策的三图上下文容易把门、柜体或冰箱等矩形误认为目标，因此其
  目标框不再直接用于画框或完成判定。复核使用源图
  可用分辨率，最大 `1920` 宽、JPEG 质量 `92`，不会通过放大制造虚假细节。
  模型必须返回与用户指定对象一致的标签、归一化边界框和距离估计。
- 增加常见日常物体的类别判别规则：饮水机必须具有出水口/托盘/按键或
  顶部桶装水瓶等定义性结构，不能把木门、柜子、冰箱、显示器或垃圾桶当成
  饮水机；同时对椅子、桌子、柜子、门、垃圾桶、显示器、洗手池、瓶子、
  杯子、纸箱和植物给出结构与易混淆类别约束，并要求模型扫描整张全景后
  比较所有相似候选。现场全景实测中，旧主决策框落在中间木门
  `[0.52, 0.35, 0.55, 0.55]`，新高分辨率复核正确返回右侧饮水机
  `[0.617, 0.365, 0.654, 0.682]`，估距 `3.5 m`。安全观察完成阈值同步
  调整为默认 `4.0 m`，因此该场景会保留正确目标框并直接完成任务，不再因
  阈值过小发布新的移动目标后清除框。
- 目标类别会与当前指令核对：看到无关的近距离物体不会误结束查找任务。
  高分辨率复核确认为请求目标且距离不超过默认 `4.0 m` 时，程序直接返回
  `mission_complete=true` 结束自主导航；较远目标继续用于安全观察点映射，
  不让机械狗走到物体本体。新增阈值可通过
  `SCAN_PANORAMA_TARGET_CONFIRM_WIDTH`、
  `SCAN_PANORAMA_TARGET_CONFIRM_JPEG_QUALITY` 调整，
  `SCAN_PANORAMA_TARGET_CONFIRM=0` 可关闭复核。
- 任务完成后的目标框会持续保留在停稳全景上。此前里程计短暂状态变化会在
  完成结果产生约 `0.1` 秒后执行“运动中清除旧框”，导致框立即消失；现在
  `mission_completed=true` 时不会因这类状态变化清除完成目标。下一次自主
  任务启动或真正发布新的运动目标时再清除旧框，任务执行中误检框仍按原逻辑
  在明确移动前移除。
- 定向全景/Agent 回归 `135 passed`，完整 `plan_manage` 回归
  `284 passed`；Python 编译、Shell 语法检查和 `git diff --check` 均通过。

## 2026-12-25 全景目标进入安全观察范围后自动完成任务

- 自主导航此前完全依赖 VLM 主动返回 `mission_complete=true`；即使全景已经
  识别出饮水机并处于安全距离，只要模型继续返回道路点，`auto_tick` 在停稳
  后仍会进入下一轮选点。现已在程序侧增加确定性的全景目标完成判定。
- 单目标自主导航现在保留 VLM 的 `detected_target` 语义标签、置信度、框和
  距离；距离优先取当前雷达在全景框内的投影测量，其次采用 VLM 距离估计或
  相机标定地面投影。目标置信度达到阈值且距离不超过
  `panorama_target_near_distance_m`（默认 `3.0 m`）时，程序直接生成
  `mission_complete=true`、`current_safe_observation=true`，覆盖模型继续
  选出的道路点并结束自主导航，不再发送 SCAN 目标。
- 目标较远时仍映射为几何地图上的安全观察点并前往；机械狗到达附近并停稳
  后，下一轮全景重新确认目标，再自动完成。明确拆分出的子任务继续由停稳后
  的独立子任务验证流程判断，不绕过原有完成条件。
- 提示词要求 VLM 在全景目标上提供 `estimated_distance_m`，并明确近目标
  应返回完成状态。新增回归覆盖高置信度近目标自动完成、远目标不提前完成、
  低置信度或无距离不误判，以及 `query_worker` 收到完成结果后确实退出自动
  导航循环。定向全景/Agent 回归 `128 passed`，完整 `plan_manage` 回归
  `277 passed`，Python 编译与 `git diff --check` 通过。

## 2026-12-25 固定自主导航为几何地图选点

- 删除 RViz 自主导航面板中的“选点方式：几何地图点”按钮、槽函数、成员状态、
  信号连接和状态同步；正常运行界面不再显示或发送
  `action_selection_strategy` 切换命令。
- VLM 节点同步删除 `action_selection_strategy` 状态、命令入口、候选模式
  提示词、模式分支和状态返回字段。自主导航现在固定使用几何地图选点：
  常规决策只接受全景绿色道路映射的 `panorama_road` 或几何全局 BEV 上的
  `geometric` 自由点，`P#` 只用于跨图核对。
- 保留连续两次几何选点无效后的安全回退：只对当前一轮开放经过道路、连通性、
  障碍净空和范围校验的 `P#`，下一轮自动恢复固定几何地图选点，不重新引入
  用户可切换模式。
- 定向全景/Agent 回归 `126 passed`，`scan_planner` 重新编译成功；加载
  `install/setup.bash` 后完整 `plan_manage` 回归 `275 passed`。Python
  `py_compile` 与 `git diff --check` 通过。

## 2026-12-25 恢复 A4000 GPU 0 全景拼接链路

- 全景卡住的直接原因有两处。A4000 的 GPU 2 已被其他计算任务占用约
  `15.3/16 GB`，原 `insta360-mediasdk-gpu2` 拼接容器仍映射到该卡；
  Go2 的 `insta360-camera-net` 同时持续报 `device_lost`，采集计数冻结在
  `59872`，A4000 输入端口 `9998` 没有新数据，健康状态停在
  `waiting/streaming=false`。
- 已将原 GPU 2 容器停止并保留为
  `insta360-mediasdk-gpu2-backup-20261225-195807`（`restart=no`），使用
  A4000 原有 `run-gpu0.sh` 在空闲 GPU 0 重建拼接服务，保持 `7 Hz`、
  JPEG Q90、1920×960 和 `9997/9998/9999` 端口不变。GPU 0 上
  `realtime_live` 与 `ffmpeg` 稳定运行，其他 GPU 2 任务未受影响。
- 重启 Go2 发送容器后重新识别 USB Insta360 X3，视频包和陀螺数据恢复；
  反向 SSH、UDP 中继与 A4000 输入队列随即恢复消费。
- 连续复核 30 秒：A4000 健康接口保持 `status=ok`、`streaming=true`、
  `panorama_output_fps=7`；工作站全景发布计数从 `11717` 增至 `12241`
  （新增 181 帧，约 `6.0 Hz`），源帧龄稳定在 `0.08～0.09 s`，RViz 订阅的
  全景叠加话题持续输出当前时间戳新帧。本轮未重启导航与运动节点，也未
  发送任何运动命令。

## 2026-12-25 局部走廊地图增量扩展为全局 BEV

- 上一版走廊聚焦只解决了当前 VLM 显示干净的问题，但全局输出仍只覆盖当前
  窗口，不符合“把局部地图逐步更新到全局地图”的要求。现在地图链路改为：
  双雷达扫描 -> Cartographer 局部滚动子图 -> 当前主走廊过滤 ->
  世界坐标增量写入 `IncrementalGlobalBEV` -> Geometric Global BEV。
- 新增 `cartographer_bev_map.py:IncrementalGlobalBEV`。它以 `0.1 m` 对数
  概率格维护全局证据，按 `5 m × 5 m` 稀疏 tile 动态分配；收到新的局部
  道路/障碍证据时只创建所需 tile，不设定固定世界原点，也不会因机器人离开
  当前局部区域而删除已经积累的通道。会话内历史持续保留。
- 每次 `0.5 s` 全局渲染更新，当前局部图先完成去毛刺和主走廊过滤，再把
  可通行格作为自由证据、贴边障碍格作为占据证据增量写入全局 tile。重复确认
  可提高置信度；真实的新道路之后可以逐步覆盖旧占据格。
- Geometric Global BEV 现在从增量全局栅格读取，不再只显示当前走廊窗口。
  显示边界由全局 tile 的全部有效证据和机器人当前位置决定，最小 `12 m`，
  随累计范围按 `5 m` 扩展，最大显示范围仍由 `global_map_size_m` 限制。
  元数据新增 `incremental_global`，报告节点修订号、提交次数、tile 数、
  全局有效边界和最近一次写入统计。
- 走廊过滤继续作为**局部更新过滤**：每次局部贡献不包含左右侧门、玻璃穿透
  射线和远端房间，因此全局地图随探索扩展时不会把每处横向杂波都永久写入。
  已积累的旧通道、旧障碍和当前机器人位姿都使用同一世界坐标。
- 新增回归覆盖稀疏 tile 动态扩展、先前局部区域持续保留以及局部栅格到全局
  坐标写入；定向几何/Cartographer 回归 `21 passed`。实机新节点稳定后，
  最小 `12 m` 显示区因累计走廊证据自动扩展到 `15 m`，全局存储使用
  `4` 个 `5 m` tile，修订/提交持续增长，地图仍保持单一清晰主走廊。

## 2026-12-25 Geometric Global BEV 走廊聚焦过滤

- 现场几何图虽然方向已经正确，但仍把侧门、玻璃穿透射线和远处房间全部
  展开，显示成机器人左右延伸的多岔路与大量障碍块。根因是地图窗口使用全部
  活动子图边界，并对所有已观测道路/障碍只做连通域过滤。
- `bev_map_node.py` 新增走廊聚焦显示过滤。内部 Cartographer 世界子图和历史
  仍完整保留；新窗口始终以机器人为中心、范围收紧到 `12 m`。过滤先从
  机器人附近主道路连通域估计主走廊方向，再沿该方向构造 `±0.95 m` 的
  通道带，去掉与当前通道垂直的侧向分支。
- 主道路再使用沿走廊方向的细长形态学开运算，只保留纵向连续的路面；真实
  急转弯使保留率过低时自动退回通道带内道路，避免把有效通道清空。障碍只在
  主走廊外侧 `0.30 m` 邻域内保留，远处房间障碍和与主通道无关的障碍簇全部
  不再进入 VLM 几何图。
- 新增参数：`--global-focus-range-m=12.0`、
  `--global-corridor-half-width-m=0.95`、
  `--global-corridor-obstacle-margin-m=0.30`、
  `--global-corridor-directional-length-m=1.20`。元数据明确报告走廊方向、
  范围、边界、内部历史保留状态，并说明该过滤不改写 SCAN 安全层。
- VLM 标签和自主导航提示同步说明：当前图是主走廊聚焦视图，左右侧门、
  玻璃穿透和远处房间显示为未知；未知区域不代表障碍，程序内部仍有完整
  世界历史。
- 新增回归覆盖：垂直支路被裁掉、远处无关障碍被删除、贴近走廊的真实障碍
  保留、主走廊轴向由最长连通道路 PCA 估计，且机器人朝向横跨走廊时不会
  把真实主通道裁掉。定向回归 `20 passed`。
- 现场稳定后 `12 m` 走廊窗口约 `19,195` 个道路像素，形成一个连通的
  主走廊；通道外横向延伸为 `0`，障碍仅在主走廊两侧保留约
  `6,448` 个贴近边界的像素。已只热重启工作站 `bev_map_node` 和 VLM
  节点，未发送运动命令。

## 2026-12-25 对齐几何全局 BEV 与双雷达地图的世界 Y 轴

- 现场对比 Geometric Global BEV、`/grid_map/occupancy` 和 RViz
  `/LIO/clouds_lidar` 后确认，机器人箭头使用的 `robot_x/robot_y/robot_yaw`
  与 `/LIO/odom_vehicle` 一致；错位来自几何栅格采样把世界 Y 轴反向：
  数组第一行实际采样到低 Y，而机器人箭头和 RViz 世界坐标都把高 Y 画在
  上方，导致道路/障碍相对机器人整体上下镜像。
- `bev_map_node.py` 的全局栅格行坐标改为从 `center_y + view_range / 2`
  向 `center_y - view_range / 2` 递减；现在图像中 X 从左到右增大、Y 从下到
  上增大，与 `world_to_hsgm_pixel()`、HSGM/几何重绘、RViz 固定
  `world` 坐标系和机器人箭头使用同一坐标约定。
- 新增回归将障碍放在机器人正北 `+Y`，断言它必须绘制在机器人箭头像素的
  上方，防止再次翻转。定向几何/Cartographer 回归 `17 passed`。
- 实机校验将当前 `/grid_map/occupancy` 实时障碍点投到几何安全图：方向
  正确时有 `513` 个像素重合，上下翻转后仅 `129` 个；VLM 发布的
  `/bev_map/hsgm_geometry_meta` 与原始 `/bev_map/global_meta` 的机器人
  位姿逐项一致。叠加核对图保存在 `debug/alignment_overlay_after.png`。
- 已只热重启工作站 `bev_map_node`；VLM、RViz、Go2、双雷达、定位与 SCAN
  保持运行，未发送运动命令。

## 2026-12-25 双雷达几何全局 BEV 重构与主体结构清理

- 现场确认旧几何全局图仍订阅 `/grid_map/occupancy`，因此继承了规划占据
  栅格的膨胀边缘、残留障碍和稀疏孤立点，并没有直接使用 Mid-360 与 L1 的
  融合测量。`bev_map_node.py` 现在默认订阅 `/LIO/clouds_lidar`，不从规划
  占据层构造几何地图。
- `body` 双雷达点云通过 `base <- body` TF 变换到水平机器人坐标系，并在
  短时里程计历史中按云帧时间戳插值位姿；超过 `0.50 s` 对不齐时跳过该帧，
  避免移动时用过新位姿造成障碍拖影。点云支持 `body`、`base` 和显式世界
  坐标系，默认实机链路为融合后的 `body`。
- 几何全局图改由 `CartographerBEVMapper` 维护世界坐标对数概率滚动子图：
  连续障碍命中累积占据置信度，地面回波与 720 束自由射线累积自由证据；
  同一扫描中命中格优先于相邻射线误投的 miss，真实障碍需两次独立命中才
  显示，历史障碍需连续确认自由后才会清除。已完成子图继续保留并参与全局
  合成，本启动内的历史道路和障碍不会因离开当前局部子图而消失。
- 显示给 VLM 前，在 `0.1 m` 米制栅格清理孤立障碍点、短毛刺、过小且互不
  连接的障碍碎片，以及道路轮廓毛刺；最终 `640×640` 图再按米制面积去除
  缩放产生的细小碎段。障碍优先于道路，保留连续墙体、成片家具障碍和主要
  连通道路。清理只作用于几何可视/全局几何层，不改写 SCAN 碰撞栅格、
  安全膨胀或最终运动检查。
- VLM 图标签和自主导航提示词同步说明：几何全局 BEV 主要由时间对齐的
  Mid-360 + L1 双雷达构建，孤立毛刺和零碎噪点已清理，浅灰为确认可通行、
  黑色为确认障碍、白斜纹为未知；模型应以连续道路带、成片障碍和连接拓扑
  理解主体结构。
- 新增/调整参数：`--global-local-map-size-m=24`、
  `--global-lidar-min-range-m=0.25`、`--global-lidar-max-range-m=12`、
  `--global-lidar-max-height-m=1.6`、`--global-ray-angle-bins=720`、
  `--global-update-interval-s=0.25`、`--global-pose-max-skew-s=0.50`。
  在线元数据明确报告双雷达来源、清理策略、修订号和最近一次扫描解析结果。
- 离线回归 `271 passed`；定向几何/Cartographer 回归 `16 passed`；
  Python `py_compile`、Shell 语法和 `git diff --check` 通过。新增用例覆盖
  单帧障碍不误报、连续命中保留、真实自由射线清除陈旧后方障碍、已完成
  子图合成、主体结构清理、`body -> base` 转换和点云时刻位姿插值。
- 实机静止对比：旧 `/grid_map/occupancy` 链路的安全图约 `4,238` 障碍像素
  并分成 `70` 个碎片；新双雷达链路稳定后约 `12,568` 道路像素、
  `7,671` 成片障碍像素，道路压缩为 `2` 个主要连通区、障碍压缩为 `14`
  个连通块，每帧约 `642` 条自由射线。机器人正后方 `0.4 m` 宽的 `3 m`
  通道区域实测障碍像素为 `0`，主体道路连续且后方不再出现环形红点。
  前后快照保存在 `debug/geometric_global_bev_before.png`、
  `debug/geometric_global_bev_after.png` 及其 safety companions。
- 已仅热重启工作站 `bev_map_node` 和 VLM 节点以加载新地图与提示词；
  Go2、Mid-360、L1、定位、SCAN、速度桥、共享 Wi-Fi 桥、全景中继和 RViz
  均保持运行，未发送任何运动命令。

## 2026-12-25 放宽历史全局 A* 对当前安全候选的重复否决

- 现场“找到饮水机”任务失效时，VLM 首先选择了当前全景绿色道路点，程序
  兜底又依次检查了 `P1`～`P5`。这 5 个候选都来自当前帧全景、双雷达和
  融合局部 BEV，已经通过道路、机器人连通性、0.18 m 净空和全局已知
  障碍检查；拒绝它们的唯一条件是累计 Geometric Global BEV 的历史 A*
  未找到路径，其中 `P3` 报“目标附近没有可通行区域”，其余 4 个报
  “BEV A* 未找到可行路径”。
- 对运行中的 `/bev_map/global_safety_image` 和 `/bev_map/global_meta`
  检查后确认全局图累计的已确认可通行区域只有 `7,692` 像素，A* 膨胀后
  机器人当前连通分量只有 `3,447` 像素；机器人自身确实位于可通行且已
  连通的位置。因此失败根因是累计历史图尚未包含当前局部已确认道路，
  不是候选点落在障碍上。
- `plan_agent_candidate_global_route()` 现在继续优先尝试原 BEV A* 并
  保留其航点；仅当累计历史图无法连接一个已经通过当前场景安全校验的
  候选或全景道路映射点时，记录 `scan_local_planner_fallback` 和失败
  原因，并以最终世界目标交给 SCAN-Planner 做实际碰撞检查和轨迹规划。
  不再重复执行两次 A*，也不会因历史地图暂时缺口否决当前可走候选。
- 道路内部、机器人当前连通分量、障碍/语义净空、距离和全局已知障碍
  仍是硬检查；物理碰撞和可执行路径仍由 SCAN-Planner 最终负责。提示词
  同步说明全局 A* 是路线优先建议，历史图不完整时不会否决当前安全点。
- 若某一轮确实仍没有可执行点，自动导航不再立即把任务标成失效；状态机
  保持任务有效并约 2 秒后重试新观测。只有用户点击“结束当前任务”才
  结束这种重试状态。
- 回归 `plan_manage` 全量 `269 passed`，新增用例覆盖历史图断连时保留
  已校验候选、严格模式仍可拒绝，以及无执行点时保持任务有效；Python
  `py_compile`、Shell 语法和 `git diff --check` 通过。已仅热重启 VLM
  节点加载修改，Go2 桥、雷达、定位、SCAN、RViz 和全景中继未重启。

## 2026-12-25 全景延迟四项优化

- 全景 UDP 客户端把 socket 接收请求从 `4 MB` 提高到 `8 MB`，并新增
  `tools/99-panorama-udp.conf` 的默认缓冲配置
  （`rmem_max=16 MB`、`rmem_default=2 MB`、
  `netdev_max_backlog=16384`）。启动脚本会检查三项内核值；有 root 或免密
  sudo 时自动安装并应用，否则明确打印需要管理员执行的一次性命令。
- 默认关闭无人订阅的 `/go2/panorama/image_raw` 解码器；启动全景时若发现
  遗留的 `image_transport republish` 进程会主动清理。需要原始图像时仍可
  用 `SCAN_PANORAMA_RAW_DECODER_ENABLE=1` 显式开启。正常启动就绪检查改为
  等待 `/go2/panorama/image_raw/compressed`。
- 删除重复的全景后台工作线程：轻量叠加线程只解码当前帧并绘制缓存候选、
  道路掩膜和目标框，新全景帧会立即唤醒它；K-means、融合局部 BEV 和
  Semantic-Geometric Global BEV 重绘移到独立 `panorama-fusion` 线程，默认
  每 `0.5 s` 刷新。显示线程不再被重型融合阻塞。
- 全景叠加发布增加按源时间戳的视觉修订跟踪：同一时间戳最多发布两次，
  第一条是当前帧基础渲染，第二条仅在道路掩膜、候选集合、选中目标或目标框
  确实变化时发布；完全相同的重复图像被丢弃。
- A4000 拼接容器保持原镜像、挂载、GPU 设备、host 网络和启动参数不变，仅将
  `PANORAMA_JPEG_QUALITY` 从 `95` 调整为 `90`。原容器未删除，保留为
  `insta360-mediasdk-gpu0-q95-backup-20261225-133519`，新容器健康接口返回
  `streaming=true`。
- 现场验证：Q90 压缩帧中位 `274 KB`（原约 `415 KB`），raw 全景话题和
  解码进程均已消失；15 秒叠加采样中完全相同消息为 `0`，同一帧最多两条且
  第二条均为真实视觉变化；叠加帧龄中位约 `0.14 s`、P95 约 `0.33 s`。
  VLM、RViz、BEV、桥接和 Go2 雷达/定位/SCAN 进程保持运行。
- 已通过桌面管理员认证把同一配置持久化到
  `/etc/sysctl.d/99-panorama-udp.conf`，运行值确认恢复为
  `rmem_max=16777216`、`rmem_default=2097152`、
  `netdev_max_backlog=16384`。仅重启工作站全景中继后，UDP socket 实际
  接收缓冲显示为 `rb=16777216`。
- 放大缓冲后的 20 秒现场复测收到 `121` 个唯一压缩帧，约 `6.04 Hz`，
  Q90 帧大小中位 `273.8 KB`，相邻帧间隔 P95 约 `0.18 s`；同步采样中
  叠加图 P95 帧龄约 `0.24 s`。配置前同一链路的唯一帧率约 `4.05 Hz`，
  叠加图 P95 帧龄约 `0.33 s`。
- 回归与静态检查：`plan_manage` 全量 `267 passed`；定向全景回归
  `145 passed`；Shell `bash -n`、Python `py_compile` 与
  `git diff --check` 通过。

## 2026-12-25 精简 RViz 任务结束入口与按钮布局

- 从 `VlmApprovalPanel` 删除“仅预览分解”和“停止自主导航”两个按钮、
  `decomposeInstruction()`/`stopInstructionNavigation()` 槽函数、信号连接、
  成员指针和所有启用/禁用逻辑。RViz 现在只保留“结束当前任务”作为任务
  结束入口；“开始自主导航”仍会自动判断是否需要分解并在完成后直接进入
  自主导航，不依赖预览按钮。
- 从 VLM 节点删除只供旧按钮使用的 `mission_decompose`、`mission_stop`
  命令分支，以及优雅停止专用的 `request_auto_stop()`、
  `auto_stop_requested` 状态和查询/子任务/自动状态机中的相关分支。
  `/planning/task_cancel` 与 `task_stop` 的即时取消路径继续负责清除 VLM
  决策、SCAN 目标、BEV 航点并让机械狗停车。
- RViz 面板重新划分为“自主导航”“寻找物体”“BEV 点选”三个分组；
  “开始自主导航”和“结束当前任务”并排放在自主导航区，减少顶部重复按钮，
  同时保留原来的选点方式、任务状态、子任务、推理和批准操作。
- 回归确认 `mission_decompose`、`mission_stop` 以及旧自动执行命令不会改变
  当前任务；`plan_manage` 全量回归 `263 passed`，`scan_planner` Release
  构建成功，`py_compile`、Shell 语法和 `git diff --check` 通过。
- 已热重启 VLM 节点与 RViz；现场界面确认两个旧按钮不存在，“结束当前任务”
  是唯一任务结束按钮，新分组布局完整显示且底部审批/转向按钮可达。

## 2026-12-25 停稳后全景门控与低延迟发送

- 根因是机械狗虽已停稳，VLM 仍可能在连续静止窗口刚结束时读取停稳前约
  `0.1～1 s` 到达的全景缓存；全景中继此前默认也允许缓存最多 `5 s` 的旧帧。
- 全景压缩回调现在同时记录源帧 `header.stamp` 和本机接收时刻。自主决策和
  子任务判定要求当前里程计已确认静止，且至少收到 `2` 个不同源时间戳，
  每个源帧都晚于本次停稳确认时刻 `0.25 s`；运动、里程计失效、停稳窗口
  重置、帧过旧或新帧不足时都不会启动 VLM 请求。
- `maybe_query()` 在门控通过后才创建查询线程。查询线程开始和最终编码前
  各复核一次停稳条件；编码前重新抓取当时最新的停稳后全景，P# 仍按静态
  机器人坐标系投影到这张新图，避免使用融合阶段留下的较早快照。若查询
  期间机械狗重新运动，任务保持可重试状态，不调用模型。
- 全景中继默认最大源帧龄从 `5.0 s` 收紧为 `1.0 s`，启动脚本显式传递
  `SCAN_PANORAMA_MAX_SOURCE_AGE=1.0`、收帧超时和重连间隔；VLM 最大全景
  帧龄默认从 `3.0 s` 收紧为 `2.0 s`。新增参数
  `SCAN_VLM_PANORAMA_POST_SETTLE_MARGIN_S=0.25` 和
  `SCAN_VLM_PANORAMA_POST_SETTLE_MIN_FRAMES=2`。
- `plan_manage` 全量回归 `263 passed`；定向全景/任务取消回归
  `122 passed`；`py_compile`、Shell 语法和 `git diff --check` 通过。
- 已仅热重启工作站全景中继、C++ 解码器和 VLM 节点，未重启 Go2 桥、雷达、
  定位或 SCAN 规划器。重启后约 `30.7 s` 收到 `183` 帧（约 `5.96 Hz`），
  日志源帧龄为 `0.10～0.11 s`；VLM 模型 `/health` 为 `ok`。

## 2026-12-25 删除手动“VLM 选点 / 重选”入口

- 从 RViz `VlmApprovalPanel` 删除“VLM 选点 / 重选”按钮、槽函数、信号连接、
  禁用状态和诊断结果显示；手动点选入口不再存在。
- 从 VLM 节点删除 `diagnostic_select`、`reselect` 命令分支，以及独立的诊断
  选点状态、后台线程、三图诊断提示词、状态发布和雷达标记包装函数。
- 自主导航 Agent 的自动决策、几何地图自由点、`H#/P#` 候选、物体搜索、
  批准执行及全景/几何目标显示保持不变。普通目标显示改为直接复用统一
  `hsgm_display_target`，不再经过手动诊断状态。
- 删除手动按钮专属回归，保留并调整统一目标显示回归。定向回归
  `116 passed`，全量回归 `256 passed`；`scan_planner` Release 重新构建成功，
  已热重启 RViz 和 VLM 节点。

## 2026-12-25 稳定全景与几何候选并强制绿路过滤

- 融合候选生成后增加当前全景绿色道路支持掩膜。候选必须同时通过融合安全栅格、
  全局障碍门和 SegFormer 绿色道路投影；离开道路的候选在进入稳定器前删除，
  全景 `P#` 与几何全局 BEV 共用过滤后的同一批候选，不出现一侧有、一侧没有。
- 稳定复核不再被单帧原始 LiDAR 稀疏回波直接打断：稳定层使用当帧清洗后的
  道路/障碍模型，原始回波仍完整保留在 SCAN 的安全栅格中。道路掩膜保持硬约束；
  锚点落在道路边界外时，先在 `0.45 m` 内吸附到仍同时安全且在路面上的最近格，
  保留编号，不存在邻近道路时才删除。
- 机械狗静止时，候选锚点保持 `8.0 s`，新候选必须连续确认 `4` 帧。机器人位姿
  在 `0.10 m / 3°` 死区内锁定；候选运动必须连续确认后才切换运动模式，避免
  里程计尖峰重置全部编号。短时融合源缺口期间沿用同一机器人局部锚点并重新
  投影到当前全景帧，原始时间戳不刷新，超过稳定窗口仍自动失效。
- SegFormer 路面掩膜增加静止场景边界滞回：相邻全景灰度差很小且掩膜 IoU 高时，
  只补回距当前绿路一个形态学邻域内的边界缺口；发生真实移动或大面积掩膜变化
  时立即使用当前帧，不保存旧道路历史。
- 全量回归 `263 passed`；全景路面分割、融合候选和全景输入定向回归
  `188 passed`；`py_compile`、`pyflakes`、`git diff --check` 通过。
- 实机静止验收：全景叠加连续 `59/59` 帧固定显示同一组 7 个候选；几何全局
  BEV 连续 `23/23` 帧保持同一组 `1..7`，每个候选只有一个位置，稳定器删除
  计数全部为 0；道路过滤 `161/161` 个候选全部位于绿色路面支持区。
- 启动脚本和节点入口把 OpenBLAS/OpenMP/MKL/OpenCV 限制为单线程感知预算；
  重启后 VLM 进程从约 `4.3` 核降至约 `1.3` 核，避免后台线程池抢占 SCAN 和
  RViz 的实时资源。

## 2026-12-25 全景路面叠加保留机械狗脚下近景

- 现场全景画面在地平线以下约 `73%` 高度出现水平绿色截断，其下道路没有
  涂色。根因是 `restrict_road_mask_to_min_ground_range()` 把导航投影使用
  的 `0.35 m` 最小距离直接用于全景显示，按相机高度 `0.45 m` 计算出只保留
  约 `50%～73%` 图像行。
- 现在显示与 VLM 全景输入只限制到地平线以下的完整地面半球，不再裁掉近景；
  SegFormer 判定为 `floor/road/sidewalk/path` 的底部区域会一直覆盖到图像
  底边，包括机械狗脚下可见路面。
- 几何全局 BEV 投影继续单独执行 `0.35 m` 最小距离过滤，因此近景道路只为
  视觉理解和候选方位提供信息，不会直接生成过近的导航目标；占据、障碍和
  SCAN 安全掩膜均未改变。
- 新增回归确认全景上半幅不涂色、地平线以下到底边持续涂色。相关全景路面
  分割回归 `19 passed`，全量 Python 回归 `250 passed`；`py_compile`、
  `pyflakes` 与 `git diff --check` 通过。
- 已热重启 VLM 节点并抓取实时 `960×480`
  `/go2/panorama/vlm_candidate_overlay`：原先底部的水平截断线消失，绿色
  路面覆盖持续到图像最下边，机械狗脚边和下缘可见地面也被保留。

## 2026-12-25 导航模式收敛为自主导航

- RViz 删除导航模式下拉框及前视相机、Semantic-Geometric Global BEV、
  全景相机、融合局部 BEV 四个手动选项；界面固定显示“导航模式：自主导航”。
- 删除 C++ 侧 `selection_mode` 发布、下拉框同步和禁用逻辑。VLM 推理面板
  不再读取后端旧模式值，固定显示“模式 自主导航”。
- Python 删除 `selection_mode` 控制命令以及四种旧模式的独立查询、图像拼装、
  提示词、候选校验、选择结果和坐标回退代码。Agent 查询现在固定要求当前
  前置相机、全景、几何全局 BEV 和几何-语义全局 BEV，并从几何自由点、
  `H#` 与 `P#` 三条自主路线中选择。
- 融合局部 BEV 并未删除：它仍是生成全景 `P#` 候选的内部当前帧信息源，
  并通过几何全局 BEV 参与全局可达性校验；“选点方式”也仍是自主 Agent 的
  内部策略。旧 `selection_mode` 命令收到后不会改变状态，协议字段为兼容
  固定输出 `agent`。
- 删除仅测试旧融合独立查询模式的两项测试，新增确认旧模式切换命令被忽略
  的回归。
- 全量 Python 回归 `249 passed`；`scan_planner` Release 重新构建成功；
  `py_compile`、`pyflakes`、`git diff --check` 和插件旧模式字符串检查通过。
- 已热重启 VLM 节点和 RViz；现场界面确认只显示静态“导航模式：自主导航”，
  VLM `/health` 正常。未重启共享 Go2 桥、雷达或导航规划器，也未发送目标。

## 2026-12-25 删除 RViz 自动执行按钮和旧指令入口

- 从 `VlmApprovalPanel` 删除“开始自动执行”“结束自动执行”两个按钮，以及
  对应 `QPushButton` 成员、`auto_row` 布局、槽函数声明、信号连接、无 ROS
  状态禁用、任务结束/空闲/运行状态中的按钮启用逻辑。
- 删除 C++ 侧 `startAutoExecution()`、`stopAutoExecution()` 和
  `publishCommand("auto_start"|"auto_stop")` 调用；RViz 不再提供这两个
  无自然语言指令的旧自动执行入口。
- Python 节点同步删除只供这两个按钮使用的 `auto_start`、`auto_stop` 命令
  分支，`start_auto_mode()` 也不再接受空指令启动。正式按钮
  “开始自主导航”“停止自主导航”“结束当前任务”仍使用
  `mission_start`、`mission_stop` 和 `task_stop`，功能保持不变。
- 状态显示在无自然语言指令的运行状态下统一标为“自主导航”，不再展示
  旧“自动执行”模式文案。
- 新增回归确认旧 `auto_start/auto_stop` 命令不会改变任务状态。全量回归
  `250 passed`；`scan_planner` Release 重新构建成功；Python
  `py_compile`、`pyflakes` 和 `git diff --check` 通过。

## 2026-12-24 候选统一几何地图样式并稳定全景刷新

- 融合局部 BEV 和全景上的候选点都改用几何全局 BEV 已使用的统一样式：
  `HSGM_CANDIDATE_BGR` 青色实心圆、深色细描边、圆内深色数字；候选编号仍
  以元数据中的 `g1..gN` 保存，圆内显示对应的数字部分。Astra 的金色圆点和
  此前的紫色菱形均不再使用，橙色 `SELECTED` 保持独立。全景圆点在此基础上
  略放大到填充半径 `8 px`、描边半径 `9 px`、文字比例 `0.34`，融合局部 BEV
  保持几何图的 `6/7 px` 尺寸。
- 全景候选不再因全景帧时间戳与候选快照时间戳不同而瞬间清空。机械狗停稳
  且 `motion_ready=true` 时，稳定候选会以其机器人局部锚点重新通过共享全景
  标定投影到新全景帧，只在当前图像上重画；不使用旧全景像素。允许的候选
  快照年龄继续受 `SCAN_FUSED_SOURCE_MAX_AGE` 限制。
- 机械狗开始运动、运动状态未知、候选锚点超过最大年龄或当前融合安全栅格/
  全局障碍门不再允许该点时，不重投影旧候选，保持 fail-closed。
- 全量回归 `249 passed`；定向全景/候选/融合/路面分割回归 `197 passed`；
  `py_compile`、`pyflakes`、Shell 语法和 `git diff --check` 通过。

## 2026-12-24 融合候选稳定跟踪与项目专用图标

- 保留 Astra 的当前帧候选生成不变，在其后增加项目自有的
  `AstraCandidateStabilizer`。机械狗停稳且运动状态有效时，把 `0.45 m`
  内的当前 K-means++ 点匹配到已确认锚点；中心小幅漂移不再改变显示位置，
  已确认候选的 `g#` 编号保持不变。
- 当前帧短暂没有产生同一聚类时，已确认点最多保留 `1.5 s`，但每一帧都
  必须仍位于当前融合 `astra_navigable_mask` 与全局障碍采样掩膜内；障碍、
  净空、连通性或全局图否决使锚点失效时立即删除，不保留旧融合地图。
- 新候选必须连续在 `2` 帧的当前安全栅格中出现才显示，过滤单帧 K-means
  或分割抖动。机械狗运动、运动状态未知或融合源不完整时立即清空锚点，
  只使用当前帧结果；稳定层只改变显示/选择的锚点，不绕过最终 SCAN 安全
  检查。
- 稳定后的同一批锚点同时用于融合局部 BEV 和共享外参全景投影，因此两张图
  继续使用相同的 `g#` 编号和物理点，但显示位置不再逐帧跳动。
- 候选图标改为项目专用的紫色菱形、深色描边和深色 `g#` 标牌，不再使用
  Astra 的金色圆点/白色中心样式；橙色 `SELECTED` 选中标记保持不变。
- 新参数为 `SCAN_FUSED_STABILITY_MATCH_RADIUS=0.45`、
  `SCAN_FUSED_STABILITY_HOLD_SECONDS=1.5` 和
  `SCAN_FUSED_STABILITY_CONFIRM_FRAMES=2`，启动日志会打印实际值。
- 全量回归 `248 passed`；`py_compile`、`pyflakes`、Shell 语法和
  `git diff --check` 均通过。

## 2026-12-24 融合局部 BEV 候选直连 Astra

- 融合局部 BEV 的候选俯视图不再沿用本地固定扇区方案，直接对齐
  `AnyaCoder/Astra` 的最新实现：`120×120`、`0.05 m/格`、`6.0 m` 机器人
  中心栅格；机器人净空 `0.18 m`；候选距离 `0.35～2.95 m`；最小间距
  `0.60 m`。
- 当前帧融合证据先做 Astra 式可见射线闭合、障碍栅格化、距离变换和机器人
  四邻域连通筛选，再对全部可通行像素质心运行 `K=10`、`seed=42`、最多
  `64` 次迭代的确定性 K-means++。每个通过安全复核的簇中心直接成为一个
  `g#` 候选，不再作为固定方向扇区的距离参考，也不执行分支聚合或时间稳定。
- 候选俯视图采用 Astra 的原始图层顺序和 BGR 配色：未知、已观测区、绿色
  可通行候选区、红色障碍、白色机器人、金色 `g#` 实体圆点。候选圆点使用
  Astra 的固定像素大小并带深色标签，避免放大显示后遮挡道路结构。
- 全景和融合俯视图使用同一批候选及同一 `g#` 编号。默认读取
  `$HOME/SuperMap/calibration_panorama.yaml`，先按共享外参把全景旋转到
  “机械狗正前方位于图像中心”，再用同一外参把候选前向/左侧/地面高度投影
  到同一张全景帧；全景标记使用 Astra 的黑底、金色实心、白色中心和 `g#`
  标签。
- 共享标定现在是融合候选全景投影的硬前置条件：标定不可用时只保留融合
  俯视图，不再退回旧的高度/地平线近似投影。当前帧融合源缺失时显示
  `WAITING CURRENT` 并清空候选；不再拼接 HSGM/全景地面兜底候选，也不再
  把旧全景帧候选重投影或粘贴到新帧。
- 启动脚本和命令行删除了旧固定扇区、候选稳定器和候选中心加权参数，默认
  为 `SCAN_FUSED_LOCAL_BEV_SIZE=120`、
  `SCAN_FUSED_LOCAL_BEV_DISPLAY_SIZE=320`、
  `SCAN_FUSED_LOCAL_BEV_RANGE=6.0` 和
  `SCAN_FUSED_CANDIDATE_MAX_COUNT=10`。
- 全量回归 `243 passed`；三个修改模块 `py_compile`、`pyflakes`，启动脚本
  `bash -n` 与 `git diff --check` 均通过。

## 2026-12-24 修复全景观测被误判为 VLM 查询失败

- 现场日志确认模型 `/health` 正常且前两轮均返回合法 JSON；第二轮实际失败是
  `P candidates=0` 时程序把“没有局部融合候选”错误等同于“没有全景图”，
  因此只组装出前置相机与两张全局图共 3 路输入，随后在调用模型前抛出
  “缺少全景观测”。外层又把该内部输入错误显示为“VLM 查询异常”。
- `snapshot_live_fused_selection()` 现在区分 `panorama_ready`（当前全景图片
  是否存在）与 `candidates_ready`（当前是否生成 P 候选）。零候选但全景帧
  新鲜时，Agent 仍获得完整的前置相机、几何全局 BEV、语义-几何全局 BEV 和
  当前全景，并可从 `H#` 或几何全局 BEV 继续选点。
- 局部融合源暂时不完整时，Agent 不再要求融合快照同时提供全景图，而是独立
  读取当前全景。图片丢失、过期或全局 BEV 缺失会单独报告为
  `observation_unavailable`，不再伪装成模型服务故障。
- 自主任务遇到短暂观测未就绪时保持 `selecting` 状态，2 秒后自动重试，
  不再立刻以“VLM 查询异常”终止任务；只有用户停止或任务被取消时才结束。
- 离线回归 `240 passed`，覆盖 `P=0` 仍发送四路观测和短暂缺图自动重试；
  `py_compile`、`pyflakes`、Shell 语法及 `git diff --check` 通过。

## 2026-12-24 增加 Agent 几何选点失败后的候选恢复

- Agent 在几何地图连续两次选到未知区或其他无效位置后，不再抛出异常并把
  页面显示为“VLM 查询异常”。第三次请求会临时覆盖前文的几何选点限制，
  明确要求 VLM 从当前真实存在且已经过滤历史重复的 `H#/P#` 候选中选一个。
- 第三次响应仍须经过
  `validate_agent_selection_decision(..., strategy="candidates")`。
  如果模型再次返回无效自由点、错误编号或虚假候选，程序会
  按“多方向评分优先、其余候选依次尝试”的顺序选择第一个通过道路连通、
  障碍净空和全局 A* 的候选，不再因为模型格式问题停止任务。
- 第三次候选恢复请求本身若发生非 JSON、超时等瞬时错误，也不会冒泡为
  “VLM 查询异常”；程序会直接进入上述安全候选校验和兜底。只有安全候选
  列表确实为空时才返回关闭式结果。
- 候选回退只影响本轮动作，不修改 RViz 的 `action_selection_strategy`。
  状态结果新增 `selection_fallback` 和
  `agent_next_selection_strategy`；原先为几何选点模式时，下一轮仍恢复几何
  地图自由选点。
- 如果当前帧连一个通过安全校验的 `H#/P#` 候选都没有，查询会返回正常的
  `ok=true, walkable=false, action=none` 关闭式结果和明确原因，不再把安全
  校验失败伪装成模型服务异常。
- 新增回归覆盖：第三次由 VLM 选候选成功、第三次仍无效时程序候选兜底、
  候选恢复请求瞬时失败时继续安全兜底、无候选时安全关闭，以及回退后下一轮
  策略仍为几何选点。自动批准回归还确认候选回退与普通几何目标均复用同一
  `publish_goal` 发布路径。全量回归 `239 passed`，`py_compile`、`pyflakes`、
  Shell 语法和
  `git diff --check` 通过。

## 2026-12-24 清理 VLM 节点中的失效实现

- 删除已经不可达的旧 Local BEV 选点链路：过时的橙色候选采样、候选标注、
  世界坐标转换、道路颜色支持率检查及对应降级分支。当前 `bev` 模式只走
  Semantic-Geometric Global BEV，缺少该地图时仍按原有安全规则拒绝。
- 删除只写不读的遗留状态字段，包括旧 BEV 显示目标、观察选择缓存、融合
  元数据副本、旧候选来源、重复的任务指令/分解原因副本以及不再读取的旋转
  时间戳。真正的 ROS 订阅、发布器和线程句柄全部保留。
- `VlmPixelShadow.__init__` 中的融合稳定器参数改为复用
  `_fused_local_bev_options()`，不再重复计算距离、净空和间距配置。
- 删除 `--panorama-image-topic` 这个从未被节点读取的空参数及其启动脚本
  传参；节点原本就只订阅 `--panorama-compressed-topic`。
- 清理提示词中已删除的 GPS 引用，避免模型把不存在的模块当成可用输入。
- 本轮没有删除仍由 RViz 暴露的自主导航、寻找物体、诊断选点、前视/
  全景/融合局部 BEV、转向、后退、安全观察点或空间记忆功能。
- 离线回归 `237 passed`；`py_compile`、`pyflakes`、Shell 语法和
  `git diff --check` 通过。`vlm_pixel_shadow.py` 共减少 `450` 行。

## 2026-12-24 优化自主导航 Agent 的探索与安全观察闭环

- 全景未发现目标时，探索点仍优先选择约 `1.8～5.0 m` 的连通道路点。
  首次不足 `1.5 m` 会要求 VLM 重选一次；第二次仍不足时只放宽“探索距离”
  这一项，不再因过近直接拒绝。道路连通、障碍与语义净空、全局 A* 可达性
  仍全部必须通过，实际执行点会保留 `exploration_distance_relaxed=true`
  供状态和日志追踪。
- 自主导航已发送目标后，如果机械狗停稳且连续 `agent_stall_replan_seconds`
  （默认 `12 s`）没有产生真实运动，Agent 会暂停旧 SCAN 执行、把该目标记
  为 `stalled` 并写入空间记忆，避免重复选择，然后重新调用 VLM 规划探索。
  新目标通过校验并发布前才解除暂停；候选过滤同时排除已到达和未产生运动
  的历史目标。
- 新增统一的 Agent 后处理边界 `prepare_autonomous_safe_observation()`。
  无论 VLM 本轮回的是几何自由点、全局候选还是全景候选，只要当前全景检测
  到目标，最终 SCAN 目标都会替换成安全观察点，而不是物体本体或语义标签
  坐标。观察点依次从当前融合局部 BEV、语义-几何全局 BEV 和当前无覆盖
  全局安全道路生成，保留目标观察距离，并重新检查连接性、净空和全局 A*；
  找不到合格位置时 fail-closed，不发布目标。
- 自主任务收到无法执行的关闭式安全结果时会明确结束本轮并显示原因，不再
  停留在 `selecting` 等不到下一轮选择。重启入口显式传递停滞重规划参数。
- 离线回归 `237 passed`；`py_compile`、`pyflakes`、脚本语法和
  `git diff --check` 通过。已热重启 VLM 节点并确认加载新参数；VLM 服务
  `/health` 正常。本轮没有向机械狗发布任何导航或运动目标。

## 2026-12-24 修复反向 SSH 全景链路无法承载 UDP

- 现场确认 A4000 的 `9997/9998` 和 Go2 的 `insta360-camera-net` 均在
  运行，但 Go2 相机发送端以 UDP 推流，原反向 SSH 隧道只创建 TCP forward；
  `configure_go2_panorama_sender.sh` 却把可达的 TCP 监听误当成可用 UDP
  路径，导致无校园网 `wlan1` 时全景永远停在等待状态。
- 新增 `tools/panorama_udp_relay.py`：Go2 监听本地 UDP `19998`，用 32 位
  长度前缀把数据报送入现有 SSH TCP 反向隧道；工作站读取完整帧后转发到
  A4000 UDP `9998`。队列满时丢弃最旧帧，避免延迟持续累积。
- `tools/panorama_tunnel.sh` 现在同时管理两条 SSH 控制和这两个用户态中继；
  status/stop 会一并检查或清理它们，不需要 Go2 root 权限。
- 反向隧道模式且缺失校园网上行时，发送容器没有外部 NTP。新增
  `tools/panorama_ntp_responder.pl`，由发送端配置脚本在反向模式下以只挂载
  到容器的临时本地 NTP 响应器完成对时；校园网直连模式不启用。
- 离线验证：UDP→TCP→UDP 回环传输单个 51,200 字节数据报内容完全一致；
  `bash -n`、`py_compile`、`perl -c`、`git diff --check` 通过。
- 实机通过仓库启动脚本验证：UDP 中继两端连接成功，A4000
  `status=ok, streaming=true`，Go2/A4000/工作站隧道持续在线；ROS 全景
  10 秒收到 59 帧（约 5.84 Hz），59 帧 MD5 全部不同。

## 2026-12-24 修复停稳状态卡在 `settling`

- 现场确认机械狗已经静止、`/LIO/odom_vehicle` 稳定为 5 Hz，但 VLM
  状态持续显示“等待机械狗停稳”，字段为
  `motion_state=settling`、`motion_stable_s=0.0`。
- 原因是运动检测窗口使用 Python 回调执行时间而不是里程计消息时间。
  VLM 单线程执行器受到图像回调调度影响，相邻里程计回调偶尔超过
  `0.5 s` 时会把已积累的窗口清空，导致静止判定不断重新开始。
- 运动就绪、位移窗口与稳定持续时间现统一使用里程计消息自身的连续时间戳；
  只有真实里程计时间戳回跳或间隔超过 `1.0 s` 才重建窗口。状态新鲜度门限
  放宽到 `1.0 s`，避免正常调度抖动造成 `settling`/`unknown` 闪烁。
- 新增回归覆盖“里程计样本连续、Python 回调被批处理延迟超过 0.5 秒”的
  场景，确认窗口就绪后进入 `stationary`。`test_panorama_input.py`
  `105 passed`，加载项目 ROS 环境后的完整 Python 回归 `231 passed`，
  `py_compile` 与 `git diff --check` 通过。
- 已热重启 VLM 节点并清除旧的卡住任务状态。使用实时 5 Hz 里程计回放验证
  修复后的检测实例为 `stationary`、稳定计时连续增长、运动窗口完整；本轮
  未发布任何运动目标。

## 2026-12-24 充电窗口：全仓库去重与离线清理

- 删除 Go2 描述包中 7 个与 `meshes/` 完全相同的 `dae/` 模型副本，并停止
  `go2_description` 安装该目录；同时删除 4 个无引用的历史演示 GIF、
  `framework.jpg` 和 2 张未引用的碰撞模型截图，共减少约 `46.61 MiB`
  版本库资产。xacro、配置、文档仍引用的图片和点云样例保持不变。
- 世界坐标系水平校准只保留符合目录边界的
  `debug/tools/calibrate_world_alignment.py`，删除功能完全相同的
  `tools/` 副本并同步构建与部署文档。删除 `debug/tests/` 中过期的
  Wi-Fi bridge 测试副本，正式且覆盖更完整的测试继续保留在
  `src/planner/plan_manage/test/`。
- 删除经全仓库引用检查确认无调用的 Python 辅助函数、类方法和未使用导入，
  包括融合局部 BEV 的旧重采样/极坐标可达函数、遗留诊断函数和桥接客户端
  空队列方法。没有改动候选生成、道路掩膜、VLM 任务状态、SC-PGO、雷达
  融合或运动控制逻辑，也没有调整任何现场参数。
- `CURRENT_CONSTRUCTION.md`、`tools/README.md`、`必看.md` 和
  `lio_bridge/README.md` 的入口保持与代码一致。全部 Git 跟踪文件已重新
  检查，不再存在内容完全相同的重复文件。

离线验证：

- `go2_description`、`scan_planner`、`lio_bridge`、`lio_sc_pgo` 构建成功。
- Python、全景、BEV、VLM 全量回归 `230 passed`。
- `scan_planner` CTest `2/2`、`lio_bridge` CTest `2/2`、
  `lio_sc_pgo` CTest `5/5` 通过。
- 全部 Python 脚本 `py_compile`、`pyflakes`，全部 shell 入口 `bash -n`
  以及 `git diff --check` 通过。

## 2026-12-24 充电窗口：修复 FAST-LIO 雷达点云漂移配置

- 对比 `AnyaCoder/SCAN-Planner` 的 `ros2-community` 当前代码后确认，
  FAST-LIO 5 Hz 注册点云限频、健康门、IDK 运行时重建，以及 `lio_bridge`
  的速度漂移门限和双雷达固定外参融合都已存在于本地代码。
- 本地 `mid360_fastlio.yaml` 将 `mapping.extrinsic_est_en` 临时改成了
  `true`，这会在机械狗移动时在线修正 MID-360 外参，使注册点云逐渐旋转、
  平移，表现为雷达点云漂移。现按上游修复恢复为固定值 `false`，继续使用
  已标定的 `extrinsic_T/extrinsic_R`；`lio_bridge` 保持
  `align_base_on_start: false` 和固定 `imu_to_base_*`，不会因重启重新定义
  地图 yaw。
- 保留上游 `scan_publish_divisor: 2` 和 FAST-LIO 健康/重置补丁，避免
  10 Hz 注册点云在融合前增加处理压力。新增 ROS 无关的 CMake 配置回归，
  同时检查运行时配置和固定版本 FAST-LIO 补丁，防止以后再次误开在线外参
  估计。
- 本轮仅修改本地代码并做离线构建、回归；机械狗仍在充电，尚未部署或进行
  实机运动验证。

离线验证：

- `lio_bridge` 与 `lio_sc_pgo` Release 构建成功。
- `lio_bridge` CTest `2/2` 通过（漂移/点云核心和固定外参配置回归）。
- `lio_sc_pgo` CTest `5/5` 通过。
- Python、全景、BEV 和 VLM 全量回归 `230 passed`。
- `tools/install_fastlio_foxy.sh` 语法检查和 `git diff --check` 通过。

## 2026-12-24 充电窗口：升级全局 SLAM 回环与持久化模块

- `lio_sc_pgo` 的回环精配准增加 PCL GICP 主路径，并保留点对点 ICP 回退；
  状态 JSON 和日志记录实际采用的 `gicp` 或 `point_to_point`。综合测试验证
  GICP 能在已知位姿变换上收敛，同时显式点对点模式仍可用。
- 普通回环新增多帧一致性门：默认要求两个独立关键帧得到一致残差
  （`0.20 m`、`3 deg`），候选、残差或位姿图代次变化会清空确认序列，避免
  长走廊和对称区域单帧误回环直接进入 GTSAM。可用
  `loop_consensus_count` 调整，现场诊断可设为 `1`。
- 新增持久化全局关键帧地图，默认保存到
  `/home/unitree/SCAN-Planner/maps/lio_sc_pgo_global.map`。文件包含关键帧
  索引、优化位姿、点云和坐标系，带 magic/version、数量上限、有限值检查、
  FNV-1a 校验和以及同目录临时文件原子替换。
- 重复启动加载旧图时，SC-PGO 不直接输出 FAST-LIO 位姿，而是保持
  `health=false`，使用加载的 Scan Context 和子图数据库执行停稳实时重定位；
  只有现有 FAST-LIO reset/epoch 流程完成后，才把新会话锚定到旧地图坐标系。
- `stop_scan_stack.sh --stop-go2` 在停止 SC-PGO 前调用
  `/lio_sc_pgo/save_map`，避免进程被 SIGKILL 时丢失大图。损坏、版本不符或
  坐标系不符的地图会失败关闭并保留原文件，禁止新进程覆盖。
- 新增 ROS 无关 C++ 回归覆盖 GICP/回退、多帧回环确认、地图保存加载、
  校验和/截断文件拒绝、导入图构建 Scan Context 重定位，以及现有恢复与
  图窗口压缩。机械狗充电期间仅构建和启动无传感器本地节点冒烟，未连接 Go2
  或发布运动命令。完整验证结果记录在本文末尾。

## 2026-12-24 充电窗口：项目结构整理与离线维护修复

- 修正完整测试收集失败：`test_vlm_common.py` 仍在测试已随旧流式接口移除的
  `StreamValueParser` 和 `parse_decision_values`，但生产代码已经不存在这两个
  符号。确认无生产引用后删除该过期测试，保留继续被
  `vlm_pixel_shadow.py` 和全景回归使用的 `vlm_common.py` 传输层。
- 修复机械狗关机时 `stop_semantic_scene.sh` 可能卡住工作站清理的问题。现在
  先无条件停止本地语义服务，再用非交互、2 秒连接超时且总时限 5 秒的 SSH
  尝试清理 Go2；机械狗不可达时快速跳过，不再阻塞 BEV、VLM 等后续停止步骤。
- 增加 `docs/ARCHITECTURE.md` 和 `docs/DEVELOPMENT.md`，分别固化当前数据流、
  安全边界、脚本职责、离线构建、回归测试、日志和提交前检查方法；README
  增加开发入口。
- `debug/.gitignore` 现在忽略派生的几何截图、全景分割调试图、VLM 输入图和
  标定输出。删除本次现场调参留下的约 102 MB 临时 PNG/JSON 快照，保留
  `debug/tools/` 和 `debug/maps/map.pcd` 等可复用资产。
- 更新本文底部已经过期的旧“相机落点/贴墙转向”说明，改为当前双雷达、
  多 BEV、全景路面投影、VLM 自主导航和 SCAN 安全执行基线。
- 本轮只做离线代码与文档整理，不启动机械狗、不发布 ROS 控制命令、不修改
  已实现的导航算法与现场参数。验证结果记录在本文末尾。

## 2026-12-24 VLM 选点落到全景道路并修正道路中线

- VLM 几何选点提示现在明确要求：首选同时位于当前全景绿色道路投影内的
  浅灰色道路，禁止白色斜纹未知区、黑色障碍和道路边缘，并尽量落在道路
  内部或中线。提示只提供视觉目标，实际道路合法性由程序侧二次修正保证。
- `hsgm_bev.py` 新增 `refine_geometric_point_to_road_center()`：先基于
  机器人所在全局连通可通行区域构造候选，未知区与障碍均不能进入结果；
  有当前全景绿色道路投影落入修正半径时，优先只在绿色投影与可通行道路
  的交集中选点，否则退回已确认灰色道路。
- 道路中线不是简单取绿色掩膜中心。程序在机器人连通道路的完整距离场中
  计算真实道路净空，再在限定修正半径和同一连通分支内选择“净空更大、
  离 VLM 原点更近”的位置。默认最大修正距离沿用 `1.25 m`，避免跨障碍
  跳到另一条道路；无法在半径内安全落到道路上时自动要求 VLM 重选一次。
- 该修正同时接入“VLM 选点”诊断路径和“寻找物体”第二阶段的探索选点。
  诊断状态新增 `road_refinement`、`on_panorama_road`、道路净空和修正
  距离；探索点在道路中线修正后还会再次经过语义净空与全局 A* 校验。
- 新增回归覆盖未知区点拉回道路、优先落入全景绿色投影、同一道路连通
  分支约束、完整道路距离场中线选择以及无法安全修正时拒绝。全景输入、
  任务取消、路面分割、候选和 HSGM 相关回归共 `162 passed`；
  `py_compile` 与 `git diff --check` 通过。
- 热重启 VLM 后现场发送“找到饮水机”：VLM 第一次点未满足道路/距离要求，
  自动纠正后的最终几何坐标为 `(0.584, 0.411)`、世界坐标
  `(4.8711, 2.7583)`，距机器人 `2.158 m`；程序修正距离 `1.245 m`、
  道路净空 `0.401 m`，并确认
  `on_panorama_road=true`、修正来源为
  `panorama_road_centerline`。随后用“测试灭火器”验证两阶段物体查找：
  第二阶段同样绕过原始障碍点并修正到 `(4.8711, 2.7583)`，停在
  `approval_required=true`、`goal_publishing=false`。两个测试均未批准、
  未发送导航目标，测试状态已取消清除。

## 2026-12-24 修正 VLM 左右方向并约束探索点距离

- 复查共享全景标定后确认图像方向没有 180° 翻转：标定对齐量仅为
  `+0.393° / +2.10 px`，当前场景语义图中右侧椅子也与全景右侧一致。
  现场 VLM 误报“饮水机在右侧”的直接原因是它把固定世界 BEV 的图面
  右侧当成机械狗右侧，并优先相信保留时间较长的历史 S# 语义标签；
  全局图屏幕左右实际不等于机器人坐标系左右，历史语义也可能比当前
  全景陈旧。
- 所有几何语义提示现在明确列出 `forward_m/left_m` 并转换为自然语言：
  `left>0` 是机械狗左侧，`left<0` 是机械狗右侧，负 forward 是后方；
  同时明确固定世界图的屏幕左右不能直接当机器人左右。S# 被标记为
  跨帧历史线索，当前全景与其冲突时以当前全景为准，禁止再根据 S# 声称
  目标当前位于左侧或右侧。
- VLM 几何选点提示新增 `target_visible_in_panorama` 与
  `selection_kind`。目标在当前全景清晰可见时才允许选择目标附近的接近
  点；不可见时必须选择进一步探索点，优先约 `2.0～4.0 m`，且硬性排除
  不足 `1.5 m` 的近点。程序收到“探索”结果仍不足 `1.5 m` 时会自动
  追加一次纠正请求；第二次仍过近则拒绝标记并提示重选。
- “寻找物体”第二阶段探索的全局校验下限也由 `0.80 m` 提高到
  `1.50 m`，提示词同步要求优先 `2.0～4.0 m`，并且仍必须通过道路
  连通、障碍净空和全局 A* 校验。
- 新增回归覆盖机器人坐标系方向说明、当前全景优先于历史 S#、探索点
  距离规则、目标可见/探索分类以及过近探索点自动重试。全景输入、任务
  取消、路面分割、候选和 HSGM 相关回归共 `161 passed`；
  `py_compile` 与 `git diff --check` 通过。
- 热重启 VLM 后现场发送“找到饮水机”：当前全景未发现目标，第一次回答
  被判定为过近并自动触发第 2 次纠正；最终几何坐标 `(0.62, 0.35)`、
  世界坐标 `(4.7919, 2.0789)`，距机器人 `2.001 m`，结果标记为
  `target_visible_in_panorama=false`、`selection_kind=exploration`。
  仅发布诊断标记，未发送任何导航目标。

## 2026-12-24 找回物体任务的两阶段探索流程

- RViz 的“寻找物体”由单次全景检查改为两阶段流程。第一阶段仍只向
  VLM 发送当前 360 度全景，要求判断目标是否清晰可见；只有第一阶段
  明确返回不存在，才进入第二阶段，避免模型在未确认缺席时直接选路。
- 第二阶段向 VLM 同一次提供 Geometric Global BEV、Semantic-Geometric
  Global BEV 和当前全景，要求选择能获得新视野的下一段道路。提示词
  明确要求优先利用同/相近语义位置，否则选择通向未知边界、未探索通道、
  门口或岔路的道路点，并禁止选择障碍、未知区、物体本体、机器人脚下和
  已走且不能获得新视野的重复位置。
- 第二阶段的几何点不会直接执行：程序先按全局 BEV 确认道路连通、与
  机器人同分量、障碍和语义净空，并要求距机器人至少 `0.80 m`；随后
  生成全局 BEV A* 路线。校验失败会保持 fail-closed，不移动机械狗。
- 通过校验的探索点锁定为待批准目标，RViz 按钮改为“批准并前往探索”。
  批准并发送 SCAN 目标后，只有机械狗实际移动至少 `0.25 m`、到达目标
  容差并停稳至少 `1.0 s`，程序才会自动重新抓取全景并开始下一轮第一阶段
  检查；若仍未找到，再选下一探索点，直到找到目标或用户结束任务。
- RViz 面板标题、按钮和状态同步更新为两阶段语义，并显示继续探索点；
  “结束当前任务”会立即清除探索后续状态，停止后不会在到达时自动重启。
  `scan_planner` C++/RViz 插件重新构建成功。
- 新增回归覆盖第二阶段提示词、三图输入、不存在后的探索点锁定、探索
  不可用时 fail-closed、机器人到达后自动重启全景检查以及批准前不发布
  SCAN 目标。全景输入、任务取消、路面分割、候选和 HSGM 相关回归共
  `158 passed`；`py_compile`、RViz 插件构建、启动脚本 `bash -n` 与
  `git diff --check` 通过。
- 现场用当前不存在于全景的“蓝色独角兽”做无移动联调：第一阶段返回
  不存在，第二阶段选择几何坐标 `(0.52, 0.50)`、世界坐标
  `(2.6739, -0.4775)`，距机器人约 `0.877 m`，置信度 `0.95`。结果停在
  `approval_required=true`、`goal_publishing=false`，未批准、未发布
  SCAN 目标；验证后已发送任务取消清除测试状态，机械狗未移动。

## 2026-12-24 修复全景左侧路面漏分割

- 现场同帧抓取确认问题不在左侧阈值或叠加绘制，而在 SegFormer 输入
  预处理：原来的 `prepare_segformer_input()` 把约 `1920×960` 的 2:1
  全景直接压成 `384×384` 正方形，横纵比例同时改变，导致模型对左侧
  地面的语义概率显著偏低。原设置下左侧只有 `0.13%` 像素通过 `0.55`
  阈值，右侧为 `16.06%`，整帧仅 `5.27%`。
- 预处理现改为保持源图宽高比，并把短边对齐到 SegFormer 的 32 像素
  步长；当前 `1920×960` 全景使用动态矩形的 `384×192` 输入。模型实测
  左侧覆盖率恢复到 `31.99%`、整帧 `32.31%`，不再降低检测阈值，也不
  增加左/右不同分支逻辑。
- 同帧实测预热后单次推理约 `85.5～110.4 ms`（均值 `93.8 ms`），比原
  方形输入像素数减半，达到既有约 5 Hz 路面叠图目标。节点日志会报告实际
  输入尺寸，不再把长边 `384` 错报成 `384×384`。
- 新增预处理回归验证 2:1、1:2 和 4:1 输入的宽高比与 32 像素对齐。
  全景输入、全景路面分割、全景候选和 HSGM 相关回归共 `149 passed`；
  `py_compile` 与 `git diff --check` 通过。
- 热重启当前 VLM 节点后现场日志报告
  `Panorama road segmentation ready (276.6 ms, 384x192 input)`；
  同一源帧与 `/go2/panorama/vlm_candidate_overlay` 匹配成功，左侧原图中
  可见的浅色路面已持续显示绿色覆盖。

## 2026-12-24 细化全景路面掩膜避免覆盖左侧柜体

- 现场复查发现左侧白色柜体、抽屉被涂成绿色。直接读取 512 输入下的
  SegFormer logits 后确认：384 长边输出过粗，会把白色柜体以
  `0.62～0.75` 的概率误判为 `floor`；这不是简单调高全局阈值能够可靠
  解决，因为真实地面也有较高置信度。
- 分割输入提高到模型原生 `512` 长边，即全景使用 `512×256`；道路阈值
  由 `0.55` 调整为 `0.65`，并在低分辨率分割结果中删除不足 `32` 个
  输出连通栅格的孤立误检块。相同场景下左侧柜体区域误覆盖低于 `1%`、
  抽屉区域约 `0.1%`，真实左侧通道仍保留约 `67%`，画面中央真实道路
  保留约 `96%`。
- 路面叠图新增最小地面距离裁剪：使用既有 `0.35 m` 地面投影下限、
  相机高度和地平线参数，隐藏距离过近、主要由机械狗自身遮挡形成的
  低行像素。该几何裁剪同时用于 RViz 全景叠图和发给 VLM 的全景图；
  几何全局 BEV 的路面投影也共享同一个可配置最小距离，并继续按标定
  射线拒绝近距交点，避免“显示层还涂着、投影层已经拒绝”的不一致；
  机器人底盘区域实测覆盖为 `0`。
- 预处理实测预热后约 `143～180 ms`，最短更新间隔仍为 `0.20 s`，
  保持既有约 5 Hz 路面刷新。新增回归覆盖小连通块清理、最小地面距离
  裁剪以及 RViz 叠图路径不会把底部自遮挡区域染绿。全景输入、全景
  路面分割、全景候选和 HSGM 相关回归共 `152 passed`；`py_compile`、
  启动脚本 `bash -n` 与 `git diff --check` 通过。
- 热重启当前 VLM 节点后日志确认 `512x256 input`；现场同帧叠加图核验
  左侧柜体和机械狗底盘不再显示绿色，真实地面上仍显示绿色覆盖。

## 2026-12-24 全景可见路面说明与 VLM 落点雷达地图投影

- 全景提示词统一改为明确说明：半透明绿色覆盖的是当前全景相机画面中
  视觉识别到的可见路面区域（地面、道路、人行道、小径），并按标定投影
  到几何图中的对应位置。VLM 可直接用绿色区域理解“全景相机当前能看到
  的路面”及其几何位置，同时仍以雷达几何和黑色障碍作为安全优先证据；
  该说明不会把绿色伪装成雷达确认的安全掩膜。
- VLM 的正常选点和“VLM 选点 / 重选”诊断选点都新增雷达地图落点投影。
  选择的世界 XY 先按当前 LiDAR 地面平面求表面高度，再在现有
  `/vlm_pixel_shadow` MarkerArray 的 `vlm_radar_map_selected_point`
  命名空间发布：落地圆盘、圆环、竖线、顶端球和
  `VLM SELECTED POINT` 文字。Marker 使用 `world` 坐标，所以与 RViz 中的
  `/grid_map/occupancy` 雷达点云地图和全局空间处于同一坐标系。
- 普通 VLM 结果状态新增 `radar_map_target_xyz` 与
  `radar_map_target_source`；诊断选点状态新增
  `projected_to_radar_map` 与 `radar_map_target_xyz`。雷达地图 Marker
  仅用于定位显示，不发送 SCAN 目标、不修改地图历史，也不改变选点校验。
- 新增回归覆盖提示词中的“全景可见路面”语义、正常 VLM 结果雷达 Marker、
  诊断选点雷达 Marker、LiDAR 地面求交、旧 Marker 清理和文字标签。相关
  全景输入、全景路面分割、全景候选与 HSGM 回归共 `148 passed`，并通过
  `py_compile`、`pyflakes` 与 `git diff --check`。
- 热重启 VLM 后现场测试“请标出当前机械狗正前方约3米的可通行位置”：
  VLM 选中几何坐标 `(0.520, 0.480)`、世界 XY
  `(1.742, -0.171)`；`/vlm_pixel_shadow` 收到 5 个 `world` 坐标 Marker，
  圆盘位置 `(1.7419, -0.1711, -0.3515)`，由 LiDAR 地面平面确定表面
  高度 `z=-0.3765 m`。与 `/grid_map/occupancy` 最近雷达点水平距离
  `1.7 cm`，最近点高度中位数 `-0.375 m`。机械狗未移动。

## 2026-12-24 全景路面区域映射到几何全局 BEV

- `panorama_candidates.py` 新增整块路面掩膜投影：把 SegFormer 当前帧
  全景道路/地面像素向下采样后，按共享等距柱状相机标定转换为相机射线，
  与 LiDAR 估计的局部地面相交，得到机器人坐标系地面点，再按几何全局
  BEV 的机器人位姿、朝向和世界范围光栅化为固定世界坐标掩膜。
- 几何全局 BEV 渲染增加半透明绿色区域和绿色边界，并显示
  `PANORAMA ROAD PROJECTION`；映射只叠加到几何图，不叠加到
  语义-几何图。全景误分割区域如果落在几何图已确认黑色障碍上，则不会
  覆盖障碍；该层仅在绘制阶段混合，不修改浅灰可通行、黑色障碍、未知、
  A* 连通或 SCAN 安全掩膜，属于视觉对应信息。
- 几何图元数据新增 `panorama_road_mapping`，记录路面掩膜帧号/年龄、
  采样和投影点数、地图覆盖率、投影耗时、可见叠加像素及
  `visual_overlay_only/does_not_modify_navigation_masks`。自主导航和
  VLM 几何选点图像标签、提示词同步说明绿色区域来自当前全景路面映射，
  不能替代几何安全判断，也不能覆盖真实障碍。
- 启动脚本新增可配置项 `SCAN_PANORAMA_ROAD_MAP_MAX_RANGE`（默认
  10 m）、`SCAN_PANORAMA_ROAD_MAP_SAMPLE_WIDTH`（320）、
  `SCAN_PANORAMA_ROAD_MAP_GRID_SIZE`（320）和
  `SCAN_PANORAMA_ROAD_MAP_OPACITY`（0.38）。
- 新增回归覆盖标定射线逆投影、世界方向与 yaw 映射、地图光栅化、向上
  射线拒绝、几何图叠加、障碍优先保护以及语义-几何图不叠加。相关全景、
  HSGM 和 VLM 回归共 `134 passed`，`py_compile`、`pyflakes`、启动脚本
  `bash -n` 与 `git diff --check` 通过。
- 热重启 VLM 后现场连续验证：当前 `110816` 个全景道路像素经采样得到
  `8038` 个有效地面点，在几何图 `320×320` 内部栅格形成约
  `3.4%` 覆盖，投影与光栅化总耗时约 `2.0 ms`；几何图消息持续报告
  `available=true`，渲染图检测到 `4518` 个绿色边界像素，语义-几何图
  没有映射叠加。机械狗未移动。

## 2026-12-24 VLM 按钮三图诊断选点

- RViz 的“VLM 选点 / 重选”按钮不再发送旧的 `reselect`。按钮现在读取
  “导航模式”旁的输入框文本，并发送独立的 `diagnostic_select` 命令。
  输入为空时直接提示，不启动后台查询。
- 后端诊断路径固定读取当前 Geometric Global BEV、Semantic-Geometric
  Global BEV 和当前 360 度全景三张图，要求 VLM 按输入指令在几何地图
  方形区域返回一个 `geometric_x/geometric_y`。该路径不调用候选选择、
  连通性、A*、净空、距离或安全阈值校验；只检查坐标存在且处于
  `[0, 1]`。程序故意不替模型修正道路合法性，因此模型若违反提示词，
  障碍或未知区域上的结果仍会原样标记，便于直接发现问题。
- 现场查找饮水机时，VLM 把饮水机所在位置 `(0.420, 0.480)` 当成落点。
  根因是原提示允许任意地图点，并明确排除了障碍约束；目标位置和道路
  落点没有区分。诊断提示现已把“位于 IMAGE 1 方形地图内、无斜纹灰色
  道路内部”设为硬性规则，禁止障碍、未知白斜纹、边界、语义物体、
  机器人位置、标题/图例和地图外坐标，并要求查找物体时选择物体附近
  朝向它的道路观察点，而不是物体本体或 S# 标签。候选圆点等叠加层
  只作参考，必须查看其底层是否为道路。
- 返回点按同一全局地图元数据换算世界坐标，只在几何全局 BEV 上以
  `VLM POINT` 绘制，不再同时画到语义-几何图。状态栏显示地图坐标、
  世界坐标和模型理由；模型原始推理与 JSON 继续进入“VLM 思考过程与
  决策”面板。
- 诊断请求不写入 `locked_result`、`pending_rotation`、
  `pending_backup`、空间记忆或 BEV 路径队列，不发布 SCAN 目标，也不
  修改正式导航指令。取消全部任务会清除后台诊断状态和旧标记。
- 新增回归验证三图输入、系统不做道路后处理兜底、道路硬性提示词、
  按钮指令到后端的参数传递，以及诊断标记只出现在几何全局 BEV。
  相关全景、HSGM 和
  BEV 坐标回归 `118 passed`，`pyflakes`、`py_compile` 与
  `scan_planner` C++/RViz 插件构建通过。
- 热重启 VLM 与 RViz 后现场发送测试指令“请标出当前机械狗正前方约
  3 米的可通行位置”。Qwen 返回地图坐标 `(0.480, 0.500)`、世界坐标
  `(2.253, 0.993)`、置信度 `0.95`，并用全景与几何图说明了方向；
  后续 `/bev_map/hsgm_geometry_meta` 连续确认
  `target_world_xyz=[2.2528, 0.9931]` 和 `target_label="VLM POINT"`。
  日志没有 SCAN 目标发布记录，机械狗未移动。
- 道路约束提示词热重启后，对同一句“找到饮水机”复测，模型从原物体
  坐标 `(0.420, 0.480)` 改选 `(0.520, 0.500)`，世界坐标
  `(3.053, 0.993)`，理由明确说明选择了前方偏右的宽阔灰色道路并避开
  障碍/未知区。随后用 `/bev_map/global_safety_image` 的实际掩膜核对
  该世界点，5×5 邻域 `25/25` 像素均为道路、障碍 `0`、未知 `0`；
  仍未发送导航目标。

## 2026-12-24 几何地图链路代码清理

- 删除 `hsgm_bev.py` 中最终几何图已不再使用的三组旧扩展：外部
  `source_masks` 覆盖、A* 可达/不可达双色重绘，以及显示专用轮廓和
  坐标刻度绘制。`render_hsgm_base`、`annotate_hsgm` 和
  `render_hsgm_bev` 现有实现与 GitHub `27de778` 的对应函数一致，
  当前几何图输出不变。
- 删除无调用方的 `hsgm_road_support`、VLM 中旧
  `_stabilize_hsgm_display_metadata` 及其两个 CLI 参数、启动脚本中的
  对应环境变量/传参/提示；相应旧测试一并移除。
- `bev_map_node.py` 删除只接收并缓存、从未读取的
  `/grid_map/occupancy_inflate` 订阅及其回调、参数。RViz 和其他节点
  对膨胀占据图的发布/订阅不受影响。
- 清理后 `py_compile`、`pyflakes`、启动脚本 `bash -n` 均通过；全景/Agent、
  BEV A*、局部融合、HSGM 和几何后端回归共 `152 passed`。热重启 VLM
  后 4 秒内收到 7 帧 768×768 几何全局 BEV。保留现有 BEV 进程和其地图
  历史，未发送运动目标。

## 2026-12-24 正向复现 GitHub 最终几何全局 BEV 渲染链

- 上一轮只对齐了 `/bev_map/global_image` 的占据更新，未完整对照最终
  `/bev_map/hsgm_geometry_image` 的生成链。该图不是 `bev_map_node.py`
  直接发布，而是 `vlm_pixel_shadow.py` 读取全局占据图后调用
  `hsgm_bev.py::render_hsgm_base`、`annotate_hsgm` 和 `render_hsgm_bev`
  二次渲染。
- 现已按 GitHub `Lucky-SpongeBob/every-scan` `ros2-community`
  （提交 `27de778`）恢复这条最终链路。本地此前加入的安全掩膜覆盖、
  A* 可达/不可达双色重分类、黑色轮廓重画和归一化坐标刻度不再用于
  最终几何全局图；默认渲染重新从 `global_image` 提取道路、障碍和未知
  掩膜，保留 GitHub 原有的道路轮廓、障碍颜色、标题、图例和 Grid 样式。
- `render_hsgm_view` 已与 GitHub 原方法恢复为同一实现；三图观测里的
  几何图和语义-几何图调用也恢复为原参数和原候选集合。后续本地 Agent
  所需的世界坐标只在与原 P# 合并时补充到候选元数据，不再改写地图像素
  或替换原全景候选字段。
- 使用同一帧现场 `global_image` 和 `global_meta` 并行调用 GitHub 原始
  `hsgm_bev.py` 与本地模块做像素校验：基础图 canvas 差异 `0`、布局
  一致、`walkable/obstacle/unknown` 掩膜完全一致；完整几何图 canvas
  差异 `0`，元数据也一致。
- 热重启 VLM 后连续 6 秒收到 10 帧 768×768 几何全局 BEV，浅灰道路
  像素约 `19573～19600`、黑色障碍像素约 `25249～25267`，不再出现
  可达区重分类造成的道路缩减。相关全景/Agent、BEV A*、局部融合、
  HSGM 和后端回归共 `155 passed`。Go2 桥接、双雷达、SCAN 和 BEV
  保持运行，未发送运动目标。

## 2026-12-24 严格恢复 GitHub 几何全局 BEV 构建链路

- 几何全局 BEV 的构建已按 GitHub `Lucky-SpongeBob/every-scan`
  `ros2-community`（提交 `27de778`）的 `bev_map_node.py` 实现复现。
  输入恢复为 SCAN `GridMap` 发布的 `/grid_map/occupancy`；该点云由双激光
  在 SCAN 侧完成世界坐标体素化和占据维护，不再额外订阅
  `/LIO/clouds_lidar` 或执行第二套定位投影。
- 每次更新先估计地面高度，把 `|z-ground_z| <= 0.14 m` 投影为道路、
  `z > ground_z + 0.20 m` 投影为障碍，写入 0.1 m、120 m × 120 m
  全局栅格。道路和障碍累计到 1 次即达到显示阈值，同格冲突证据按远端
  原始逻辑从相反层扣减 0.4。只有机器人平移超过 0.12 m 或偏航超过 2°
  才接入新观测，避免静止定位噪声逐帧重投影。
- 全局视野按当前全部已确认道路、障碍和机器人位置求包围框，四周留
  2 m 后按 5 m 台阶缩放；道路随后执行闭合、开运算和最小连通面积过滤，
  障碍保留为独立占据层。无覆盖 `/bev_map/global_safety_image` 仍作为
  VLM 安全校验伴随输出保留，但不会修改上述几何层或替代 SCAN 碰撞层。
- 新增回归验证 SCAN 占据点云的道路/障碍高度分类、0.12 m 更新门限、
  1 次阈值累计、全局视野范围和原始形态学输出。BEV、HSGM、全局 A* 和
  viewer 定向回归共 `29 passed`，`scan_planner` 构建成功。
- 热重启 BEV 与 VLM 后现场验证：BEV 日志确认
  `Clean BEV map ready: /grid_map/occupancy -> /bev_map/image`；连续
  12 秒收到 24 帧 640×640 安全图，视野范围稳定为 15 m；VLM 连续
  7.5 秒发布 15 帧 768×768 `world_aligned_global_bev_geometry`。
  最终几何图现场快照保存在
  `debug/geometry/github_geometry_20261224.png`。Go2 桥接、双雷达、
  SCAN-Planner 和全景链路未重启，也未发送运动目标。

## 2026-12-24 恢复几何地图边界、选点方式切换与 VLM 目标标记

- 对照 GitHub `Lucky-SpongeBob/every-scan` 的 `ros2-community`
  （提交 `27de778`）确认：基线几何/语义地图通过全局图中的道路和障碍
  轮廓形成清晰黑色边界。本地为修复标注掩膜污染安全校验，改用了无覆盖
  `global_safety_image`，真实占据更准确，但轮廓层也被一起丢掉，导致
  两个全局地图只剩稀疏障碍点，不能体现道路和障碍的完整边界。
- `hsgm_bev.py` 现在继续使用无覆盖安全图提取真实 `walkable/obstacle/
  unknown` 掩膜，同时从同一份干净掩膜独立生成显示专用轮廓，并重新画到
  几何全局 BEV 和语义-几何全局 BEV 上。轮廓不写回安全掩膜，因此不会
  改变 A*、障碍净空、候选可达性或 SCAN 碰撞检查；图例同步标明
  `OBSTACLE/EDGE`。现场两张地图都能看到连续边界，实测几何图边界像素
  `8552`、语义图边界像素 `8219`。
- RViz 的 VLM 面板新增可点击的“选点方式”按钮，在两个状态间切换：
  “几何地图点”和“离散候选点”。按钮通过
  `action_selection_strategy` 命令设置 VLM 的下一步选点策略，并从
  `/vlm_pixel_shadow/auto_status` 反向同步；导航运行中也能切换，下一轮
  VLM 决策立即采用新策略。
- 后端现在把选点策略作为硬约束和提示词双重执行：
  `geometric` 模式要求未完成目标时返回 `route_source=geometric` 和
  方形图框内的 `geometric_x/y`，不得直接把 H#/P# 当移动目标；
  `candidates` 模式只接受图中真实存在的 H#/P#，禁止自由几何标点。
  模型返回错误来源时会带上当前模式要求再纠正一次，仍不合法则拒绝执行。
  旋转预算耗尽后的程序兜底选点也遵守当前模式，不会绕过用户选择。
- 修复 VLM 几何选点只画在语义图上、没有画在几何图上的问题。现在 VLM
  在自主导航中选中任意几何点或离散候选后，最终世界坐标都会传给
  `GEOMETRIC GLOBAL BEV`，并立即显示为带 `VLM TARGET` 标签的目标圈和
  十字，而不再要求同时检测到语义物体才显示。
- 新增回归覆盖显示边界不改变障碍安全掩膜、无物体检测时几何图仍可标记
  VLM 点、选点策略别名归一化、两种模式的提示词与硬来源约束。相关
  Python 回归共 `193 passed`，`scan_planner` C++/RViz 插件编译成功；
  现场切换 `candidates → geometric` 已验证命令确认及状态同步，并已恢复
  默认“几何地图点”模式。仅热重启 VLM 和 RViz，未重启 Go2 桥接、雷达、
  SCAN 或发送任何运动目标。

## 2026-12-23 稳定几何全局 BEV 的障碍边界

- 现场定位到几何全局 BEV 闪烁来自“静止里程计抖动 → 道路掩膜变化 →
  A* 膨胀连通边缘变化”的放大链，而不是障碍占据层自身在变化。机械狗
  静止时，底层 BEV 直接使用瞬时里程计每一位姿重画，实测位姿仍有约
  `2～3 cm`、`0.5°` 的抖动；这会把合成机器人净空区和道路掩膜移动一个
  像元，使纯占据图约 29 个道路像元改变，再被机器人半径膨胀放大成
  200～500 个浅灰/淡灰可达边缘像元，视觉上就是障碍外侧一圈反复闪烁。
- `bev_map_node.py` 的全局渲染新增静止位姿锚点：只有相对当前锚点平移
  超过 `10 cm` 或偏航超过 `3°` 才接纳新位姿，否则沿用上次位姿。锚点
  同时用于机器人净空种子、道路层、显示箭头和元数据，因此不仅锁住箭头，
  也阻止占据图与元数据因厘米级定位噪声重新计算。真实运动超过死区后仍会
  立即更新，不影响正常建图、目标规划或 SCAN 最终碰撞检查。
- VLM 读取全局地图时不再在安全图尚未配齐时退回到从人读带标注图反推
  障碍。此前回退会把道路轮廓、候选圆和机器人图形误认成障碍，启动阶段
  可让障碍像元短暂接近翻倍。现在必须等显示图、无覆盖安全图和同一时间戳
  元数据组成完整组后才渲染；完整组未到齐时沿用上一组，首组未到齐时
  fail closed，不发布错误几何图。
- 现场重启 BEV 与 VLM 后连续 15 秒抓取：30 帧全局安全图的位姿完全唯一，
  障碍像元翻转 `0`、道路像元翻转 `0`；25 帧几何图的障碍层翻转 `0`，
  浅灰可达与淡灰不可达两类底图之间的直接翻转也为 `0`。剩余像素差异只
  来自候选圆、机器人箭头等动态覆盖层，不是地图边界变化。
- 相关 BEV、HSGM、地图融合、全景候选和 VLM 回归共 `190 passed`。现场
  仅热重启了 BEV 节点和 VLM 节点，单目/全景/雷达、Go2 桥接和
  SCAN-Planner 未重启，也未发送任何运动目标。

## 2026-12-23 统一几何全局 BEV 显示、候选与 A* 可达空间

- 现场“找到饮水机”失败的 VLM 实际已经理解并返回了
  `route_source="geometric"` 和 `geometric_x/y`，不是模型服务或 JSON
  查询故障。失败点 `(0.52, 0.48)` 经连通和净空吸附后仍报
  `BEV A* 未找到可行路径`，纠错点 `(0.55, 0.45)` 报净空不足。
- 抓取现场图后确认两大根因：人读全局 BEV 把机器人箭头、路径和候选直接
  画在占据图上，VLM 再按颜色反推安全性时会把机器人所在像元误判为未知，
  造成 A* 起点或通路被切断；同时本地融合 P# 只经过已知障碍距离检查，
  没有经过与 A* 相同的机器人半径膨胀连通检查，因而会出现“图上显示候选
  但实际 A* 不通”。
- BEV 节点新增 `/bev_map/global_safety_image`，在任何机器人箭头、路径、
  航点和边界轮廓绘制之前发布与全局图同时间戳的无覆盖占据图。VLM 和
  候选融合只从该安全图提取可通行、障碍和未知掩膜；没有安全图时兼容旧图
  作为过渡，但上线后不再使用展示标注反推占据。
- 新增与全局 A* 同口径的机器人连通分量计算，默认机器人半径与 BEV 节点
  一致为 `0.12 m`。所有展示给 VLM 的 H#/P# 候选先经过该连通检查；
  不可达候选不再显示，P# 与全景 P# 始终使用同一组编号和同一物理位置。
  VLM 选择 H#、P# 或几何自由点后，Agent 都必须生成真实的 BEV A* 航点，
  再走现有逐航点队列并交给 SCAN 最终碰撞检查和执行。
- 几何图继续保留原始可通行掩膜用于安全验证，但 VLM 视图按最终可执行语义
  着色：浅灰表示机器人当前经全局 A* 可达，淡灰表示已被雷达扫到但当前过窄
  或断连、不可作为目标，黑色为障碍，斜纹为未知。方形地图框底边和左边
  新增 0.00～1.00 坐标刻度；图例、图像标签和提示词明确禁止使用整张图片
  坐标，并说明青色 P# 在几何图和全景中一一对应。
- 提示词明确指导 VLM：先用全景确认通道，再读取几何地图浅灰道路中线或
  P# 圆心的 `geometric_x/geometric_y`，优先返回 `route_source="geometric"`
  触发全局 BEV A*；直接选择 P# 时程序也会补做同一份全局 A*。道路边缘
  的同连通区域安全吸附上限由 `0.75 m` 调整为默认 `1.25 m`，仍不会跨过
  障碍、未知区或跳到另一连通分量。
- 新增回归覆盖无标注安全图保真、带标注图覆盖机器人时安全掩膜不污染、
  窄通道机器人膨胀断连拒绝、显示候选可达性过滤、H# 自动生成全局 A*
  计划，以及坐标/编号对应提示词。相关回归 `198 passed`，`scan_planner`
  编译成功。
- 现场新链路验证：全局元数据报告 H 候选 `1/1` 通过、P 候选 `2/3`
  通过且 1 个不可达候选被明确拒绝；当前图上的全部 H#/P# 再次独立验证
  均位于机器人连通分量中。后续 3 个显示 P# 按其圆心转成
  `route_source="geometric"` 后全部通过校验，最大安全吸附仅 `0.125 m`，
  并分别生成 2～5 个 BEV A* 航点；选取最大净空浅灰自由点同样可生成完整
  BEV A* 航点。仅重启了 BEV 地图节点和 VLM 节点，Go2 桥接、雷达、定位、
  全景和 SCAN 未重启。

## 2026-12-23 自主导航禁止原地反复旋转

- 现场“找到饮水机”日志中，VLM 连续 12 轮以“当前全景未见目标”为
  理由返回旋转，机械狗在同一位置反复转圈。根因是当前全景已经覆盖完整
  360 度，旋转不会扩大观测范围；原流程既没有记录同位置连续旋转次数，
  也没有在预算耗尽后强制模型改为移动探索。
- 自主导航现在按“同位置连续旋转次数”和“累计旋转角度”双重计数，
  默认任一达到 1 次或 120 度即耗尽。只有机械狗实际平移超过 0.35 米后，
  或在开始新任务/取消任务时，预算才重置；单纯旋转不会补充预算。
- 提示词明确解释 360 度全景与朝向的关系：全景暂时看不到目标时，优先在
  几何全局 BEV 选择能离开当前位置的未探索道路；旋转只用于对准已确认的
  下一段道路。提示词同时禁止正反旋转抵消，并删除“候选全被历史过滤时
  返回 rotate”的冲突指令。
- 程序加入不依赖模型服从的硬约束。旋转预算耗尽后，若 VLM 在首轮或
  二次纠错后仍返回 `rotate`/`look_around`/未可行原因，程序会取消该
  旋转并替换为已通过历史过滤的 H#/P# 安全候选；若离散候选为空，则从
  当前几何全局 BEV 采样避开最近已访问目标、机器人连通、满足障碍净空的
  自由点，交由原有连通性、BEV A* 和 SCAN 碰撞检查继续验证。
- 若几何地图确实不存在任何可安全离开当前位置的连通点，程序拒绝继续
  原地旋转并明确报错，不再让任务无限循环。自动状态发布新增当前旋转
  次数、累计角度、上限和是否耗尽字段，启动脚本支持
  `SCAN_AGENT_MAX_CONSECUTIVE_ROTATIONS` 与
  `SCAN_AGENT_MAX_CONSECUTIVE_ROTATION_DEG` 覆盖默认预算。
- 新增回归覆盖预算耗尽与移动后重置、提示词约束、历史候选跳过、几何
  自由探索点生成，以及 VLM 超限仍返回旋转时被安全探索路线替换。
- 相关 Python 回归共 `193 passed`，`scan_planner` 编译成功；仅热重启
  VLM 节点后现场命令已确认加载默认预算“1 次 / 120 度”，Go2 桥接、
  全景、BEV 和 SCAN 进程无需重启。

## 2026-12-23 修复 VLM 几何地图贴边点误报查询失败

- 现场“找到饮水机”的 VLM 服务、图像输入和模型 JSON 均正常；失败原因是
  两轮自由选点分别为 `(0.55, 0.48)`、`(0.52, 0.48)`，虽然位于机器人
  连通的浅灰色路面，但都未满足 `0.28 m` 障碍净空，第二次仍失败后被通用
  异常处理显示为“VLM 查询异常”。
- 几何全局 BEV 自由点校验现在支持同一连通路面内的有限安全吸附：选中点
  必须首先位于可通行且与机器人连通的区域；只有净空不足时才沿该连通
  组件搜索最近满足净空要求的点，默认最大移动 `0.75 m`，不会跳过障碍、
  未知区或跳到另一连通分量。吸附后仍重新检查机器人距离、语义净空、
  全局 A* 路径和最终 SCAN 安全约束。
- `validate_hsgm_free_point` 的连通分量距离变换增加不可通行外边距，避免
  当整张地图都被标为可通行时错误地把图像边界算成无限净空；返回结果同时
  记录 VLM 原始请求坐标、实际吸附坐标、吸附距离和是否发生吸附。
- 自主导航提示词继续要求优先选道路中部，并明确程序只会在同一连通路面内
  做小范围安全吸附；纠错提示会在净空不足时要求模型不要只做极小修正。
- 新增回归覆盖连通路面贴边点击自动吸附、默认不吸附时仍拒绝、自动吸附后
  的 Agent 全局 A* 路径以及既有障碍/断连/语义拒绝规则。

## 2026-12-23 VLM 全景道路涂色解释约束

- 全景道路掩膜存在时，VLM 图像标签现在带有明确的
  `PANORAMA ROAD PAINT` 标记。所有 VLM 请求统一经过本地 `query_json()`
  包装器；检测到该标记后，会在最终提示词末尾追加固定的
  “全景叠加层解释（必须遵守）”规则，不依赖各个工作流自行拼接，也不会
  被子任务、分解和自主导航流程覆盖。
- 规则明确说明半透明绿色涂色与绿色轮廓是系统后处理生成的地面、道路、
  人行道和小径语义可视化，不是真实物体、障碍、颜色变化或新增地形，也
  不是已确认可通行区域。VLM 必须透过绿色层观察原始场景，不得让覆盖色
  改变对材质、边界、障碍和物体类别的判断。
- 规则同时重申：绿色既不能否决真实障碍，也不能证明可以通行；青色候选
  编号、目标框和方向线仍是有效信息；最终路线判断继续以当前雷达、融合
  局部 BEV、全局 BEV 语义和 SCAN 安全约束为准。
- 新增回归覆盖规则仅在带道路标记的全景请求中注入、重复调用不重复追加，
  以及统一 `query_json()` 在请求发出前应用最终提示词。

## 2026-12-23 修复全景候选点跨线程闪烁

- 根因是轻量道路叠图线程按约 5 Hz 发布新全景，而完整融合候选约
  1 Hz 才重算；新帧与缓存候选帧号不一致时，原实现直接清空候选，导致
  候选反复从有到无。
- 现在为候选保存已确认的世界平面位置。新全景到达而完整候选仍在重算时，
  只在默认 `2.0 s` 的短窗口内承载上一次已确认候选：机械狗静止时保持原
  机器人坐标和候选位置；真实运动时先由当前里程计变换回机器人坐标，再
  重投影到新全景。ID、安全净空和其他融合字段保持不变，新候选刷新完成后
  立即替换；过期或无法转换的候选仍按失败关闭清空。
- 发送给 VLM 的全景仍由 `snapshot_live_panorama_candidates()` 强制生成
  当前帧候选，不使用只有显示层才使用的承载结果。
- 新增回归覆盖候选跨平移/旋转重投影、距离上限和道路叠图连续绘制。真机
  修复前 22 帧中候选像素反复出现 `0/537/1449` 交替；修复后连续 8 秒
  `45` 帧的缺失帧为 `0`，全程保持同一候选及位置，最大质心漂移
  `0.00 px`。

## 2026-12-23 全景可通行路面实时语义着色

- VLM 节点的全景叠加链路新增独立 SegFormer-B0 ADE20K CPU 分割线程，
  只把 `floor`、`road`、`sidewalk`、`path` 四类语义概率达到阈值的区域
  涂成半透明绿色并描出边界。该颜色同时写入 RViz 的
  `/go2/panorama/vlm_candidate_overlay` 和发送给 VLM 的当前全景图，候选
  编号、选中点、目标框、方向网格和文字仍绘制在道路颜色之上。
- 为适配没有 CUDA 的工作站并避免拖慢导航，推理使用
  `384×384` 单线程 ONNX Runtime。实测一次预处理、推理、语义概率聚合、
  形态学清理和全景掩膜生成约 `0.144 s`，约 `6.97 Hz`；后台线程最短
  间隔默认 `0.20 s`，即最多约 `5 Hz`。
- 分割采用容量为 1 的最新帧队列：推理期间新全景只覆盖等待项，不累积
  旧帧。掩膜以源帧单调时间检查，默认超过 `0.75 s` 自动隐藏；全景时间戳
  回退时也不会叠加未来掩膜。模型缺失、ONNX Runtime 缺失或推理异常只记录
  告警并继续运行全景、VLM、雷达、BEV 和 SCAN，不阻塞主链路。
- 路面叠图由独立轻量线程刷新，不再等待候选和融合 BEV 的耗时计算。若当前
  帧还没有新候选，轻量叠图只发布绿色分割、不会把上一帧候选错误贴到新
  画面上；候选刷新完成后仍由原线程原子补发。真机探针连续 8 秒收到
  `47` 帧，约 `6.01 Hz`，绿色路面像素约占画面的 `31.1%`。
- 绿色区域被明确标记为视觉语义辅助，不是已确认可通行区域。VLM 图像
  标签明确要求继续依据当前 LiDAR、融合局部 BEV、几何全局 BEV 和 SCAN
  安全层，禁止仅凭绿色像素选择目标。
- 新增 `tools/setup_panorama_road_segmentation.sh` 用于从镜像下载
  `optimum/segformer-b0-finetuned-ade-512-512` ONNX 并安装本地 CPU
  `onnxruntime==1.16.3`；模型与运行环境均位于已忽略目录，不提交二进制
  文件。启动脚本可用 `SCAN_PANORAMA_ROAD_SEGMENTATION=0` 关闭功能，并可
  调整输入尺寸、线程、阈值、最短间隔、掩膜帧龄和透明度。
- 新增回归覆盖模型预处理、四类路面概率聚合、阈值/缩放/形态学、只修改
  掩膜区域、候选点位于道路色之上、最新帧覆盖旧等待帧、过期/未来掩膜
  拒绝，以及模型异常不终止异步线程。

## 2026-12-23 自主 Agent 几何地图连续标点与 BEV 全局 A*

- 自主导航 Agent 除 `P#`/`H#` 离散候选外，新增
  `route_source="geometric"` 连续地图点。VLM 根据前置近景、当前全景、
  几何全局 BEV 和语义-几何全局 BEV 综合判断，在几何地图边框内返回
  `geometric_x`、`geometric_y`；坐标以地图边框归一化，不再只能从稀疏
  候选编号中选择。
- 程序对自由点执行失败关闭校验：点必须位于浅灰色确认可通行区域、属于
  机器人所在全局连通分量、与障碍至少保持默认 `0.28 m` 净空、距机器人
  `0.35～5.5 m`，并避开默认 `0.50 m` 内的累计语义物体。障碍、未知区、
  断开区域、路缘过近、越界或过远都会带原因拒绝并要求 VLM 重选一次。
- 通过几何安全校验的点还会进入项目已有的 `bev_astar.plan_bev_path`。
  A* 使用相同的障碍膨胀、未知区、通道净空和转弯代价生成全局路线；
  没有全局可行路径时同样不会发送给 SCAN。
- 自主导航执行 `geometric_global_click` 时，A* 简化航点按顺序逐个发给
  SCAN：机械狗到达中间点并停稳后自动继续下一个航点，最后停在 VLM
  标定的最终世界坐标。取消任务会立即清空尚未执行的 BEV 路线队列。
  `P#`/`H#` 继续保留为离散备选，前端近景、候选和历史记忆均可辅助
  VLM 判断连续标点。
- 新增回归覆盖自由地图点解析、连通性/障碍/语义净空/距离拒绝、与既有
  BEV A* 的集成、A* 航点队列顺序执行，以及原候选路径兼容性。

## 2026-12-23 统一“结束当前任务”按钮

- RViz 的 VLM 控制面板顶部新增始终可用的红色“结束当前任务”按钮。它不再
  等待当前动作自然完成，而是发布统一的 `/planning/task_cancel` 事件，并
  同时清理 BEV 待规划目标、分航点队列、局部路线状态和地图目标标记。
- Wi-Fi 桥把 `/planning/task_cancel` 作为可靠下行控制话题转发到 Go2。
  SCAN 规划器收到后清空当前目标、活动航点、恢复/重新规划计数和 Mission
  状态并回到 `WAIT_TARGET`；闭环控制器立即释放 VLM 暂停状态、丢弃旧轨迹，
  连续发布零速度使机械狗停车。若规划器在取消瞬间又产生一帧轨迹，规划器
  重新发布的取消信号会再次将其清除。
- 本机 VLM 节点订阅同一取消事件并递增任务版本号，立即结束自主导航、
  指令分解、子任务复查、候选查询、原地旋转、恢复后退和物体查找。旧查询
  线程即使稍后才收到模型响应，也会因版本号不匹配而丢弃，不能重新发布
  目标或覆盖已结束状态。点云/航点记录器的巡航队列同样监听该事件。
- 新增回归覆盖统一状态清理、VLM 旋转/后退零速度、迟到查询失效、桥接下行
  转发和长生命周期的既有 VLM 行为；相关 Python 回归 `84 passed`。

## 2026-12-23 自主导航三路观测闭环

- RViz 的“选点方式”改为“导航模式”，默认项为“自主导航”，启动按钮改为
  “开始自主导航”。提交自然语言指令时，后端无论之前处于哪种手动模式都会
  强制进入 `agent` 自主循环，先由 VLM 自动判断是否需要分解，再持续执行
  “观测、完成判定、选点/旋转/后退、停稳后复查”的闭环。
- 每一轮自主决策会同时发送四张图：前置近景补充、几何全局 BEV、
  几何-语义全局 BEV、当前 360 度全景。两张全局图由同一原始占据图、同一
  机器人位姿和同一时刻的候选集合重新渲染，确保世界坐标、底图和机器人朝向
  一致。
- 几何全局 BEV 不含物体类别，只表达固定世界坐标下的可通行、障碍、未知、
  连通性和真实历史轨迹；当前近距融合候选以 `P#` 同步投影到该图和当前全景。
  几何-语义全局 BEV 在相同几何上叠加跨帧 `S#` 类别/位置，并提供独立
  `H#` 候选。
- 提示词明确说明三类输入的含义和对应关系：全景提供当前真实外观及近景、
  侧后方盲区；几何图负责全局连通与可走空间；几何-语义图把门、椅子、设备
  等类别连接到全局位置。VLM 必须联合核验，全景中当前可见的遮挡可以否决
  历史候选，未知和障碍不可作为目标。
- 自主循环允许 VLM 返回 `mission_complete`、`rotate` 或 `backup`。
  旋转和后退在自主导航中自动执行，完成旋转后重新采集三路观测并继续规划；
  选点仍需经过真实候选编号校验，最终目标仍由 SCAN-Planner 执行。
- 新增回归覆盖：自然语言任务强制进入自主模式、分解请求包含三路核心观测、
  子任务完成检查包含三路核心观测、Agent 可分别选择 `H#`/`P#` 候选，以及
  VLM 旋转请求无需人工批准即可自动派发。

## 2026-12-23 修复校园网手动登录隧道

- 机械狗重启后，Go2 的 `go2-wlan1.service` 可能早于 USB
  AIC8800 驱动生成 `wlan0`，导致 `wlan1` 校园网接口没有创建。
- 工作站已启用 `192.168.76.1` 的 SSH ControlMaster 时，
  `ensure_go2_campus_login.sh` 的临时 `ssh -N -D` 会复用主连接并立即退出，
  脚本因此把实际仍有效的 SOCKS5 登录转发误判为启动失败。
- 手动登录隧道现在显式使用 `ControlMaster=no` 和 `ControlPath=none`，
  保持为本次登录独立的短生命周期 SSH 进程；登录成功后退出脚本会自动关闭
  隧道，不会改动工作站系统代理。
- 工作站桥接就绪判断改用客户端实际输出的
  `channel timestamps: native Go2 time`，与当前“状态通道 + UDP 点云通道”
  日志格式一致，避免真实数据已经恢复时仍因旧文案检查而中止启动。

## 2026-12-23 全景物体视觉框与地图投影解耦

- VLM 物体查找得到的全景归一化框现在先独立保存为当前会话的视觉目标；
  即使框底部射线没有命中可接受的地面范围、共享标定暂不可用或雷达坐标投影
  失败，RViz 的 `Panorama Candidates` 仍会持续把该框和类别标签画在实时全景
  上，不再把已经确认的视觉检测结果一并清除。
- 雷达地图投影仍保持失败关闭：只有地面投影、世界坐标变换和安全观察候选
  全部成功时，才会出现 `OBJECT`、`OBSERVE` 标记并解锁审批；视觉框存在本身
  不会发布 SCAN 目标。
- 世界坐标仍可可靠换算时，框继续随目标世界位姿重投影；否则使用 VLM 返回的
  当前全景源框作为可视化后备。开始新的查找、切换选点模式或清空目标会清除
  旧视觉框。
- 新增回归覆盖“蓝色塑料瓶”全景框在 LiDAR 地面投影失败时仍持续输出，
  以及物体查找失败但保留视觉框、不生成导航目标的完整流程。
- 物体框标签原先优先使用 `DroidSansFallbackFull`，该字体只有中文后备字形，
  导致同一标签中的 `TRACK`、数字和百分号显示为方框；标签字体现优先使用
  `NotoSansCJK-Bold.ttc` 的简体中文字库面（index 2），统一覆盖中文、英文、
  数字和符号，并增加混排字形回归检查。

## 2026-12-23 目标距离判定与近距免地图投影

- 现场“蓝色塑料瓶”的雷达投影问题不是相机框解析失败，而是桌面物体的几何
  歧义：框底射线穿过桌面后继续与地板求交，近处桌面目标可能被算成远处地板
  点，或在可接受距离内没有地板交点而被判为投影失败。原日志曾把约半米处的
  瓶子算成 `12.56 m`。
- 物体查找现在先测真实目标距离：将当前 `/LIO/clouds_lidar` 的 body 点云按
  共享等距柱状标定投影到全景，在 VLM 框内寻找最近的、有足够点数支持的
  深度簇；当前蓝色塑料瓶框内中位距离约 `0.5–0.6 m`。点云不可用时才依次使用
  VLM 返回的 `estimated_distance_m` 和原地面射线兜底，并明确记录来源。
- 新增 `SCAN_PANORAMA_TARGET_NEAR_DISTANCE`，默认 `3.0 m`。估算距离不超过
  该阈值时直接返回“已找到”，保留实时全景框并清除地图观察状态，不调用
  地板投影、不生成 `OBJECT/OBSERVE`、不请求 SCAN 审批、不发布运动目标。
- 超过阈值的目标才继续生成雷达/全局 BEV 投影：使用目标方位和已测距离构造
  目标地面投影，不再只依赖框底与地板的交点；随后仍由当前融合局部 BEV 和
  Semantic-Geometric Global BEV 选择安全观察候选，等待 RViz 批准。
- 新增 LiDAR 框内距离、桌面/高处目标 range-bearing 投影、近距离跳过地图
  投影以及近距离物体查找完整返回行为的回归测试。
- 重启后现场复测“蓝色塑料瓶”得到 `0.586 m`、
  `distance_source=lidar_panorama_bbox`；返回 `found=true`、
  `approval_required=false`、`observation_goal=null`，实时全景框仍正常
  绘制，未发布任何 SCAN 目标。
- RViz 审批面板原先只根据 `walkable=false` 推断“没有安全可达观察点”，
  因而会把近距离分支的正确成功结果覆盖成旧提示。面板现在优先识别
  `current_safe_observation=true` / `near_target_already_observed`，明确
  显示“已找到，当前已处于安全可达观测点，无需发送导航目标”。

## 2026-12-23 机械狗运动后清除过期全景框

- 批准并发布 SCAN 目标时立即清除当前会话的全景目标框，避免机械狗开始移动、
  全景画面已经变化后仍显示旧位置的框。
- 原地旋转和恢复后退在动作真正启动时同样清除；即使机械狗由 RViz
  `2D Goal Pose`、遥控器或其他节点驱动，里程计检测到真实平移/转向后也会
  自动清除旧框。静止里程计漂移仍受原有滞回门限制，不会误清目标。
- 近距离目标没有获批运动时仍保留检测框；只有开始移动或用户发起新查找、
  切换模式、清空目标时才消失。

## 2026-12-22 修复无线链路造成的里程计超时、点云卡顿与 RViz 不流畅

- 现场定位到旧 AIC USB 无线网卡运行中会触发驱动
  `rwnx_close` 告警并反复 USB 重枚举；重枚举期间桥接客户端因
  `recv_exact` 无限等待旧 socket，表现为数秒收不到点云/里程计。更换网卡
  后新链路协商为 `108–150 Mb/s`、信号约 `-53 dBm`，省电关闭，20 次测速
  0 丢包。
- Wi-Fi 桥接把点云与状态拆开：状态、里程计、TF、路径和下行控制走可靠
  TCP `9000`，实时雷达扫描 `/LIO/clouds_lidar` 走独立 UDP `9001`。
  原来的占据栅格 `/grid_map/occupancy` 和障碍膨胀栅格
  `/grid_map/occupancy_inflate` 恢复显示；两者均压缩后走可靠 TCP `9001`
  重通道，避免 88k 点的膨胀栅格因一个 UDP 分片丢失而整帧消失，同时不占用
  状态通道。TCP `9001` 仍可作为全部重话题的兼容回退。
- 点云在 Go2 侧单次 zlib 压缩后按不超过 1200 字节拆片，携带帧序号、
  分片序号、分片总数和整帧大小；工作站只重组完整帧，缺片时丢弃当前帧，
  不会阻塞里程计或下一帧。UDP 客户端每 2 秒续订，服务端 8 秒无续订后
  释放对应 ROS subscription。收发 UDP socket 请求 4 MB 缓冲区以吸收无线
  突发，实际值受系统 `rmem_max`/`wmem_max` 限制。
- TCP 状态通道和 TCP 回退通道保留 12 秒空闲看门狗；底层 socket 超时
  不再无限吞掉，网卡重置或链路断流后会自动重连并清理对应队列。
- RViz 的 `/LIO/clouds_lidar` 从 `FlatColor` 纯白改为按 `Z` 轴高度着色的
  `AxisColor` Rainbow 显示，保留当前雷达点云，地面与不同高度障碍物可明显
  区分；两路重复的旧占据栅格仍保持关闭。
- `/LIO/clouds_lidar` 保持原始 5 Hz，不再因 `0.25 s` 限流恰好隔帧丢弃；
  改为 `0.18 s` 阈值，并在 Go2 单次 zlib 压缩后同时分发给客户端。
- 默认 `SCAN_BRIDGE_TOPICS=rviz` 保留 15 类，重新包含
  `/grid_map/occupancy` 与 `/grid_map/occupancy_inflate`。实测占用栅格
  1741 点，原始约 28 KB、压缩约 6.8 KB；膨胀栅格 87799 点，原始约 1.4 MB、
  压缩约 255 KB。RViz 的 `Occupancy` 和 `Inflated Occupancy` 重新启用，
  保留填充占用和障碍膨胀效果；当前实时雷达点云继续按高度显示。
- Go2 前置相机常驻采集由 15 Hz 降到 8 Hz，保持 1280×720 标定分辨率；
  工作站仍按 5 Hz 发布，YOLO 仍按 2.5 Hz 检测。低状态推送由 30 Hz 降到
  5 Hz，电池接口仍按 1 Hz 查询。VLM 全景候选叠图周期由 `0.15 s` 调到
  `0.25 s`，保留实时更新并降低单核占用。
- 新网卡和双 TCP 通道阶段曾实测 `/LIO/clouds_lidar` 与
  `/LIO/odom_vehicle` 均为 `5.01 Hz`；继续改为 UDP 点云后，当前工作站实测
  完整雷达帧约 `4.34 Hz`、里程计 `5.13 Hz`，缺片只丢弃单帧而不会阻塞状态
  链路。RViz 抓图确认点云已按高度显示多色，前置相机、全景图和点云同时更新。
- 双雷达链路复核正常：`go2-l1`、`go2-livox` 和 `go2-lio-bridge` 均为
  active；L1 `/utlidar/cloud_base` 约 `15 Hz`、每帧约 `1219` 点，桥接日志
  每秒合并约 `1200～1500` 点，输出 `/LIO/clouds_lidar` 融合帧约 `4900` 点。
- A4000 当前把全景输出从 legacy TCP 切换为 `SUPF` v3 JPEG-over-UDP：
  96 字节帧头包含序号、分片号、分片总数、整帧大小和时间戳，后续为不超过
  1200 字节的 JPEG 分片。工作站中继新增自动协议探测，TCP 不监听时自动发送
  `SUPF` 订阅包并重组 UDP 完整帧，同时保留旧 TCP 兼容。
- 重启全景中继后连续 4 秒收到 `21` 帧且 `21` 个图片哈希均不同，约
  `5.44 Hz`；A4000 源时间戳与工作站时钟相差约 `0.07 s`，RViz 的全景、
  候选点叠图和 VLM 输入已恢复实时变化。

## 2026-12-22 当前全景物体查找与安全观察审批

- RViz 的 VLM 面板新增“寻找物体”输入框和“查找并标记”按钮。按钮通过
  `/go2/vlm_approval` 发送
  `{"command":"find_object","object_name":"饮水机"}`；面板有独立结果显示，
  不再把物体查找混入普通选路指令。
- 每次点击只在后台抓取一张通过 `panorama_max_age` 检查的当前全景图发送
  给 VLM，并要求严格返回 `object_exists`、`answer`、`confidence` 和
  可选 `detected_target.bbox_norm`。模型必须区分编号和相似类别；不存在的
  结果不得附带检测框。
- 程序对响应执行一致性检查：`object_exists=false` 若同时伪造可用的检测框
  会直接判为无效；`object_exists=true` 必须带与查询名称一致的有效全景框，
  且置信度不得低于 `SCAN_PANORAMA_TARGET_MIN_CONFIDENCE`。置信度不足时显示
  “无法确认”，不会误报“不存在”或“存在”。
- 存在的目标继续使用共享全景标定，把框底中心反投影到当前地面并转换到
  LiDAR 世界坐标。程序只把已经由当前融合局部 BEV 或
  Semantic-Geometric Global BEV 验证的候选点作为观察终点，默认保持
  `1.10 m` 观察距离和 `0.70 m` 目标净空；目标本体不会直接作为 SCAN 目标。
- 找到目标且存在安全观察点时，RViz 同时显示红色 `OBJECT`、绿色
  `OBSERVE` 及两者连线，全景叠加层绘制目标框。结果锁定后必须由用户点击
  “批准并前往观察”，复用现有 `approve` 命令才会向 SCAN 发布观察点。
- 当前全景过期、VLM 响应无效、投影失败、里程计缺失或没有安全可达候选时
  全部按失败关闭处理：不启用批准按钮、不发布 SCAN 目标。自动指令导航或
  VLM 查询正在运行时拒绝并发查找。
- 新增解析、后台查找、无目标、无安全点和“批准前不发布目标”的回归测试。
  `colcon build --packages-select scan_planner --symlink-install` 通过，
  当前本地回归为 `151 passed`；工作站 VLM 节点和 RViz 已重启加载新接口。
- 现场复启时发现 Google `connectivitycheck.gstatic.com` 在校园网链路中
  超时，但 Go2 的 `wlan1` 实际已经在线。校园网探测默认地址改为中国网络
  可访问的 `http://connect.rom.miui.com/generate_204`；已验证 Go2 返回
  `204`，自动认证流程可正常继续，并在启动时同步更新 Go2 常驻认证脚本。

## 2026-12-22 借鉴 Astra 的局部点云、候选与全景对应

- 直接复用同一台 Go2 在 Astra 中使用的共享全景标定
  `~/SuperMap/calibration_panorama.yaml`：`1920×960` 等距柱状投影、
  `360°×180°` 视场、原始外参矩阵和约 `0.393°` 的车体前向校准旋转。
  节点还读取当前 `base <- body` TF 并左乘到外参矩阵，使候选的机器人
  `base` 坐标和 Astra 的全景投影约定一致。标定文件不可用时才退回原来的
  相机高度/地平线公式。
- `/LIO/clouds_lidar` 的 `cloud_registered_body` 点不再被错误地当作
  `base` 平面点直接投影。`bev_map_node` 和 VLM 融合快照都通过当前
  `base <- body` TF 将其转换到 `base`，消除了 IMU 安装俯仰导致的局部
  BEV 旋转。实时点云验证中转换后的地面高度约为 `-0.42 m`。
- 双雷达局部点云证据改用 Astra 的 Go2 参数和稳健地面平面拟合：
  `ground_fit_radius=3.0 m`、`ground_fit_tolerance=0.03 m`、
  `ground_min/max_below_body=0.18/0.85 m`、最大倾斜 `25°`；
  `obstacle_min/max_height=0.12/1.20 m`、可见高度
  `-0.10～1.20 m`、自车过滤半径 `0.28 m`。128 次确定性 RANSAC
  后再用 SVD 精修平面；稀疏帧仍保留原高度众数回退。
- 点云可见区按 Astra 的射线方式统计，但只作为候选置信度的软证据：
  每 `1°` 方位保留最远可见回波并从机器人中心绘制可见射线。稀疏单帧
  射线不会修改稳定道路/障碍轮廓，也不会绕过现有安全障碍检查。
- 候选引入 Astra CLASH 风格的确定性 K-means++ 导航区中心：
  `K=10`、固定种子 `42`、最多 `64` 次迭代、最多采样 `4000` 个
  安全连通像素。中心只用于修正固定 `45°` 扇区内的推荐距离，不改变
  扇区承担的朝向，因此不会破坏八方向覆盖。固定扇区、真实分支聚类、
  每个窄分支一个候选、开放方向分别保留和最高 `12` 个安全上限保持
  不变。
- 候选安全参数改用 Astra 同机参数：机器人净空 `0.18 m`、
  候选距离 `0.35～2.95 m`、最小间距 `0.60 m`。SCAN-Planner 仍负责
  最终碰撞检查。已确认候选与新提案保持四帧连续确认、静止位置锁定、
  分支拆分四帧释放和短时源缺失保留等抗闪规则。
- 融合候选投影到全景图时使用完整三维地面点
  `[forward_m, left_m, local_z_m]`：
  先应用共享外参得到光学坐标，再用方位和仰角投影到等距柱状图；
  同时应用 Astra 的前向像素对齐。`local_z_m` 由当前 RANSAC 地面平面
  在每个候选位置计算，不再假设所有地面都在固定高度。左右接缝附近的
  候选圆点会同时画到图像两侧，避免从后方切换时标记突然消失。
- 回归新增覆盖：倾斜地面 RANSAC/可见射线、自车点过滤、确定性
  K-means 引导、`body -> base` 点云变换、共享 YAML 标定解析、
  三维全景投影、ID 保持和跨接缝绘制。相关回归 `116 passed`。
- 用当前实时双雷达点云、实时局部 BEV 和实时里程计验证，一帧融合成功：
  RANSAC 找到 `1176` 个内点、地面平面法向基本朝上、生成 `5` 个候选，
  全部带 K-means 引导和逐点地面高度；首帧（含全景地面分析）约
  `151 ms`，其中雷达平面/可见射线约 `29 ms`。本轮验证时全景相机未
  开启，A4000 返回超过十分钟的旧帧，中继按既有安全规则丢弃，因此
  全景投影使用同标定几何的合成图验证，未把旧帧当作当前画面。

## 2026-12-21 重命名 Semantic-Geometric Global BEV

- 用户可见名称 “HSGM Global BEV” 统一改为英文
  **Semantic-Geometric Global BEV**。地图顶部标题使用
  `SEMANTIC-GEOMETRIC GLOBAL BEV`；VLM 图像标签、RViz 选点模式、自主
  Agent 提示、审批面板和 BEV Viewer 使用完整英文名称。
- 几何视图继续叫 `GEOMETRIC GLOBAL BEV`。ROS 话题名 `hsgm_*`、脚本名、
  Python 内部变量和 `H#` 候选编号保持兼容，避免影响现有启动脚本和地图
  数据链路。

## 2026-12-21 融合局部 BEV 候选抗闪烁

- 现场确认剩余的候选闪烁不是地图刷新周期造成的。局部融合图中确有
  `5` 个可通行方向，但此前相邻扇区会对同一片道路给出两个点，而且系统把
  `0.03 m/s` 的静止里程计漂移误判为运动，临时关闭全部候选稳定逻辑，导致
  候选数量在 `3` 与 `5` 之间切换。
- 候选生成仍使用固定 `8` 个 `45°` 方向扇区，每个扇区最多一个提案，但
  最终数量不再固定为 5。稳定器之后执行近端真实分支聚类：取机器人周围
  `0.84–1.10 m` 的稳定可达环形区域，按其中的连通开口分配候选。窄开口
  （角度跨度小于 `120°`）只保留一个最高优先级代表；开放区域（跨度至少
  `120°`）继续保留每个不同方向扇区，避免把一片开放道路误合并成一个点。
- 当前场景中左后方两个相邻扇区落入同一个窄开口，因此自动合并为 1 个，
  右侧、右前、正前、左前仍在开放开口内，合计仍是用户要求的 `5` 个；如果
  存在更多彼此分离的真实开口，会保留 6、7 直到 12 个候选。
  `SCAN_FUSED_CANDIDATE_MAX_COUNT` 默认改为 `12`，只作为异常数据下的安全
  上限，不再把第 6 个真实分支截掉。
- `FusedCandidateStabilizer` 在机械狗静止时使用四帧连续安全确认。新候选
  必须连续四帧均有当前局部安全支持；只要其中一帧不支持，确认历史就清零。
  已确认候选的位置被锁定，局部净空、连通分量或 Semantic-Geometric 补位
  暂时波动时保留最多 `3.0 s`；连续至少 `5` 帧且 `2.8 s` 仍不支持才撤点。
  当前局部稳定 BEV 障碍仍然立即硬删除，候选不会换到已知障碍上。
- 已通过几何与当前局部检验的 Semantic-Geometric 兜底点在局部自由区短暂
  缺失时不再立即硬删除，而是进入相同的支持宽限；新兜底点仍必须处于当前
  局部 `free_mask` 且不得命中当前障碍，避免把全局历史图中的未知/障碍点
  重新带回画面。
- Geometric Global BEV 的障碍只在候选进入稳定器之前用于筛选当前提案，
  不再在稳定器之后第二次硬删除已确认候选。这样全局历史图与当前局部图
  短暂不一致时不会先删点、再等新点确认；全局障碍仍会阻止新候选进入，
  当前局部稳定障碍和 SCAN 最终碰撞检查仍拥有即时安全否决权。
- 里程计运动判定新增启停滞回：静止漂移速度约 `0.03–0.04 m/s` 时不再
  触发移动；真实平移超过 `0.08 m/s` 或转向超过 `0.12 rad/s` 才进入运动
  状态，并分别降到 `0.05 m/s`、`0.08 rad/s` 以下才退出。运动状态仍关闭
  位置锁定，让候选即时跟随当前帧，但不会再因定位噪声误关稳定器。
- 短时缺少全景、LiDAR 或局部 BEV 时，稳定器不再立即清空确认状态，而是
  保留已建立候选项最长 `3.0 s`；这段宽限内重新恢复当前帧时继续锁定原
  像素，并在同一宽限内保留上一张已经验证的完整融合图，避免短帧源间隔
  让 RViz 在正常图和 `WAITING CURRENT` 之间闪切。元数据仍把
  `ready=False` 并记录 `display_hold_age_s`；超过期限后明确显示等待状态，
  不会把旧地图伪装成当前地图。
- 离线回归用早期现场的五方向掩码重放：在一侧人工加入同分支重复提案后，
  最终仍稳定为 `5` 个真实方向；合成 `7` 条彼此分离的分支时保留 `7` 个，
  合成 `13` 条分支时由安全上限截为 `12` 个。分支被单帧噪声错误拆开时不会
  立即增加候选，必须连续 `4` 帧确认拆分后第二个候选才会重新出现。
- 清场后的最新版实机连续采样 `152` 个融合 BEV 发布帧（约 `40 s`）。当前
  机械狗朝向对应两个真实主要开口，约 `3.9 s` 完成就绪后的 `122` 个连续
  稳定帧始终恰好显示 `2` 个候选，数量没有切换、候选像素位置切换 `0` 次。
  这组现场数据也确认候选数不再被强制补齐或限制为 `5`：两个真实方向就是
  `2` 个，更多真实方向按同一聚类逻辑保留。融合地图本身仍由当前全景、
  LiDAR 和局部 BEV 逐帧重建，不引入历史地图；仅有候选叠加层保留短时确认
  状态。

## 2026-12-21 岔路口左右分支候选恢复

- 现场问题不是局部融合图没有路：局部稳定连通域约有 `1.2–1.3 万` 个像素，
  可以稳定选出右侧 `(248,154)`、左侧 `(69,129)` 等安全提案。真正原因是
  这些提案随后全部被 Geometric Global BEV 的 `0.45 m` 历史净空门拒绝。
- 当前实测局部 BEV 分辨率约 `2.8 cm`，历史全局 BEV 分辨率约 `2.3 cm`；
  两者在岔路口边界、道路轮廓和地图更新时间上存在差异。局部当前帧已经证明
  `0.45 m` 安全净空后，又在历史全局图上按同样 `0.45 m` 方形净空重复否决，
  会把原本可走的整个左右方向都删掉。
- VLM 节点现在先把 Geometric Global BEV 的已知障碍投影到机器人局部网格，
  形成全局引导采样掩膜，再在“当前稳定连通自由区 ∩ 全局障碍安全区”内重新
  选择每个方向扇区的候选。若原首选点靠近全局旧障碍，会在同一分支内改选
  更靠里的安全点，而不是删除整个方向。这里不再额外要求历史全局图自身
  在岔路中间保持连通，因为当前局部稳定连通域已经证明当前可达性；全局图
  只负责排除候选落点附近的已知障碍。
- 当前局部融合图仍是机器人完整 `0.45 m` 净空的唯一负责人；全局图只确认
  候选没有被已知障碍直接占据，使用独立默认值 `0.10 m`，对应全局像素量化
  和少量地图误差。全局未知前沿仍允许，全局图视野外、缺失或过期仍按失败
  关闭处理。该值可由 `SCAN_FUSED_GLOBAL_OBSTACLE_CLEARANCE` 调整。
- 当时固定 30° 扇区仍可能在同一宽分支上选到两个相邻点，末级曾使用拓扑分支聚合：
  在机器人周围去掉默认约 `0.84 m` 的圆盘后，如果剩余可达区分成多个连通
  分支，则每个物理分支只保留一个优先级最高的候选；开放空间仍保持环形连通，
  因此不会误删多方向候选。该规则会合并同一分支的融合点和 Semantic-Geometric
  兜底点，保留当前融合主候选。该动态切分会随单帧连通性变化，现已被上方
  “固定方向扇区采样、按真实连通分支聚合，最多 12 个候选”的方案取代。
- 实际重启验证中，岔路口现在稳定显示左侧 `#8` 候选 `(82,105)` 和右侧
  `#4` 候选 `(219,150)`。连续采样 58 个融合 BEV 发布帧，全部恰好保留
  这两个候选，没有空帧、单侧消失或位置跳动，VLM 可以明确选择左走或右走。

## 2026-12-21 全景旧帧卡住恢复

- 启动时 A4000 曾向工作站返回一张 `host_ns` 比当前时间早约
  `41000 s` 的缓存全景帧。`panorama_camera_relay.py` 当时没有检查源帧龄，
  直接把旧帧发布到 RViz，随后相机开启时用户会看到长期不变化的旧画面。
- 中继新增 `panorama_source_age_s()` 和
  `SCAN_PANORAMA_MAX_SOURCE_AGE` 上限，默认 `5.0 s`。超过上限的旧帧、
  缺失时间戳或非法时间戳会被丢弃并限频告警，不进入
  `/go2/panorama/image_raw`，直到 A4000 返回真实新帧。
- 现场实测恢复后 A4000 `/health` 为 `status=ok`、`streaming=true`、
  `panorama_output_fps=7`；压缩帧约 6 Hz 且每帧哈希变化，A4000
  `media_ms` 每帧递增约 167 ms，VLM 叠加图约 2.5 Hz 更新。重启中继和
  RViz 后会丢弃旧图像显示并重新订阅实时叠图。
- 工作站到 A4000 的校园 Wi-Fi 直连会偶发 TCP 超时或关闭，使最后一张
  实时图停留在 RViz。全景中继现在默认在 `1.0 s` 收帧超时或连续
  `3` 帧源龄超限时，切换到已建立的 `127.0.0.1:19997` SSH 隧道；通道
  故障时自动往返切换，并在 `0.5 s` 后重连。直连和 SSH 隧道实测均为
  `6.3–6.4 Hz`、10 秒无断流，最大帧间隔分别为 `0.37 s` 和
  `0.25 s`。

## 2026-12-20 Geometric Global BEV 实际行进轨迹

- 修复 Geometric Global BEV 将相邻已批准选点直接连线的错误展示。旧的
  `HISTORY` 折线可能跨过桌脚、墙或其他障碍，因为它只连接相隔数米的
  目标点，并不知道机械狗实际走过的路径。
- VLM 节点的里程计回调现在持续记录 `/LIO/odom_vehicle` 的世界坐标实测
  轨迹。相邻记录至少间隔 `0.08 m`，既保留拐弯形状又控制点数和渲染开销；
  单次相邻里程计位移超过 `0.35 m` 时视为数据间隙或定位跳变，建立新
  segment 并在图上断线；相邻里程计时间戳间隔超过 `1.0 s` 时也主动断线，
  不在跳变或数据缺失前后补画穿过障碍的直线。
- 实际轨迹最多保留最近 `4096` 个样本，仅保存在 VLM 进程内。每个样本
  记录顺序号、segment、是否连接前一点、世界坐标和里程计时间戳，不写入
  磁盘，也不作为障碍、可通行性或 SCAN 碰撞判断依据。
- 渲染器只连接同一 segment 内且
  `connected_from_previous=true` 的相邻实测点；实际轨迹默认不逐点绘制
  大圆点，避免密集采样形成粗重色块，只保留连续折线和最新位置标记。
  `trajectory_length_m` 只累计真实连接段，并新增
  `trajectory_segment_count`。
- `spatial_memory` 仍单独记录已批准选点，用于 VLM 提示词和防重复选点；
  它不再被当作路径显示。Geometric Global BEV 元数据新增
  `trajectory_source=odometry_actual_path` 和
  `trajectory_session_only=true`，避免把实际轨迹和选点历史混淆。

## 2026-12-20 移除 GPS/GNSS 功能

- 删除独立的 `gps_status_node.py` 和对应测试，不再解析 Go2 的 `/gnss`
  字符串，也不再发布 `/go2/gps/fix` 或 `/go2/gps/status`。
- `scan_wifi_bridge.py` 的上行话题表已删除 `/gnss`，因此默认桥接和
  `--topics all` 都不会再订阅该话题。
- `start_scan_stack.sh` 不再启动 GPS 状态节点，`stop_scan_stack.sh` 不再
  管理该进程；RViz 审批面板删除 GPS 状态栏、`/go2/gps/status` 订阅和
  状态解析逻辑。
- 项目启动依赖不再安装 GPS 脚本。LIO 里程计、地图重定位、SCAN 规划与
  VLM/BEV 功能保持不变，不使用 GPS 作为定位或导航输入。

## 2026-12-20 自主导航闭环抑制与 VLM 决策诊断

- 现场日志显示，“找到白色大门”时自主 Agent 的四个已发布目标在约
  `[5.08, 0.00]` 与 `[2.22, 0.08]` 两处附近交替，证明旧版空间记忆只
  进入提示词，没有从算法候选集合中阻止重新选择已到达点。
- 空间记忆现在会在机械狗停稳后按里程计记录 `reached=true`。Agent 每次
  查询还会用当前机器人位置复检最近 `8` 个历史目标；距最近已到达目标
  不超过默认 `0.75 m` 的历史点视为已访问。
- 如果 Semantic-Geometric 或全景候选中仍有一个不与已访问区域重合的
  安全点，程序会从 Semantic-Geometric 和全景两组候选中删除与已访问
  目标相距不超过默认 `1.0 m` 的点，
  并在提示词中列出实际删除的编号。候选集合随后才叠加编号、生成图像并
  交给 VLM，模型不能再选一个已经不在图中的旧编号。
- 如果当前全部候选都落入最近已访问区域，程序会全部删除并把状态返回给
  VLM，要求 Agent 不再前往旧位置，而是原地旋转观察尚未覆盖的方向。
  这样即使当前画面只剩两个旧目标，也无法再次执行两点间往返；转向后的
  新画面会重新生成候选。过滤摘要写入
  `/vlm_pixel_shadow/auto_status` 的 `candidate_history_filter`。
- VLM thinking 默认重新开启（`SCAN_VLM_ENABLE_THINKING=1`，默认
  `reasoning_effort=low`）。模型返回的 `reasoning_content`、最终内容和
  解析后的 JSON 决策会同时写入节点日志并发布到
  `/vlm_pixel_shadow/vlm_reasoning`。RViz 审批面板新增“VLM 思考过程与
  决策”只读区域，按轮次显示这些信息。
- thinking token 与最终 JSON 共用 completion budget。开启 thinking 时，
  请求 token 上限默认至少提高到 `1024`，避免模型把预算全部用于思考而
  截断选点 JSON；可通过 `SCAN_VLM_THINKING_MAX_TOKENS` 调整。即使最终
  JSON 缺失或解析失败，已收到的推理内容也会保留到诊断日志。
- 现场第二轮查询在 thinking 开启时返回 `finish=length`、
  `content_chars=0`、`reasoning_chars=1606`，说明模型将 1024 tokens
  全部用于推理，没有余量输出选点 JSON。现改为默认关闭 thinking；
  执行框架仍保留日志、话题和 RViz 诊断区域，只有显式设置
  `SCAN_VLM_ENABLE_THINKING=1` 才开启。

## 2026-12-20 全局障碍复检、短程约束与三级候选保底

- 融合局部 BEV 候选现在必须同时满足四项条件：位于机器人当前连通的
  可通行分量内、当前距离变换净空达到默认 `0.45 m`、避开所有当前局部
  BEV/雷达安全障碍、世界坐标投影后通过 Geometric Global BEV 障碍复检。
- 全局复检当时直接读取 `/bev_map/global_image` 的已知障碍和道路边界，并在
  候选周围按同一 `0.45 m` 净空检查；2026-12-21 已改为全局引导重新采样，
  局部负责完整 `0.45 m` 净空，全局只按 `0.10 m` 确认偏离已知障碍核心，
  详见上方岔路口条目。命中全局已知障碍、位于全局图视野外或无法投影的
  候选仍会删除；全局未知前沿仍允许，但必须由当前帧融合证据证明可达。
- 为解决“有路但主候选为空”的问题，候选采用三级供给：第一层是当前帧
  融合且通过全局障碍复检的主候选；第二层用
  Semantic-Geometric Global BEV 已验证的
  全局候选补齐主候选缺失的方向扇区；第三层在前两层都没有点时，使用
  全景地面分割候选用作紧急兜底。补充点与主候选共享固定方向编号和间距
  约束，不覆盖已有主候选。
- Semantic-Geometric 补位点先从世界坐标转换到机械狗当前前向/左侧坐标，
  再投影回融合
  图和全景；补位前还会检查当前局部 BEV 与雷达安全障碍，命中当前障碍的
  Semantic-Geometric 点会被删除。全景紧急兜底不冒充经过完整几何验证的点，
  图片标签和 VLM 提示会明确列出 `SEMANTIC-GEOMETRIC GLOBAL FALLBACK` 与
  `PANORAMA-GROUND EMERGENCY` 编号，并要求 VLM 对后者只在画面确认道路
  连续无遮挡时使用。
- 全景输入解码现在独立于局部 BEV、雷达和定位新鲜度：即使局部融合因某路
  临时缺失或超时而进入 `WAITING CURRENT`，只要全景本身仍新鲜，后台仍会
  生成并投影 Semantic-Geometric 或全景地面补充候选。Agent 与全景选点模式可以使用这些
  候选；专用融合局部 BEV 模式仍要求当前局部融合图本身就绪。
- 候选稳定缓存把稳定道路连通性与原始 LiDAR 安全点分开处理；原始孤立
  回波不再直接驱动候选显示，短暂连通域/净空下降使用短时确认。2026-12-21
  的最终确认规则见上方抗闪烁条目。
- 融合局部 BEV 候选新增独立的最大距离配置
  `SCAN_FUSED_CANDIDATE_MAX_RANGE`，默认 `3.0 m`。目标仍优先取约
  `2.8 m`，但硬上限低于 SCAN 的 `5 m` 规划时域，减少单次远目标让机械狗
  先沿一条长路径启动、随后因新雷达帧重规划而掉头的情况。
- 发送给 VLM 的融合图说明和 Agent 提示明确区分主候选、Semantic-Geometric 补位和全景
  紧急兜底，并要求在任务和通道允许时优先选择当前方向可平滑延续的短程
  候选，避免无必要的后方选点和大角度掉头。Semantic-Geometric Global BEV 自己的 `H#`
  候选逻辑保持不变。

## 2026-12-20 行动选点历史空间记忆

- VLM 节点新增仅本次启动有效的 `spatial_memory`。记录入口放在
  `publish_goal()` 中，并且只在目标已经批准并发布到
  `/move_base_simple/goal` 后写入，因此人工审批和自主 Agent 自动审批
  使用同一份历史，尚未批准或仅被 VLM 选中的候选不会进入历史。
- 每个历史节点保存顺序号、世界坐标、选择时间、目标话题、目标/路线/选点
  来源、候选编号，以及距上一节点的平面距离。单次启动最多保留最近
  `512` 个节点；节点不写入磁盘，重启 VLM 后清空，也不作为占据地图或
  安全规划证据。
- Geometric Global BEV 的紫色 `HISTORY` 现在只绘制里程计实际轨迹，
  不再连接已批准选点。图外轨迹点不绘制，但仍保留在元数据的
  `trajectory`、`trajectory_count`、`trajectory_in_view_count` 和
  `trajectory_length_m` 中。已批准选点仍单独保存在 `spatial_memory`，
  元数据标记其来源为 `approved_navigation_goals`。
- 历史轨迹只叠加在 Geometric Global BEV；Semantic-Geometric Global BEV 的语义和候选
  逻辑保持不变，当前帧融合局部 BEV 仍不读取任何历史图或历史道路。
- 每次 VLM 查询都会把历史点换算为相对机器人当前位置与朝向的前向/左侧
  坐标。最近 10 个点完整提供，更早的点按顺序等间隔抽样，并同时提供节点
  总数和选点路径长度，避免提示词随长距离导航线性膨胀。提示词明确说明
  选点历史不保证实际到达，也不代表实际轨迹或当前占据证据；
  VLM 可在符合用户任务时优先进入尚未被轨迹覆盖的可通行区域，但当前帧
  融合地图、Semantic-Geometric 地图、雷达和相机的安全约束始终优先。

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
  通道净宽和稳定展示障碍/独立安全障碍检查，再按固定方向扇区生成
  稀疏代表点；每个扇区保留多个不同距离的备选后再统一筛选，避免相邻方向
  因单点评分过近而消失。最终候选默认满足 `0.45 m` 净空、`3.0 m` 最大
  距离和 `0.8 m` 最小间距，不沿道路边缘密集铺点，编号绑定固定方向扇区。
  当前默认方向宽度为 `45°`（共 `8` 个扇区），取代早期 `30°`（`12` 个）
  设置。
- 静止时，当前连通自由区和净空仍能确认的候选保持原位置，不因单帧评分
  变化而跳动；孤立 LiDAR 安全点和短暂连通域下降使用短时确认，稳定障碍
  仍立即删除，机械狗真实运动时关闭保持。保持器不保存历史融合地图，所有点仍
  由当前帧安全区域和障碍掩码重新验证；Geometric Global BEV 用于筛选新提案，
  不在稳定后重复硬删除已确认的当前局部安全点。
- 全景地面投影使用当前 Insta360 安装的地平线比例 `0.60`，并继续按
  `0.45 m` 相机高度标定；投影候选与融合 BEV 使用同一组固定方向编号。
- 候选点先保存在融合 BEV 像素和机器人前向/左侧米制坐标中，再按 Insta360
  标定投影回全景，左侧到右侧连续编号。融合 BEV 与全景使用同一组编号；
  选中后继续经 TF 还原世界坐标，仍由 RViz 人工批准和 SCAN-Planner 最终
  规划、碰撞检查负责执行。
- 融合所需四路（全景、局部 BEV、激光、定位）分别检查当前帧龄，默认最大
  `0.85 s`。任一路缺失或过期时立即清空候选并重置稳定器，同时在融合图
  显示缺失源；不会沿用历史融合地图或未经当前帧验证的候选。
- VLM 节点持续发布 `/vlm_pixel_shadow/fused_local_bev`，Semantic-Geometric 地图持续发布
  `/bev_map/hsgm_image`。独立 `bev_viewer.py` 窗口在同一画布默认显示
  当前帧融合局部 BEV，按 `M` 在两个主视图间切到
  Semantic-Geometric Global BEV，再按一次切回；数字键 `1`–`3` 只保留
  融合局部 BEV、Semantic-Geometric Global BEV 和
  几何全局 BEV。旧的独立 `Global BEV`、`Local BEV` 视图入口及相应订阅
  已删除，`/vlm_pixel_shadow/bev_target_image` 也不再发布；本地/全局占据
  观测仅作为融合局部 BEV 和 Semantic-Geometric Global BEV 的后端输入继续运行。
  `Panorama Candidates` 继续显示当前全景上的融合候选投影。手动点击 VLM
  选点时立即重新抓取同一批当前源，不读取后台候选历史。
- Geometric Global BEV 改由 VLM 节点使用当前几何全局占据图渲染，候选点
  只来自同一时刻的融合局部 BEV：先按机器人位姿将候选的前向/左侧坐标变换
  到世界坐标，再投影到几何全局图，并保留原候选编号。世界范围外的候选不
  绘制，几何全局图不再自行采样候选；Semantic-Geometric Global BEV 的 `H#` 候选逻辑保持
  独立不变。
- 自然语言导航启动前由 VLM 先判断是否需要任务分解。单一目标指令（例如
  “找到白色的大门”）不会强制拆成子任务，而是直接让 Agent 在每轮根据完整
  指令、当前 Semantic-Geometric Global BEV 和全景候选决定下一步，并在目标到达后自行结束；只有包含
  两个以上明确阶段的任务才分解并逐项验证。分解结果少于两个有效子任务、
  显式返回 `decompose=false` 或格式不完整时，回退到完整指令直接执行。
- GPS/GNSS 模块现已完整删除；旧室内推算和真实卫星定位入口都不再参与
  启动、桥接、状态展示或导航。

## 2026-12-18 Go2 断电自恢复与校园网一键启动

- Wi-Fi TCP 桥默认改为 `rviz` 话题配置；启动与 RViz 重启脚本显式传
  `--topics rviz`，不再默认订阅全部话题。Go2 服务端根据多客户端联合订阅
  动态创建/销毁 ROS subscription，所有上行订阅直接接收 raw bytes（含
  Marker），每个编码帧只生成一次并在服务器端按快/慢队列调度；工作站按
  PointCloud2 与其他话题分两个有界队列发布。
- Semantic-Geometric Global BEV 只保留物体实例，过滤 `person`；过滤同时
  作用于图像标记、候选点避让和发送给 VLM 的语义-几何元数据，前方局部
  BEV 的原始检测不变。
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

## 当前基线

当前有效状态以最近日期条目和代码为准：

- Go2 机端运行双 LiDAR、FAST-LIO2、位姿图、健康门、SCAN-Planner、Sport
  速度桥、常驻前置相机/状态服务和按客户端订阅的共享 Wi-Fi 桥。
- SC-PGO 使用 GICP 精配准、多帧一致回环确认、大修正停稳重定位和持久化
  全局关键帧地图。持久化文件只作为下次启动的先验地图；未完成实时重定位前
  不发布定位，也不自动覆盖损坏的旧文件。
- 工作站运行前置相机与 360 度全景中继、语义分割、BEV 构建、VLM 节点、
  RViz 和审批面板。全景使用 SegFormer 实时标记可见路面，并将当前帧道路
  投影到几何全局 BEV 作为视觉辅助信息。
- `cartographer_bev_map.py` 负责概率地图；局部/全局内部 BEV 保留本次启动
  期间的证据。显示给操作员和 VLM 的核心视图是当前帧融合局部 BEV、
  语义-几何全局 BEV 和几何全局 BEV；旧的独立 Local BEV、Global BEV、
  GPS/GNSS、室内推算和 Visual Jev 功能均已移除。
- VLM 可以结合前置相机、全景、几何图与语义-几何图进行物体查找、自主探索、
  候选点和几何道路点决策。道路合法性、障碍/语义净空、机器人连通性和全局
  A* 由程序二次校验；几何点最终仍转换为 SCAN 可执行目标。
- 物体查找统一由自然语言自主导航完成，没有独立“寻找物体”入口。单目标
  查询会执行高分辨率二次复核；近距高置信度目标直接结束任务，远目标映射到
  安全观察点。完成后的框保留在停稳全景上，移动或下一次任务时清除。
- RViz 固定使用自主导航和几何地图选点，不提供旧导航模式或选点方式切换；
  统一“结束当前任务”按钮取消规划、旋转、候选查询和待执行航点。自主导航
  可自动执行通过校验的几何点或低速原地转向，最终碰撞检查仍由 SCAN 完成。

## 固定边界

1. SCAN-Planner 始终拥有最终碰撞检查、路径规划和运动执行权。
2. VLM 不直接判断机械狗是否可以通过，也不修改安全掩膜或直接发布速度。
3. 全景绿色路面、几何图候选点、语义标签和历史轨迹都是决策或显示信息，
   不得覆盖障碍、占据概率或 SCAN 安全层。
4. 图像只用于当前 VLM 请求；跨帧历史保存紧凑文本、已批准世界点、实测
   里程计轨迹和有限任务状态，不保存大图像上下文。
5. BEV 图、实际轨迹和 VLM 空间记忆只保存在本次进程内；LIO-SC-PGO 的全局
   关键帧位姿图是独立持久化层，仅用于跨启动重定位和继续建图，不包含 BEV
   图像或视觉历史。
6. 共享 Go2 桥默认不被工作站停止脚本关闭，避免影响其他操作员。
7. 当前接口、脚本职责与数据流以 `docs/ARCHITECTURE.md` 和代码为准，避免在
   历史条目中复制可能过期的长接口表。

## 已知限制

- VLM 输出是非确定性的视觉判断。即使程序侧完成道路、净空、距离和 A*
  校验，模型仍可能把历史语义或固定世界图的左右方向解释错；手动选点和
  目标复核结果仍需要保守阈值和失败关闭，不用主动碰撞测试验证模型。
- BEV 历史和 VLM 空间记忆不跨进程持久化。LIO-SC-PGO 持久化图保存全局
  关键帧几何和位姿，供启动重定位及当前会话锚定；新会话不会反向重写已保存
  的历史位姿，也不是对 BEV 或视觉历史的保存。
- 当前规划面向室内平地 2D 可通行结构，不包含楼梯、电梯和崎岖地形控制。
- `vlm_pixel_shadow.py` 仍是集成度较高的单文件状态机。后续拆分为纯函数、
  任务状态机和 ROS I/O 时，需要逐项补回归并安排现场验证，不能在机械狗
  不可用时直接大改。
- VLM 服务、校园网和全景流都依赖外部进程；节点会报告不可用状态，但不会
  把过期图像当作当前观测继续决策。

## 离线验证入口

构建、回归和提交前检查命令统一维护在
[`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md)。真机启动与停止仍只能从仓库
脚本执行：

```bash
./run_project.sh
./tools/stop_scan_stack.sh
```

2026-12-24 充电期间完成以下离线验证，没有运行真机启动链路：

- `pytest -q src/planner/plan_manage/test`：`230 passed`。
- `py_compile`、`pyflakes`：全部 Python 脚本和工具无报错。
- 全部 `run_project.sh` 与 `tools/*.sh`：`bash -n` 通过。
- `colcon build --packages-select scan_planner --symlink-install
  --cmake-args -DCMAKE_BUILD_TYPE=Release`：构建成功。
- Go2 离线探测退出码为 `255`；单跑 `stop_semantic_scene.sh` 约 2 秒后
  跳过远端清理；完整 `stop_scan_stack.sh --workstation-only` 约 3.2 秒正常
  结束。
- `git diff --check` 通过；现场截图已移入桌面回收站，可由用户恢复。

同一天完成全局 SLAM 模块升级的离线验证：

- 工作站安装 GTSAM `4.2.0` 到 `/home/syw/.local/calib_deps`；
  `colcon build --packages-select lio_sc_pgo --symlink-install
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
  -DCMAKE_PREFIX_PATH=/home/syw/.local/calib_deps` 构建成功。
- `colcon test --packages-select lio_sc_pgo`：`5/5` 通过，覆盖原有恢复、
  位姿图窗口压缩，以及新增回环一致性、GICP/点对点配准、持久化地图
  往返、校验和损坏和导入图 Scan Context 重定位。
- `lio_sc_pgo` 无传感器本地节点在 Domain 42 启动成功，日志确认
  `registration gicp`、`loop consensus 2` 和 GTSAM ISAM2；服务
  `/lio_sc_pgo/save_map` 可被发现，空图查询按预期返回 `success=false`，
  Ctrl-C 后进程干净退出。测试没有连接 Go2，也没有发布运动命令。
- 当前 Python/全景/VLM 全量回归仍为 `230 passed`；脚本语法、Python
  `py_compile`/`pyflakes` 和 `git diff --check` 均通过。
- 持久化地图保存与启动真实重定位尚未在机械狗上验证；充电结束后的首轮
  测试应先在日志确认 `Loaded persistent SC-PGO map` 和重定位记录，并检查
  `/LIO/pgo/status` 的恢复阶段稳定，再批准运动。

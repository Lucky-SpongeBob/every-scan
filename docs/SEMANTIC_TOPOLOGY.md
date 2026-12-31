# 分层语义拓扑记忆：会话级全局只读观察

## 当前状态

`semantic_topology` 已完成基础 MVP 和会话级全局记忆升级，并增加了独立只读
ROS 观察节点；
核心包位于 `src/planner/plan_manage/scripts/semantic_topology/`，观察入口为
`scripts/semantic_topology_observer.py`。核心包本身不依赖 ROS；观察节点只
记录拓扑结果，不发布运动目标，也不改变当前 VLM、BEV A* 或
SCAN-Planner 的执行链路。

当前实现先用现有几何全局 BEV 验证：

- 房间、走廊、路口和门节点能否稳定提取；
- 节点 ID 能否跨地图 revision 保持稳定；
- 物体能否归入房间并保留安全观察点；
- 已知目标能否规划到目标房间；
- 未记忆目标能否按未知空间和目标共现先验选择探索区域；
- 旧拓扑路线能否在每次执行前重新通过当前 BEV A*。
- 历史区域离开当前 15 米视口后是否仍能在同一次启动中保留。
- 拓扑没有可用路线时，是否能用当前几何 BEV 的 `F#` 形成一个经过 A*
  校验的真实保底计划。
- 重定位产生的刚性地图修正是否同时移动会话 BEV、机器人位姿和拓扑节点。
- 高层记忆路线是否只使用当前实时视口验证一段短路线。
- 骨架噪声产生的短走廊、低度路口和单侧门能否在发布前被折叠或丢弃。

## 实时并行观察

完整启动栈默认启用实时观察，也可单独启动或停止：

```bash
./tools/start_semantic_topology_shadow.sh
```

观察节点订阅：

- `/bev_map/global_safety_image`：没有机器人、路径和航点叠加的原始三色
  几何栅格；
- `/bev_map/global_meta`：中心、范围、位姿、revision 和重置 epoch；
- `/LIO/pgo/map_correction`：SC-PGO 重定位产生的刚性修正；
- `/vlm_pixel_shadow/semantic_objects`：当前项目已生成的世界坐标语义物体。

安全视口默认按 `256×256` 读取；它不再直接充当拓扑记忆，而是合并到
世界坐标对齐的会话级全局 BEV：

- 默认分辨率为 `0.08 m/像素`，最大维度 `320`；
- 只累计 `walkable` 和 `blocked`，当前帧的 `unknown` 不擦除历史；
- 未知格首次变为可通行或障碍需要连续确认 2 次；已经确认的类型发生反转
  需要连续确认 3 次，降低真实 BEV 局部抖动造成的反复改写；
- 地图 epoch 改变时清空旧画布，避免混用不同坐标系的记忆；
- 旧节点只能由全局画布中的真实障碍变化使其失效，不能因为离开当前
  视口而累计漏检；
- 画布只在当前启动周期内保存，不写磁盘。

观察节点默认每 `3.0 s` 更新一次。它只发布：

- `/semantic_topology/shadow_status`：完整只读记录；
- `/semantic_topology/summary`：紧凑拓扑与路线摘要；
- `/semantic_topology/overlay`：BGR8 全局拓扑诊断图。

它不创建 `/cmd_vel`、SCAN 目标、BEV 规划请求或任何运动 Action 发布接口。
每条记录都显式包含：

```json
{
  "mode": "shadow_observation",
  "control_impact": "none",
  "motion_commands_published": false
}
```

运行记录写入：

```text
/tmp/scan_planner_local_logs/semantic_topology_shadow.jsonl
/tmp/scan_planner_local_logs/semantic_topology_shadow_latest.json
```

JSONL 达到默认 `5 MB` 后轮换为 `.1`，最新记录文件原子替换，不会无限增长。
可用 `SCAN_SEMANTIC_TOPOLOGY_ENABLE=0` 关闭自动启动，或用
`SCAN_SEMANTIC_TOPOLOGY_INTERVAL`、`SCAN_SEMANTIC_TOPOLOGY_SIZE` 调整后台
占用。

诊断目标查询也只写入影子记录，不发送导航指令：

```bash
ros2 topic pub --once /semantic_topology/shadow_query \
  std_msgs/msg/String "{data: '饮水机'}"
```

如果目标不在记忆里，影子规划器会记录“继续探索”的候选区域；如果目标已经在
记忆里，则记录目标房间路线。两种结果都还要通过当前 BEV A*，验证结果与路线
一并写入 JSONL。主拓扑计划无路线或 A* 未通过时，观察节点还会：

1. 从最新实时视口生成几何 `F#`，不读取历史自由空间放行；
2. 对每个 `F#` 调用生产配置的 BEV A*；
3. 把通过验证的候选、路径长度和选中点写入 `fallback_plan`；
4. 在拓扑诊断图上以橙色 `F#` 标记，仍不发布运动目标。

诊断记录还包含 `runtime_stability`，记录路线可用率、验证成功率、保底成功率和
相邻观测间的节点 ID 保持率。每个拓扑节点另有
`evidence.viewport_observation`，用于区分
`in_view_walkable / in_view_unknown / in_view_blocked / out_of_view`。

路线验证分为两层：会话级 BEV 只回答“记忆中的高层拓扑是否仍然连通”；
实际用于执行判断的 `exploration_verification` / `target_verification`
只把当前实时视口内、距离机器人不超过 `6 m` 的高层路线前缀交给生产 BEV
A*。如果第一入口已经不在当前视口或当前障碍掩膜中，不会用历史自由空间
放行，而是转入当前视口 `F#` 保底。

## BEV 查看器和浏览器查看

语义拓扑不放在 RViz 中。BEV 查看器提供三个独立视图：

- `1`：融合局部 BEV；
- `2`：几何全局 BEV；
- `3`：会话级语义拓扑图，包含当前验证过的 `F#` 前沿保底。

浏览器诊断台把该图像作为第四路只读观测，与全景、前置和几何地图组成
双行双列布局。页面同时读取 `/semantic_topology/summary`，在拓扑图底部显示：

- 房间、走廊、门和物体的数量；
- 当前所在拓扑区域；
- 推荐探索路线的节点类型顺序；
- 当前 BEV A* 是否通过。

浏览器拓扑面板不提供点击、目标发布或任何运动按钮；它只反映并行观察记录。

拓扑诊断图先在低分辨率栅格上确定世界坐标，再放大底图并按最终画布分辨率
绘制节点、连接和文字。只有 active 节点显示标签，标签使用带背景框的碰撞
避让布局；普通走廊仅稀疏标注当前走廊和最长走廊，其他节点保留可见锚点但
不强行显示文字。当前节点使用双层高亮环，候选先验边使用虚线，非 active
节点降为淡色空心轮廓。

## 模块

| 文件 | 职责 |
|---|---|
| `schema.py` | `BEVSnapshot`、节点、边、状态、坐标变换和严格 JSON 序列化 |
| `global_bev.py` | 维护会话级世界坐标 BEV、确认迟滞、视口分类和局部窗口采样 |
| `extractor.py` | 从会话级 BEV 提取房间、走廊、路口、门和物体观察 |
| `memory.py` | 跨 revision 稳定 ID、连续确认、过期、物体合并和地图修正 |
| `planner.py` | 已知目标查询、未知探索排序和软拓扑路线 |
| `verification.py` | 用当前机器人连通 BEV 和生产 BEV A* 重新验证符号路线 |
| `fallback.py` | 生成当前几何 `F#`，逐点执行 BEV A* 并输出只读保底计划 |
| `renderer.py` | 生成诊断图和有长度上限的 VLM 摘要 |
| `adapters.py` | 把现有 `geometric_masks/geometric_meta` 观察转换为输入快照 |

## 安全边界

1. 几何 BEV 是当前可通行性的唯一几何事实来源。
2. `contains` 表示稳定的语义归属；走廊、门和房间之间的路线仍是可失效的
   导航先验。
3. 某条边在最新会话级 BEV 中不再成立时立即标记
   `requires_revalidation`，不会继续参与查询；离开当前视口本身不会使边失效。
4. 地图 epoch 变化、显式位姿修正或门被标记为 blocked 时，相关导航边撤销。
5. `verify_topology_plan()` 只验证会话记忆中的高层可行性；
   `verify_next_topology_leg()` 必须使用当前实时视口验证下一段。
6. `fallback_plan` 只包含经过同一 BEV A* 的只读 `F#`，不会直接发送给 SCAN。

## 第一轮数据结构

节点类型：

- `room`
- `corridor`
- `junction`
- `portal`
- `object`

边类型：

- `contains`
- `connects`
- `candidate_transition`
- `visible_from`

每个几何节点保存锚点、轮廓或骨架、地图 revision、epoch、置信度、连续观测
次数和漏检次数。门保存估计宽度、方向和 `open/blocked/unknown` 状态。
物体保存所属房间和安全观察点，不把实体中心直接当运动终点。

## 更新规则

- 新几何节点首先进入 `candidate`；连续 revision 确认后才进入 `active`。
- 短于 `0.8 m` 的走廊碎片会折叠成相邻关键节点之间的直接边，度为 2 的
  路口同样收缩；只依附一个区域的门、度为 1 的路口会被丢弃，反复清理到
  图结构不再变化。
- 单次漏检只累积 `missed_updates`，超过阈值才进入 `stale`，不会立即删除。
- 当前视口看不到但会话全局图仍确认存在的节点保持 `active`，只记录
  `viewport_observation=out_of_view`。
- 机器人当前所在区域可由新鲜位姿立即确认。
- 物体需要重复观测或 VLM 明确确认；同帧同类且空间接近的检测先合并。
- 同一房间的物体 pair 会累计共现次数；也支持显式传入开放式先验。
- 地图修正会刚性变换世界坐标、保留节点 ID、撤销导航边，等待新 BEV 验证。
- 实时观察器收到 `/LIO/pgo/map_correction` 后，同时移动会话画布和拓扑记忆，
  并清空修正前缓存的图像、元数据和语义物体，避免旧坐标系数据再次合入。

## 规划规则

### 已知目标

```text
目标类别/别名
→ 已确认 object
→ contains 边指向的 room
→ room / portal / corridor / junction 高层路线
→ 目标房间
→ 物体安全观察点
```

若机器人已经在目标房间，查询直接返回
`already_in_target_room`，不要求移动到房间中心。

### 未记忆目标

只返回探索顺序，不声称目标一定在哪里。候选区域综合：

- 区域附近未知空间比例；
- `unexplored / partial / explored` 状态；
- 历史访问次数；
- 到候选区域的拓扑距离；
- 目标类别与房间内已记物体的共现先验。

拓扑没有路线或路线未通过 A* 时，`fallback.py` 从当前几何 BEV 生成 `F#`，
对每一个候选重新运行 BEV A*，再按净空、未知区接近程度、距离和路径长度排序，
因此不再只是一个 `safe_frontier` 字符串。

高层探索优先使用可达房间；若房间节点存在但全部与机器人不连通，会继续使用
可达走廊，避免一个孤立房间遮住整个候选集合。当前的 `F#` 保底只使用最新
实时视口。

## 最小使用示例

```python
from semantic_topology import (
    SemanticTopologyMemory,
    TopologyPlanner,
    extract_topology,
)
from semantic_topology.adapters import snapshot_from_observation
from semantic_topology.verification import verify_topology_plan

snapshot = snapshot_from_observation(bev_observation)
memory = SemanticTopologyMemory()
topology = memory.update(snapshot, semantic_objects)

planner = TopologyPlanner(memory)
plan = planner.plan("找到饮水机")
verified = verify_topology_plan(snapshot, topology, plan)
```

这些调用不会发送 ROS 目标。实时数据已由 `semantic_topology_observer.py`
按上述只读方式调用，并把结果写入诊断日志；现行动作系统保持不变。

## 验证

专项测试：

```bash
python3 -m pytest -q \
  src/planner/plan_manage/test/test_semantic_topology.py \
  src/planner/plan_manage/test/test_semantic_topology_shadow.py \
  src/planner/plan_manage/test/test_semantic_topology_global.py
```

合成场景覆盖房间—门—走廊—门—房间、T 形路口、长走廊、稳定 ID、
物体合并、已知目标、未知探索、临时堵路、门阻塞、地图修正、当前 BEV
拒绝过期路线、视口外保留、unknown 不擦除历史、类型变化确认迟滞、
地图 epoch 清理、多视口累计后的跨房间路线、真实 `F#` A* 保底、节点
视口状态、运行时稳定性、短走廊折叠、无效门/路口清理、会话画布修正、
下一段实时视口验证和 30 轮真机地图回放稳定性。

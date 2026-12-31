# Relocalization replay

`relocalization_replay.sh` runs the validated
FAST-LIO -> `map_relocalizer` -> SCAN chain:

```bash
./tools/relocalization_replay.sh start
./tools/relocalization_replay.sh replay
./tools/relocalization_replay.sh stop
./tools/relocalization_replay.sh status
```

`start` accepts a bundle directory or `map_world.pcd`. It waits for
`2D Pose Estimate` and ICP convergence before starting SCAN. `replay` only
restarts SCAN when relocalization is already converged.

# FAST-LIO2 (ROS 2 Foxy)

`install_fastlio_foxy.sh` checks out the pinned FAST-LIO2 revision, applies
the Foxy, TF-remap, gravity-alignment, health-gate, runtime ikd-Tree clear,
and 5 Hz cloud-rate patches, and builds `fast_lio`:

```bash
./tools/install_fastlio_foxy.sh ~/fastlio_ws
```

The Go2 deployment and runtime sequence are documented in
`docs/DEVELOPMENT.md`; `run_project.sh --help` prints the supported deployment
options.

# Drift protection and SC-PGO

The localization stack used by SCAN-Planner has three cooperating layers:

- `lio_bridge` uses fixed calibrated IMU/base and L1/base extrinsics. It
  rejects pose jumps, compares LIO velocity with SportModeState chassis speed,
  and latches a drift fault instead of forwarding a corrupted pose or cloud.
- `lio_sc_pgo` maintains a Scan Context pose graph and bounded keyframe
  history. Accepted loop closures become pose-reset epochs so downstream
  consumers stop before the local map is rebuilt.
- `fast_lio` rejects degenerate or non-finite updates, constrains weak
  translation directions, supports a runtime local-map reset, and publishes
  registered clouds at 5 Hz to match the navigation bandwidth.

Build the pose-graph package on a machine with GTSAM 4.2:

```bash
./tools/install_gtsam_foxy.sh
colcon build --packages-select lio_bridge lio_sc_pgo \
  --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
```

The Go2 resident units run:

```text
go2-fastlio.service    -> /Odometry and /cloud_registered_body
go2-lio-pgo.service    -> /LIO/pgo/odom, /LIO/pgo/health and reset epochs
go2-lio-bridge.service -> /LIO/odom_vehicle, /LIO/odom_imu,
                          /LIO/clouds_lidar, /LIO/health and drift state
```

`scan_planner_node` cancels an active trajectory when localization becomes
unhealthy or a pose-reset epoch is announced. The closed-loop controller
stops immediately and ignores trajectories older than the cancellation.

# World alignment calibration

`calibrate_world_alignment.py` fits the local ground plane from
`/grid_map/occupancy` and prints the quaternion for
`src/planner/lio_bridge/config/fastlio_bridge.yaml`:

```bash
source /opt/ros/foxy/setup.bash
source install/local_setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$HOME/.config/ros2/cyclonedds.xml
python3 debug/tools/calibrate_world_alignment.py
```

Run it on a stationary robot with a fresh map. The default `1.5 m` radius and
lowest `12%` height band isolate the floor around the robot.

# Wi-Fi state/control and UDP point-cloud bridge

`scan_wifi_bridge.py` keeps ROS/DDS local to each machine and sends only the
SCAN visualization graph across the Go2 Wi-Fi link:

- Go2 DDS: `eth0`, including `--server`
- workstation DDS: `lo`, including `--client` and RViz
- reliable state and goals: TCP `9000`
- continuous odometry/TF: fragmented UDP `9002`
- live LiDAR scan: UDP `9001`
- occupancy and inflated occupancy maps: compressed TCP `9001`
- legacy all-heavy fallback: TCP `9001`

On Go2:

```bash
python3 /home/unitree/SCAN-Planner/tools/scan_wifi_bridge.py \
  --server --bind 0.0.0.0 --port 9000
```

On the workstation:

```bash
python3 tools/scan_wifi_bridge.py \
  --client --host 192.168.76.1 --port 9000
```

The bridge keeps only the newest sample per topic, rejects stale backlogs, and
preserves Go2 native timestamps. The TCP server accepts multiple clients
concurrently and tracks the union of their topic subscriptions. A Go2 ROS
subscription is created only when the first client requests that topic and is
destroyed after the last requesting client disconnects. This prevents unused
topics, including publisher-on-subscription topics such as `/go2/imu_yaw`, from
consuming Go2 CPU. Every uplink subscription receives raw serialized bytes,
including Marker topics, and each frame is encoded once on Go2 and shared by
all client writers. Reliable state and goals use TCP port `9000`.
`/LIO/odom_vehicle` and `/tf` use a dedicated latest-frame UDP stream on port
`9002`: these values are refreshed continuously, so dropping one frame is
preferable to waiting for TCP retransmission while Wi-Fi retries accumulate.
Static TF, reset epochs, map corrections, battery and navigation status stay
on reliable TCP.

`/LIO/clouds_lidar` uses UDP port `9001`: it is compressed once, split into
MTU-safe fragments of at most 1200 bytes, and sent with a frame sequence number
and fragment index/count. The workstation reassembles only complete frames; if
a fragment is lost, that one frame is discarded and the next proceeds. UDP
clients renew their topic subscription every 2 seconds and the server releases
an inactive subscription after 8 seconds. Realtime UDP and heavy UDP use
separate server sockets and kernel buffers so point-cloud bursts cannot fill
the odometry/TF queue.

The rendered SCAN obstacle maps use `/grid_map/occupancy` (2 Hz) and
`/grid_map/occupancy_inflate` (1 Hz). They are much larger than the live scan,
so each is compressed once on Go2 and sent over the reliable TCP `9001` heavy
channel. This preserves the filled obstacle-inflation map without letting a
single lost UDP fragment blank the whole occupancy layer, and it keeps the
separate TCP `9000` state channel free of head-of-line blocking.
`--heavy-transport tcp` forces every heavy topic onto TCP, while
`--realtime-transport tcp` or `--realtime-port 0` restores the old
odometry/TF-over-TCP behavior for diagnostics. `--heavy-port 0` is only for
compatibility with a legacy single-port peer. Socket buffers are intentionally
bounded: heavy UDP, realtime UDP and TCP use separate queues, and TCP limits
unsent bytes so several seconds of stale pose cannot build up during weak
Wi-Fi reception. TCP channels have a 12-second receive watchdog for automatic
reconnection after an adapter reset.
The default server accepts clients without an IP filter. Set
`SCAN_BRIDGE_ALLOW_CLIENT` only when restricting access; list every workstation
IP separated by commas so each operator can connect to the same server.
Stopping one workstation's SCAN stack leaves this shared Go2 bridge available
for other connected workstations; each station stops only its local client.

Each client can limit the uplink topics it receives:

```bash
# Default SCAN/RViz profile (15 required topics, including occupancy maps)
python3 tools/scan_wifi_bridge.py \
  --client --host 192.168.76.1 --port 9000 --topics rviz

# Full diagnostic stream for locating an issue
python3 tools/scan_wifi_bridge.py \
  --client --host 192.168.76.1 --port 9000 --topics all

# Point cloud and pose only
python3 tools/scan_wifi_bridge.py \
  --client --host 192.168.76.1 --port 9000 \
  --topics /LIO/clouds_lidar,/LIO/odom_vehicle,/tf,/tf_static

# Control/downlink only; receive no uplink topics
python3 tools/scan_wifi_bridge.py \
  --client --host 192.168.76.1 --port 9000 --topics none
```

The state/control filter is negotiated during the clock handshake; heavy
topics are selected separately by the renewable UDP subscription.
`start_scan_stack.sh` and `restart_rviz.sh` explicitly use `--topics rviz`;
override them with `SCAN_BRIDGE_TOPICS`. The relocalization tool uses its own
`--topics relocalization` set. The bridge protocol version is bumped whenever
this handshake changes; all machines must be updated together.
Global compression is off by default. `/grid_map/occupancy_inflate` is always
compressed once per frame and limited to 1 Hz because a raw frame is about
2 MB;
use global `--compress` only on a severely bandwidth-limited link.
`start_scan_stack.sh` starts and stops both ends automatically.

Campus access uses the root-owned NetworkManager profile `go2-uplink` on
`wlan1` with persistent autoconnect enabled. `configure_go2_campus.sh`
installs the Go2 portal timer; the optional account saved by
`run_project.sh --configure-campus` remains in a mode-`0600` file on Go2.
Every project launch calls `ensure_go2_campus_login.sh`. It first verifies the
uplink and attempts the saved automatic login. If the portal is still
unauthenticated, it opens a temporary loopback-only SSH SOCKS5 tunnel to Go2
and launches the real campus login page in an isolated Firefox/Chrome profile
(Firefox uses remote DNS through SOCKS5 and disables direct fallback). This
keeps the workstation system proxy unchanged and makes the login request come
from Go2's `wlan1`. The launcher polls Go2's real portal state and continues
automatically after login. `SCAN_CAMPUS_LOGIN_TIMEOUT` defaults to `900 s`;
set `SCAN_CAMPUS_ENSURE=0` only when deliberately starting without campus
access.

The backend local and global occupancy maps use Cartographer-style log-odds
occupancy grids. They are no longer displayed as standalone `Local BEV` or
`Global BEV` views; they remain internal evidence required by the fused local
BEV and Geometric Global BEV, so removing the old views does not disrupt either map.
The displayable Geometric Global BEV subscribes directly to the fused dual-LiDAR
topic `/LIO/clouds_lidar` (Mid-360 plus L1), transforms `body` points into the
level `base` frame, and interpolates odometry at the cloud timestamp. It does
not inherit inflation or stale obstacle cells from `/grid_map/occupancy`.
Each sweep is range/height filtered and isolated elevated returns without local
multi-point support are discarded before ray insertion. The bridge uses a
`0.12 s` L1 freshness window so an older L1 sweep is not blended with a newer
MID-360 pose while the robot is moving.
Each fused LiDAR scan supplies hit updates for elevated obstacles and miss
updates along free-space rays plus observed ground returns. Probabilities are
clamped, allowing later free rays to clear temporary obstacles. The local BEV
maintains a 24 m, 5 cm rolling active submap and copies the overlap when the
robot nears an edge. The rolled-out submap is retained as immutable history;
the global BEV composites all finished submaps with the current active submap.
Overlapping cells use confidence-aware fusion: unknown or weak evidence never
erases history, matching signs keep the stronger confidence, confirmed obstacles
override historical free space, and historical obstacles require confirmed free
observations before they are cleared. `cartographer_bev_map.py` contains this
ROS-free mapping logic and `test_cartographer_bev_map.py` covers ray insertion,
overlap preservation, completed-submap history, confidence-gated updates and
stale-obstacle clearing.
The bridge forwards `/LIO/pgo/pose_reset_epoch` and
`/LIO/pgo/map_correction`. A small loop correction publishes the rigid
world-frame delta that moves the current SC-PGO pose epoch; BEV applies the
same delta to that epoch's Cartographer submaps and sparse global tiles before
accepting later scans. On relocalization the old epoch is corrected first,
the cross-epoch odometry interpolation queue is cleared, a new mapping epoch
starts directly at the corrected pose, and completed epochs remain immutable
probabilistic layers. This prevents current scans from moving while old global
BEV cells stay at the pre-loop coordinates.
For the VLM-facing geometric layers, cleaning runs at the `0.1 m` metric grid
resolution: isolated elevated returns, short one-cell spurs and tiny
disconnected obstacle fragments are suppressed, while continuous walls,
compact furniture legs, large obstacle groups and the main connected road
structure remain. Each local update estimates the dominant connected road axis,
retains a `±0.95 m` lateral band for the local `12 m` focus, and keeps only
obstacles within `0.30 m` of that corridor. The filtered local road and
obstacle evidence is then committed incrementally to the sparse, world-aligned
`IncrementalGlobalBEV` (`5 m` tiles at `0.1 m` resolution). The displayed global
map expands from its `12 m` minimum in `5 m` steps as accumulated evidence
grows, while previously visited corridors remain in memory. Side rooms,
glass-penetrating rays and remote obstacle clusters from each local update do
not spread into the global map. Obstacles take priority over road in the clean
safety-mask companion image. This cleanup is global-geometry evidence only;
SCAN's collision grid and execution safeguards are unchanged.

The Geometric Global BEV viewer supports two-stage target navigation.
Clicking a walkable cell publishes `/bev_map/clicked_goal`; the panel then offers
`BEV 全局规划`. That runs A* over the current global BEV road mask, publishes
`/bev_map/global_plan`, and draws a blue route in the BEV image. RViz also
shows it through the `BEV Global Plan` display. Only the subsequent
`批准 BEV 路径并导航` action sends the target to SCAN-Planner.
On approval, the route is split at A* corner points and representative frontier
points instead of a fixed distance. Frontier points are free-road cells closest
to the boundary of unknown space; nearby duplicates are removed while preserving
the final goal. Waypoints are sent one at a time on
`/move_base_simple/goal`. The next waypoint is released after the robot stays
within `0.35 m` of the current one for `0.5 s`. SCAN-Planner replans its LiDAR
A*/B-spline trajectory for each intermediate waypoint.
The RViz panel option `按前沿航点拆分执行` is enabled by default. Clear it to
send only the final BEV goal directly to SCAN-Planner.

`/bev_map/hsgm_geometry_image` and `/bev_map/hsgm_geometry_meta` publish the
single **Geometric Global BEV** shown to the VLM. It is rendered from the
current global occupancy without semantic class labels. Light gray is
traversable space, black is obstacle, hatched white is unknown, and the blue
arrow is the robot pose. Compact cyan circles `P#` preserve the current
fused-local BEV candidates. Orange diamonds `F#` are exploration frontiers
built on robot-connected confirmed road cells next to unknown space using the
former semantic-geometric map's sector, clearance and spacing method. `P#`
and `F#` use separate arrays and ID spaces. Off-map points are omitted.
Geometric Global BEV displays the robot's actual session trajectory from
`/LIO/odom_vehicle` rather than joining approved goals with straight lines.
Odometry samples are recorded after at least `0.08 m` of movement, capped at
`4096` points, and marked as disconnected when an adjacent odometry sample
jumps more than `0.35 m` or arrives more than one second after the previous
sample. The renderer therefore does not draw through an obstacle across a
localization jump or missing data gap. The purple `HISTORY`
line is built only from connected measured samples, and
`trajectory_segment_count` reports the number of continuous pieces. Its
metadata fields are `trajectory`, `trajectory_count`,
`trajectory_in_view_count`, `trajectory_length_m`, and
`trajectory_segment_count`.

Approved navigation goals remain in a separate session-only
`spatial_memory` capped at 512 goals. They are still used for robot-relative
VLM context and duplicate-goal suppression, but are no longer connected or
drawn as the geometric trajectory. Both actual trajectory and goal memory are
cleared when the VLM node restarts; neither is written to disk or used to
modify fused-local, geometric, or occupancy maps.
The BEV Viewer opens in
Fused Local BEV mode; press `M` to switch between Fused Local BEV and
Geometric Global BEV, or use number keys `1`–`2`. The old standalone `Global BEV` and `Local BEV`
modes, subscriptions, and redundant Local-BEV display topic have been removed.

The workstation pulls the Go2 front camera directly from
`http://192.168.77.18:8765/frame.jpg` over Wi-Fi, without adding a ROS node on
the robot or passing camera frames through the state bridge. A separate
`front_camera_relay.py` process publishes `CompressedImage`, then the C++
`image_transport republish` node decodes it to
`/go2/front_camera/image_raw` for the RViz `Front Camera` display.
The workstation needs `ros-foxy-compressed-image-transport`.

The Insta360 panorama is read from the SuperMap A4000 timed-frame stream at
`10.126.56.7:9997`. A4000 targets 7 Hz at 1920x960 and JPEG quality 90 after
its 30 fps source-frame pacing. The Python relay
passes received JPEG packets through on `/go2/panorama/image_raw/compressed`;
the VLM caches that compressed frame and decodes it on demand, while RViz
shows `/go2/panorama/vlm_candidate_overlay`. The unused raw
`/go2/panorama/image_raw` decode is disabled by default, so the
`image_transport` node does not continuously decode a second 1920x960 stream.
Set `SCAN_PANORAMA_RAW_DECODER_ENABLE=1` only when a raw-image consumer is
needed. Timing metadata is published on
`/go2/panorama/meta`. The relay discards cached frames whose A4000 source age
exceeds `SCAN_PANORAMA_MAX_SOURCE_AGE` (default `1.0` second), so a stale
frame available while the Insta360 camera is initially off cannot remain in
RViz and be mistaken for a live panorama. A read timeout or three consecutive
stale frames switches the relay from the direct A4000 address to the existing
`127.0.0.1:19997` SSH tunnel and retries after `0.5` seconds. Set the fallback
with `SCAN_PANORAMA_FALLBACK_HOST` and `SCAN_PANORAMA_FALLBACK_PORT`.

The A4000 stitcher loads `libpanorama_udp_buffer.so` with a bounded receive
buffer for port `9998`. The earlier 4 MB request produced an 8 MB kernel queue
and multi-second latency, while Linux's roughly 425 KB default receive buffer
dropped most incoming H.264 fragments during bursts and caused stitched-image
ghosting. `tools/panorama_udp_buffer_shim.c` now accepts
`PANORAMA_UDP_RCVBUF_BYTES` from 512 KB to 4 MB and defaults to a 512 KB request
(about 1 MB after the kernel doubles it). The corresponding deployment patch is
`tools/patches/a4000_panorama_udp_buffer_opt_in.patch`; `run-gpu0.sh` enables
the shim and passes the bounded value by default. Override
`PANORAMA_UDP_BUFFER_SHIM=0` for a diagnostic run without the shim, or choose a
different `PANORAMA_UDP_RCVBUF_BYTES`, then recreate the container. Do not
restore the old fixed 4 MB queue as a normal setting.

The deployed Go2 sender is based on the UDP implementation in SuperMap commit
`b820dac`. Its original per-packet limiter allowed every new packet to start a
fresh 30 Mbit/s pacing window, so short video packets and control packets were
still emitted in bursts even though the averaged panorama stream was only
about 4.4 Mbit/s. A4000 dropped those bursts into its UDP receive buffer,
sometimes leaving multi-second gaps between stitched frames.

`tools/patches/supermap_camera_queue_latency.patch` replaces that behavior with
one deadline shared by every UDP datagram. The default is 8 Mbit/s with the
existing 512 KiB queue bound; both values can be changed with the Go2
container variables `CAMERA_NET_UDP_BITRATE_BPS` (1–30 Mbit/s) and
`CAMERA_NET_QUEUE_BYTES` (64 KiB–8 MiB). The workstation configuration script
forwards its `SCAN_PANORAMA_UDP_BITRATE_BPS` and
`SCAN_PANORAMA_UDP_QUEUE_BYTES` settings when it recreates the sender.

The VLM control panel has one fixed navigation mode, `自主导航`; the former
manual `前视相机`, `Geometric Global BEV`, `全景相机`, and
`融合局部 BEV` navigation-mode selector and their independent query paths
were removed. Selection is also fixed to `几何地图选点`; the RViz
`选点方式：几何地图点/离散候选点` toggle and its
`action_selection_strategy` command were removed. Normal Agent decisions use
the panorama road-to-geometry mapping or a free point on Geometric Global BEV.
Validated `P#` candidates remain only as an automatic one-cycle safety
fallback after repeated invalid geometric selections. The autonomous agent
still consumes the current front camera, panorama, and Geometric Global BEV
together. The fused local BEV remains an internal observation source for
panorama candidates rather than a separate user-selectable mode.

For autonomous navigation, the VLM node builds a new, stateless local BEV
from the current panorama RGB, current dual-LiDAR cloud, and current local
BEV image.
The fused map never reuses a previous frame or a previous candidate. Its
candidate overlay follows Astra directly: build the 120 x 120, 5 cm, 6 m
robot-centered grid; retain the robot-connected observed component; enforce
0.18 m clearance, 0.35–2.95 m range and 0.60 m separation; then run
deterministic K-means++ with `K=10`, `seed=42` and at most 64 iterations on all
navigable cells. Each cluster center is itself the `g#` candidate. Fixed
direction sectors, branch merging and fallback candidate layers are
intentionally absent. A separate project-specific stability layer keeps an
already confirmed point's position and ID while the robot is stationary; it
never changes the K-means generation.
The map is available on
`/vlm_pixel_shadow/fused_local_bev`. The standalone `bev_viewer.py` window
displays it in one image canvas together with
`/bev_map/hsgm_geometry_image`: it starts with the fused local BEV, and `M`
toggles Geometric Global BEV. Number keys `1`–`2` make the same selection;
legacy Global BEV and Local BEV views are not
available. The calibrated equirectangular
image is sampled on an azimuth/range
ground-plane grid. Its adaptive near-ground appearance model detects
continuous low-texture floor while rejecting tinted glass, textured objects,
walls, and vertical surfaces that continue above the horizon. Panorama
visibility is positive free-space evidence only; missing visual ground is not
converted into an obstacle. Supported floor patches beyond a near-body
occlusion are retained separately from the continuous visible rays, so the
dog's own body does not erase rear road structure. A patch must still connect
to the robot's current free-space component before it can produce a candidate.

In autonomous navigation mode, clicking `开始自主导航` first lets the VLM
decide whether the instruction needs decomposition. One-target commands such
as `找到白色的大门` remain intact and enter the direct loop; instructions with
two or more explicit stages become a small ordered task list whose completion
is checked after the robot stops. Every decomposition, selection, and
completion-check request receives the same three core observations:

- the live 360-degree panorama, including `P#` candidates projected from the
  current geometry;
- the world-aligned Geometric Global BEV, which contains traversable,
  obstacle, unknown, robot-pose, travel-history geometry, cyan `P#` local
  fusion candidates, and orange `F#` unknown-boundary frontier candidates;
  and
- the current front camera, used for close-range confirmation.

The VLM is explicitly told how the three views relate and how to reconcile
them. Current visible obstacles in the panorama can veto a candidate, and the
geometry map decides global connectivity and unknown space. When the current
explored view has not found the target, the VLM may choose an orange `F#`
frontier to explore new unknown space. Its preferred free-road route mode is
`{"route_source":"geometric","geometric_x":X,"geometric_y":Y}`, where the
coordinates are normalized inside the Geometric Global BEV map border rather
than the full title-and-legend canvas. This lets the VLM choose a continuous
point between the sparse `P#`/`F#` candidates. The program accepts the point
only when it is in the robot-connected confirmed walkable component, has at
least the configured obstacle and semantic-object clearance, and remains
within the accepted navigation range. It then runs the same
`bev_astar.plan_bev_path` global planner used by RViz BEV global navigation;
the returned simplified waypoints are sent to SCAN in order and advanced
after the dog reaches and stabilizes at each intermediate point. The cumulative
Geometric Global BEV can temporarily omit connections that the current local
map and cameras confirm. In that case an already locally validated point is
not discarded: its global plan reports `scan_local_planner_fallback`, and
SCAN-Planner performs the final collision checking and route planning.
`P#` remains available as an explicit fallback via
`{"route_source":"panorama","candidate_id":N}`. If one autonomous cycle still
has no executable point, the task stays active and retries instead of being
marked invalid. The VLM can mark a
mission or subtask complete only when the observations support it, or return
a `rotate`/`backup` action. In autonomous navigation those actions execute
without another manual approval; every selected goal still passes through
SCAN-Planner. The current front camera remains an additional close-range
image.

The fusion combines complementary evidence conservatively:

- Current local-BEV road fill and continuous calibrated panorama floor supply
  the stable binary road shape. The cleaned local BEV is already a current
  LiDAR product.
- `/LIO/clouds_lidar` values in the FAST-LIO `body` frame are transformed to
  the current `base` frame through TF before BEV rasterization. A deterministic
  128-iteration RANSAC plane fit with three SVD refinements estimates the local
  ground plane from nearby returns, using Astra's Go2 thresholds. This avoids
  treating the IMU/body mounting pitch as a tilted road.
- Raw LiDAR ground returns increase candidate confidence but are prevented
  from moving the binary road boundary from frame to frame. Every unique
  current observed cell supplies a visibility ray from the robot, matching
  Astra's ray-closure step; the resulting observation mask remains candidate
  evidence rather than a hard road edge.
- The current local-BEV obstacle skeleton supplies the stable displayed
  obstacle structure.
- Every current LiDAR obstacle return, including isolated thin returns, stays
  in SCAN's path-safety mask. Candidate generation samples the stable road
  component; the candidate layer treats at least six high returns in one local
  neighborhood as a confirmed obstacle. Isolated one- or two-return spikes
  therefore cannot make the VLM overlay blink while the stable local-BEV
  obstacle and confirmed point cluster remain hard safety evidence.

The fused free space is restricted to the robot-connected component. Candidate
generation now follows Astra directly instead of adapting the previous local
sector sampler:

1. Build a `120 x 120`, `0.05 m/cell`, `6.0 m` robot-centered grid from the
   current fused observed and occupied masks.
2. Close visibility from the robot to every unique observed cell, remove
   occupied cells, and retain only the component connected to the robot.
3. Compute obstacle clearance with a Euclidean distance transform. Astra's
   shared Go2 values are used: required clearance `0.18 m`, candidate range
   `0.35–2.95 m`, minimum separation `0.60 m`.
4. Run deterministic K-means++ (`K=10`, `seed=42`, at most `64` iterations)
   directly on all navigable cells. A cluster center that passes connectivity,
   clearance, range and separation is itself a candidate; it is not a guide
   for a fixed-sector sample.
5. Order candidates by Astra's top-down left-to-right convention and label
   them `g1`, `g2`, and so on.

The rendered raster layers and base colors match Astra's waypoint map: dark background for
unknown, brown for observed space outside the candidate annulus, green for
navigable candidate space, red for occupied space and a white robot marker.
Candidate points reuse the exact Geometric Global BEV style: a small cyan
filled circle, dark outline and dark numeric ID inside. Fixed 45-degree
sectors, branch clustering, saved-fusion maps, HSGM fallback candidates and
panorama-ground fallback candidates are not part of this fused view.

To suppress K-means and segmentation flicker, a confirmed stationary anchor
is matched to the current Astra point within `0.45 m`. Small center movements
keep the original grid cell and `g#` ID, and a missing point may be held for at
most `8.0 s`, but only while its anchor remains on the current green panorama
road support and in the cleaned current Astra safety grid/global obstacle gate.
Raw sparse LiDAR returns continue to constrain SCAN without flashing the VLM
overlay. An edge anchor is moved to the nearest safe road cell within `0.45 m`
while retaining its ID; if no nearby road exists it is removed. New candidates
must be present for four consecutive frames before they appear. Confirmed
motion or unavailable motion state resets tracking; a stationary robot freezes
pose noise below `0.10 m / 3 deg` and requires consecutive motion confirmation
before resetting. This state contains no historical fused map.

The current-frame candidates are also transformed to the world frame and
checked against known obstacles in Geometric Global BEV at the configured
`0.10 m` tolerance. A rejected current candidate also disables its stable
anchor immediately. Global unknown cells are not promoted to safe local road;
the current fused map remains the evidence for local reachability.
Missing or stale fused inputs produce no new candidates and show
`WAITING CURRENT`; a stationary robot may re-project an existing robot-local
anchor onto a current panorama frame across a short source gap, without
refreshing its timestamp. The hold expires at the `8.0 s` stability deadline.

Each required source must be no older than `SCAN_FUSED_SOURCE_MAX_AGE`
(default `0.85 s`). The background worker republishes the fused map and
annotated panorama as current sources change; a manual VLM request rebuilds
immediately from the same snapshot.
The overlay is 960 pixels wide by default
(`SCAN_PANORAMA_OVERLAY_WIDTH`). Its lightweight display loop wakes on each new
panorama frame and checks at most every `0.10 s`
(`SCAN_PANORAMA_OVERLAY_INTERVAL`). Candidate fusion, fused-BEV publication
and Geometric Global BEV rendering run in a separate background loop;
configure that heavier loop with `SCAN_PANORAMA_FUSION_REFRESH_INTERVAL`
(default `0.5 s`). The display loop never waits for K-means or multi-source
fusion, and one panorama timestamp is published at most twice: the initial
rendering plus one important visual update such as a completed road mask,
candidate change or selected target.
The fused candidate view gives the VLM geometry-verified numbered proposals
instead of asking it to invent approximate ground coordinates. Current-frame
fusion uses `SCAN_FUSED_LOCAL_BEV_SIZE=120`,
`SCAN_FUSED_LOCAL_BEV_DISPLAY_SIZE=320`,
`SCAN_FUSED_LOCAL_BEV_RANGE=6.0`,
`SCAN_FUSED_SOURCE_MAX_AGE=0.85`, and
`SCAN_FUSED_CANDIDATE_CLEARANCE=0.18`,
`SCAN_FUSED_CANDIDATE_MAX_RANGE=2.95`,
`SCAN_FUSED_CANDIDATE_MAX_COUNT=10`,
`SCAN_FUSED_GLOBAL_MAP_MAX_AGE=3.0`; the output topic is configurable with
`SCAN_FUSED_LOCAL_BEV_TOPIC`. The candidate range and separation controls are
`SCAN_PANORAMA_CANDIDATE_MIN_RANGE=0.35`,
`SCAN_PANORAMA_CANDIDATE_MAX_RANGE=2.95`, and
`SCAN_PANORAMA_CANDIDATE_MIN_SPACING=0.60`. Direct Astra clustering is
controlled by
`SCAN_FUSED_CANDIDATE_CLUSTER_COUNT=10`,
`SCAN_FUSED_CANDIDATE_CLUSTER_ITERATIONS=64`,
and `SCAN_FUSED_CANDIDATE_CLUSTER_SEED=42`. Project-side stability is
controlled by `SCAN_FUSED_STABILITY_MATCH_RADIUS=0.45`,
`SCAN_FUSED_STABILITY_HOLD_SECONDS=8.0`, and
`SCAN_FUSED_STABILITY_CONFIRM_FRAMES=4`. Candidate centers must additionally
lie on the current SegFormer green road projection; the panorama and
Geometric Global BEV receive the same filtered `P#` set.
`/LIO/clouds_lidar` uses FAST-LIO
`cloud_registered_body` values by default and transforms them from `body` to
the candidate `base` frame through TF; set
`SCAN_FUSED_CLOUD_COORDINATE_FRAME=world` only for a replay source whose point
values are truly world-aligned.
The candidate-to-panorama mapping uses the same Astra/Insta360 calibration as
the other Go2 project by default:
`SCAN_PANORAMA_CALIBRATION=$HOME/SuperMap/calibration_panorama.yaml`. Candidate
forward, left, and fitted-local-ground height coordinates are transformed by
the calibration's optical pose and projected as full 3D points onto the
equirectangular panorama. Before display or VLM projection, the panorama is
rotated around its seam using the calibration's body-to-panorama yaw so robot
forward is at the image center. The projector adds the matching alignment
shift, so the top-down and panorama markers refer to the same physical point.
The overlay uses the same cyan numbered circle as Geometric Global BEV on both
views; the panorama marker is enlarged slightly (filled radius `8`, outline
`9`, label scale `0.34`) so it remains readable at the wider field of view.
Markers near the horizontal wrap seam are drawn on both sides of
the image. If the shared calibration cannot be loaded, fused candidates are
not projected onto the panorama; the old height/horizon projection is not used
as a compatibility fallback. Camera height and horizon controls remain only
for judging panorama ground evidence in the local fusion map.
While the robot is stationary and its motion state is valid, a stabilized
robot-local candidate is re-projected through the shared calibration onto each
new panorama frame during the short refresh overlap. It is a new projection
onto the current image, not a pasted old panorama pixel. This keeps the marker
visible and stationary between candidate updates. Reprojection stops
immediately when the robot moves, when motion state is unavailable, when the
candidate is older than the `8.0 s` stability window, leaves the green road
support, or when the cleaned fused safety grid no longer confirms its anchor.
Current `P#` anchors use that full stability window for stationary
re-projection so a slower fusion snapshot does not make a stable panorama
marker blink out.
The relay retries while the A4000 reports `waiting`, so a temporarily offline
panorama does not block the rest of the navigation stack. Configure it with
`SCAN_PANORAMA_HOST`, `SCAN_PANORAMA_PORT`, `SCAN_PANORAMA_MAX_WIDTH`,
`SCAN_VLM_PANORAMA_MAX_AGE`, `SCAN_VLM_PANORAMA_WIDTH` (default `1280`),
and `SCAN_VLM_PANORAMA_JPEG_QUALITY` (default `85`), or disable the stream
with `SCAN_PANORAMA_ENABLE=0`. The higher panorama JPEG quality is isolated
from the front-camera and BEV quality so small objects and text remain
recognizable without increasing every VLM image unnecessarily.
When a navigation instruction names a concrete object, the Agent requests a
normalized panorama bounding box in the same VLM response and keeps that box
on the live panorama overlay. Target distance is estimated first from current
LiDAR points projected inside that panorama box, with the VLM's
`estimated_distance_m` as fallback. Objects at or below
`SCAN_PANORAMA_TARGET_NEAR_DISTANCE` (default `4.0 m`) are reported as already
found: the box remains visible, but no radar/global-BEV projection, `OBSERVE`
goal or SCAN approval is created. This avoids the floor-ray error for nearby
objects on desks and tables, where the box-bottom ray would otherwise pass
through the tabletop and intersect distant floor. For farther targets, the box
bearing is combined with the measured range to place the ground footprint; a
connected, collision-free route candidate is selected as the green
`OBSERVE` goal, preferring a `1.10 m` standoff while enforcing at least
`0.70 m` target clearance. This near-target completion rule applies to
single-target autonomous navigation: once the requested object is visibly
confirmed inside the safe
observation range, the program ends autonomous navigation even if the model
also returned another road point. Tune distance and clearance with
`SCAN_PANORAMA_TARGET_STANDOFF` and
`SCAN_PANORAMA_TARGET_MIN_CLEARANCE`; confidence and projection range are
controlled by `SCAN_PANORAMA_TARGET_MIN_CONFIDENCE` (default `0.60`) and
`SCAN_PANORAMA_TARGET_MAX_RANGE` (default `15.0`). The existing RViz approval
step still precedes publishing the SCAN goal.

Before an autonomous VLM request, the node now waits for both post-settle
panorama frames and a complete stationary candidate warm-up. The latter must
reach `SCAN_FUSED_STABILITY_CONFIRM_FRAMES` (default `4`) consecutive current
fusion frames; a stop reset, motion, or missing fusion source clears the
counter. For single-object search instructions such as `找到饮水机`, the main
three-image decision's object box is never trusted directly. A dedicated
independent one-image panorama confirmation is always sent at the largest
native source resolution up to `SCAN_PANORAMA_TARGET_CONFIRM_WIDTH`
(default `1920`). The source image is never upscaled to invent detail. The
confirmation prompt includes defining visible structures and likely
confusers for common objects, such as requiring an outlet/tray/button or
top-mounted water bottle for a water dispenser rather than accepting a door,
cabinet, or refrigerator. A matching target
inside `SCAN_PANORAMA_TARGET_NEAR_DISTANCE` ends autonomous navigation
immediately; unrelated nearby objects and mismatched labels are ignored.
Set `SCAN_PANORAMA_TARGET_CONFIRM=0` to disable the extra confirmation,
and use `SCAN_PANORAMA_TARGET_CONFIRM_JPEG_QUALITY` (default `92`) to tune
its encoding quality. A confirmed target box remains on the stationary
panorama after mission completion; transient odometry-state changes do not
clear it. The old box is cleared when the next autonomous task starts or a
new movement goal is published.
When the campus network cannot open new TCP connections directly to A4000, the
stack maintains dedicated SSH tunnels. On the workstation, A4000 stitch input
`19996` maps to `127.0.0.1:9998` and the panorama stream `19997` maps to
`127.0.0.1:9997`. A reverse Go2 tunnel maps its local `127.0.0.1:19998` to the
workstation stitch input. While A4000 is streaming, `configure_go2_panorama_sender.sh`
preserves the working sender path. If the stream is unavailable, it probes both
paths from Go2 and configures the `insta360-camera-net` sender to use the
direct A4000 address when available, otherwise the `127.0.0.1:19998` reverse
tunnel.

The panorama output on A4000 may use either the legacy timed TCP stream or the
current `SUPF` v3 JPEG-over-UDP stream. `panorama_camera_relay.py` uses
`SCAN_PANORAMA_TRANSPORT=auto` by default: it selects TCP when port `9997`
accepts a connection and otherwise subscribes to UDP port `9997` with the
eight-byte `SUPF` request. UDP frames use a 96-byte big-endian header with
sequence, fragment index/count and total size, followed by at most 1200 bytes
of JPEG payload. The relay reassembles only complete frames and subscribes
once per second while receiving. Set `SCAN_PANORAMA_TRANSPORT=tcp` or `udp` to
pin a protocol. The workstation socket requests an 8 MB receive buffer.
`tools/99-panorama-udp.conf` raises the kernel limits to 16 MB maximum,
2 MB default and a 16384-packet network backlog; the startup scripts install
it automatically when the current user has passwordless root access, and
otherwise print the exact configuration path that an administrator must apply
once:

```bash
sudo install -m 0644 tools/99-panorama-udp.conf /etc/sysctl.d/99-panorama-udp.conf
sudo sysctl -p /etc/sysctl.d/99-panorama-udp.conf
```

Both `start_scan_stack.sh` and `restart_rviz.sh` run this selection before
starting the panorama relay. Reconfiguring preserves the previous container as
a stopped backup and rolls back if the replacement cannot start. Configure or
disable the tunnels with `SCAN_PANORAMA_INGEST_TUNNEL_ENABLE`,
`SCAN_PANORAMA_INGEST_TUNNEL_PORT`, `SCAN_PANORAMA_STREAM_TUNNEL_PORT`, and
`SCAN_PANORAMA_A4000_SSH_TARGET`.

Both the front camera and VLM overlay start by default with the full stack. Set
`SCAN_CAMERA_ENABLE=0` to disable the camera, or `SCAN_VLM_ENABLE=0` to keep the
camera but skip VLM candidate generation.
The Unitree source is 1920x1080; `front_camera_bridge.py` downsamples it to
1280x720 before JPEG encoding. Capture runs at 8 Hz while the relay publishes
the required frames at 5 Hz, avoiding double-rate Go2 encoding and CPU load.
The relay rate is `SCAN_CAMERA_FPS`; the resident Go2 service capture rate is
set in `go2-front-camera.service`. Disable the camera with
`SCAN_CAMERA_ENABLE=0`. YOLO detection starts with the full stack; SegFormer
and semantic overlay are optional and controlled by their `SCAN_*_ENABLE`
environment variables.

## YOLO object detection

The YOLO-World detector runs on Go2 and writes a small JSON file containing
each object class, confidence, and RGB pixel bounding box. The workstation
polls that JSON without sending a second video stream over Wi-Fi. In the full
stack, the VLM node draws these boxes onto
`/go2/front_camera/vlm_point_overlay` while keeping the raw image passed to the
multimodal model free of annotations. This preserves the existing VLM floor
selection behavior and shows both detected objects and the approved floor
target in the RViz `Front Camera`.

Detections above `SCAN_SEMANTIC_MIN_CONFIDENCE` (default `0.55`) are projected
from the bottom-center of each RGB box through the calibrated fisheye camera,
world TF, estimated ground plane, and nearby LiDAR floor support. Their world
positions are transformed into the robot-centred local BEV and drawn as
numbered, class-labelled instances. The same labelled BEV image and a textual
instance list are sent to the VLM, allowing it to reason about semantic
objects such as `chair`, `door`, `desk`, and `trash can` together with road
geometry. Projected instances are also published on
`/vlm_pixel_shadow/semantic_objects` as JSON for diagnostics.
The LiDAR/camera semantic projection runs in a background thread at 1 Hz by
default (`SCAN_SEMANTIC_PROJECTION_INTERVAL=1.0`) so it cannot block new camera
frames. RViz receives a 960-pixel-wide camera overlay by default
(`SCAN_VLM_DISPLAY_WIDTH=960`), while VLM model queries continue to use the
full-resolution camera frame.

Object detection starts by default with the full stack. Disable it with
`SCAN_YOLO_ENABLE=0`. The detection JSON remains available on Go2 at
`http://127.0.0.1:8767/latest_detections.json` for other perception modules.

For pixel-to-world validation, start the VLM shadow node with
`./tools/start_vlm_pixel_shadow.sh`. The VLM makes one low-reasoning request,
returns a normalized floor pixel, and the node locks that point in the world.
When thinking is enabled, the model's exported
`reasoning_content`, final response, and parsed decision are written to the
node log and published on `/vlm_pixel_shadow/vlm_reasoning`; the RViz approval
panel shows them in its `VLM 思考过程与决策` section. Thinking is disabled by
default so its tokens cannot crowd out the final JSON. Set
`SCAN_VLM_ENABLE_THINKING=1` to enable it, optionally with
`SCAN_VLM_THINKING_MAX_TOKENS` (default `1024`) to raise the shared completion
budget.
VLM selection is owned by the autonomous navigation Agent. Startup does not
query the VLM; enter a natural-language instruction and click `开始自主导航`.
The Agent requests a new decision on each navigation cycle. Set
`SCAN_VLM_AUTO_SELECT=1` only when the legacy off-mission periodic query loop
is explicitly desired.

The launcher now defaults to the multimodal
`unsloth/Qwen3.5-27B-GGUF` llama.cpp server behind an SSH tunnel to
`YiweiShuang@10.126.62.90:127.0.0.1:8001`. The tunnel exposes it locally on
port `8001` for the VLM node. Set
`SCAN_VLM_API_BACKEND=remote` and provide `SCAN_VLM_API_URL`,
`SCAN_VLM_MODEL`, plus `VLM_API_KEY` in the Go2 `~/.env` to use another
OpenAI-compatible multimodal endpoint.
The local ground plane is estimated from the LiDAR cloud rather than assuming
`z=0`. After locking, no further model requests are made: the fixed world
point is projected back through the calibrated fisheye camera at the camera
rate, so its image marker follows naturally as Go2 moves. The pin and ray are
published on `/vlm_pixel_shadow`, while the live debug image is published on
`/go2/front_camera/vlm_point_overlay`. The prompt targets a visible mid-range
ground point rather than the farthest visible ground. Targets farther than
`SCAN_VLM_PIXEL_MAX_DISTANCE` (default `5.5` m from robot center) are rejected
and never locked.

Object-search observation points may still wait for `批准并发送到 SCAN`;
verified autonomous-Agent goals follow the normal autonomous execution path.
Use `结束当前任务` to immediately cancel the current task. SCAN still performs
its normal planning, collision checks, and emergency stop. Set
`SCAN_VLM_DRIVE=0` for display-only validation.

## Autonomous navigation mission console

`start_scan_stack.sh` starts a local, dependency-free mission console by
default:

```text
http://127.0.0.1:8080
```

The page intentionally focuses on one operation: autonomous navigation. It
exposes only natural-language instruction submission and task cancellation.
All manual VLM approval, recovery, BEV targeting, A* planning, 2D Goal, and
Publish Point controls are absent from the page.

The desktop layout follows Astra's fixed one-screen workspace: the left column
contains the enlarged current execution stage, the seven-step workflow, and a
three-tile live observation grid: panorama above front camera on the left and
the taller geometric map on the right. The right column contains only the VLM
decision input/output and a pinned instruction composer. The document itself
does not scroll at desktop widths; narrower layouts collapse to one column.

The first screen shows:

- the current instruction and a large, unambiguous current execution stage;
- a seven-step workflow from instruction intake and decomposition through
  stationary observation, VLM decision, SCAN execution, subtask verification,
  and completion;
- a VLM decision input card listing the task instruction, execution context,
  panorama, front camera, Geometric Global BEV, and task context;
- a VLM decision output card with the latest result, visible reasoning when the
  model provides it, parsed navigation fields, validation state, and expandable
  raw model output.

Battery level, robot pose, motion status, a separate subtask list, a historical
timeline, and redundant technical topic labels are intentionally absent. The
stage title and workflow carry progress; the right panel stays focused on the
inputs delivered to the VLM and the decision it returned.

Task and decision data are held only in memory by the dashboard process; the
page does not write snapshots to disk. The trace always follows the latest
event so a failed autonomous task can be diagnosed from the sequence of
requests, validation decisions, and execution states.

The bottom observation area is display-only and shows the live front camera,
the annotated 360-degree panorama, and the Geometric Global BEV. The two camera
tiles are stacked on the left and the geometric map spans the full height on
the right. Camera tiles automatically prefer the fresh diagnostic overlay and
fall back to the raw stream. The map renders the current target, global route,
waypoints, and robot pose as read-only overlays.

The page sends only `mission_start` and `task_cancel` to `/api/action`.
`POST /api/action` requires `application/json`, and browser requests with a
cross-origin `Origin` header are rejected before they can reach ROS. SCAN
retains trajectory planning, collision checking, and final motion authority.

The console subscribes to these existing visual topics:

```text
/go2/front_camera/image_raw/compressed
/go2/front_camera/vlm_point_overlay
/go2/panorama/image_raw/compressed
/go2/panorama/vlm_candidate_overlay
/bev_map/hsgm_geometry_image
```

`vlm_pixel_shadow.py` publishes structured lifecycle records on
`/vlm_pixel_shadow/decision_events`. The console also reads the retained
`/vlm_pixel_shadow/vlm_reasoning`, `/vlm_pixel_shadow/status`,
`/vlm_pixel_shadow/auto_status`, and `/vlm_pixel_shadow/instruction_tasks`
topics, plus `/go2/battery_percent`, `/LIO/odom_vehicle`,
`/planning/navigation_status`, the two BEV metadata topics, and the BEV
planning/path topics, so an older VLM process still produces a useful partial
decision view and the visible state remains accurate. Battery, pose, and motion
remain available in the snapshot API for diagnostics even though they are not
rendered in the focused page.

Start or restart only the dashboard:

```bash
./tools/start_navigation_dashboard.sh
```

Useful overrides are `SCAN_DASHBOARD_ENABLE=0`, `SCAN_DASHBOARD_HOST`,
`SCAN_DASHBOARD_PORT`, and the `--image-max-fps`, `--max-image-width`, and
`--jpeg-quality` options of `navigation_dashboard.py`. The default bind address
is `127.0.0.1`; only set `SCAN_DASHBOARD_HOST=0.0.0.0` when another workstation
needs LAN access. Image encoding uses one bounded-rate OpenCV thread so the
diagnostic page does not compete with SCAN or odometry. The default is 15 fps
with weighted round-robin slots:
two for each live camera overlay and one for each global BEV map. The page
polls at a fixed 150 ms cadence and swaps decoded frames through a two-image
buffer, so the previous image remains visible until the next one is ready.

Start or stop the robot-side detector without restarting LIO or SCAN:

```bash
./tools/start_yolo_overlay.sh
./tools/stop_yolo_overlay.sh
```

Go2 defaults are `perception/yolo_trt/build/yolo_trt` with the fixed-vocabulary
YOLO-World engine `perception/engines/yolov8s_worldv2_indoor_fp16.engine` and
the existing camera endpoint `http://127.0.0.1:8765/frame.jpg`. The startup
script syncs `perception/yolo_world/classes.txt` to Go2 and passes it through
`--names`, so the labels match the exported vocabulary. Detection JSON is
exposed on port `8767`;
port `8766` is already used by `live_robot_state.py`. The detector runs at
2.5 Hz (`SCAN_YOLO_INTERVAL=0.4`) to reduce Orin CPU load. Camera frames and
the RViz overlay remain at 5 Hz; semantic labels held between detector updates.
The robot-side detector runs at roughly 2.5 Hz with end-to-end inference around
40 ms, while camera display latency is dominated by the local ROS/RViz path.
The detector does not write annotated JPEG files by default
(`SCAN_YOLO_WRITE_IMAGE=0`); the workstation draws boxes from JSON, avoiding an
extra 1280x720 image encode on Orin.

Useful overrides are `SCAN_YOLO_ENGINE`, `SCAN_YOLO_NAMES`,
`SCAN_YOLO_CLASSES_SOURCE`, `SCAN_YOLO_CONFIDENCE`, `SCAN_YOLO_INTERVAL`,
and `SCAN_YOLO_PORT`. Set `SCAN_YOLO_ENGINE` to
`perception/engines/yolov8n_fp16.engine` to fall back to the old COCO detector;
omit `SCAN_YOLO_CLASSES_SOURCE` only when the remote `SCAN_YOLO_NAMES` file is
already present.

The open vocabulary lives in `perception/yolo_world/classes.txt`. Export and
engine-build commands are in `perception/README.md`.

Logs:

- `/tmp/scan_planner_logs/yolo.log`
- `/tmp/scan_planner_logs/yolo_http.log`

`restart_rviz.sh` reopens only the workstation RViz window when the Go2 stack
is still running. It validates `/tf`, `/LIO/clouds_lidar`, and `world -> body`,
and restarts only the local TCP client if the visualization data stream is
stale. It never stops Go2 algorithms or the speed bridge.

# Click waypoint editor

`start_scan_stack.sh` starts `clicked_waypoint_recorder.py` automatically in
`navi_mode=1` in a separate terminal. It records RViz `Publish Point` clicks as
numbered waypoints and writes `maps/clicked_waypoints.yaml` by default.
Nothing is saved until you press `s` or `q` in that terminal. Its log is
`/tmp/scan_planner_local_logs/clicked_waypoints.log`.
The automatic recorder publishes every click to `/move_base_simple/goal`, so
the dog drives to that point as it is recorded. Set
`SCAN_CLICKED_WAYPOINTS_DRIVE=0` to record without moving.

To run the recorder manually instead:

```bash
ros2 run scan_planner clicked_waypoint_recorder.py \
  --output maps/clicked_waypoints.yaml \
  --z 0.4
```

In the normal `default_real.rviz` view use `Publish Point` with fixed frame
`world`. The `Clicked Waypoints` MarkerArray layer shows the ordered points and
numbers.
Terminal controls:

- `u`: undo the last point
- `c`: clear all
- `s`: save
- `l`: list
- `q`: save and quit

To make the dog drive to each clicked point while recording, add `--drive`.
This publishes each point to `/move_base_simple/goal`, so it only works with
SCAN `navi_mode=1` and the speed bridge enabled:

```bash
ros2 run scan_planner clicked_waypoint_recorder.py \
  --drive \
  --output maps/clicked_waypoints.yaml \
  --z 0.4
```

Without `--drive`, clicks are recording-only. With `--drive`, undo removes the
saved point but does not cancel a goal the dog is already executing.

The output is directly usable by `navi_mode=2`:

```yaml
scan_planner_node:
  ros__parameters:
    fsm.navi_mode: 2
    fsm.waypoints: [x0, y0, z0, x1, y1, z1]
```

Copy the YAML to Go2 and start waypoint navigation with:

```bash
SCAN_NAVI_MODE=2 \
SCAN_KEYPOINTS_FILE=/home/unitree/SCAN-Planner/maps/clicked_waypoints.yaml \
./tools/start_scan_stack.sh --restart
```

If the saved PCD is in another frame, set it to `world` or transform it first;
the recorder ignores clicks whose frame is not `world` or `map`.

# Dense PCD save

`fast_lio_dense_map_save.patch` appends every registered LiDAR frame to a dense
save buffer, then voxel-downsamples once at save time. The path and leaf size
are configured in `mid360_fastlio.yaml`:

```yaml
map_file_path: "/home/unitree/SCAN-Planner/maps/go2_scan.pcd"
pcd_save:
  pcd_save_en: true
  voxel_size: 0.05
```

To save the dense map together with the path points while the stack is still
running, use `save_relocalization_bundle.sh` as described above.

`stop_scan_stack.sh` saves the raw dense map automatically before stopping
FAST-LIO2.
Longer scans use more RAM until the final voxel filter runs.

With `--stop-go2`, the stop script also calls `/lio_sc_pgo/save_map` before
stopping SC-PGO. That atomically writes the keyframe pose/cloud database used
for startup Scan Context relocalization; see
`src/planner/lio_sc_pgo/README.md`. The workstation-only default stop path
leaves SC-PGO and this shared map untouched.

Reference DDS configurations:

```text
tools/cyclonedds_go2_eth0.xml
tools/cyclonedds_workstation_lo.xml
```

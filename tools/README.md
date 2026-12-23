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

The Go2 deployment and runtime sequence are documented in the repository root
`必看.md`.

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
python3 tools/calibrate_world_alignment.py
```

Run it on a stationary robot with a fresh map. The default `1.5 m` radius and
lowest `12%` height band isolate the floor around the robot.

# Wi-Fi state/control and UDP point-cloud bridge

`scan_wifi_bridge.py` keeps ROS/DDS local to each machine and sends only the
SCAN visualization graph across the Go2 Wi-Fi link:

- Go2 DDS: `eth0`, including `--server`
- workstation DDS: `lo`, including `--client` and RViz
- state and control: TCP `9000`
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
all client writers. State and control traffic uses TCP port `9000`.
`/LIO/clouds_lidar` uses UDP port `9001`: it is compressed once, split into
MTU-safe fragments of at most 1200 bytes, and sent with a frame sequence number
and fragment index/count. The workstation reassembles only complete frames; if
a fragment is lost, that one frame is discarded and the next proceeds. UDP
clients renew their topic subscription every 2 seconds and the server releases
an inactive subscription after 8 seconds.

The rendered SCAN obstacle maps use `/grid_map/occupancy` (2 Hz) and
`/grid_map/occupancy_inflate` (1 Hz). They are much larger than the live scan,
so each is compressed once on Go2 and sent over the reliable TCP `9001` heavy
channel. This preserves the filled obstacle-inflation map without letting a
single lost UDP fragment blank the whole occupancy layer, and it keeps the
separate TCP `9000` state/odometry channel free of head-of-line blocking. Use
`--heavy-transport udp` only for diagnostics that do not need reliable maps,
`--heavy-transport tcp` to force every heavy topic onto TCP, and `--heavy-port
0` only for compatibility with a legacy single-port peer. Both ends request
4 MB kernel socket buffers for UDP bursts; Linux may cap the effective value
according to `net.core.rmem_max` and `net.core.wmem_max`. TCP channels have a
12-second receive watchdog for automatic reconnection after an adapter reset.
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
BEV and Semantic-Geometric Global BEV, so removing the old views does not disrupt either map.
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

The Semantic-Geometric/Geometric global viewer supports two-stage target navigation.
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

A Semantic-Geometric Global BEV is generated from
`/bev_map/global_image` and `/bev_map/global_meta`. It is published on
`/bev_map/hsgm_image` with JSON metadata on `/bev_map/hsgm_meta`. The map uses
light gray for traversable space, black for obstacles, hatched white for
unknown space, colored numbered diamonds for accumulated semantic objects,
compact numbered cyan dots for reachable candidate waypoints, and a blue arrow
for the robot pose. `person` instances are excluded from this Semantic-Geometric Global BEV
layer, its candidate clearance, and its metadata; other semantic objects remain
visible. The VLM uses this view as its primary BEV input when available.
`/bev_map/hsgm_geometry_image` and `/bev_map/hsgm_geometry_meta` provide the
matching **Geometric Global BEV** without semantic labels. It is rendered by
the VLM node from the current global occupancy and projects only the current
fused-local BEV candidates into world coordinates. Candidate IDs are preserved,
off-map points are omitted, and Geometric Global BEV no longer auto-samples its
own candidate set while H candidates remain specific to Semantic-Geometric Global BEV.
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
modify fused-local, semantic-geometric, or occupancy maps.
The BEV Viewer opens in
Fused Local BEV mode; press `M` to switch between Fused Local BEV and
Semantic-Geometric Global BEV, and use number keys `1`–`3` for Fused Local BEV, Semantic-Geometric Global BEV,
and Geometric Global BEV. The old standalone `Global BEV` and `Local BEV`
modes, subscriptions, and redundant Local-BEV display topic have been removed.

The workstation pulls the Go2 front camera directly from
`http://192.168.77.18:8765/frame.jpg` over Wi-Fi, without adding a ROS node on
the robot or passing camera frames through the state bridge. A separate
`front_camera_relay.py` process publishes `CompressedImage`, then the C++
`image_transport republish` node decodes it to
`/go2/front_camera/image_raw` for the RViz `Front Camera` display.
The workstation needs `ros-foxy-compressed-image-transport`.

The Insta360 panorama is read from the SuperMap A4000 timed-frame stream at
`10.126.56.7:9997`. A4000 targets 7 Hz at 1920x960 and JPEG quality 95,
providing about 6 Hz after its 30 fps source-frame pacing. The Python relay
passes received JPEG packets through on `/go2/panorama/image_raw/compressed`;
the C++ `image_transport republish` node decodes them to
`/go2/panorama/image_raw` for RViz. The RViz panorama display must use
`Reliable` QoS to match the raw publisher on ROS Foxy. The VLM caches only the
compressed frame and decodes it on demand. Timing metadata is published on
`/go2/panorama/meta`. The relay discards cached frames whose A4000 source age
exceeds `SCAN_PANORAMA_MAX_SOURCE_AGE` (default `5.0` seconds), so a stale
frame available while the Insta360 camera is initially off cannot remain in
RViz and be mistaken for a live panorama. A read timeout or three consecutive
stale frames switches the relay from the direct A4000 address to the existing
`127.0.0.1:19997` SSH tunnel and retries after `0.5` seconds. Set the fallback
with `SCAN_PANORAMA_FALLBACK_HOST` and `SCAN_PANORAMA_FALLBACK_PORT`. The Go2
sender uses the latency guard from
`tools/patches/supermap_camera_queue_latency.patch`, bounding queued packets to
500 ms or 2 MB so navigation traffic is not starved during congestion.

When the panorama is no more than three seconds
older than the current front-camera frame, the VLM can use it as either
surrounding context or the active waypoint-selection view. The RViz
`导航模式` selector defaults to `自主导航` and also retains manual `前视相机`,
`Semantic-Geometric Global BEV`, `全景相机`, and `融合局部 BEV` modes for
diagnostics.
In panorama mode, the VLM node builds a new, stateless local BEV from the
current panorama RGB, current dual-LiDAR cloud, and current local BEV image.
The fused map itself never reuses a previous frame. Its sparse candidate
overlay first samples fixed 45-degree direction sectors (eight with the
default maximum sector width) and keeps several range-separated alternatives
inside each reachable sector. An Astra-style deterministic K-means++ pass
proposes ten navigable-region centers from up to 4000 currently safe pixels;
it adjusts only the preferred radial score inside a fixed sector, so it cannot
add a dense cluster of points or move bearing coverage away from the sampled
directions. After stabilization, a near-robot annulus (`0.65–1.10 m`) groups
proposals by their actual connected opening: a narrow opening keeps one
representative, while an opening spanning at least 120 degrees preserves its
distinct sector directions. Proposals whose bearings differ by no more than
12 degrees are deduplicated, and `SCAN_FUSED_CANDIDATE_MAX_COUNT=12` is a
safety cap rather than a fixed number of candidates.
A new point needs four consecutive safe frames. While the robot is stationary,
an established point holds its exact pixel for up to three seconds while
clearance, connectivity, or a source briefly fluctuates; a confirmed
obstruction (five frames and 2.8 seconds) or loss of hard-current safety still
removes it immediately. The sparse candidate overlay therefore has bounded
hysteresis, but the fused map underneath is rebuilt from current inputs only.
The map is available on
`/vlm_pixel_shadow/fused_local_bev`. The standalone `bev_viewer.py` window
displays it in one image canvas together with `/bev_map/hsgm_image`: it starts
with the fused local BEV, `M` switches to Semantic-Geometric Global BEV, and another `M`
switches back. Number keys `1`–`3` select Fused Local BEV, Semantic-Geometric Global BEV,
and Geometric Global BEV; legacy Global BEV and Local BEV views are not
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
  obstacle, unknown, robot-pose, and travel-history geometry without semantic
  class labels; and
- the Semantic-Geometric Global BEV, which uses the same world geometry plus
  accumulated `S#` object classes/positions and independent `H#` candidates.

The VLM is explicitly told how the three views relate and how to reconcile
them. Current visible obstacles in the panorama can veto a candidate, the
geometry map decides global connectivity and unknown space, and the semantic
map links named objects to global positions. Its preferred route mode is
`{"route_source":"geometric","geometric_x":X,"geometric_y":Y}`, where the
coordinates are normalized inside the Geometric Global BEV map border rather
than the full title-and-legend canvas. This lets the VLM choose a continuous
point between the sparse `P#`/`H#` candidates. The program accepts the point
only when it is in the robot-connected confirmed walkable component, has at
least the configured obstacle and semantic-object clearance, and remains
within the accepted navigation range. It then runs the same
`bev_astar.plan_bev_path` global planner used by RViz BEV global navigation;
the returned simplified waypoints are sent to SCAN in order and advanced
after the dog reaches and stabilizes at each intermediate point. `H#` and
`P#` remain available as explicit fallbacks via
`{"route_source":"hsgm"|"panorama","candidate_id":N}`. The VLM can mark a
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
  from moving the binary road boundary from frame to frame. One farthest
  visible return per one-degree bearing supplies an Astra-style soft
  free-ray-observation mask; it is candidate evidence, not a hard road edge.
- The current local-BEV obstacle skeleton supplies the stable displayed
  obstacle structure.
- Every current LiDAR obstacle return, including isolated thin returns, stays
  in SCAN's path-safety mask. Candidate generation samples the stable road
  component; the candidate layer treats at least six high returns in one local
  neighborhood as a confirmed obstacle. Isolated one- or two-return spikes
  therefore cannot make the VLM overlay blink while the stable local-BEV
  obstacle and confirmed point cluster remain hard safety evidence.

The fused free space is restricted to the component connected to the robot.
The fused map samples the connected safe component in fixed 45-degree
direction sectors (eight by default). Each sector keeps several spatially
separated range alternatives so an adjacent direction is not lost merely
because its single highest-scoring point is too close to another candidate.
A greedy pass then enforces Astra's shared Go2 `0.18 m` clearance and
`0.60 m` world-space spacing within a `2.95 m` maximum range. The K-means++
centers described above guide the preferred radius for each sector while the
fixed sectors retain responsibility for full bearing coverage.

Candidate stabilization separates stable obstacles from transient road
segmentation changes. A stable obstacle removes a point immediately. A
confirmed point cluster, clearance dip or momentary loss of road connectivity
must persist for five frames and 2.8 seconds, with total support grace capped
at three seconds, before a previously supported point is removed. A new point
must be proposed on four consecutive safe current-map frames. While the robot
is stationary, an established candidate keeps its original pixel and metric
position while the current map still supports it, so a one-to-two-pixel score
fluctuation cannot move it. Motion disables this position hold and follows
the latest frame immediately. This remains a current-frame check: no
historical fused map is retained.
A second world-space gate projects every candidate into Geometric Global BEV.
Current local fusion owns the complete 0.18 m robot clearance. The global map
is projected back into the local grid before sampling, at a default 0.10 m
known-obstacle tolerance, and each reachable direction sector is re-sampled
inside the local/global safe intersection. A fork therefore keeps its safe
left and right branch even when the first local score maximum lies close to a
historical global obstacle contour. Candidates outside the global view are
omitted. Global unknown cells remain eligible as frontiers because
current-frame fused evidence still establishes local reachability. A missing,
stale or mismatched
global image/metadata pair fails closed for primary fused candidates and
removes them until both are available again. Because the publisher sends the
image and metadata as two separate topics, the VLM node caches the latest pair
whose timestamps match exactly. During the short update interval it uses that
last synchronized pair rather than falsely clearing candidates; the pair still
obeys the 3.0-second freshness limit. The default 2.95 m range limit keeps
each target comfortably below SCAN's 5 m planning horizon, reducing the chance
that a long initial A* route is aborted and reversed after a new LiDAR frame.
To avoid an empty panorama when the road is still usable, candidate supply has
three layers. Primary candidates come from the current fusion and global
obstacle gate. Missing direction sectors are then filled from fresh HSGM
Global BEV candidates, converted from world into the robot-local frame and
checked once more against current local obstacle masks. If both sources are
empty while the panorama is fresh, strictly thresholded panorama-ground
candidates provide an emergency visual fallback. IDs remain tied to the fixed
direction sector, primary points are never overwritten, and all candidates
keep the configured spacing. Image labels and VLM prompts identify
`SEMANTIC-GEOMETRIC GLOBAL FALLBACK` and `PANORAMA-GROUND EMERGENCY` points explicitly so
the emergency fallback is not presented as complete geometric proof.
Stabilization is applied to the final composed set after these three sources
are merged, so switching between them cannot flash a missing sector.
Geometric Global BEV screens new proposals before stabilization; it does not
re-delete an established point because of a transient mismatch with the
current local map. For a narrow fork, the node groups stabilized candidates by
connected openings in a `0.65–1.10 m` annulus around the robot. A narrow
opening keeps one highest-priority candidate, while an opening spanning at
least `120°` is treated as open space and preserves its distinct sector
directions. This keeps the normal five-direction scene stable while allowing
6–12 genuinely separate branches.
A distance transform verifies corridor width and obstacle clearance.
Continuous reachable bearing intervals are aggregated into sparse regions
rather than placing dense points around the robot. The candidates are then
projected into the calibrated panorama with the same stable direction IDs.
Each candidate retains its fused-BEV pixel, LiDAR support, local-BEV support,
panorama-ground support, fitted local ground height, and K-means guidance
diagnostics. The VLM returns one `candidate_id`; that point is converted from
robot-local forward/left/height coordinates into a world goal through TF and
still requires RViz approval and SCAN-Planner collision checking.

This is a spatial/frame-local stability scheme; it does not create a temporal
map history. Each required source must be no older than
`SCAN_FUSED_SOURCE_MAX_AGE` (default `0.85` s). If local BEV, LiDAR, or
localization becomes stale, primary fused candidates are cleared and the
fused display shows which current source is missing. A fresh panorama is
still decoded independently so HSGM or panorama-ground fallback directions
can remain visible. Retained primary points never reuse an old fused map:
every point must still be safe in the current component and obstacle masks.
The background worker republishes the fused map and annotated
panorama as current sources change; a manual VLM request rebuilds immediately
from the same current sources.
The overlay is 960 pixels wide by default
(`SCAN_PANORAMA_OVERLAY_WIDTH`) and checks for updates every 0.15 s
(`SCAN_PANORAMA_OVERLAY_INTERVAL`).
This follows the common PIVOT/VLFM approach of giving a VLM geometry-verified
numbered proposal instead of asking it to invent continuous ground
coordinates. Fused candidate controls are
`SCAN_PANORAMA_CANDIDATE_MIN_RANGE` (default `0.35` m),
`SCAN_PANORAMA_CANDIDATE_MAX_RANGE` (default `2.95` m),
`SCAN_PANORAMA_MAX_CANDIDATES` (default `12`),
`SCAN_PANORAMA_CANDIDATE_CLEARANCE` (default `0.18` m, matching Astra's
shared Go2 robot clearance), `SCAN_PANORAMA_CANDIDATE_MIN_REGION`
(default `8°`), `SCAN_PANORAMA_CANDIDATE_MAX_REGION` (default `60°`), and
`SCAN_PANORAMA_CANDIDATE_MIN_SPACING` (default `0.60` m). Current-frame fusion
uses `SCAN_FUSED_LOCAL_BEV_SIZE=320`,
`SCAN_FUSED_SOURCE_MAX_AGE=0.85`, and
`SCAN_FUSED_CANDIDATE_CLEARANCE=0.18`,
`SCAN_FUSED_CANDIDATE_MAX_RANGE=2.95`,
`SCAN_FUSED_CANDIDATE_MAX_COUNT=12`,
`SCAN_FUSED_CANDIDATE_HOLD_SECONDS=3.0`, and
`SCAN_FUSED_GLOBAL_MAP_MAX_AGE=3.0`; the output topic is configurable with
`SCAN_FUSED_LOCAL_BEV_TOPIC`. K-means guidance is controlled by
`SCAN_FUSED_CANDIDATE_CLUSTER_COUNT=10`,
`SCAN_FUSED_CANDIDATE_CLUSTER_ITERATIONS=64`,
`SCAN_FUSED_CANDIDATE_CLUSTER_SEED=42`, and
`SCAN_FUSED_CANDIDATE_CLUSTER_BONUS=0.50`. `/LIO/clouds_lidar` uses FAST-LIO
`cloud_registered_body` values by default and transforms them from `body` to
the candidate `base` frame through TF; set
`SCAN_FUSED_CLOUD_COORDINATE_FRAME=world` only for a replay source whose point
values are truly world-aligned.
The candidate-to-panorama mapping uses the same Astra/Insta360 calibration as
the other Go2 project by default:
`SCAN_PANORAMA_CALIBRATION=$HOME/SuperMap/calibration_panorama.yaml`. Candidate
forward, left, and fitted-local-ground height coordinates are transformed by
the calibration's optical pose and projected as full 3D points onto the
equirectangular panorama. Markers near the horizontal wrap seam are drawn on
both sides of the image. Only when that calibration cannot be loaded does the
code fall back to the older height/horizon model, controlled by
`SCAN_PANORAMA_CAMERA_HEIGHT=0.45`,
`SCAN_PANORAMA_HORIZON_FRACTION=0.50`, and
`SCAN_PANORAMA_FORWARD_OFFSET=0`.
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
`SCAN_PANORAMA_TARGET_NEAR_DISTANCE` (default `2.0 m`) are reported as already
found: the box remains visible, but no radar/global-BEV projection, `OBSERVE`
goal or SCAN approval is created. This avoids the floor-ray error for nearby
objects on desks and tables, where the box-bottom ray would otherwise pass
through the tabletop and intersect distant floor. For farther targets, the box
bearing is combined with the measured range to place the ground footprint; a
connected, collision-free route candidate is then selected as the green
`OBSERVE` goal, preferring a `1.10 m` standoff while enforcing at least
`0.70 m` target clearance. Tune these with
`SCAN_PANORAMA_TARGET_STANDOFF` and
`SCAN_PANORAMA_TARGET_MIN_CLEARANCE`; confidence and projection range are
controlled by `SCAN_PANORAMA_TARGET_MIN_CONFIDENCE` (default `0.60`) and
`SCAN_PANORAMA_TARGET_MAX_RANGE` (default `15.0`). The existing RViz approval
step still precedes publishing the SCAN goal.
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
pin a protocol.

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
`SCAN_CAMERA_ENABLE=0`. YOLO, SegFormer, and the depth-color camera overlay are
disabled by default and can be enabled explicitly with their `SCAN_*_ENABLE`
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
Selection is manual by default: startup does not call the VLM. Click
`VLM 选点 / 重选` in the RViz approval panel to request one selection. Set
`SCAN_VLM_AUTO_SELECT=1` only when the previous automatic query loop is
explicitly desired.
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

Navigation is approval-gated. A locked point does not publish anything to
`/move_base_simple/goal` until `批准并发送到 SCAN` is clicked in the
`VLM Approval` RViz panel. Approval publishes exactly one goal to SCAN;
`让 VLM 重选` clears the locked point, marker, and approval state, then
requests a new low-reasoning selection. SCAN still performs its normal
planning, collision checks, and emergency stop. Set `SCAN_VLM_DRIVE=0` for
display-only validation.

Build the workstation node once:

```bash
source /opt/ros/foxy/setup.bash
colcon build --packages-select scan_planner \
  --cmake-args -DCMAKE_BUILD_TYPE=Release
```

Start or stop the overlay without restarting LIO or SCAN:

```bash
./tools/start_yolo_overlay.sh
./tools/stop_yolo_overlay.sh
```

To start or stop the robot-side detector without restarting the camera stack:

```bash
SCAN_YOLO_LOCAL_OVERLAY=0 ./tools/start_yolo_overlay.sh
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
`SCAN_YOLO_PORT`, and `SCAN_YOLO_STALE`. Set `SCAN_YOLO_ENGINE` to
`perception/engines/yolov8n_fp16.engine` to fall back to the old COCO detector;
omit `SCAN_YOLO_CLASSES_SOURCE` only when the remote `SCAN_YOLO_NAMES` file is
already present.

The open vocabulary lives in `perception/yolo_world/classes.txt`. Export and
engine-build commands are in `perception/README.md`.

Logs:

- `/tmp/scan_planner_logs/yolo.log`
- `/tmp/scan_planner_logs/yolo_http.log`
- `/tmp/scan_planner_local_logs/combined_camera_overlay.log`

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

Reference DDS configurations:

```text
tools/cyclonedds_go2_eth0.xml
tools/cyclonedds_workstation_lo.xml
```

# lio_sc_pgo

ROS 2 Foxy port of the public
[`gisbi-kim/FAST_LIO_SLAM`](https://github.com/gisbi-kim/FAST_LIO_SLAM)
SC-PGO pipeline. It keeps the public loop-detection and pose-graph structure
and adds bounded, algorithm-based recovery for global drift:

1. Scan Context with 20 rings, 60 sectors, ring-key KD-tree candidates,
   sector-key alignment, and column-wise cosine distance.
2. PCL point-to-point ICP between the current cloud and a candidate-centered
   historical submap.
3. GTSAM ISAM2 pose-graph optimization with fixed odometry factors and a
   Cauchy robust kernel on loop factors.
4. A live-scan relocalization gate. A large graph correction freezes output
   until the stationary live scan independently relocalizes against history.

The ROS 1 reference uses keyframe-only output. This package adds the transport
layer required by SCAN-Planner: continuous corrected odometry, input health,
an explicit coordinate reset epoch, and an absolute relocalized pose.

## Data flow

```text
FAST-LIO2
  -> /Odometry
  -> /cloud_registered_body
       -> lio_sc_pgo
            -> /LIO/pgo/odom
            -> /LIO/pgo/health
            -> /LIO/pgo/pose_reset_epoch
            -> /LIO/pgo/status
            -> /LIO/pgo/loop_markers
                 -> lio_bridge
                      -> /LIO/odom_vehicle
                      -> /LIO/odom_imu
                      -> /LIO/clouds_lidar
                      -> /LIO/health
                      -> /LIO/pose_reset_epoch
                           -> SCAN-Planner
```

`lio_sc_pgo` does not publish TF. `lio_bridge` remains the single owner of the
`world -> base -> body` transform tree, L1 point-cloud fusion, and chassis
velocity estimation.

## Algorithm

- Keyframes are created when continuous translation or rotation accumulation
  crosses `0.5 m` or `10 deg`.
- Each keyframe cloud is cropped and voxel-filtered at `0.4 m` before Scan
  Context and ICP.
- Scan Context queries only history before the current keyframe and excludes
  the most recent `30` keyframes. The descriptor implementation and the
  `0.1` sector-key local rotation search follow the public implementation.
- The history submap around the Scan Context candidate is transformed into the
  candidate keyframe frame using the optimized graph poses. ICP runs in that
  same frame, so its final transform is directly the graph measurement
  `T_candidate_current`.
- ICP starts from the graph-predicted relative pose, the Scan Context yaw
  hypothesis, and the identity-translation fallback. A candidate is accepted
  only when ICP converges, the mean squared nearest-neighbour error over inliers
  is below `0.05 m^2`, and the inlier ratio is at least `0.45`.
- GTSAM uses:
  - `PriorFactor` at the first keyframe;
  - `BetweenFactor` for adjacent raw keyframes, with odometry covariance that
    grows quadratically with keyframe translation and rotation;
  - robust Cauchy `BetweenFactor` for loops. The six-dimensional covariance is
    obtained from the final inlier point-to-point registration Hessian
    `H = sum(J^T J)` and `sigma^2 = fitness / 3`; weak geometric directions
    therefore retain large uncertainty instead of being given artificial
    strong constraints.
- GTSAM `Pose3` tangent order is `[rotation (3), translation (3)]`. The noise
  vector follows this order explicitly.
- The solver uses stable ISAM2 without in-place variable deletion. It retains
  `max_keyframes` (default `500`) active poses plus a small headroom, then
  rebuilds a fresh ISAM2 from the current nonlinear odometry and loop factors.
  This avoids a GTSAM 4.0.2 `IncrementalFixedLagSmoother` failure where a
  stale Bayes-tree variable can remain after a keyframe is marginalized.
- A bounded persistent global map stores keyframe clouds and global poses,
  independently of the active solver window. One Scan Context database serves
  recovery and normal loop queries. Normal loop candidates and their submaps
  stay within the active graph window.
- Each rebuilt graph re-anchors its oldest pose at the optimized estimate and
  recreates the adjacent odometry and active loop constraints. This preserves
  the global coordinate frame while bounding CPU and memory use.
- Smoothing runs in a worker thread. ICP never runs in the odometry callback.

## Continuous correction and SCAN safety

For every incoming FAST-LIO odometry frame:

```text
T_correction = T_optimized_latest_keyframe * inverse(T_raw_latest_keyframe)
T_output     = T_correction * T_raw
```

This preserves the FAST-LIO frame rate instead of publishing only optimized
keyframe poses.

Small graph corrections are applied continuously. When graph optimization
moves the current corrected pose by at least `0.25 m` or `5 deg`, recovery begins.

1. freezes the pose graph and stops adding keyframes;
2. keeps the last trusted correction and publishes `/LIO/pgo/health=false`;
3. waits until the chassis reports near-zero speed for `0.8 s` (or falls back
   to a stationary raw pose when chassis speed is unavailable);
4. queries the bounded persistent global Scan Context map without modifying
   its descriptor database;
5. builds the candidate-centered global submap and runs ICP against the live
   scan;
6. requires at least `2` consecutive stationary hypotheses from distinct fresh
   scans whose resulting global poses agree within `0.20 m` and `3 deg`.

For an accepted live-scan hypothesis:

```text
T_map_current = T_optimized_candidate * T_candidate_current
T_map_raw     = T_map_current * inverse(T_raw_current)
```

The node logs `T_map_current`, calls `/fastlio/reset_localization`, and waits
for its acknowledgement, a new
`/fastlio/reset_epoch`, and a valid health report after that epoch followed by a
fresh scan. It then rebuilds only the active fixed-lag graph and anchors
its first keyframe at `T_map_current`, while preserving the global map. Only
after that anchor exists does it publish `/LIO/pgo/pose_reset_epoch` and resume
output.

The bridge also latches a recovery request when its independent Sport-velocity
comparison detects persistent drift or a pose jump. Short FAST-LIO health gaps
pause output without deleting history. A pose discontinuity starts the same
global relocalization and local-map rebuild path.

The node latches `/LIO/pgo/health=false` at startup and publishes only health
changes; late subscribers receive the retained state. Loop markers update
when the graph changes and clear once when the last loop disappears.
`/LIO/pgo/status` exposes graph size, loop fitness/inlier ratio
and residual, applied correction, recovery stage, attempt and acceptance
counts, relocalization fitness/inlier values, and the latest decision.

The accepted relocalization pose is logged at the moment of acceptance.
There is no separate pose topic because the
bridge and SCAN consume the latched reset epoch followed by corrected odometry.

## Build

GTSAM 4.x is required. The current workstation has a compatible GTSAM 4.2
installation under `~/.local/calib_deps`. For example:

```bash
source /opt/ros/foxy/setup.bash
colcon build --packages-select lio_sc_pgo --symlink-install \
  --cmake-args -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$HOME/.local/calib_deps"
```

`tools/install_gtsam_foxy.sh` provides a reproducible installation path on a
new host.

## Main parameters

See `config/sc_pgo.yaml`. The defaults preserve the public SC-PGO algorithms
and use Go2-specific integration parameters:

- `scan_context_lidar_height: 0.22` shifts the body-frame cloud to floor height
  for the maximum-height Scan Context descriptor. It is a sensor-mount
  parameter, not a dataset-independent constant.
- `scan_context_max_radius: 25.0` fits the Go2 indoor operating range.
- `scan_context_distance_threshold: 0.30`.
- `loop_history_search_radius: 25` keyframes around the candidate.
- `icp_max_correspondence_distance: 1.0` restricts local correspondences to
  the same place instead of spanning tens of metres.
- `loop_fitness_score_threshold: 0.05` and `loop_min_inlier_ratio: 0.45`.
- `loop_detection_period_sec: 1.0` is also the retry period while stationary
  relocalization is required.
- `pose_reset_translation_m: 0.25` and `pose_reset_rotation_deg: 5.0` are the
  continuity gate that switches from continuous correction to relocalization.
- `relocalization_fitness_threshold: 0.04`,
  `relocalization_min_inlier_ratio: 0.55`, and
  `relocalization_consensus_count: 2`.
- `max_keyframes: 500` bounds the active fixed-lag pose-graph window.
- `max_global_keyframes: 2000` bounds the persistent recovery map.
- `relocalization_stationary_chassis_speed_mps: 0.05` and
  `chassis_speed_max_age_sec: 0.30` define the chassis stillness signal used
  before relocalization.

No synthetic correctness tests are included here. Validation uses public
LiDAR data and the real Go2 sensor stream.

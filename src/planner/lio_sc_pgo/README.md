# lio_sc_pgo

ROS 2 Foxy port of the public
[`gisbi-kim/FAST_LIO_SLAM`](https://github.com/gisbi-kim/FAST_LIO_SLAM)
SC-PGO pipeline. It keeps the public loop-detection and pose-graph structure
and adds bounded, algorithm-based recovery for global drift:

1. Scan Context with 20 rings, 60 sectors, ring-key KD-tree candidates,
   sector-key alignment, and column-wise cosine distance.
2. PCL GICP between the current cloud and a candidate-centered historical
   submap, with a bounded point-to-point ICP fallback when GICP cannot produce
   an accepted transform.
3. GTSAM ISAM2 pose-graph optimization with fixed odometry factors and a
   Cauchy robust kernel on loop factors.
4. A live-scan relocalization gate. A large graph correction freezes output
   until the stationary live scan independently relocalizes against history.
5. Multi-frame loop confirmation. A candidate must report a consistent
   correction from independent keyframes before a loop factor is queued.
6. A checksummed, atomically replaced persistent global map. On restart the
   map is loaded for Scan Context relocalization but is never treated as a
   trusted live pose until the stationary robot matches it.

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
            -> /LIO/pgo/map_correction
            -> /LIO/pgo/status
            -> /LIO/pgo/loop_markers
            <-> /lio_sc_pgo/save_map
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

The SC-PGO keyframe/loop cloud input remains the Mid-360 registered body cloud
by default. L1 continues to enrich the downstream SCAN/navigation cloud after
the calibrated bridge transform. Promoting L1 into the Scan Context/GICP cloud
requires separate synchronized time-offset and extrinsic validation on the live
robot, so it is intentionally not enabled without field data.

## Algorithm

- Keyframes are created when continuous translation or rotation accumulation
  crosses `0.5 m` or `10 deg`.
- Raw registered scans are first filtered by radial range, height, occupied
  azimuth bins and elevated structural support. Degenerate ground-only scans
  cannot create keyframes or descriptors. Accepted keyframe clouds are then
  voxel-filtered at `0.4 m` before Scan Context and ICP.
- Scan Context queries only history before the current keyframe and excludes
  the most recent `40` keyframes. The descriptor implementation and the
  `0.1` sector-key local rotation search follow the public implementation.
- Scan Context returns up to eight descriptor candidates. Each candidate is
  checked against the current optimized pose and rejected when it is more than
  `4.0 m` from the graph prediction, preventing visually similar, physically
  distant corridors from creating false loops.
- The history submap around the Scan Context candidate is transformed into the
  candidate keyframe frame using the optimized graph poses. Registration runs
  in that same frame, so its final transform is directly the graph measurement
  `T_candidate_current`.
- Registration starts from the graph-predicted relative pose, the Scan Context
  yaw hypothesis, and the identity-translation fallback. GICP uses local
  covariance estimates from the voxelized keyframes. A result is accepted only
  when it converges to a valid rigid transform, the mean squared
  nearest-neighbour error over inliers is below `0.03 m^2`, and the inlier ratio
  is at least `0.55`. If GICP fails, point-to-point ICP is tried and the status
  JSON records which method produced the result.
- A geometrically accepted loop is still pending until `loop_consensus_count`
  independent query keyframes report a similar correction (`0.20 m` and `3 deg`
  by default). Adjacent historical keyframes within `1.0 m / 20 deg` count as
  the same revisited place, so a normal descriptor-index change does not drop a
  real loop. An inconsistent residual, an empty candidate window, or a graph
  reset clears the pending confirmation.
- A confirmed correction above `2.0 m / 20 deg` is not inserted directly into
  the local graph. It invokes the independent stationary live-scan
  relocalization and FAST-LIO reset path instead.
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
  `max_keyframes` (default `1000`) active poses plus a small headroom, then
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

## Persistent global map and startup relocalization

When `persistent_map_path` is non-empty, the node keeps a bounded global map of
keyframe indices, optimized `T_world_keyframe` poses, and voxelized local
clouds. The binary format has an explicit magic/version, finite-value and size
checks, a trailing FNV-1a checksum, and atomic temporary-file replacement.
Rejected/truncated files are never overwritten.

On shutdown the node saves the map if new keyframes or pose-graph corrections
changed the current revision. The normal Go2 stop script also calls
`/lio_sc_pgo/save_map` before stopping the node so a large map has time to
finish writing:

```bash
ros2 service call /lio_sc_pgo/save_map std_srvs/srv/Trigger {}
```

If a stored map exists at startup:

1. the node loads and validates it before accepting live topics;
2. the active pose graph remains empty and `health=false`;
3. the live, stationary scan is matched against the stored Scan Context and
   submap database;
4. the existing consensus and FAST-LIO local-map reset path runs;
5. only after the reset epoch and next valid scan is a new active session
   anchored in the old map frame.

This is a prior-map/reuse layer. Stored historical poses are not rewritten by a
new session; the current session is anchored at the relocalized pose and
continues its bounded active pose graph. The file contains geometry and poses,
not the session-only BEV images or VLM visual history.

Panorama frames are not sent to this C++ pose graph. A future visual place
verification gate should use compact workstation-side descriptors or pass/fail
results; raw panorama images must not enter the Go2 optimization path.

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
3. waits until the FAST-LIO raw pose stays within its maximum excursion for
   `0.8 s` and fresh chassis speed is near zero for the same window; stale
   chassis evidence falls back to the raw-pose check. The registered scan
   window needs at least 70% time coverage because the 5 Hz stream may leave
   only four samples between window boundaries;
4. queries the bounded persistent global Scan Context map without modifying
   its descriptor database;
5. builds the candidate-centered global submap and runs ICP against the live
   scan;
6. requires at least `2` consecutive stationary hypotheses spanning at least
   `1.5 s`, from fresh scans whose global candidate indices differ by no more
   than `2` and whose resulting global poses agree within `0.20 m` and `3 deg`.
7. rejects a runtime recovery when its correction exceeds `1.20 m` or `10 deg`.
   When bridge drift started recovery, the correction must also fit
   `1.5 * bridge_disagreement + 0.35 m` using fresh
   `/LIO/bridge/drift_disagreement_m` evidence. Startup relocalization remains
   exempt because a persisted map can require a legitimate large first match.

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

Before a small loop correction is committed, the node publishes the planar
world correction `T_map_new = delta * T_map_old` on
`/LIO/pgo/map_correction`. The message is a latched
`geometry_msgs/TransformStamped`; `child_frame_id` is `epoch:N`, identifying
the raw-pose session to which the transform applies. The same convention is
used immediately before a relocalization reset: existing observations in the
old epoch are moved first, then the new FAST-LIO session is anchored directly
in the corrected global map. This keeps historical BEV geometry consistent
with corrected scans without applying later session corrections to completed
map epochs.

The bridge also latches a recovery request when its independent Sport-velocity
comparison detects persistent drift or a pose jump. Short FAST-LIO health gaps
pause output without deleting history. A pose discontinuity starts the same
global relocalization and local-map rebuild path. While its pose outputs are
paused, the bridge continues publishing the current drift disagreement at
10 Hz on `/LIO/bridge/drift_disagreement_m`; SC-PGO uses its receipt time to
reject recovery if this evidence stream is unavailable.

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
- `scan_context_distance_threshold: 0.28`.
- `loop_history_search_radius: 25` keyframes around the candidate.
- `registration_method: gicp` with `icp_point_to_point_fallback: true`.
- `icp_max_correspondence_distance: 1.0` restricts local correspondences to
  the same place instead of spanning tens of metres.
- `loop_fitness_score_threshold: 0.03` and `loop_min_inlier_ratio: 0.55`.
- `loop_consensus_count: 3`, `loop_consensus_translation_m: 0.20`, and
  `loop_consensus_rotation_deg: 3.0` reject isolated false loops.
- `loop_detection_period_sec: 1.0` is also the retry period while stationary
  relocalization is required.
- `pose_reset_translation_m: 0.12` and `pose_reset_rotation_deg: 3.0` are the
  continuity gate that switches from continuous correction to relocalization.
- `relocalization_fitness_threshold: 0.055`,
  `relocalization_min_inlier_ratio: 0.58`, and
  `relocalization_consensus_count: 2`.
  Startup relocalization compares a live scan with the older persisted global
  map, so it needs a slightly wider fitness gate than normal loop closure.
  The inlier-ratio, consensus and stationary checks remain strict; ordinary
  loops still use the `0.03` threshold above.
- `relocalization_consensus_min_span_sec: 1.5` and
  `relocalization_consensus_candidate_index_delta: 2` prevent two adjacent
  tries from confirming a transient global candidate.
- `relocalization_runtime_max_correction_translation_m: 1.20` and
  `relocalization_runtime_max_correction_rotation_deg: 10.0` bound recovery
  during an active session. `relocalization_drift_consistency_factor: 1.50`,
  `relocalization_drift_consistency_margin_m: 0.35`, and
  `relocalization_drift_evidence_max_age_sec: 1.0` additionally require a
  bridge-triggered correction to agree with the measured bridge drift.
- `max_keyframes: 1000` bounds the active fixed-lag pose-graph window.
- `max_global_keyframes: 4000` bounds the persistent recovery map.
- `persistent_map_path` defaults to
  `/home/unitree/SCAN-Planner/maps/lio_sc_pgo_global.map`;
  `persistent_map_load_enabled` and `persistent_map_save_enabled` can disable
  loading or saving independently.
- `relocalization_stationary_translation_m: 0.03`,
  `relocalization_stationary_rotation_deg: 1.5`,
  `relocalization_stationary_chassis_speed_mps: 0.05`, and
  `chassis_speed_max_age_sec: 0.30` define the raw-pose and fresh chassis
  stillness checks used together before relocalization. Raw translation is
  the maximum offset from the first sample, not the sum of zero-mean scan
  jitter. Long ICP alignments are rechecked against fresh input, end-to-end
  raw pose motion, and fresh chassis speed, while recovery retries use a
  dedicated periodic worker path.
- `mapping_min_range_m`, `mapping_min_z_m`, `mapping_max_z_m`,
  `mapping_min_points`, `mapping_min_occupied_azimuth_bins` and
  `mapping_min_elevated_points` filter raw scans before keyframe creation.

Build and run the ROS-independent tests with:

```bash
source /opt/ros/foxy/setup.bash
colcon build --packages-select lio_sc_pgo --symlink-install \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_PREFIX_PATH="$HOME/.local/calib_deps"
(cd build/lio_sc_pgo && ctest --output-on-failure)
```

The tests cover recovery state transitions, bounded graph compaction, loop
consensus, GICP/point-to-point registration, persistent-map round trips, and
startup relocalization database reconstruction. Real-robot validation is still
required for final GICP and consensus thresholds.

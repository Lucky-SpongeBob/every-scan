# Debug workspace

This directory holds diagnostic helpers and generated artifacts that are not
part of the normal Go2 runtime entry points.

```text
debug/
  tools/             calibration, point-cloud capture, and VLM snapshot helpers
  maps/              small sample/debug point-cloud maps
  pointcloud_views/  on-demand camera/top-down snapshots (ignored by Git)
  calibration/       calibration reports and overlays (ignored by Git)
  geometry/          temporary BEV geometry captures (ignored by Git)
  panorama_*_debug/  temporary panorama segmentation captures (ignored by Git)
  vlm_*_debug/       temporary VLM input/meta captures (ignored by Git)
```

Normal stack startup, stopping, control, networking, and ROS services remain in
`tools/`. Do not move those runtime entry points here.

The VLM snapshot flow renders the live five-second point-cloud window on demand.
No image sequence is written continuously.

Temporary captures may be deleted at any time. They must not become runtime
inputs, must not replace version-controlled reference maps, and must not be
committed. Put repeatable capture code under `debug/tools/` instead.

Typical commands:

```bash
./debug/tools/capture_vlm_navigation_snapshot.sh
./debug/tools/start_rolling_topdown.sh
python3 debug/tools/calibrate_world_alignment.py
python3 debug/tools/calibrate_l1_to_mid360.py
```

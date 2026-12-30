foreach(required_variable FASTLIO_CONFIG BRIDGE_CONFIG FASTLIO_PATCH)
  if(NOT DEFINED ${required_variable})
    message(FATAL_ERROR "${required_variable} was not provided")
  endif()
endforeach()

file(READ "${FASTLIO_CONFIG}" fastlio_config)
file(READ "${BRIDGE_CONFIG}" bridge_config)
file(READ "${FASTLIO_PATCH}" fastlio_patch)

function(require_text input expected description)
  string(FIND "${input}" "${expected}" position)
  if(position EQUAL -1)
    message(FATAL_ERROR "${description}: missing '${expected}'")
  endif()
endfunction()

# Online radar-to-IMU extrinsic estimation can rotate and translate the
# registered cloud as the robot moves. The calibrated extrinsic is fixed by
# design; keep both the runtime profile and the pinned FAST-LIO patch aligned.
require_text(
  "${fastlio_config}"
  "extrinsic_est_en: false"
  "FAST-LIO must not estimate MID-360 extrinsics online")
require_text(
  "${fastlio_patch}"
  "declare_parameter<bool>(\"mapping.extrinsic_est_en\", false)"
  "FAST-LIO patch must default online extrinsic estimation off")
require_text(
  "${fastlio_config}"
  "scan_publish_divisor: 2"
  "FAST-LIO registered scans must remain capped before cloud fusion")

# The bridge uses a fixed IMU-body to base transform. Re-aligning it on every
# restart would redefine map yaw and make a previously good cloud look shifted.
require_text(
  "${bridge_config}"
  "align_base_on_start: false"
  "lio_bridge must preserve the calibrated base alignment across restarts")
require_text(
  "${bridge_config}"
  "secondary_cloud_max_age: 0.12"
  "L1 fusion must reject sweeps that cannot be aligned to the current motion pose")
require_text(
  "${bridge_config}"
  "drift_magnitude_topic: /LIO/bridge/drift_disagreement_m"
  "SC-PGO must receive fresh bridge drift evidence during runtime recovery")
require_text(
  "${bridge_config}"
  "cloud_min_range_m: 0.20"
  "raw fused clouds must reject self-returns and metric outliers")
require_text(
  "${bridge_config}"
  "cloud_max_range_m: 20.0"
  "raw fused clouds must have a bounded observation range")

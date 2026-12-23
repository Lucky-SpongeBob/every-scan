#!/usr/bin/env bash
set -euo pipefail

WS="${1:-$HOME/fastlio_ws}"
SRC="$WS/src/FAST_LIO"
IKD_SRC="$SRC/include/ikd-Tree"
GRAPH_WS="${SCAN_REMOTE_GRAPH_WS:-/unitree/module/graph_pid_ws}"
PATCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/patches"
IKD_PATCH="$PATCH_DIR/fast_lio_ikd_runtime_clear.patch"
PATCHES=(
  "$PATCH_DIR/fast_lio_foxy_service_callback.patch"
  "$PATCH_DIR/fast_lio_tf_remap.patch"
  "$PATCH_DIR/fast_lio_gravity_alignment.patch"
  "$PATCH_DIR/fast_lio_dense_map_save.patch"
  "$PATCH_DIR/fast_lio_health_gate.patch"
  "$PATCH_DIR/fast_lio_cloud_rate.patch"
)
UPSTREAM="https://github.com/hku-mars/FAST_LIO.git"
COMMIT="a4743b095409588842a5b30ddfa27e29d2f99164"
IKD_COMMIT="e2e3f4e9d3b95a9e66b1ba83dc98d4a05ed8a3c4"

apply_patch_once() {
  local repo="$1" patch="$2" component="$3"
  if git -C "$repo" apply --check "$patch"; then
    git -C "$repo" apply "$patch"
  elif git -C "$repo" apply --reverse --check "$patch"; then
    echo "$component patch already applied: $(basename "$patch")"
  else
    echo "$component source does not match pinned revision or patch context: $patch" >&2
    return 1
  fi
}

if [[ ! -f /opt/ros/foxy/setup.bash ]]; then
  echo "ROS 2 Foxy is required: /opt/ros/foxy/setup.bash not found" >&2
  exit 1
fi

# shellcheck disable=SC1091
set +u
source /opt/ros/foxy/setup.bash
if [[ -f "$GRAPH_WS/install/local_setup.bash" ]]; then
  # shellcheck disable=SC1090,SC1091
  source "$GRAPH_WS/install/local_setup.bash"
fi
set -u

mkdir -p "$WS/src"
if [[ ! -d "$SRC" ]]; then
  git clone --recursive "$UPSTREAM" "$SRC"
  git -C "$SRC" checkout "$COMMIT"
  git -C "$SRC" submodule update --init --recursive
elif [[ ! -d "$SRC/.git" ]]; then
  echo "$SRC exists but is not a Git checkout; remove it or choose another workspace" >&2
  exit 1
else
  git -C "$SRC" fetch origin "$COMMIT"
  git -C "$SRC" checkout "$COMMIT"
  git -C "$SRC" submodule update --init --recursive
fi

if ! ikd_root="$(git -C "$IKD_SRC" rev-parse --show-toplevel 2>/dev/null)" ||
   [[ "$ikd_root" != "$(cd "$IKD_SRC" && pwd -P)" ]]; then
  echo "ikd-Tree submodule was not initialized: $IKD_SRC" >&2
  exit 1
fi
git -C "$IKD_SRC" checkout "$IKD_COMMIT"
apply_patch_once "$IKD_SRC" "$IKD_PATCH" ikd-Tree

for patch in "${PATCHES[@]}"; do
  apply_patch_once "$SRC" "$patch" FAST-LIO
done

cd "$WS"
colcon build --symlink-install --packages-select fast_lio \
  --cmake-args -DCMAKE_BUILD_TYPE=Release

echo "FAST-LIO2 built in $WS"
echo "source $WS/install/local_setup.bash"

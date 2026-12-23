#!/usr/bin/env bash
set -euo pipefail

PREFIX="${GTSAM_PREFIX:-/usr/local}"
GTSAM_TAG="${GTSAM_TAG:-4.2.0}"
GTSAM_REPOSITORY="${GTSAM_REPOSITORY:-https://github.com/borglab/gtsam.git}"
FORCE=0

usage() {
  cat <<'EOF'
Usage: install_gtsam_foxy.sh [--prefix DIR] [--force]

Build and install GTSAM 4.2.0 for the ROS 2 Foxy colcon workspace.

Options:
  --prefix DIR  Installation prefix (default: /usr/local or $GTSAM_PREFIX)
  --force       Rebuild even when GTSAMConfig.cmake already exists
  -h, --help    Show this help

Environment overrides:
  GTSAM_PREFIX, GTSAM_TAG, GTSAM_REPOSITORY

After installation, build lio_sc_pgo with:
  colcon build --packages-select lio_sc_pgo --symlink-install \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=DIR
EOF
}

while (($# > 0)); do
  case "$1" in
    --prefix)
      (($# >= 2)) || { echo "--prefix requires a directory" >&2; exit 2; }
      PREFIX=$2
      shift 2
      ;;
    --prefix=*)
      PREFIX=${1#*=}
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$PREFIX" || "$PREFIX" != /* ]]; then
  echo "installation prefix must be an absolute path: $PREFIX" >&2
  exit 2
fi

for command in cmake git c++; do
  if ! command -v "$command" >/dev/null 2>&1; then
    echo "required command not found: $command" >&2
    exit 1
  fi
done

CONFIG="$PREFIX/lib/cmake/GTSAM/GTSAMConfig.cmake"
if [[ -f "$CONFIG" && $FORCE -eq 0 ]]; then
  echo "GTSAM is already installed: $CONFIG"
  echo "Use --force to rebuild it."
  exit 0
fi

if ! mkdir -p "$PREFIX" 2>/dev/null || [[ ! -w "$PREFIX" ]]; then
  echo "installation prefix is not writable: $PREFIX" >&2
  echo "Choose --prefix or run with sufficient permissions." >&2
  exit 1
fi

BUILD_DIR=$(mktemp -d "${TMPDIR:-/tmp}/gtsam-build.XXXXXX")
trap 'rm -rf "$BUILD_DIR"' EXIT

source_dir="$BUILD_DIR/source"
build_dir="$BUILD_DIR/build"
git clone --depth 1 --branch "$GTSAM_TAG" "$GTSAM_REPOSITORY" "$source_dir"

cmake -S "$source_dir" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DGTSAM_BUILD_TESTS=OFF \
  -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
  -DGTSAM_BUILD_UNSTABLE=ON \
  -DGTSAM_BUILD_PYTHON=OFF \
  -DGTSAM_WITH_TBB=OFF \
  -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF \
  -DGTSAM_USE_SYSTEM_EIGEN=ON

cmake --build "$build_dir" --parallel "$(nproc)"
cmake --install "$build_dir"

echo "Installed GTSAM $GTSAM_TAG to $PREFIX"
echo "Use -DCMAKE_PREFIX_PATH=$PREFIX when building lio_sc_pgo."

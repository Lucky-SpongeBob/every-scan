#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
LOCAL_WS=$(cd -- "$SCRIPT_DIR/.." && pwd)
PYTHON_EXECUTABLE=${SCAN_PYTHON:-/usr/bin/python3}
PYTHON_VERSION=$(
  "$PYTHON_EXECUTABLE" -c \
    'import sys; print("%d.%d" % sys.version_info[:2])'
)
MODEL_DIR=${SCAN_PANORAMA_ROAD_MODEL_DIR:-$LOCAL_WS/perception/models/segformer_b0_ade_512}
MODEL_FILE=$MODEL_DIR/model.onnx
PYTHON_DIR=${SCAN_PANORAMA_ROAD_PYTHON_DIR:-$LOCAL_WS/perception/.venv/lib/python$PYTHON_VERSION/site-packages}
BASE_URL=${SCAN_PANORAMA_ROAD_MODEL_BASE_URL:-https://hf-mirror.com/optimum/segformer-b0-finetuned-ade-512-512/resolve/main}
ONNX_RUNTIME_VERSION=${SCAN_PANORAMA_ROAD_ONNXRUNTIME_VERSION:-1.16.3}
PIP_INDEX_URL=${SCAN_PANORAMA_ROAD_PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}

mkdir -p "$MODEL_DIR" "$PYTHON_DIR"

download_if_missing() {
  local name=$1
  local destination=$MODEL_DIR/$name
  if [[ -s "$destination" ]]; then
    return
  fi
  local temporary=$destination.part
  printf '下载 %s\n' "$name"
  curl -fL --retry 3 --connect-timeout 15 \
    "$BASE_URL/$name" \
    -o "$temporary"
  mv "$temporary" "$destination"
}

download_if_missing model.onnx
download_if_missing config.json
download_if_missing preprocessor_config.json

if ! PYTHONPATH="$PYTHON_DIR${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON_EXECUTABLE" -c \
    "import onnxruntime; assert onnxruntime.__version__ == '$ONNX_RUNTIME_VERSION'" \
    >/dev/null 2>&1; then
  "$PYTHON_EXECUTABLE" -m pip install \
    --disable-pip-version-check \
    --no-input \
    --index-url "$PIP_INDEX_URL" \
    --trusted-host "$(printf '%s' "$PIP_INDEX_URL" | sed -E 's#https?://([^/]+).*#\1#')" \
    --target "$PYTHON_DIR" \
    "onnxruntime==$ONNX_RUNTIME_VERSION"
fi

PYTHONPATH="$PYTHON_DIR${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON_EXECUTABLE" -c \
    "import onnxruntime; print('onnxruntime', onnxruntime.__version__)"
printf '全景路面分割模型与 CPU 推理依赖已就绪: %s\n' "$MODEL_FILE"

"""Low-latency walkable-surface segmentation for the 360-degree panorama.

The SegFormer-B0 ADE20K masks are visual evidence only.  They never replace
LiDAR clearance, the fused local BEV, the global BEVs, or SCAN-Planner's
collision and motion checks.
"""

from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np


# This node is budgeted as a one-core perception worker.  OpenCV otherwise
# creates a 16-thread pool and keeps it active for even small morphology
# operations, which steals CPU from SCAN and increases navigation latency.
cv2.setNumThreads(1)

ROAD_CLASS_IDS = (3, 6, 11, 52)
ROAD_CLASS_NAMES = {
    3: "floor",
    6: "road",
    11: "sidewalk",
    52: "path",
}
ROAD_OVERLAY_BGR = (70, 225, 90)
MINIMUM_ROAD_COMPONENT_CELLS = 32
DEFAULT_MODEL_RELATIVE_PATH = Path(
    "perception/models/segformer_b0_ade_512/model.onnx"
)


def default_panorama_road_model_path():
    """Return an overridable model path inside the current workspace."""
    configured = os.getenv("SCAN_PANORAMA_ROAD_MODEL", "").strip()
    if configured:
        return Path(configured).expanduser()
    repository = Path(__file__).resolve().parents[4]
    return repository / DEFAULT_MODEL_RELATIVE_PATH


def segformer_input_dimensions(
    image_height,
    image_width,
    input_size=384,
):
    """Return a stride-aligned shape with the source image aspect ratio.

    The panorama is roughly 2:1.  Squashing it into a square changes the
    horizontal and vertical scales independently and makes the same floor
    look very different on opposite sides of the frame.  Keep the aspect
    ratio and let SegFormer's dynamic-height/width input accept the resulting
    rectangle.
    """
    height = int(image_height)
    width = int(image_width)
    size = int(input_size)
    if height < 1 or width < 1:
        raise ValueError("SegFormer source image dimensions must be positive")
    if size < 64 or size % 32 != 0:
        raise ValueError("SegFormer input size must be >=64 and divisible by 32")
    scale = float(size) / float(max(height, width))

    def aligned_dimension(value):
        aligned = int(round(value * scale / 32.0)) * 32
        return max(32, min(size, aligned))

    input_height = aligned_dimension(height)
    input_width = aligned_dimension(width)
    if max(input_height, input_width) != size:
        if height >= width:
            input_height = size
        else:
            input_width = size
    return input_height, input_width


def prepare_segformer_input(image, input_size=384):
    """Convert a BGR panorama frame to aspect-preserving SegFormer input."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("pano road segmentation needs a BGR image")
    input_height, input_width = segformer_input_dimensions(
        image.shape[0],
        image.shape[1],
        input_size,
    )
    resized = cv2.resize(
        image,
        (input_width, input_height),
        interpolation=cv2.INTER_AREA,
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(
        np.float32
    )
    rgb *= np.float32(1.0 / 255.0)
    rgb -= np.asarray(
        (0.485, 0.456, 0.406),
        dtype=np.float32,
    )
    rgb /= np.asarray(
        (0.229, 0.224, 0.225),
        dtype=np.float32,
    )
    return np.ascontiguousarray(
        np.transpose(rgb, (2, 0, 1))[None, ...],
        dtype=np.float32,
    )


def road_probability_from_logits(
    logits,
    road_class_ids=ROAD_CLASS_IDS,
):
    """Return the per-pixel probability that a logit map is walkable surface."""
    values = np.asarray(logits, dtype=np.float32)
    if values.ndim == 4:
        if values.shape[0] != 1:
            raise ValueError("SegFormer output batch size must be one")
        values = values[0]
    if values.ndim != 3:
        raise ValueError("SegFormer output must be CxHxW")
    class_ids = tuple(int(value) for value in road_class_ids)
    if (
        not class_ids
        or min(class_ids) < 0
        or max(class_ids) >= values.shape[0]
    ):
        raise ValueError("road class ID outside SegFormer class map")
    shifted = values - np.max(values, axis=0, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= np.sum(
        probabilities,
        axis=0,
        keepdims=True,
    )
    road_probability = np.sum(
        probabilities[list(class_ids)],
        axis=0,
        dtype=np.float32,
    )
    return np.clip(road_probability, 0.0, 1.0)


def road_mask_from_probability(
    road_probability,
    output_width,
    output_height,
    threshold=0.55,
    min_component_cells=0,
):
    """Threshold, denoise, resize and smooth a low-resolution road mask."""
    width = int(output_width)
    height = int(output_height)
    if width < 2 or height < 2:
        raise ValueError("road overlay target must be at least 2x2")
    probability = np.asarray(
        road_probability,
        dtype=np.float32,
    )
    if probability.ndim != 2 or not np.isfinite(probability).all():
        raise ValueError("road probability must be a finite 2-D map")
    cutoff = float(threshold)
    component_cells = int(min_component_cells)
    if not 0.0 < cutoff < 1.0:
        raise ValueError("road segmentation threshold must be inside (0, 1)")
    if component_cells < 0:
        raise ValueError(
            "minimum road component size must not be negative"
        )
    binary = (probability >= cutoff).astype(np.float32)
    if min(binary.shape) >= 8:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (3, 3),
        )
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    if component_cells > 0 and np.any(binary):
        component_count, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                binary.astype(np.uint8),
                connectivity=8,
            )
        )
        keep = np.zeros(component_count, dtype=np.bool_)
        keep[1:] = (
            stats[1:, cv2.CC_STAT_AREA] >= component_cells
        )
        binary = keep[labels].astype(np.float32)
    mask = cv2.resize(
        binary,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )
    if min(width, height) >= 128:
        kernel_size = 5 if min(width, height) < 512 else 7
        mask = cv2.GaussianBlur(
            mask,
            (kernel_size, kernel_size),
            0,
        )
    return mask >= 0.5


def stabilize_road_mask_for_static_scene(
    current_mask,
    image,
    previous_mask=None,
    previous_image_small=None,
    *,
    maximum_frame_difference=2.5,
    minimum_iou=0.85,
):
    """Suppress one-frame boundary flicker without freezing scene changes.

    The brief grace only restores previous road pixels that are still within
    one morphological neighborhood of the current paint.  Large image motion
    or a substantial mask change resets immediately to the current frame.
    """
    mask = np.asarray(current_mask, dtype=bool)
    if mask.ndim != 2 or image is None:
        raise ValueError("road mask and image must be two-dimensional")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("road image must be grayscale or BGR")
    small = cv2.resize(
        gray,
        (160, 80),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    if (
        previous_mask is None
        or previous_image_small is None
        or np.asarray(previous_mask).shape != mask.shape
        or np.asarray(previous_image_small).shape != small.shape
    ):
        return mask.copy(), small
    frame_difference = float(
        np.mean(
            np.abs(small - np.asarray(previous_image_small))
        )
    )
    if frame_difference > float(maximum_frame_difference):
        return mask.copy(), small
    previous = np.asarray(previous_mask, dtype=bool)
    union = int(np.count_nonzero(mask | previous))
    if union <= 0:
        return mask.copy(), small
    intersection = int(np.count_nonzero(mask & previous))
    if float(intersection) / float(union) < float(minimum_iou):
        return mask.copy(), small
    nearby = cv2.dilate(
        mask.astype(np.uint8),
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (5, 5),
        ),
    ).astype(bool)
    stable = mask | (previous & nearby)
    return stable, small


def restrict_road_mask_to_min_ground_range(
    road_mask,
    *,
    camera_height_m=0.45,
    horizon_fraction=0.5,
    min_range_m=None,
):
    """Restrict road paint to the panorama's ground-facing lower half.

    A finite ``min_range_m`` additionally hides the nearest image rows.
    That is useful for navigation projection, where points closer than the
    navigation boundary must not become targets.  Passing ``None`` keeps
    every lower-hemisphere row, including road under the robot, for visual
    overlay use; the geometric projection still applies its own finite
    range independently.
    """
    if road_mask is None or np.asarray(road_mask).ndim != 2:
        raise ValueError("road mask must be two-dimensional")
    height = int(np.asarray(road_mask).shape[0])
    if height < 2:
        raise ValueError("road mask must be at least 2 rows high")
    camera_height = float(camera_height_m)
    horizon = float(horizon_fraction)
    if (
        not np.isfinite(camera_height)
        or camera_height <= 0.0
        or not np.isfinite(horizon)
        or not 0.1 <= horizon <= 0.9
    ):
        raise ValueError("invalid ground-range filter parameters")
    row_fraction = (
        np.arange(height, dtype=np.float32) + 0.5
    ) / float(height)
    valid_rows = row_fraction >= horizon
    if min_range_m is not None:
        minimum_range = float(min_range_m)
        if not np.isfinite(minimum_range) or minimum_range <= 0.0:
            raise ValueError(
                "invalid ground-range filter parameters"
            )
        downward_angle = np.arctan2(
            camera_height,
            minimum_range,
        )
        maximum_fraction = horizon + downward_angle / np.pi
        valid_rows &= row_fraction < maximum_fraction
    return (
        np.asarray(road_mask, dtype=np.bool_)
        & valid_rows[:, None]
    )


def apply_road_mask_overlay(
    image,
    road_mask,
    *,
    color_bgr=ROAD_OVERLAY_BGR,
    opacity=0.38,
    draw_contours=True,
):
    """Return a copy of ``image`` with the segmented road painted in color."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("road overlay needs a BGR image")
    annotated = image.copy()
    if road_mask is None:
        return annotated
    alpha = float(opacity)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("road overlay opacity must be in [0, 1]")
    mask = np.asarray(road_mask)
    if mask.ndim != 2:
        raise ValueError("road mask must be two-dimensional")
    if mask.shape != annotated.shape[:2]:
        mask = cv2.resize(
            mask.astype(np.uint8),
            (annotated.shape[1], annotated.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    selected = mask.astype(bool)
    if np.any(selected) and alpha > 0.0:
        color = np.asarray(color_bgr, dtype=np.float32)
        pixels = annotated[selected].astype(np.float32)
        annotated[selected] = np.clip(
            pixels * (1.0 - alpha) + color * alpha,
            0.0,
            255.0,
        ).astype(np.uint8)
    if draw_contours and np.any(selected):
        contours, _ = cv2.findContours(
            selected.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if contours:
            cv2.drawContours(
                annotated,
                contours,
                -1,
                (90, 255, 110),
                2,
                cv2.LINE_AA,
            )
    return annotated


class SegformerRoadSegmenter:
    """CPU-only SegFormer road/floor/path semantic segmentation adapter."""

    def __init__(
        self,
        model_path=None,
        *,
        input_size=512,
        intra_op_threads=1,
        threshold=0.65,
        road_class_ids=ROAD_CLASS_IDS,
        min_component_cells=MINIMUM_ROAD_COMPONENT_CELLS,
    ):
        self.model_path = Path(
            model_path
            if model_path is not None
            else default_panorama_road_model_path()
        ).expanduser()
        self.input_size = int(input_size)
        self.intra_op_threads = int(intra_op_threads)
        self.threshold = float(threshold)
        self.road_class_ids = tuple(
            int(value) for value in road_class_ids
        )
        self.min_component_cells = int(min_component_cells)
        if self.intra_op_threads < 1:
            raise ValueError("SegFormer CPU thread count must be positive")
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("SegFormer threshold must be in (0, 1)")
        if self.min_component_cells < 0:
            raise ValueError(
                "minimum road component size must not be negative"
            )
        if (
            self.input_size < 64
            or self.input_size % 32 != 0
        ):
            raise ValueError(
                "SegFormer input size must be >=64 and divisible by 32"
            )
        self._session = None
        self._input_name = None

    def _load(self):
        if self._session is not None:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(
                "SegFormer ONNX model not found: %s"
                % self.model_path
            )
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is unavailable; run "
                "tools/setup_panorama_road_segmentation.sh"
            ) from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.intra_op_threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 3
        session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        inputs = session.get_inputs()
        if not inputs:
            raise RuntimeError("SegFormer ONNX graph has no input")
        self._session = session
        self._input_name = inputs[0].name

    def predict(self, image):
        self._load()
        tensor = prepare_segformer_input(
            image,
            self.input_size,
        )
        outputs = self._session.run(
            None,
            {self._input_name: tensor},
        )
        if not outputs:
            raise RuntimeError("SegFormer ONNX graph returned no output")
        probability = road_probability_from_logits(
            outputs[0],
            self.road_class_ids,
        )
        return road_mask_from_probability(
            probability,
            image.shape[1],
            image.shape[0],
            self.threshold,
            self.min_component_cells,
        )


@dataclass(frozen=True)
class RoadMaskResult:
    mask: np.ndarray
    source_stamp_ns: int
    source_monotonic: float
    completed_monotonic: float
    sequence: int
    inference_ms: float


class LatestPanoramaRoadSegmenter:
    """Capacity-one asynchronous worker that never queues stale frames."""

    def __init__(
        self,
        segmenter,
        *,
        minimum_interval_s=0.20,
        status_callback=None,
    ):
        self.segmenter = segmenter
        self.minimum_interval_s = max(
            0.0,
            float(minimum_interval_s),
        )
        self.status_callback = status_callback
        self._condition = threading.Condition()
        self._pending = None
        self._result = None
        self._sequence = 0
        self._last_started_monotonic = 0.0
        self._cooldown_until = 0.0
        self._stop_event = threading.Event()
        self._thread = None
        self._last_error = ""
        self._last_error_reported_at = 0.0
        self._success_reported = False
        self._previous_image_small = None
        self._previous_stable_mask = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._worker,
            name="panorama-road-segmentation",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout=2.0):
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._thread = None

    def submit(self, image, source_stamp_ns):
        if (
            image is None
            or image.ndim != 3
            or image.shape[2] != 3
        ):
            return None
        source_stamp = int(source_stamp_ns or 0)
        with self._condition:
            if self._stop_event.is_set():
                return None
            self._sequence += 1
            sequence = self._sequence
            self._pending = (
                image,
                source_stamp,
                time.monotonic(),
                sequence,
            )
            self._condition.notify()
        return sequence

    def latest_result(
        self,
        *,
        max_age_s,
        frame_stamp_ns=None,
        now=None,
    ):
        with self._condition:
            result = self._result
        if result is None:
            return None
        current = time.monotonic() if now is None else float(now)
        if current - result.source_monotonic > float(max_age_s):
            return None
        frame_stamp = int(frame_stamp_ns or 0)
        if (
            frame_stamp
            and result.source_stamp_ns
            and result.source_stamp_ns > frame_stamp
        ):
            return None
        return result

    @property
    def last_error(self):
        with self._condition:
            return self._last_error

    def _report(self, message, *, error=False):
        callback = self.status_callback
        if callback is None:
            return
        try:
            callback(message, error=error)
        except TypeError:
            callback(message)
        except Exception:
            pass

    def _worker(self):
        while not self._stop_event.is_set():
            with self._condition:
                while (
                    self._pending is None
                    and not self._stop_event.is_set()
                ):
                    self._condition.wait()
                if self._stop_event.is_set():
                    break
                request = self._pending
                self._pending = None
                now = time.monotonic()
                cooldown_wait = self._cooldown_until - now
            if cooldown_wait > 0.0:
                self._stop_event.wait(timeout=cooldown_wait)
                continue

            image, source_stamp, source_monotonic, sequence = request
            wait_s = (
                self.minimum_interval_s
                - (time.monotonic() - self._last_started_monotonic)
            )
            if wait_s > 0.0 and not self._stop_event.wait(
                timeout=wait_s
            ):
                # A newer request may have replaced no queue entry; consume
                # the newest one before spending time on this older frame.
                with self._condition:
                    if self._pending is not None:
                        request = self._pending
                        self._pending = None
                        (
                            image,
                            source_stamp,
                            source_monotonic,
                            sequence,
                        ) = request

            started = time.monotonic()
            self._last_started_monotonic = started
            try:
                mask = self.segmenter.predict(image)
                if (
                    mask is None
                    or mask.ndim != 2
                    or mask.shape != image.shape[:2]
                ):
                    raise RuntimeError(
                        "SegFormer returned an invalid road mask"
                    )
                mask, current_image_small = (
                    stabilize_road_mask_for_static_scene(
                        mask,
                        image,
                        self._previous_stable_mask,
                        self._previous_image_small,
                    )
                )
                self._previous_stable_mask = mask.copy()
                self._previous_image_small = current_image_small
                completed = time.monotonic()
                result = RoadMaskResult(
                    mask=np.asarray(mask, dtype=bool),
                    source_stamp_ns=source_stamp,
                    source_monotonic=source_monotonic,
                    completed_monotonic=completed,
                    sequence=sequence,
                    inference_ms=(completed - started) * 1000.0,
                )
                with self._condition:
                    if (
                        self._result is None
                        or sequence >= self._result.sequence
                    ):
                        self._result = result
                    self._last_error = ""
                if not self._success_reported:
                    self._success_reported = True
                    input_height, input_width = (
                        segformer_input_dimensions(
                            image.shape[0],
                            image.shape[1],
                            getattr(
                                self.segmenter,
                                "input_size",
                                512,
                            ),
                        )
                    )
                    self._report(
                        "Panorama road segmentation ready "
                        "(%.1f ms, %dx%d input)"
                        % (
                            result.inference_ms,
                            input_width,
                            input_height,
                        )
                    )
            except Exception as exc:
                message = str(exc) or exc.__class__.__name__
                now = time.monotonic()
                with self._condition:
                    self._last_error = message
                    self._cooldown_until = now + 5.0
                    should_report = (
                        now - self._last_error_reported_at >= 30.0
                    )
                    if should_report:
                        self._last_error_reported_at = now
                if should_report:
                    self._report(
                        "Panorama road segmentation unavailable; "
                        "continuing without road color: %s" % message,
                        error=True,
                    )

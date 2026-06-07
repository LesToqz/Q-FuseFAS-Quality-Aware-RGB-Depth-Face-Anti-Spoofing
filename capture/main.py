from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:  # pragma: no cover - hardware dependency
    rs = None


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_FACE_DEPTH_MIN_MM = 300.0
DEFAULT_FACE_DEPTH_MAX_MM = 1200.0


def colorize_depth_for_preview(depth_mm: np.ndarray) -> np.ndarray:
    depth = depth_mm.astype(np.float32)
    valid = depth > 0
    normalized = np.zeros_like(depth, dtype=np.uint8)
    if np.any(valid):
        valid_values = depth[valid]
        lower = float(np.percentile(valid_values, 2.0))
        upper = float(np.percentile(valid_values, 98.0))
        if upper > lower:
            scaled = np.clip((depth - lower) / (upper - lower), 0.0, 1.0)
        else:
            scaled = valid.astype(np.float32)
        normalized = (scaled * 255.0).astype(np.uint8)
    return cv2.applyColorMap(normalized, cv2.COLORMAP_JET)


def depth_to_casia_grayscale(depth_mm: np.ndarray) -> np.ndarray:
    depth = depth_mm.astype(np.float32)
    face_mask = (depth >= DEFAULT_FACE_DEPTH_MIN_MM) & (depth <= DEFAULT_FACE_DEPTH_MAX_MM)
    grayscale = np.zeros_like(depth, dtype=np.uint8)
    if not np.any(face_mask):
        return grayscale

    face_depth = depth[face_mask]
    near_depth = max(float(face_depth.min()), DEFAULT_FACE_DEPTH_MIN_MM)
    far_depth = min(float(face_depth.max()), DEFAULT_FACE_DEPTH_MAX_MM)
    if far_depth <= near_depth:
        far_depth = near_depth + 1.0

    # Normalize only valid face-range depths, then invert so nearer pixels become whiter.
    scaled = np.clip((depth - near_depth) / (far_depth - near_depth), 0.0, 1.0)
    whiteness = 1.0 - scaled
    grayscale_float = np.zeros_like(depth, dtype=np.float32)
    grayscale_float[face_mask] = whiteness[face_mask] * 255.0
    grayscale = np.clip(grayscale_float, 0.0, 255.0).astype(np.uint8)
    grayscale[~face_mask] = 0
    return grayscale


@dataclass(slots=True)
class CaptureConfig:
    frames_dir: Path = field(default_factory=lambda: ROOT_DIR / "frames")
    window_name: str = "Q-FuseFAS Capture"
    color_width: int = 1280
    color_height: int = 720
    depth_width: int = 1280
    depth_height: int = 720
    fps: int = 30
    capture_timeout_ms: int = 5000
    use_high_accuracy_preset: bool = True
    depth_units_m: float | None = 0.0005
    emitter_enabled: bool | None = True
    laser_power: float | None = 240.0
    enable_auto_exposure: bool | None = True
    exposure: float | None = None
    gain: float | None = None
    global_time_enabled: bool | None = True
    output_trigger_enabled: bool | None = False
    auto_exposure_limit: float | None = 165000.0
    auto_gain_limit: float | None = 248.0
    apply_advanced_depth_controls: bool = True
    enable_spatial_filter: bool = True
    enable_temporal_filter: bool = True
    enable_hole_filling_filter: bool = True
    spatial_filter_magnitude: float = 5.0
    spatial_filter_smooth_alpha: float = 0.55
    spatial_filter_smooth_delta: float = 20.0
    spatial_filter_holes_fill: float = 3.0
    temporal_filter_smooth_alpha: float = 0.4
    temporal_filter_smooth_delta: float = 20.0
    temporal_filter_persistence_control: float = 3.0
    small_hole_fill_kernel_size: int = 5
    small_hole_fill_min_neighbors: int = 5
    small_hole_fill_passes: int = 2
    toolbar_height: int = 112
    max_window_width: int = 1440
    max_window_height: int = 900


class CaptureApp:
    def __init__(self, config: CaptureConfig) -> None:
        if rs is None:  # pragma: no cover - hardware dependency
            raise RuntimeError(
                "pyrealsense2 is not installed in the active environment. "
                "Install it before running capture/main.py."
            )

        self.config = config
        self.config.frames_dir.mkdir(parents=True, exist_ok=True)
        self._pipeline: Any | None = None
        self._profile: Any | None = None
        self._align = rs.align(rs.stream.color)
        self._spatial_filter = rs.spatial_filter() if self.config.enable_spatial_filter else None
        self._temporal_filter = rs.temporal_filter() if self.config.enable_temporal_filter else None
        self._hole_filling_filter = (
            rs.hole_filling_filter() if self.config.enable_hole_filling_filter else None
        )
        self._button_rects: dict[str, tuple[int, int, int, int]] = {}
        self._capture_requested = False
        self._quit_requested = False
        self._status_message = "Preview is live. Click OK to capture the current RGB and depth pair."
        self._status_deadline = 0.0
        self._latest_color: np.ndarray | None = None
        self._latest_depth: np.ndarray | None = None
        self._latest_depth_raw: np.ndarray | None = None
        self._latest_sensor_timestamp_s: float | None = None
        self._runtime_info: dict[str, Any] = {
            "use_high_accuracy_preset_requested": self.config.use_high_accuracy_preset,
            "depth_units_m_requested": self.config.depth_units_m,
            "emitter_enabled_requested": self.config.emitter_enabled,
            "laser_power_requested": self.config.laser_power,
            "enable_auto_exposure_requested": self.config.enable_auto_exposure,
            "exposure_requested": self.config.exposure,
            "gain_requested": self.config.gain,
            "global_time_enabled_requested": self.config.global_time_enabled,
            "output_trigger_enabled_requested": self.config.output_trigger_enabled,
            "auto_exposure_limit_requested": self.config.auto_exposure_limit,
            "auto_gain_limit_requested": self.config.auto_gain_limit,
            "apply_advanced_depth_controls_requested": self.config.apply_advanced_depth_controls,
            "enable_spatial_filter_requested": self.config.enable_spatial_filter,
            "enable_temporal_filter_requested": self.config.enable_temporal_filter,
            "enable_hole_filling_filter_requested": self.config.enable_hole_filling_filter,
            "small_hole_fill_passes_requested": self.config.small_hole_fill_passes,
        }
        self._depth_units_m_for_conversion = 0.001
        self._configure_processing_filters()

    def _set_status(self, message: str, duration_s: float = 2.5) -> None:
        self._status_message = message
        self._status_deadline = time.time() + duration_s

    def _configure_processing_filters(self) -> None:
        if self._spatial_filter is not None:
            self._set_processing_option_by_name(
                self._spatial_filter,
                "filter_magnitude",
                self.config.spatial_filter_magnitude,
            )
            self._set_processing_option_by_name(
                self._spatial_filter,
                "filter_smooth_alpha",
                self.config.spatial_filter_smooth_alpha,
            )
            self._set_processing_option_by_name(
                self._spatial_filter,
                "filter_smooth_delta",
                self.config.spatial_filter_smooth_delta,
            )
            self._set_processing_option_by_name(
                self._spatial_filter,
                "holes_fill",
                self.config.spatial_filter_holes_fill,
            )
        if self._temporal_filter is not None:
            self._set_processing_option_by_name(
                self._temporal_filter,
                "filter_smooth_alpha",
                self.config.temporal_filter_smooth_alpha,
            )
            self._set_processing_option_by_name(
                self._temporal_filter,
                "filter_smooth_delta",
                self.config.temporal_filter_smooth_delta,
            )
            self._set_processing_option_by_name(
                self._temporal_filter,
                "persistence_control",
                self.config.temporal_filter_persistence_control,
            )

    def _set_processing_option_by_name(self, block: Any, option_name: str, value: float) -> None:
        option = getattr(rs.option, option_name, None)
        if option is None:
            self._runtime_info[f"processing_option_{option_name}_supported"] = False
            return
        self._set_processing_option(block, option, value)

    def _set_processing_option(self, block: Any, option: Any, value: float) -> None:
        try:  # pragma: no cover - hardware dependency
            block.set_option(option, float(value))
        except Exception:
            return

    def start(self) -> None:
        pipeline = rs.pipeline()
        pipeline_config = rs.config()
        pipeline_config.enable_stream(
            rs.stream.color,
            self.config.color_width,
            self.config.color_height,
            rs.format.bgr8,
            self.config.fps,
        )
        pipeline_config.enable_stream(
            rs.stream.depth,
            self.config.depth_width,
            self.config.depth_height,
            rs.format.z16,
            self.config.fps,
        )
        self._profile = pipeline.start(pipeline_config)
        self._pipeline = pipeline
        self._apply_camera_settings()

    def _apply_camera_settings(self) -> None:
        if self._profile is None:
            return
        try:  # pragma: no cover - hardware dependency
            device = self._profile.get_device()
            depth_sensor = device.first_depth_sensor()
            self._runtime_info["device_name"] = str(device.get_info(rs.camera_info.name))
            self._runtime_info["serial_number"] = str(device.get_info(rs.camera_info.serial_number))

            if depth_sensor.supports(rs.option.depth_units):
                self._runtime_info["depth_units_m"] = float(depth_sensor.get_option(rs.option.depth_units))
                self._depth_units_m_for_conversion = float(self._runtime_info["depth_units_m"])

            self._set_sensor_option(
                depth_sensor,
                rs.option.depth_units,
                self.config.depth_units_m,
                "depth_units_m_applied",
            )
            if depth_sensor.supports(rs.option.depth_units):
                self._depth_units_m_for_conversion = float(depth_sensor.get_option(rs.option.depth_units))
                self._runtime_info["depth_units_m"] = self._depth_units_m_for_conversion

            if self.config.enable_auto_exposure is not None:
                self._set_sensor_option(
                    depth_sensor,
                    rs.option.enable_auto_exposure,
                    1.0 if self.config.enable_auto_exposure else 0.0,
                    "enable_auto_exposure_applied",
                    bool_value=True,
                )
            self._set_sensor_option(
                depth_sensor,
                rs.option.exposure,
                self.config.exposure,
                "exposure_applied",
            )
            self._set_sensor_option(
                depth_sensor,
                rs.option.gain,
                self.config.gain,
                "gain_applied",
            )
            self._set_sensor_option(
                depth_sensor,
                rs.option.laser_power,
                self.config.laser_power,
                "laser_power_applied",
            )
            self._set_sensor_option(
                depth_sensor,
                rs.option.emitter_enabled,
                None if self.config.emitter_enabled is None else (1.0 if self.config.emitter_enabled else 0.0),
                "emitter_enabled_applied",
                bool_value=True,
            )
            self._set_sensor_option(
                depth_sensor,
                rs.option.global_time_enabled,
                None
                if self.config.global_time_enabled is None
                else (1.0 if self.config.global_time_enabled else 0.0),
                "global_time_enabled_applied",
                bool_value=True,
            )
            self._set_sensor_option(
                depth_sensor,
                rs.option.output_trigger_enabled,
                None
                if self.config.output_trigger_enabled is None
                else (1.0 if self.config.output_trigger_enabled else 0.0),
                "output_trigger_enabled_applied",
                bool_value=True,
            )
            self._set_sensor_option(
                depth_sensor,
                rs.option.auto_exposure_limit,
                self.config.auto_exposure_limit,
                "auto_exposure_limit_applied",
            )
            self._set_sensor_option(
                depth_sensor,
                rs.option.auto_gain_limit,
                self.config.auto_gain_limit,
                "auto_gain_limit_applied",
            )
            if (
                self.config.use_high_accuracy_preset
                and hasattr(rs, "rs400_visual_preset")
                and depth_sensor.supports(rs.option.visual_preset)
            ):
                depth_sensor.set_option(
                    rs.option.visual_preset,
                    float(rs.rs400_visual_preset.high_accuracy),
                )
                self._runtime_info["high_accuracy_preset_applied"] = float(
                    depth_sensor.get_option(rs.option.visual_preset)
                )
            if self.config.apply_advanced_depth_controls:
                self._apply_advanced_mode_settings(device)
        except Exception as exc:  # pragma: no cover - hardware dependency
            self._runtime_info["settings_error"] = str(exc)

    def _convert_native_depth_to_mm(self, depth_native: np.ndarray) -> np.ndarray:
        depth_mm = np.rint(
            depth_native.astype(np.float32) * float(self._depth_units_m_for_conversion) * 1000.0
        )
        return np.ascontiguousarray(np.clip(depth_mm, 0.0, np.iinfo(np.uint16).max).astype(np.uint16))

    def _fill_small_depth_holes(self, depth_mm: np.ndarray) -> np.ndarray:
        filled = depth_mm.copy()
        kernel_size = max(int(self.config.small_hole_fill_kernel_size), 3)
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = np.ones((3, 3), dtype=np.uint8)

        for _ in range(max(int(self.config.small_hole_fill_passes), 0)):
            zero_mask = filled == 0
            if not np.any(zero_mask):
                break

            valid_neighbors = cv2.filter2D(
                (filled > 0).astype(np.uint8),
                ddepth=-1,
                kernel=kernel,
                borderType=cv2.BORDER_CONSTANT,
            )
            median = cv2.medianBlur(filled, kernel_size)
            dilated = cv2.dilate(filled, kernel, iterations=1)
            candidates = np.where(median > 0, median, dilated)
            fill_mask = zero_mask & (valid_neighbors >= int(self.config.small_hole_fill_min_neighbors)) & (candidates > 0)
            if not np.any(fill_mask):
                break
            filled[fill_mask] = candidates[fill_mask]
        return filled

    def _set_sensor_option(
        self,
        sensor: Any,
        option: Any,
        value: float | None,
        runtime_key: str,
        *,
        bool_value: bool = False,
    ) -> None:
        if value is None:
            self._runtime_info[f"{runtime_key}_skipped"] = True
            return
        if not sensor.supports(option):
            self._runtime_info[f"{runtime_key}_supported"] = False
            return
        try:  # pragma: no cover - hardware dependency
            sensor.set_option(option, float(value))
            applied = sensor.get_option(option)
            self._runtime_info[runtime_key] = bool(round(applied)) if bool_value else float(applied)
        except Exception as exc:  # pragma: no cover - hardware dependency
            self._runtime_info[f"{runtime_key}_error"] = str(exc)

    def _apply_advanced_mode_settings(self, device: Any) -> None:
        try:  # pragma: no cover - hardware dependency
            advanced_mode = rs.rs400_advanced_mode(device)
        except Exception as exc:  # pragma: no cover - hardware dependency
            self._runtime_info["advanced_mode_error"] = str(exc)
            return

        try:  # pragma: no cover - hardware dependency
            if not advanced_mode.is_enabled():
                self._runtime_info["advanced_mode_enabled"] = False
                self._runtime_info["advanced_mode_note"] = (
                    "RS400 advanced mode is not enabled on the device. "
                    "The custom depth-control values from RealSense Viewer were not applied."
                )
                return

            self._runtime_info["advanced_mode_enabled"] = True

            depth_control = advanced_mode.get_depth_control()
            depth_control.deepSeaSecondPeakThreshold = 316
            depth_control.deepSeaNeighborThreshold = 95
            depth_control.deepSeaMedianThreshold = 789
            depth_control.plusIncrement = 74
            depth_control.minusDecrement = 6
            depth_control.scoreThreshA = 96
            depth_control.scoreThreshB = 1443
            depth_control.lrAgreeThreshold = 18
            depth_control.textureCountThreshold = 0
            depth_control.textureDifferenceThreshold = 2466
            advanced_mode.set_depth_control(depth_control)

            applied = advanced_mode.get_depth_control()
            self._runtime_info["advanced_depth_control"] = {
                "deepSeaSecondPeakThreshold": int(applied.deepSeaSecondPeakThreshold),
                "deepSeaNeighborThreshold": int(applied.deepSeaNeighborThreshold),
                "deepSeaMedianThreshold": int(applied.deepSeaMedianThreshold),
                "plusIncrement": int(applied.plusIncrement),
                "minusDecrement": int(applied.minusDecrement),
                "scoreThreshA": int(applied.scoreThreshA),
                "scoreThreshB": int(applied.scoreThreshB),
                "lrAgreeThreshold": int(applied.lrAgreeThreshold),
                "textureCountThreshold": int(applied.textureCountThreshold),
                "textureDifferenceThreshold": int(applied.textureDifferenceThreshold),
            }
        except Exception as exc:  # pragma: no cover - hardware dependency
            self._runtime_info["advanced_depth_control_error"] = str(exc)

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONUP:
            return
        for name, (left, top, right, bottom) in self._button_rects.items():
            if left <= x <= right and top <= y <= bottom:
                if name == "ok":
                    self._capture_requested = True
                elif name == "quit":
                    self._quit_requested = True
                return

    def _apply_filters(self, depth_frame: Any) -> Any:
        filtered = depth_frame
        if self._spatial_filter is not None:
            filtered = self._spatial_filter.process(filtered)
        if self._temporal_filter is not None:
            filtered = self._temporal_filter.process(filtered)
        if self._hole_filling_filter is not None:
            filtered = self._hole_filling_filter.process(filtered)
        return filtered

    def _read_frame_pair(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        if self._pipeline is None:
            self.start()
        assert self._pipeline is not None

        frameset = self._pipeline.wait_for_frames(self.config.capture_timeout_ms)
        sensor_timestamp_s = float(frameset.get_timestamp()) / 1000.0
        aligned_frames = self._align.process(frameset)
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("Aligned frameset is missing color or depth data.")
        depth_frame = self._apply_filters(depth_frame)
        color_image = np.asanyarray(color_frame.get_data()).copy()
        depth_native = np.asanyarray(depth_frame.get_data()).copy()
        depth_raw_mm = self._convert_native_depth_to_mm(depth_native)
        depth_image = self._fill_small_depth_holes(depth_raw_mm)
        return color_image, depth_image, depth_raw_mm, sensor_timestamp_s

    def _colorize_depth(self, depth_mm: np.ndarray) -> np.ndarray:
        return colorize_depth_for_preview(depth_mm)

    def _casia_style_depth(self, depth_mm: np.ndarray) -> np.ndarray:
        return depth_to_casia_grayscale(depth_mm)

    def _draw_text(self, image: np.ndarray, lines: list[str], *, origin: tuple[int, int]) -> None:
        x, start_y = origin
        for index, line in enumerate(lines):
            y = start_y + (index * 22)
            cv2.putText(
                image,
                line,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                line,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (28, 28, 28),
                1,
                cv2.LINE_AA,
            )

    def _draw_button(
        self,
        image: np.ndarray,
        rect: tuple[int, int, int, int],
        *,
        label: str,
        fill: tuple[int, int, int],
    ) -> None:
        left, top, right, bottom = rect
        cv2.rectangle(image, (left, top), (right, bottom), fill, thickness=-1)
        cv2.rectangle(image, (left, top), (right, bottom), (255, 255, 255), thickness=2)
        text_size, _baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        text_x = left + max(((right - left) - text_size[0]) // 2, 0)
        text_y = top + max(((bottom - top) + text_size[1]) // 2, text_size[1] + 6)
        cv2.putText(
            image,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    def _compose_preview(self, color_bgr: np.ndarray, depth_mm: np.ndarray) -> np.ndarray:
        depth_preview = self._colorize_depth(depth_mm)
        side_by_side = cv2.hconcat([color_bgr, depth_preview])
        max_image_width = self.config.max_window_width
        max_image_height = max(self.config.max_window_height - self.config.toolbar_height, 240)
        scale = min(
            max_image_width / side_by_side.shape[1],
            max_image_height / side_by_side.shape[0],
            1.0,
        )
        if scale < 1.0:
            scaled_width = max(int(round(side_by_side.shape[1] * scale)), 1)
            scaled_height = max(int(round(side_by_side.shape[0] * scale)), 1)
            side_by_side = cv2.resize(
                side_by_side,
                (scaled_width, scaled_height),
                interpolation=cv2.INTER_AREA,
            )

        canvas = np.zeros(
            (
                self.config.toolbar_height + side_by_side.shape[0],
                side_by_side.shape[1],
                3,
            ),
            dtype=np.uint8,
        )
        canvas[self.config.toolbar_height :, :, :] = side_by_side
        cv2.rectangle(
            canvas,
            (0, 0),
            (side_by_side.shape[1], self.config.toolbar_height),
            (30, 30, 30),
            thickness=-1,
        )

        valid_mask = depth_mm > 0
        valid_ratio = float(valid_mask.mean()) if valid_mask.size else 0.0
        nonzero = depth_mm[valid_mask]
        min_depth = int(nonzero.min()) if nonzero.size else 0
        max_depth = int(nonzero.max()) if nonzero.size else 0
        next_sample = self._next_sample_id()
        lines = [
            f"next sample: {next_sample}",
            f"depth valid ratio: {valid_ratio:.3f}",
            f"depth range mm: {min_depth} to {max_depth}",
            "click OK or press Enter/Space to capture, press Esc or Q to quit",
        ]
        self._draw_text(canvas, lines, origin=(14, 24))

        button_height = 52
        button_top = 18
        quit_rect = (
            canvas.shape[1] - 210,
            button_top,
            canvas.shape[1] - 30,
            button_top + button_height,
        )
        ok_rect = (
            canvas.shape[1] - 420,
            button_top,
            canvas.shape[1] - 240,
            button_top + button_height,
        )
        self._button_rects = {
            "ok": ok_rect,
            "quit": quit_rect,
        }
        self._draw_button(canvas, ok_rect, label="OK", fill=(0, 140, 0))
        self._draw_button(canvas, quit_rect, label="Quit", fill=(40, 40, 180))

        separator_x = side_by_side.shape[1] // 2
        cv2.line(
            canvas,
            (separator_x, self.config.toolbar_height),
            (separator_x, canvas.shape[0]),
            (255, 255, 255),
            thickness=1,
        )
        cv2.putText(
            canvas,
            "RGB",
            (14, self.config.toolbar_height + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Depth",
            (separator_x + 14, self.config.toolbar_height + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        if self._status_message and time.time() <= self._status_deadline:
            status_origin = (14, self.config.toolbar_height - 8)
            self._draw_text(canvas, [self._status_message], origin=status_origin)
        return canvas

    def _next_sample_id(self) -> str:
        highest = 0
        pattern = re.compile(r"^sample(\d+)_rgb\.png$", re.IGNORECASE)
        for path in self.config.frames_dir.glob("sample*_rgb.png"):
            match = pattern.match(path.name)
            if match:
                highest = max(highest, int(match.group(1)))
        return f"sample{highest + 1:04d}"

    def _save_current_sample(self) -> None:
        if (
            self._latest_color is None
            or self._latest_depth is None
            or self._latest_depth_raw is None
            or self._latest_sensor_timestamp_s is None
        ):
            self._set_status("No frame is ready yet. Wait for the preview to stabilize.")
            return

        sample_id = self._next_sample_id()
        rgb_path = self.config.frames_dir / f"{sample_id}_rgb.png"
        depth_png_path = self.config.frames_dir / f"{sample_id}_depth.png"
        depth_raw_png_path = self.config.frames_dir / f"{sample_id}_depth_raw.png"
        depth_raw_npy_path = self.config.frames_dir / f"{sample_id}_depth_raw.npy"
        depth_preview_path = self.config.frames_dir / f"{sample_id}_depth_preview.png"
        meta_path = self.config.frames_dir / f"{sample_id}_meta.json"

        casia_depth = self._casia_style_depth(self._latest_depth)
        cv2.imwrite(str(rgb_path), self._latest_color)
        cv2.imwrite(str(depth_png_path), casia_depth)
        cv2.imwrite(str(depth_raw_png_path), self._latest_depth_raw.astype(np.uint16))
        np.save(depth_raw_npy_path, self._latest_depth_raw.astype(np.uint16))
        cv2.imwrite(str(depth_preview_path), self._colorize_depth(self._latest_depth))

        valid_mask = self._latest_depth > 0
        nonzero = self._latest_depth[valid_mask]
        metadata = {
            "sample_id": sample_id,
            "saved_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "sensor_timestamp_s": self._latest_sensor_timestamp_s,
            "rgb_path": str(rgb_path),
            "depth_png_path": str(depth_png_path),
            "depth_raw_png_path": str(depth_raw_png_path),
            "depth_raw_npy_path": str(depth_raw_npy_path),
            "depth_preview_path": str(depth_preview_path),
            "frame": {
                "color_width": int(self._latest_color.shape[1]),
                "color_height": int(self._latest_color.shape[0]),
                "depth_width": int(self._latest_depth.shape[1]),
                "depth_height": int(self._latest_depth.shape[0]),
                "valid_depth_ratio": float(valid_mask.mean()) if valid_mask.size else 0.0,
                "min_valid_depth_mm": None if nonzero.size == 0 else int(nonzero.min()),
                "max_valid_depth_mm": None if nonzero.size == 0 else int(nonzero.max()),
            },
            "camera_runtime_info": self._runtime_info,
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        self._set_status(f"Saved {sample_id} to {self.config.frames_dir.name}/")
        print(f"saved: {rgb_path}")
        print(f"saved: {depth_png_path}")
        print(f"saved: {depth_raw_png_path}")
        print(f"saved: {depth_raw_npy_path}")
        print(f"saved: {depth_preview_path}")
        print(f"saved: {meta_path}")

    def run(self) -> None:
        cv2.namedWindow(self.config.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.config.window_name, self._on_mouse)
        try:
            while not self._quit_requested:
                color_bgr, depth_mm, depth_raw_mm, sensor_timestamp_s = self._read_frame_pair()
                self._latest_color = color_bgr
                self._latest_depth = depth_mm
                self._latest_depth_raw = depth_raw_mm
                self._latest_sensor_timestamp_s = sensor_timestamp_s

                preview = self._compose_preview(color_bgr, depth_mm)
                cv2.resizeWindow(self.config.window_name, preview.shape[1], preview.shape[0])
                cv2.imshow(self.config.window_name, preview)
                key_code = cv2.waitKey(1) & 0xFF
                if key_code in (13, 32):
                    self._capture_requested = True
                elif key_code in (27, ord("q")):
                    self._quit_requested = True

                if cv2.getWindowProperty(self.config.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    self._quit_requested = True

                if self._capture_requested:
                    self._capture_requested = False
                    self._save_current_sample()
        finally:
            self.close()

    def close(self) -> None:
        if self._pipeline is not None:  # pragma: no branch - cleanup
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preview RGB and depth from the RealSense camera and capture paired samples on demand."
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=ROOT_DIR / "frames",
        help="Directory where captured sample pairs will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = CaptureConfig(frames_dir=args.frames_dir.resolve())
    app = CaptureApp(config)
    app.run()


if __name__ == "__main__":
    main()

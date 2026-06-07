from __future__ import annotations

from dataclasses import dataclass
from typing import Any

try:
    import pyrealsense2 as rs
except ImportError:  # pragma: no cover - hardware dependency
    rs = None


@dataclass(slots=True)
class CameraConfig:
    color_width: int = 640
    color_height: int = 480
    depth_width: int = 640
    depth_height: int = 480
    fps: int = 30
    capture_timeout_ms: int = 5000
    reconnect_retries: int = 2
    serial_number: str | None = None
    use_high_accuracy_preset: bool = True
    laser_power: int | None = 240
    emitter_enabled: bool = True

    @classmethod
    def from_mapping(cls, payload: dict[str, Any] | None) -> "CameraConfig":
        payload = payload or {}
        return cls(
            color_width=int(payload.get("color_width", 640)),
            color_height=int(payload.get("color_height", 480)),
            depth_width=int(payload.get("depth_width", 640)),
            depth_height=int(payload.get("depth_height", 480)),
            fps=int(payload.get("fps", 30)),
            capture_timeout_ms=int(payload.get("capture_timeout_ms", 5000)),
            reconnect_retries=int(payload.get("reconnect_retries", 2)),
            serial_number=payload.get("serial_number"),
            use_high_accuracy_preset=bool(payload.get("use_high_accuracy_preset", True)),
            laser_power=payload.get("laser_power", 240),
            emitter_enabled=bool(payload.get("emitter_enabled", True)),
        )


@dataclass(slots=True)
class CapturedFrames:
    frameset: Any
    timestamp_s: float
    frame_index: int


class Camera:
    def __init__(self, config: dict[str, Any] | CameraConfig | None = None) -> None:
        self.config = config if isinstance(config, CameraConfig) else CameraConfig.from_mapping(config)
        self._pipeline: Any | None = None
        self._profile: Any | None = None
        self._frame_index = 0
        self._runtime_info: dict[str, Any] = {
            "use_high_accuracy_preset_requested": self.config.use_high_accuracy_preset,
            "laser_power_requested": self.config.laser_power,
            "emitter_enabled_requested": self.config.emitter_enabled,
        }

    def start(self) -> None:
        if rs is None:  # pragma: no cover - hardware dependency
            raise RuntimeError(
                "pyrealsense2 is not installed. Install it on the Raspberry Pi before using Camera."
            )
        if self._pipeline is not None:
            return

        pipeline = rs.pipeline()
        pipeline_config = rs.config()
        if self.config.serial_number:
            pipeline_config.enable_device(self.config.serial_number)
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
        profile = pipeline.start(pipeline_config)
        self._pipeline = pipeline
        self._profile = profile
        self._maybe_enable_high_accuracy_preset()

    def _maybe_enable_high_accuracy_preset(self) -> None:
        if rs is None or self._profile is None:
            return
        try:  # pragma: no cover - hardware dependency
            device = self._profile.get_device()
            depth_sensor = device.first_depth_sensor()
            self._runtime_info["device_name"] = str(device.get_info(rs.camera_info.name))
            self._runtime_info["serial_number"] = str(device.get_info(rs.camera_info.serial_number))
            if depth_sensor.supports(rs.option.depth_units):
                self._runtime_info["depth_units_m"] = float(depth_sensor.get_option(rs.option.depth_units))

            # Enable the IR emitter for active stereo depth
            if depth_sensor.supports(rs.option.emitter_enabled):
                depth_sensor.set_option(
                    rs.option.emitter_enabled,
                    1.0 if self.config.emitter_enabled else 0.0,
                )
                self._runtime_info["emitter_enabled_applied"] = bool(
                    round(depth_sensor.get_option(rs.option.emitter_enabled))
                )

            # Set laser power (0-360 on D435, higher = better depth in close range)
            if (
                self.config.laser_power is not None
                and depth_sensor.supports(rs.option.laser_power)
            ):
                depth_sensor.set_option(
                    rs.option.laser_power,
                    float(self.config.laser_power),
                )
                self._runtime_info["laser_power_applied"] = float(depth_sensor.get_option(rs.option.laser_power))

            # Set High Accuracy visual preset for better stereo matching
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
        except Exception:
            return

    def runtime_info(self) -> dict[str, Any]:
        return dict(self._runtime_info)

    def stop(self) -> None:
        if self._pipeline is None:
            return
        try:  # pragma: no cover - hardware dependency
            self._pipeline.stop()
        finally:
            self._pipeline = None
            self._profile = None

    def capture(self) -> CapturedFrames:
        if self._pipeline is None:
            self.start()

        assert self._pipeline is not None
        last_error: Exception | None = None
        for _attempt in range(self.config.reconnect_retries + 1):
            try:  # pragma: no cover - hardware dependency
                frameset = self._pipeline.wait_for_frames(self.config.capture_timeout_ms)
                timestamp_s = float(frameset.get_timestamp()) / 1000.0
                captured = CapturedFrames(
                    frameset=frameset,
                    timestamp_s=timestamp_s,
                    frame_index=self._frame_index,
                )
                self._frame_index += 1
                return captured
            except Exception as exc:  # pragma: no cover - hardware dependency
                last_error = exc
                self.stop()
                self.start()
        raise RuntimeError("Failed to capture frames from the D435 camera.") from last_error

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "Camera":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

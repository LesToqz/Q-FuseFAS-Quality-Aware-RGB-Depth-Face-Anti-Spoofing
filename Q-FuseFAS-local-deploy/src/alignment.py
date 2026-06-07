from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import pyrealsense2 as rs
except ImportError:  # pragma: no cover - hardware dependency
    rs = None

from src.camera import CapturedFrames


@dataclass(slots=True)
class AlignmentConfig:
    enable_spatial_filter: bool = True
    enable_temporal_filter: bool = True
    enable_hole_filling_filter: bool = False

    @classmethod
    def from_mapping(cls, payload: dict[str, Any] | None) -> "AlignmentConfig":
        payload = payload or {}
        return cls(
            enable_spatial_filter=bool(payload.get("enable_spatial_filter", True)),
            enable_temporal_filter=bool(payload.get("enable_temporal_filter", True)),
            enable_hole_filling_filter=bool(payload.get("enable_hole_filling_filter", False)),
        )


@dataclass(slots=True)
class AlignedFrames:
    color_image: np.ndarray
    depth_image: np.ndarray
    raw_depth_image: np.ndarray
    timestamp_s: float
    frame_index: int


class Aligner:
    def __init__(self, config: dict[str, Any] | AlignmentConfig | None = None) -> None:
        if rs is None:  # pragma: no cover - hardware dependency
            raise RuntimeError(
                "pyrealsense2 is not installed. Install it on the Raspberry Pi before using Aligner."
            )
        self.config = config if isinstance(config, AlignmentConfig) else AlignmentConfig.from_mapping(config)
        self._align = rs.align(rs.stream.color)
        self._spatial_filter = rs.spatial_filter() if self.config.enable_spatial_filter else None
        self._temporal_filter = rs.temporal_filter() if self.config.enable_temporal_filter else None
        self._hole_filling_filter = (
            rs.hole_filling_filter() if self.config.enable_hole_filling_filter else None
        )

    def _apply_filters(self, depth_frame: Any) -> Any:
        filtered = depth_frame
        if self._spatial_filter is not None:
            filtered = self._spatial_filter.process(filtered)
        if self._temporal_filter is not None:
            filtered = self._temporal_filter.process(filtered)
        if self._hole_filling_filter is not None:
            filtered = self._hole_filling_filter.process(filtered)
        return filtered

    def align(self, capture: CapturedFrames) -> AlignedFrames:
        aligned_frameset = self._align.process(capture.frameset)
        color_frame = aligned_frameset.get_color_frame()
        depth_frame = aligned_frameset.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("Aligned frameset is missing color or depth data.")
        raw_depth_image = np.asanyarray(depth_frame.get_data()).copy()
        depth_frame = self._apply_filters(depth_frame)

        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())
        return AlignedFrames(
            color_image=color_image,
            depth_image=depth_image,
            raw_depth_image=raw_depth_image,
            timestamp_s=capture.timestamp_s,
            frame_index=capture.frame_index,
        )

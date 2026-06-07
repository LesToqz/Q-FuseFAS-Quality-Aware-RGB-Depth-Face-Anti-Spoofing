from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(slots=True)
class VisualizerConfig:
    enabled: bool = True
    window_name: str = "Q-FuseFAS Local Test"
    show_depth: bool = True
    depth_colormap: str = "COLORMAP_JET"
    show_overlay_text: bool = True
    overlay_font_scale: float = 0.6
    bbox_thickness: int = 2
    save_key: str = "s"
    quit_key: str = "q"
    toggle_record_key: str = "r"
    toggle_depth_key: str = "d"
    pause_key: str = "p"
    recordings_dir: str = "recordings"
    record_on_startup: bool = False
    record_raw_depth_npy: bool = True
    record_filtered_depth_npy: bool = True
    record_metadata: bool = True

    @classmethod
    def from_mapping(cls, payload: dict[str, Any] | None) -> "VisualizerConfig":
        payload = payload or {}
        return cls(
            enabled=bool(payload.get("enabled", True)),
            window_name=str(payload.get("window_name", "Q-FuseFAS Local Test")),
            show_depth=bool(payload.get("show_depth", True)),
            depth_colormap=str(payload.get("depth_colormap", "COLORMAP_JET")),
            show_overlay_text=bool(payload.get("show_overlay_text", True)),
            overlay_font_scale=float(payload.get("overlay_font_scale", 0.6)),
            bbox_thickness=int(payload.get("bbox_thickness", 2)),
            save_key=str(payload.get("save_key", "s")),
            quit_key=str(payload.get("quit_key", "q")),
            toggle_record_key=str(payload.get("toggle_record_key", "r")),
            toggle_depth_key=str(payload.get("toggle_depth_key", "d")),
            pause_key=str(payload.get("pause_key", "p")),
            recordings_dir=str(payload.get("recordings_dir", "recordings")),
            record_on_startup=bool(payload.get("record_on_startup", False)),
            record_raw_depth_npy=bool(payload.get("record_raw_depth_npy", True)),
            record_filtered_depth_npy=bool(payload.get("record_filtered_depth_npy", True)),
            record_metadata=bool(payload.get("record_metadata", True)),
        )


class Visualizer:
    def __init__(self, config: dict[str, Any] | VisualizerConfig | None = None) -> None:
        self.config = config if isinstance(config, VisualizerConfig) else VisualizerConfig.from_mapping(config)
        self._recordings_dir = Path(self.config.recordings_dir)
        self._recordings_dir.mkdir(parents=True, exist_ok=True)
        self._show_depth = self.config.show_depth
        self._recording = self.config.record_on_startup
        self._paused = False
        self._window_created = False
        self._latest_preview: np.ndarray | None = None
        self._latest_color: np.ndarray | None = None
        self._latest_depth: np.ndarray | None = None
        self._latest_event: dict[str, Any] | None = None

    def _decision_color(self, decision: str) -> tuple[int, int, int]:
        if decision == "live":
            return (0, 220, 0)
        if decision == "spoof":
            return (0, 0, 255)
        if decision == "uncertain":
            return (0, 215, 255)
        return (160, 160, 160)

    def _colorize_depth(self, depth_mm: np.ndarray) -> np.ndarray:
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
        colormap_value = getattr(cv2, self.config.depth_colormap, cv2.COLORMAP_JET)
        return cv2.applyColorMap(normalized, colormap_value)

    def _draw_text(self, image: np.ndarray, lines: list[str]) -> None:
        origin_x = 12
        origin_y = 24
        line_height = 22
        for index, line in enumerate(lines):
            y = origin_y + (index * line_height)
            cv2.putText(
                image,
                line,
                (origin_x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.config.overlay_font_scale,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                line,
                (origin_x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.config.overlay_font_scale,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )

    def _compose_frame(self, color_bgr: np.ndarray, depth_mm: np.ndarray, event: dict[str, Any]) -> np.ndarray:
        preview = color_bgr.copy()
        decision = str(event.get("decision", "unknown"))
        face_box = event.get("face_box")
        if isinstance(face_box, list | tuple) and len(face_box) == 4:
            x, y, w, h = [int(value) for value in face_box]
            cv2.rectangle(
                preview,
                (x, y),
                (x + w, y + h),
                self._decision_color(decision),
                self.config.bbox_thickness,
            )

        if self.config.show_overlay_text:
            lines = [
                f"decision: {decision}",
                f"confidence: {float(event.get('confidence', 0.0)):.3f}",
                f"spoof_prob: {float(event.get('spoof_probability', 0.0) or 0.0):.3f}",
                f"qdepth: {float(event.get('qdepth', 0.0) or 0.0):.3f}",
                f"threshold: {float(event.get('threshold', 0.0)):.3f}",
                f"fps: {float(event.get('fps', 0.0)):.2f}",
                f"inference: {float(event.get('inference_ms', 0.0) or 0.0):.1f} ms",
                f"recording: {'on' if self._recording else 'off'}",
                f"paused: {'yes' if self._paused else 'no'}",
            ]
            self._draw_text(preview, lines)

        if self._show_depth:
            depth_preview = self._colorize_depth(depth_mm)
            depth_preview = cv2.resize(
                depth_preview,
                (preview.shape[1], preview.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            preview = cv2.hconcat([preview, depth_preview])
        return preview

    def _frame_prefix(self, event: dict[str, Any]) -> str:
        timestamp = str(event.get("timestamp", datetime.now().astimezone().isoformat())).replace(":", "-")
        frame_id = event.get("frame_id", "unknown")
        return f"{timestamp}_frame_{frame_id}"

    def _save_frame_pair(
        self,
        prefix: str,
        color_bgr: np.ndarray,
        depth_mm: np.ndarray,
        raw_depth_mm: np.ndarray | None,
        event: dict[str, Any],
    ) -> None:
        rgb_path = self._recordings_dir / f"{prefix}_rgb.png"
        depth_path = self._recordings_dir / f"{prefix}_depth_filtered.png"
        cv2.imwrite(str(rgb_path), color_bgr)
        cv2.imwrite(str(depth_path), depth_mm)
        if self.config.record_filtered_depth_npy:
            np.save(self._recordings_dir / f"{prefix}_depth_filtered.npy", depth_mm.astype(np.uint16))
        if raw_depth_mm is not None:
            raw_depth_path = self._recordings_dir / f"{prefix}_depth_raw.png"
            cv2.imwrite(str(raw_depth_path), raw_depth_mm)
            if self.config.record_raw_depth_npy:
                np.save(self._recordings_dir / f"{prefix}_depth_raw.npy", raw_depth_mm.astype(np.uint16))
        if self.config.record_metadata:
            raw_valid = None if raw_depth_mm is None else float((raw_depth_mm > 0).mean())
            raw_nonzero = None if raw_depth_mm is None else raw_depth_mm[raw_depth_mm > 0]
            filtered_nonzero = depth_mm[depth_mm > 0]
            metadata = {
                "event": event,
                "depth_raw_valid_ratio": raw_valid,
                "depth_filtered_valid_ratio": float((depth_mm > 0).mean()),
                "depth_raw_min_mm": None if raw_nonzero is None or raw_nonzero.size == 0 else int(raw_nonzero.min()),
                "depth_raw_max_mm": None if raw_depth_mm is None or raw_depth_mm.size == 0 else int(raw_depth_mm.max()),
                "depth_filtered_min_mm": None if filtered_nonzero.size == 0 else int(filtered_nonzero.min()),
                "depth_filtered_max_mm": None if depth_mm.size == 0 else int(depth_mm.max()),
            }
            (self._recordings_dir / f"{prefix}_meta.json").write_text(
                json.dumps(metadata, indent=2),
                encoding="utf-8",
            )

    def _handle_key(self, key_code: int) -> bool:
        if key_code < 0:
            return False
        key = chr(key_code & 0xFF).lower() if key_code not in (27,) else "esc"
        if key in (self.config.quit_key.lower(), "esc"):
            return True
        if key == self.config.save_key.lower() and self._latest_color is not None and self._latest_depth is not None and self._latest_event is not None:
            self._save_frame_pair(
                self._frame_prefix(self._latest_event),
                self._latest_color,
                self._latest_depth,
                self._latest_event.get("_raw_depth_mm"),
                {key: value for key, value in self._latest_event.items() if not key.startswith("_")},
            )
        elif key == self.config.toggle_record_key.lower():
            self._recording = not self._recording
        elif key == self.config.toggle_depth_key.lower():
            self._show_depth = not self._show_depth
        elif key == self.config.pause_key.lower():
            self._paused = not self._paused
        return False

    def _ensure_window(self) -> None:
        if self.config.enabled and not self._window_created:
            cv2.namedWindow(self.config.window_name, cv2.WINDOW_NORMAL)
            self._window_created = True

    def update(
        self,
        color_bgr: np.ndarray,
        depth_mm: np.ndarray,
        event: dict[str, Any],
        *,
        raw_depth_mm: np.ndarray | None = None,
    ) -> bool:
        self._latest_color = color_bgr.copy()
        self._latest_depth = depth_mm.copy()
        self._latest_event = dict(event)
        self._latest_event["_raw_depth_mm"] = None if raw_depth_mm is None else raw_depth_mm.copy()

        if self._recording:
            self._save_frame_pair(
                self._frame_prefix(event),
                self._latest_color,
                self._latest_depth,
                raw_depth_mm,
                event,
            )

        if not self.config.enabled:
            return False

        self._ensure_window()
        quit_requested = False

        while True:
            preview_depth = raw_depth_mm if raw_depth_mm is not None else self._latest_depth
            self._latest_preview = self._compose_frame(self._latest_color, preview_depth, self._latest_event)
            cv2.imshow(self.config.window_name, self._latest_preview)
            key_code = cv2.waitKey(1 if not self._paused else 50)
            quit_requested = self._handle_key(key_code)
            if quit_requested:
                return True
            if not self._paused:
                break
        return False

    def close(self) -> None:
        if self._window_created:
            cv2.destroyWindow(self.config.window_name)
            self._window_created = False

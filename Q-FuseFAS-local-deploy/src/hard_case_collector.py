from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(slots=True)
class HardCaseConfig:
    enabled: bool = True
    output_dir: str = "hard_cases"
    save_frames: bool = True
    confidence_threshold: float = 0.8
    near_threshold_margin: float = 0.05
    qdepth_threshold: float = 0.3
    flip_window: int = 5
    flip_count: int = 3
    max_cases_per_day: int = 500

    @classmethod
    def from_mapping(cls, payload: dict[str, Any] | None) -> "HardCaseConfig":
        payload = payload or {}
        return cls(
            enabled=bool(payload.get("enabled", True)),
            output_dir=str(payload.get("output_dir", "hard_cases")),
            save_frames=bool(payload.get("save_frames", True)),
            confidence_threshold=float(payload.get("confidence_threshold", 0.8)),
            near_threshold_margin=float(payload.get("near_threshold_margin", 0.05)),
            qdepth_threshold=float(payload.get("qdepth_threshold", 0.3)),
            flip_window=int(payload.get("flip_window", 5)),
            flip_count=int(payload.get("flip_count", 3)),
            max_cases_per_day=int(payload.get("max_cases_per_day", 500)),
        )


class HardCaseCollector:
    def __init__(self, config: dict[str, Any] | HardCaseConfig) -> None:
        self.config = config if isinstance(config, HardCaseConfig) else HardCaseConfig.from_mapping(config)
        self._output_dir = Path(self.config.output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._recent_decisions: deque[str] = deque(maxlen=self.config.flip_window)
        self._current_date: str | None = None
        self._cases_today = 0

    def _reset_daily_counter_if_needed(self, now: datetime) -> None:
        date_key = now.strftime("%Y%m%d")
        if date_key != self._current_date:
            self._current_date = date_key
            self._cases_today = 0

    def _count_decision_flips(self) -> int:
        flips = 0
        decisions = list(self._recent_decisions)
        for previous, current in zip(decisions, decisions[1:]):
            if previous != current:
                flips += 1
        return flips

    def _output_path(self, now: datetime) -> Path:
        return self._output_dir / f"hard_cases_{now.strftime('%Y%m%d')}.jsonl"

    def _frame_prefix(self, event: dict[str, Any]) -> str:
        timestamp = str(event.get("timestamp", "unknown")).replace(":", "-")
        frame_id = event.get("frame_id", "unknown")
        return f"{timestamp}_frame_{frame_id}"

    def _save_frames(
        self,
        *,
        prefix: str,
        color_bgr: np.ndarray | None,
        depth_mm: np.ndarray | None,
    ) -> dict[str, str | None]:
        rgb_path: Path | None = None
        depth_path: Path | None = None
        if color_bgr is not None:
            rgb_path = self._output_dir / f"{prefix}_rgb.png"
            cv2.imwrite(str(rgb_path), color_bgr)
        if depth_mm is not None:
            depth_path = self._output_dir / f"{prefix}_depth.png"
            depth_uint16 = np.asarray(depth_mm)
            cv2.imwrite(str(depth_path), depth_uint16)
        return {
            "rgb_frame_path": str(rgb_path) if rgb_path is not None else None,
            "depth_frame_path": str(depth_path) if depth_path is not None else None,
        }

    def check(
        self,
        event: dict[str, Any],
        *,
        color_bgr: np.ndarray | None = None,
        depth_mm: np.ndarray | None = None,
    ) -> list[str]:
        if not self.config.enabled:
            return []

        decision = str(event.get("decision", ""))
        if decision == "no_face":
            return []

        now = datetime.now().astimezone()
        self._reset_daily_counter_if_needed(now)
        self._recent_decisions.append(decision)

        reasons: list[str] = []
        confidence = float(event.get("confidence", 0.0))
        spoof_probability = float(event.get("spoof_probability", 0.0))
        threshold = float(event.get("threshold", 0.0))
        qdepth = event.get("qdepth")

        if confidence < self.config.confidence_threshold:
            reasons.append("low_confidence")
        if abs(spoof_probability - threshold) < self.config.near_threshold_margin:
            reasons.append("near_threshold")
        if qdepth is not None and float(qdepth) < self.config.qdepth_threshold:
            reasons.append("bad_qdepth")
        if self._count_decision_flips() >= self.config.flip_count:
            reasons.append("repeated_flip")

        if not reasons or self._cases_today >= self.config.max_cases_per_day:
            return reasons

        frame_paths = {"rgb_frame_path": None, "depth_frame_path": None}
        if self.config.save_frames:
            frame_paths = self._save_frames(
                prefix=self._frame_prefix(event),
                color_bgr=color_bgr,
                depth_mm=depth_mm,
            )

        record = {
            "timestamp": event.get("timestamp"),
            "trigger_reason": reasons[0],
            "trigger_reasons": reasons,
            "decision": decision,
            "spoof_probability": spoof_probability,
            "confidence": confidence,
            "qdepth": qdepth,
            "face_box": event.get("face_box"),
            "inference_ms": event.get("inference_ms"),
            "rgb_frame_path": frame_paths["rgb_frame_path"],
            "depth_frame_path": frame_paths["depth_frame_path"],
        }
        with self._output_path(now).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True))
            handle.write("\n")
        self._cases_today += 1
        return reasons

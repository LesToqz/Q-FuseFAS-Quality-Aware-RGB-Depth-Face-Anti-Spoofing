from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class HardCaseConfig:
    enabled: bool = True
    output_dir: str = "hard_cases"
    save_encrypted_frames: bool = False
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
            save_encrypted_frames=bool(payload.get("save_encrypted_frames", False)),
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

    def check(self, event: dict[str, Any]) -> list[str]:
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
            "encrypted_frame_path": None,
        }
        with self._output_path(now).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True))
            handle.write("\n")
        self._cases_today += 1
        return reasons


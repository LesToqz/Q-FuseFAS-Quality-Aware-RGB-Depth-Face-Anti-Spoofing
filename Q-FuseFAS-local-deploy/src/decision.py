from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class DecisionConfig:
    calibration_path: str = "config/calibration.json"
    spoof_threshold: float | None = None
    qdepth_reject_threshold: float = 0.3
    high_confidence_threshold: float = 0.95
    low_confidence_threshold: float = 0.8

    @classmethod
    def from_mapping(cls, payload: dict[str, Any] | None) -> "DecisionConfig":
        payload = payload or {}
        threshold = payload.get("spoof_threshold")
        return cls(
            calibration_path=str(payload.get("calibration_path", "config/calibration.json")),
            spoof_threshold=float(threshold) if threshold is not None else None,
            qdepth_reject_threshold=float(payload.get("qdepth_reject_threshold", 0.3)),
            high_confidence_threshold=float(payload.get("high_confidence_threshold", 0.95)),
            low_confidence_threshold=float(payload.get("low_confidence_threshold", 0.8)),
        )


@dataclass(slots=True)
class DecisionResult:
    decision: str
    confidence: float
    confidence_category: str
    reason: str | None
    threshold: float


class DecisionLogic:
    def __init__(self, config: dict[str, Any] | DecisionConfig) -> None:
        self.config = config if isinstance(config, DecisionConfig) else DecisionConfig.from_mapping(config)
        self.threshold = self._resolve_threshold()

    def _resolve_threshold(self) -> float:
        if self.config.spoof_threshold is not None:
            return self.config.spoof_threshold
        calibration_path = Path(self.config.calibration_path)
        if not calibration_path.exists():
            raise FileNotFoundError(f"Calibration file not found: {calibration_path}")
        payload = json.loads(calibration_path.read_text(encoding="utf-8"))
        return float(payload["threshold"])

    def _confidence_category(self, confidence: float) -> str:
        if confidence >= self.config.high_confidence_threshold:
            return "high"
        if confidence >= self.config.low_confidence_threshold:
            return "medium"
        return "low"

    def decide(self, spoof_probability: float, qdepth: float | None) -> DecisionResult:
        classifier_confidence = max(spoof_probability, 1.0 - spoof_probability)
        if qdepth is not None and qdepth < self.config.qdepth_reject_threshold:
            confidence = classifier_confidence
            return DecisionResult(
                decision="uncertain",
                confidence=confidence,
                confidence_category=self._confidence_category(confidence),
                reason="depth_quality_too_low",
                threshold=self.threshold,
            )

        if spoof_probability >= self.threshold:
            decision = "spoof"
            confidence = spoof_probability
        else:
            decision = "live"
            confidence = 1.0 - spoof_probability

        return DecisionResult(
            decision=decision,
            confidence=confidence,
            confidence_category=self._confidence_category(confidence),
            reason=None,
            threshold=self.threshold,
        )


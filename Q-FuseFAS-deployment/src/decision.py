from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class DecisionConfig:
    calibration_path: str = "config/calibration.json"
    spoof_threshold: float | None = None
    threshold_floor: float | None = None
    secondary_spoof_min_probability: float | None = None
    secondary_spoof_max_probability: float | None = None
    secondary_spoof_min_qdepth: float | None = None
    secondary_spoof_max_face_width: float | None = None
    secondary_spoof_max_face_height: float | None = None
    secondary_spoof_max_face_area: float | None = None
    secondary_spoof_max_rgb_sharpness: float | None = None
    qdepth_reject_threshold: float = 0.3
    high_confidence_threshold: float = 0.95
    low_confidence_threshold: float = 0.8

    @classmethod
    def from_mapping(cls, payload: dict[str, Any] | None) -> "DecisionConfig":
        payload = payload or {}
        threshold = payload.get("spoof_threshold")
        threshold_floor = payload.get("threshold_floor")
        return cls(
            calibration_path=str(payload.get("calibration_path", "config/calibration.json")),
            spoof_threshold=float(threshold) if threshold is not None else None,
            threshold_floor=float(threshold_floor) if threshold_floor is not None else None,
            secondary_spoof_min_probability=(
                float(payload["secondary_spoof_min_probability"])
                if payload.get("secondary_spoof_min_probability") is not None
                else None
            ),
            secondary_spoof_max_probability=(
                float(payload["secondary_spoof_max_probability"])
                if payload.get("secondary_spoof_max_probability") is not None
                else None
            ),
            secondary_spoof_min_qdepth=(
                float(payload["secondary_spoof_min_qdepth"])
                if payload.get("secondary_spoof_min_qdepth") is not None
                else None
            ),
            secondary_spoof_max_face_width=(
                float(payload["secondary_spoof_max_face_width"])
                if payload.get("secondary_spoof_max_face_width") is not None
                else None
            ),
            secondary_spoof_max_face_height=(
                float(payload["secondary_spoof_max_face_height"])
                if payload.get("secondary_spoof_max_face_height") is not None
                else None
            ),
            secondary_spoof_max_face_area=(
                float(payload["secondary_spoof_max_face_area"])
                if payload.get("secondary_spoof_max_face_area") is not None
                else None
            ),
            secondary_spoof_max_rgb_sharpness=(
                float(payload["secondary_spoof_max_rgb_sharpness"])
                if payload.get("secondary_spoof_max_rgb_sharpness") is not None
                else None
            ),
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
        base_threshold: float
        if self.config.spoof_threshold is not None:
            base_threshold = self.config.spoof_threshold
        else:
            calibration_path = Path(self.config.calibration_path)
            if not calibration_path.exists():
                raise FileNotFoundError(f"Calibration file not found: {calibration_path}")
            payload = json.loads(calibration_path.read_text(encoding="utf-8"))
            base_threshold = float(payload["threshold"])

        if self.config.threshold_floor is not None:
            return max(base_threshold, float(self.config.threshold_floor))
        return base_threshold

    def _confidence_category(self, confidence: float) -> str:
        if confidence >= self.config.high_confidence_threshold:
            return "high"
        if confidence >= self.config.low_confidence_threshold:
            return "medium"
        return "low"

    def _matches_secondary_spoof_band(
        self,
        spoof_probability: float,
        qdepth: float | None,
        *,
        face_box: tuple[int, int, int, int] | None,
        rgb_sharpness: float | None,
    ) -> bool:
        if qdepth is None:
            return False
        if self.config.secondary_spoof_min_probability is None:
            return False
        if self.config.secondary_spoof_max_probability is None:
            return False
        if self.config.secondary_spoof_min_qdepth is None:
            return False
        within_band = (
            float(self.config.secondary_spoof_min_probability)
            <= spoof_probability
            <= float(self.config.secondary_spoof_max_probability)
            and qdepth >= float(self.config.secondary_spoof_min_qdepth)
        )
        if not within_band:
            return False

        if face_box is not None:
            _x, _y, width, height = face_box
            if (
                self.config.secondary_spoof_max_face_width is not None
                and width > float(self.config.secondary_spoof_max_face_width)
            ):
                return False
            if (
                self.config.secondary_spoof_max_face_height is not None
                and height > float(self.config.secondary_spoof_max_face_height)
            ):
                return False
            if (
                self.config.secondary_spoof_max_face_area is not None
                and (width * height) > float(self.config.secondary_spoof_max_face_area)
            ):
                return False
        elif (
            self.config.secondary_spoof_max_face_width is not None
            or self.config.secondary_spoof_max_face_height is not None
            or self.config.secondary_spoof_max_face_area is not None
        ):
            return False

        if self.config.secondary_spoof_max_rgb_sharpness is not None:
            if rgb_sharpness is None:
                return False
            if rgb_sharpness > float(self.config.secondary_spoof_max_rgb_sharpness):
                return False

        return True

    def decide(
        self,
        spoof_probability: float,
        qdepth: float | None,
        *,
        face_box: tuple[int, int, int, int] | None = None,
        rgb_sharpness: float | None = None,
    ) -> DecisionResult:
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

        if self._matches_secondary_spoof_band(
            spoof_probability,
            qdepth,
            face_box=face_box,
            rgb_sharpness=rgb_sharpness,
        ):
            confidence = max(spoof_probability, qdepth)
            return DecisionResult(
                decision="spoof",
                confidence=confidence,
                confidence_category=self._confidence_category(confidence),
                reason="secondary_flat_spoof_heuristic",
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

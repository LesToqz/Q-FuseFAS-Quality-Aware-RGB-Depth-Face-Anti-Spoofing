from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(slots=True)
class FaceDetectorConfig:
    model_path: str = "models/face_detection_yunet.onnx"
    confidence_threshold: float = 0.7
    min_face_size: tuple[int, int] = (40, 40)
    input_size: tuple[int, int] = (640, 480)
    top_k: int = 5000
    nms_threshold: float = 0.3

    @classmethod
    def from_mapping(cls, payload: dict[str, Any] | None) -> "FaceDetectorConfig":
        payload = payload or {}
        min_face_size = payload.get("min_face_size", [40, 40])
        input_size = payload.get("input_size", [640, 480])
        return cls(
            model_path=str(payload.get("model_path", "models/face_detection_yunet.onnx")),
            confidence_threshold=float(payload.get("confidence_threshold", 0.7)),
            min_face_size=(int(min_face_size[0]), int(min_face_size[1])),
            input_size=(int(input_size[0]), int(input_size[1])),
            top_k=int(payload.get("top_k", 5000)),
            nms_threshold=float(payload.get("nms_threshold", 0.3)),
        )


@dataclass(slots=True)
class FaceDetection:
    x: int
    y: int
    w: int
    h: int
    confidence: float

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


class FaceDetector:
    def __init__(self, config: dict[str, Any] | FaceDetectorConfig) -> None:
        self.config = config if isinstance(config, FaceDetectorConfig) else FaceDetectorConfig.from_mapping(config)
        model_path = Path(self.config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"YuNet face detector model not found: {model_path}")
        self._detector = cv2.FaceDetectorYN.create(
            model=str(model_path),
            config="",
            input_size=self.config.input_size,
            score_threshold=self.config.confidence_threshold,
            nms_threshold=self.config.nms_threshold,
            top_k=self.config.top_k,
        )
        self._input_size = self.config.input_size

    def detect(self, color_bgr: np.ndarray) -> FaceDetection | None:
        image_height, image_width = color_bgr.shape[:2]
        current_size = (image_width, image_height)
        if current_size != self._input_size:
            self._detector.setInputSize(current_size)
            self._input_size = current_size

        _retval, faces = self._detector.detect(color_bgr)
        if faces is None or len(faces) == 0:
            return None

        best: FaceDetection | None = None
        best_area = -1.0
        for face in faces:
            x, y, w, h = [float(value) for value in face[:4]]
            score = float(face[-1])
            if score < self.config.confidence_threshold:
                continue
            if w < self.config.min_face_size[0] or h < self.config.min_face_size[1]:
                continue

            clipped_x = max(int(round(x)), 0)
            clipped_y = max(int(round(y)), 0)
            clipped_w = max(min(int(round(w)), image_width - clipped_x), 1)
            clipped_h = max(min(int(round(h)), image_height - clipped_y), 1)
            area = float(clipped_w * clipped_h)
            if area > best_area:
                best_area = area
                best = FaceDetection(
                    x=clipped_x,
                    y=clipped_y,
                    w=clipped_w,
                    h=clipped_h,
                    confidence=score,
                )
        return best


from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import cv2
import numpy as np

from src.alignment import Aligner
from src.camera import Camera
from src.decision import DecisionLogic
from src.face_detector import FaceDetector
from src.hard_case_collector import HardCaseCollector
from src.inference import InferenceEngine
from src.logger import SecurityLogger
from src.preprocessor import Preprocessor


@dataclass(slots=True)
class PipelineComponents:
    camera: Camera
    aligner: Aligner
    detector: FaceDetector
    preprocessor: Preprocessor
    engine: InferenceEngine
    decider: DecisionLogic
    actuator: Any
    logger: SecurityLogger
    collector: HardCaseCollector


class Pipeline:
    def __init__(self, components: PipelineComponents) -> None:
        self.components = components
        self._wall_start = time.perf_counter()
        self._frames_processed = 0

    def _fps(self) -> float:
        elapsed = max(time.perf_counter() - self._wall_start, 1e-6)
        return self._frames_processed / elapsed

    def _base_event(self, frame_id: int, sensor_timestamp_s: float) -> dict[str, Any]:
        return {
            "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "frame_id": frame_id,
            "sensor_timestamp_s": sensor_timestamp_s,
        }

    @staticmethod
    def _compute_rgb_sharpness(color_bgr: np.ndarray, crop_box: tuple[int, int, int, int]) -> float:
        x, y, w, h = crop_box
        crop = color_bgr[y : y + h, x : x + w]
        if crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_32F)
        return float(np.mean(np.abs(laplacian)))

    def process_once(self) -> dict[str, Any]:
        pipeline_start = time.perf_counter()
        capture = self.components.camera.capture()
        aligned = self.components.aligner.align(capture)
        event = self._base_event(aligned.frame_index, aligned.timestamp_s)
        detection = self.components.detector.detect(aligned.color_image)

        if detection is None:
            self._frames_processed += 1
            pipeline_ms = (time.perf_counter() - pipeline_start) * 1000.0
            event.update(
                {
                    "decision": "no_face",
                    "reason": "no_face_detected",
                    "confidence": 0.0,
                    "confidence_category": "low",
                    "spoof_probability": None,
                    "qdepth": None,
                    "face_detected": False,
                    "face_confidence": None,
                    "face_box": None,
                    "inference_ms": None,
                    "pipeline_ms": pipeline_ms,
                    "fps": self._fps(),
                    "threshold": self.components.decider.threshold,
                }
            )
            self.components.logger.log(event)
            return event

        prepared = self.components.preprocessor.preprocess(
            aligned.color_image,
            aligned.depth_image,
            detection.box,
        )
        inference = self.components.engine.run(prepared.rgb_tensor, prepared.depth_tensor)
        rgb_sharpness = self._compute_rgb_sharpness(aligned.color_image, prepared.crop_box)
        decision = self.components.decider.decide(
            inference.spoof_probability,
            inference.qdepth,
            face_box=prepared.crop_box,
            rgb_sharpness=rgb_sharpness,
        )

        self._frames_processed += 1
        pipeline_ms = (time.perf_counter() - pipeline_start) * 1000.0
        event.update(
            {
                "decision": decision.decision,
                "reason": decision.reason,
                "confidence": decision.confidence,
                "confidence_category": decision.confidence_category,
                "spoof_probability": inference.spoof_probability,
                "qdepth": inference.qdepth,
                "face_detected": True,
                "face_confidence": detection.confidence,
                "face_box": list(prepared.crop_box),
                "rgb_sharpness": rgb_sharpness,
                "valid_depth_ratio": prepared.valid_depth_ratio,
                "inference_ms": inference.inference_ms,
                "pipeline_ms": pipeline_ms,
                "fps": self._fps(),
                "threshold": decision.threshold,
                "logits": inference.logits.reshape(-1).tolist(),
            }
        )
        self.components.actuator.act(event)
        self.components.logger.log(event)
        event["hard_case_reasons"] = self.components.collector.check(event)
        return event

    def run(self, max_frames: int | None = None, print_every: int = 30) -> None:
        processed = 0
        try:
            while max_frames is None or processed < max_frames:
                event = self.process_once()
                processed += 1
                if print_every > 0 and processed % print_every == 0:
                    print(
                        "frame="
                        f"{event['frame_id']} decision={event['decision']} "
                        f"spoof_prob={event.get('spoof_probability')} "
                        f"qdepth={event.get('qdepth')} fps={event.get('fps'):.2f}"
                    )
        except KeyboardInterrupt:
            return
        finally:
            self.close()

    def close(self) -> None:
        self.components.actuator.close()
        self.components.logger.close()
        self.components.camera.close()

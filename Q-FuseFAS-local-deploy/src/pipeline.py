from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from src.alignment import Aligner
from src.camera import Camera
from src.decision import DecisionLogic
from src.face_detector import FaceDetector
from src.hard_case_collector import HardCaseCollector
from src.inference import InferenceEngine
from src.logger import SecurityLogger
from src.preprocessor import Preprocessor
from src.visualizer import Visualizer


@dataclass(slots=True)
class PipelineComponents:
    camera: Camera
    aligner: Aligner
    detector: FaceDetector
    preprocessor: Preprocessor
    engine: InferenceEngine
    decider: DecisionLogic
    actuator: Any
    visualizer: Visualizer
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
                    "detected_face_box": None,
                    "inference_ms": None,
                    "pipeline_ms": pipeline_ms,
                    "fps": self._fps(),
                    "threshold": self.components.decider.threshold,
                    "providers": list(self.components.engine.active_providers),
                    "camera_runtime_info": self.components.camera.runtime_info(),
                    "hard_case_reasons": [],
                }
            )
            self.components.actuator.act(event)
            event["quit_requested"] = self.components.visualizer.update(
                aligned.color_image,
                aligned.depth_image,
                event,
                raw_depth_mm=aligned.raw_depth_image,
            )
            self.components.logger.log(event)
            return event

        prepared = self.components.preprocessor.preprocess(
            aligned.color_image,
            aligned.depth_image,
            detection.box,
        )
        inference = self.components.engine.run(prepared.rgb_tensor, prepared.depth_tensor)
        decision = self.components.decider.decide(inference.spoof_probability, inference.qdepth)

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
                "detected_face_box": list(detection.box),
                "valid_depth_ratio": prepared.valid_depth_ratio,
                "inference_ms": inference.inference_ms,
                "pipeline_ms": pipeline_ms,
                "fps": self._fps(),
                "threshold": decision.threshold,
                "providers": list(self.components.engine.active_providers),
                "camera_runtime_info": self.components.camera.runtime_info(),
                "logits": inference.logits.reshape(-1).tolist(),
            }
        )
        self.components.actuator.act(event)
        event["quit_requested"] = self.components.visualizer.update(
            aligned.color_image,
            aligned.depth_image,
            event,
            raw_depth_mm=aligned.raw_depth_image,
        )
        self.components.logger.log(event)
        event["hard_case_reasons"] = self.components.collector.check(
            event,
            color_bgr=aligned.color_image,
            depth_mm=aligned.raw_depth_image,
        )
        return event

    def run(
        self,
        max_frames: int | None = None,
        print_every: int = 30,
        frame_interval: float = 0.0,
    ) -> None:
        processed = 0
        last_frame_time = 0.0
        try:
            while max_frames is None or processed < max_frames:
                # Enforce minimum interval between frames (for slow diagnostic capture)
                if frame_interval > 0.0:
                    elapsed = time.perf_counter() - last_frame_time
                    if elapsed < frame_interval:
                        time.sleep(frame_interval - elapsed)
                    last_frame_time = time.perf_counter()

                event = self.process_once()
                processed += 1
                if event.get("quit_requested"):
                    break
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
        self.components.visualizer.close()
        self.components.actuator.close()
        self.components.logger.close()
        self.components.camera.close()

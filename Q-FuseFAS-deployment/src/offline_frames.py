from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.decision import DecisionLogic
from src.face_detector import FaceDetector
from src.inference import InferenceEngine
from src.preprocessor import Preprocessor

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".npy"}
RGB_SUFFIX = "_rgb"
DEPTH_SUFFIX_PRIORITIES = (
    ("_depth_raw", 0),
    ("_depth_filtered", 1),
    ("_depth", 2),
    ("_dpth_raw", 3),
    ("_dpth_filtered", 4),
    ("_dpth", 5),
)
EXTENSION_PRIORITIES = {
    ".npy": 0,
    ".png": 1,
    ".jpg": 2,
    ".jpeg": 3,
}


@dataclass(slots=True)
class FramePair:
    sample_id: str
    rgb_path: Path
    depth_path: Path


def _extension_priority(path: Path) -> int:
    return EXTENSION_PRIORITIES.get(path.suffix.lower(), 99)


def _derive_sample_id(path: Path, raw_sample_id: str, frames_dir: Path) -> str:
    if path.parent.resolve() != frames_dir.resolve():
        return path.parent.name
    return raw_sample_id


def _load_rgb_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Unable to load RGB image: {path}")
    return image


def _load_depth_image(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        depth = np.load(path)
    else:
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(f"Unable to load depth image: {path}")
    if depth.ndim == 3:
        if depth.shape[2] == 4:
            depth = cv2.cvtColor(depth, cv2.COLOR_BGRA2GRAY)
        else:
            depth = cv2.cvtColor(depth, cv2.COLOR_BGR2GRAY)
    if depth.ndim != 2:
        raise ValueError(f"Expected depth input to be 2D after loading, got shape {tuple(depth.shape)}")
    return np.ascontiguousarray(depth)


def _compute_rgb_sharpness(color_bgr: np.ndarray, crop_box: tuple[int, int, int, int]) -> float:
    x, y, w, h = crop_box
    crop = color_bgr[y : y + h, x : x + w]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    return float(np.mean(np.abs(laplacian)))


def discover_frame_pairs(frames_dir: Path) -> list[FramePair]:
    if not frames_dir.exists():
        raise FileNotFoundError(f"Frames directory does not exist: {frames_dir}")

    rgb_candidates: dict[str, list[tuple[str, Path]]] = {}
    depth_candidates: dict[str, list[tuple[str, int, Path]]] = {}

    for path in frames_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        stem = path.stem
        stem_lower = stem.lower()
        if stem_lower.endswith(RGB_SUFFIX):
            sample_id = _derive_sample_id(path, stem[: -len(RGB_SUFFIX)], frames_dir)
            rgb_candidates.setdefault(sample_id.lower(), []).append((sample_id, path))
            continue

        for suffix, priority in DEPTH_SUFFIX_PRIORITIES:
            if stem_lower.endswith(suffix):
                sample_id = _derive_sample_id(path, stem[: -len(suffix)], frames_dir)
                depth_candidates.setdefault(sample_id.lower(), []).append((sample_id, priority, path))
                break

    pairs: list[FramePair] = []
    for sample_key, rgb_items in rgb_candidates.items():
        if sample_key not in depth_candidates:
            continue
        best_rgb_sample_id, best_rgb_path = min(
            rgb_items,
            key=lambda item: (_extension_priority(item[1]), str(item[1])),
        )
        best_depth_sample_id, _priority, best_depth_path = min(
            depth_candidates[sample_key],
            key=lambda item: (item[1], _extension_priority(item[2]), str(item[2])),
        )
        sample_id = best_rgb_sample_id or best_depth_sample_id
        pairs.append(
            FramePair(
                sample_id=sample_id,
                rgb_path=best_rgb_path,
                depth_path=best_depth_path,
            )
        )

    pairs.sort(key=lambda pair: pair.sample_id.lower())
    if not pairs:
        raise FileNotFoundError(
            "No paired frame samples found. Add files like "
            "'sample1_rgb.png' and 'sample1_depth.png' under the frames directory."
        )
    return pairs


def _result_label(decision: str) -> str:
    if decision == "spoof":
        return "fake"
    if decision == "live":
        return "live"
    return decision


def run_offline_frames_mode(
    *,
    config: dict[str, Any],
    frames_dir: Path,
    results_json_path: Path | None = None,
    sample_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    from src.actuator import build_actuator

    detector = FaceDetector(config.get("face_detection"))
    preprocessor = Preprocessor(config.get("preprocessing"))
    engine = InferenceEngine(config.get("inference"))
    decider = DecisionLogic(config.get("decision"))
    actuator = build_actuator(config.get("actuator"))

    pairs = discover_frame_pairs(frames_dir)
    if sample_ids:
        requested = {sample_id.lower() for sample_id in sample_ids}
        pairs = [pair for pair in pairs if pair.sample_id.lower() in requested]
        if not pairs:
            available = sorted({pair.sample_id for pair in discover_frame_pairs(frames_dir)})
            requested_display = ", ".join(sample_ids)
            available_display = ", ".join(available)
            raise FileNotFoundError(
                f"Requested sample(s) not found: {requested_display}. "
                f"Available samples: {available_display}"
            )

    results: list[dict[str, Any]] = []
    try:
        for pair in pairs:
            color_bgr = _load_rgb_image(pair.rgb_path)
            depth_image = _load_depth_image(pair.depth_path)
            detection = detector.detect(color_bgr)
            face_detected = detection is not None
            if detection is None:
                face_box = (0, 0, color_bgr.shape[1], color_bgr.shape[0])
            else:
                face_box = detection.box

            prepared = preprocessor.preprocess(color_bgr, depth_image, face_box)
            inference = engine.run(prepared.rgb_tensor, prepared.depth_tensor)
            rgb_sharpness = _compute_rgb_sharpness(color_bgr, prepared.crop_box)
            decision = decider.decide(
                inference.spoof_probability,
                inference.qdepth,
                face_box=prepared.crop_box,
                rgb_sharpness=rgb_sharpness,
            )
            result = {
                "sample_id": pair.sample_id,
                "rgb_path": str(pair.rgb_path),
                "depth_path": str(pair.depth_path),
                "decision": decision.decision,
                "class_name": _result_label(decision.decision),
                "confidence": decision.confidence,
                "confidence_category": decision.confidence_category,
                "reason": decision.reason,
                "spoof_probability": inference.spoof_probability,
                "qdepth": inference.qdepth,
                "threshold": decision.threshold,
                "face_detected": face_detected,
                "face_confidence": None if detection is None else detection.confidence,
                "face_box": list(prepared.crop_box),
                "rgb_sharpness": rgb_sharpness,
                "valid_depth_ratio": prepared.valid_depth_ratio,
                "inference_ms": inference.inference_ms,
                "providers": list(getattr(engine, "_session").get_providers()),
            }
            results.append(result)
            actuator.act(result)

            print(
                f"{pair.sample_id}: class={result['class_name']} "
                f"(decision={decision.decision}, confidence={decision.confidence:.3f}, "
                f"spoof_prob={inference.spoof_probability:.3f}, qdepth="
                f"{'n/a' if inference.qdepth is None else f'{inference.qdepth:.3f}'}, "
                f"face={'detected' if face_detected else 'full-frame-fallback'})"
            )
            if len(pairs) == 1:
                hold_s = max(
                    float(config.get("actuator", {}).get("unlock_duration_s", 0.0)),
                    float(config.get("actuator", {}).get("alert_duration_s", 0.0)),
                )
                if hold_s > 0.0:
                    time.sleep(hold_s + 0.1)
    finally:
        actuator.close()

    logging_config = config.get("logging", {})
    default_results_path = Path(logging_config.get("log_dir", frames_dir.parent / "logs")) / "offline_frames_results.json"
    results_path = results_json_path or default_results_path
    results_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": "offline_frames",
        "frames_dir": str(frames_dir),
        "num_samples": len(results),
        "results": results,
    }
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"results saved: {results_path}")
    return results

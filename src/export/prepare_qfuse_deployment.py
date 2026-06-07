from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

from src.export.export_casia_models import export_single_model

YUNET_MODEL_NAME = "face_detection_yunet.onnx"
YUNET_SOURCE_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the Q-Fuse deployment bundle in Q-FuseFAS-deployment/."
    )
    default_project_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--project-root", type=Path, default=default_project_root)
    parser.add_argument(
        "--deployment-root",
        type=Path,
        default=None,
        help="Deployment bundle root. Defaults to <project-root>/Q-FuseFAS-deployment.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Q-Fuse checkpoint to export. Defaults to checkpoints/qfuse_phase3/best.pt.",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="Calibration json to copy. Defaults to the checkpoint sibling calibration.json.",
    )
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--num-threads",
        type=int,
        default=4,
        help="Suggested ONNX Runtime intra-op thread count for the edge config.",
    )
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _maybe_load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return _load_json(path)


def _resolve_existing_yunet(project_root: Path) -> Path | None:
    candidates = [
        project_root / "data" / "processed" / "dpadd" / "models" / YUNET_SOURCE_NAME,
        project_root / "data" / "processed" / "casia_surf" / "models" / YUNET_SOURCE_NAME,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _copy_or_download_yunet(project_root: Path, target_path: Path) -> Path:
    existing = _resolve_existing_yunet(project_root)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if existing is not None:
        shutil.copy2(existing, target_path)
        return target_path

    urllib.request.urlretrieve(YUNET_MODEL_URL, target_path)
    return target_path


def _load_casia_test_snapshot(project_root: Path) -> dict[str, Any] | None:
    comparison_path = project_root / "logs" / "casia_phase3_5" / "casia_cross_model_comparison.json"
    payload = _maybe_load_json(comparison_path)
    if payload is None:
        return None
    for item in payload:
        if item.get("model") == "rgb_depth_qfuse":
            return item
    return None


def _build_pipeline_config(
    *,
    calibration_payload: dict[str, Any],
    checkpoint_path: Path,
    training_config: dict[str, Any] | None,
    casia_test_snapshot: dict[str, Any] | None,
    image_size: int,
    opset: int,
    num_threads: int,
) -> dict[str, Any]:
    augmentations = (training_config or {}).get("augmentations", {})
    training = (training_config or {}).get("training", {})
    calibration_threshold = float(calibration_payload["threshold"])

    return {
        "camera": {
            "color_width": 640,
            "color_height": 480,
            "depth_width": 640,
            "depth_height": 480,
            "fps": 30,
            "capture_timeout_ms": 5000,
            "reconnect_retries": 2,
            "serial_number": None,
            "use_high_accuracy_preset": False,
        },
        "alignment": {
            "enable_spatial_filter": True,
            "enable_temporal_filter": True,
            "enable_hole_filling_filter": False,
        },
        "model": {
            "name": "rgb_depth_qfuse",
            "source_checkpoint": str(checkpoint_path),
            "onnx_path": "models/rgb_depth_qfuse.onnx",
            "input_names": ["rgb", "depth"],
            "output_names": ["logits", "qdepth"],
            "opset": opset,
            "image_size": image_size,
            "spoof_class_index": 1,
            "qdepth_embedded_in_model": True,
            "hidden_dim": training.get("hidden_dim", 256),
            "dropout": training.get("dropout", 0.5),
        },
        "face_detection": {
            "model_path": "models/face_detection_yunet.onnx",
            "confidence_threshold": 0.7,
            "min_face_size": [40, 40],
            "input_size": [640, 480],
        },
        "preprocessing": {
            "image_size": image_size,
            "bbox_margin": 0.2,
            "depth_lower_percentile": augmentations.get("depth_lower_percentile", 2.0),
            "depth_upper_percentile": augmentations.get("depth_upper_percentile", 98.0),
            "imagenet_mean": [0.485, 0.456, 0.406],
            "imagenet_std": [0.229, 0.224, 0.225],
            "depth_invalid_threshold": float(augmentations.get("invalid_threshold", 0.0)),
        },
        "inference": {
            "model_path": "models/rgb_depth_qfuse.onnx",
            "num_threads": num_threads,
            "providers": ["CPUExecutionProvider"],
        },
        "decision": {
            "calibration_path": "config/calibration.json",
            "spoof_threshold": calibration_threshold,
            "threshold_floor": 0.45,
            "secondary_spoof_min_probability": 0.03,
            "secondary_spoof_max_probability": 0.3,
            "secondary_spoof_min_qdepth": 0.59,
            "secondary_spoof_max_face_width": 360,
            "secondary_spoof_max_face_height": 360,
            "secondary_spoof_max_face_area": 115000,
            "secondary_spoof_max_rgb_sharpness": 5.0,
            "qdepth_reject_threshold": 0.3,
            "high_confidence_threshold": 0.95,
            "low_confidence_threshold": 0.8,
        },
        "actuator": {
            "enabled": True,
            "type": "gpio",
            "green_led_pin": 17,
            "red_led_pin": 27,
            "buzzer_pin": None,
            "relay_pin": None,
            "unlock_duration_s": 3.0,
            "alert_duration_s": 3.0,
        },
        "logging": {
            "enabled": True,
            "log_dir": "logs",
            "format": "jsonl",
            "rotate_daily": True,
            "store_frames": False,
            "max_log_size_mb": 100,
        },
        "hard_case_collector": {
            "enabled": True,
            "output_dir": "hard_cases",
            "save_encrypted_frames": False,
            "confidence_threshold": 0.8,
            "near_threshold_margin": 0.05,
            "qdepth_threshold": 0.3,
            "flip_window": 5,
            "flip_count": 3,
            "max_cases_per_day": 500,
        },
        "metadata": {
            "source_model_type": calibration_payload.get("model_type", "rgb_depth_qfuse"),
            "source_split": calibration_payload.get("split"),
            "validation_source": calibration_payload.get("validation_source"),
            "validation_fraction": calibration_payload.get("validation_fraction"),
            "calibration_method": calibration_payload.get("method"),
            "casia_test_snapshot": casia_test_snapshot,
        },
    }


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    deployment_root = (
        args.deployment_root.resolve()
        if args.deployment_root is not None
        else (project_root / "Q-FuseFAS-deployment").resolve()
    )
    checkpoint_path = (
        args.checkpoint.resolve()
        if args.checkpoint is not None
        else (project_root / "checkpoints" / "qfuse_phase3" / "best.pt").resolve()
    )
    calibration_path = (
        args.calibration.resolve()
        if args.calibration is not None
        else checkpoint_path.with_name("calibration.json")
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not calibration_path.exists():
        raise FileNotFoundError(f"Calibration file not found: {calibration_path}")

    models_dir = deployment_root / "models"
    config_dir = deployment_root / "config"
    models_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)

    output_onnx_path = models_dir / "rgb_depth_qfuse.onnx"
    export_single_model(
        model_type="rgb_depth_qfuse",
        checkpoint_path=checkpoint_path,
        output_path=output_onnx_path,
        image_size=args.image_size,
        opset=args.opset,
        verify=args.verify,
    )

    copied_calibration_path = config_dir / "calibration.json"
    shutil.copy2(calibration_path, copied_calibration_path)

    copied_yunet_path = _copy_or_download_yunet(
        project_root=project_root,
        target_path=models_dir / YUNET_MODEL_NAME,
    )

    checkpoint_config_path = checkpoint_path.with_name("config.json")
    training_config = _maybe_load_json(checkpoint_config_path)
    calibration_payload = _load_json(calibration_path)
    casia_test_snapshot = _load_casia_test_snapshot(project_root)
    pipeline_config = _build_pipeline_config(
        calibration_payload=calibration_payload,
        checkpoint_path=checkpoint_path,
        training_config=training_config,
        casia_test_snapshot=casia_test_snapshot,
        image_size=args.image_size,
        opset=args.opset,
        num_threads=args.num_threads,
    )
    pipeline_config_path = config_dir / "pipeline_config.json"
    pipeline_config_path.write_text(json.dumps(pipeline_config, indent=2), encoding="utf-8")

    export_summary = {
        "deployment_root": str(deployment_root),
        "onnx_model": str(output_onnx_path),
        "onnx_size_bytes": output_onnx_path.stat().st_size,
        "calibration": str(copied_calibration_path),
        "face_detector": str(copied_yunet_path),
        "pipeline_config": str(pipeline_config_path),
    }
    print(json.dumps(export_summary, indent=2))


if __name__ == "__main__":
    main()

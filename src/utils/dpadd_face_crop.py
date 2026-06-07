from __future__ import annotations

import argparse
import json
import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.config import PathConfig
from src.utils.dpadd_manifest_tools import (
    build_dpadd_paths,
    dpadd_cropped_manifest_path,
    dpadd_face_crop_report_path,
    ensure_dpadd_manifest,
)

YUNET_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)


@dataclass(slots=True)
class FaceCropConfig:
    input_width: int = 320
    input_height: int = 320
    score_threshold: float = 0.6
    nms_threshold: float = 0.3
    top_k: int = 5000
    margin: float = 0.35
    min_box_fraction: float = 0.04


def yunet_model_path(paths: PathConfig, model_path: Path | None = None) -> Path:
    if model_path is not None:
        return Path(model_path).resolve()
    return paths.processed_dir / "models" / YUNET_MODEL_NAME


def ensure_yunet_model(paths: PathConfig, model_path: Path | None = None) -> Path:
    target_path = yunet_model_path(paths, model_path=model_path)
    if target_path.exists():
        return target_path

    target_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(YUNET_MODEL_URL, target_path)
    return target_path


def create_face_detector(model_path: Path, config: FaceCropConfig) -> cv2.FaceDetectorYN:
    return cv2.FaceDetectorYN.create(
        model=str(model_path),
        config="",
        input_size=(config.input_width, config.input_height),
        score_threshold=config.score_threshold,
        nms_threshold=config.nms_threshold,
        top_k=config.top_k,
    )


def _select_primary_face(
    faces: np.ndarray | None,
    *,
    image_width: int,
    image_height: int,
    min_box_fraction: float,
) -> np.ndarray | None:
    if faces is None or len(faces) == 0:
        return None

    min_box_size = min(image_width, image_height) * float(min_box_fraction)
    best_face = None
    best_score = float("-inf")
    for face in faces:
        x, y, w, h = face[:4]
        score = float(face[-1])
        if min(w, h) < min_box_size:
            continue
        ranking_score = score * float(w * h)
        if ranking_score > best_score:
            best_face = face
            best_score = ranking_score
    return best_face


def _square_crop_box(
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    image_width: int,
    image_height: int,
    margin: float,
) -> tuple[int, int, int, int]:
    side = max(w, h) * (1.0 + 2.0 * margin)
    cx = x + (w * 0.5)
    cy = y + (h * 0.5)

    left = int(math.floor(cx - (side * 0.5)))
    top = int(math.floor(cy - (side * 0.5)))
    right = int(math.ceil(cx + (side * 0.5)))
    bottom = int(math.ceil(cy + (side * 0.5)))

    left = max(left, 0)
    top = max(top, 0)
    right = min(right, image_width)
    bottom = min(bottom, image_height)
    if right <= left or bottom <= top:
        return 0, 0, image_width, image_height
    return left, top, right - left, bottom - top


def _fallback_full_frame(image_width: int, image_height: int) -> tuple[int, int, int, int]:
    return 0, 0, image_width, image_height


def detect_crop_box(
    *,
    detector: cv2.FaceDetectorYN,
    rgb_bgr: np.ndarray,
    config: FaceCropConfig,
) -> dict[str, Any]:
    image_height, image_width = rgb_bgr.shape[:2]
    detector.setInputSize((image_width, image_height))
    _retval, faces = detector.detect(rgb_bgr)
    face = _select_primary_face(
        faces,
        image_width=image_width,
        image_height=image_height,
        min_box_fraction=config.min_box_fraction,
    )

    if face is None:
        crop_x, crop_y, crop_w, crop_h = _fallback_full_frame(image_width, image_height)
        return {
            "face_detected": False,
            "crop_source": "full_frame_fallback",
            "face_confidence": None,
            "face_bbox_x": None,
            "face_bbox_y": None,
            "face_bbox_w": None,
            "face_bbox_h": None,
            "crop_x": crop_x,
            "crop_y": crop_y,
            "crop_w": crop_w,
            "crop_h": crop_h,
        }

    face_x, face_y, face_w, face_h = [float(value) for value in face[:4]]
    crop_x, crop_y, crop_w, crop_h = _square_crop_box(
        x=face_x,
        y=face_y,
        w=face_w,
        h=face_h,
        image_width=image_width,
        image_height=image_height,
        margin=config.margin,
    )
    return {
        "face_detected": True,
        "crop_source": "yunet_detected",
        "face_confidence": float(face[-1]),
        "face_bbox_x": float(face_x),
        "face_bbox_y": float(face_y),
        "face_bbox_w": float(face_w),
        "face_bbox_h": float(face_h),
        "crop_x": crop_x,
        "crop_y": crop_y,
        "crop_w": crop_w,
        "crop_h": crop_h,
    }


def _cropped_asset_paths(paths: PathConfig, *, folder: str, sample_id: str) -> tuple[Path, Path]:
    crop_dir = paths.processed_dir / "cropped" / folder
    crop_dir.mkdir(parents=True, exist_ok=True)
    rgb_path = crop_dir / f"{sample_id}_rgb.png"
    depth_path = crop_dir / f"{sample_id}_depth.npy"
    return rgb_path, depth_path


def build_dpadd_cropped_manifest(
    *,
    paths: PathConfig,
    force: bool = False,
    model_path: Path | None = None,
    config: FaceCropConfig | None = None,
) -> pd.DataFrame:
    config = config or FaceCropConfig()
    raw_manifest = ensure_dpadd_manifest(paths, force=False)
    cropped_manifest_path = dpadd_cropped_manifest_path(paths)
    report_path = dpadd_face_crop_report_path(paths)

    if not force and cropped_manifest_path.exists() and report_path.exists():
        return pd.read_csv(cropped_manifest_path)

    model_path = ensure_yunet_model(paths, model_path=model_path)
    detector = create_face_detector(model_path, config)

    cropped_rows: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    detected_confidences: list[float] = []

    for row in raw_manifest.to_dict(orient="records"):
        color_path = paths.project_root / row["color_rel_path"]
        depth_path = paths.project_root / row["depth_rel_path"]

        rgb_bgr = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
        if rgb_bgr is None:
            raise FileNotFoundError(f"Unable to load DPADD RGB image: {color_path}")
        depth_array = np.load(depth_path)
        if depth_array.ndim == 3:
            depth_array = np.squeeze(depth_array)
        if depth_array.ndim != 2:
            raise ValueError(f"Expected DPADD depth array to be 2D, got shape {tuple(depth_array.shape)}")

        crop_info = detect_crop_box(detector=detector, rgb_bgr=rgb_bgr, config=config)
        crop_x = int(crop_info["crop_x"])
        crop_y = int(crop_info["crop_y"])
        crop_w = int(crop_info["crop_w"])
        crop_h = int(crop_info["crop_h"])

        rgb_crop = rgb_bgr[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
        depth_crop = depth_array[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
        if rgb_crop.size == 0 or depth_crop.size == 0:
            crop_x, crop_y, crop_w, crop_h = _fallback_full_frame(rgb_bgr.shape[1], rgb_bgr.shape[0])
            rgb_crop = rgb_bgr[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
            depth_crop = depth_array[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
            crop_info["crop_source"] = "full_frame_fallback"
            crop_info["face_detected"] = False
            crop_info["face_confidence"] = None

        output_rgb_path, output_depth_path = _cropped_asset_paths(
            paths,
            folder=str(row["folder"]),
            sample_id=str(row["sample_id"]),
        )
        cv2.imwrite(str(output_rgb_path), rgb_crop)
        np.save(output_depth_path, depth_crop)

        crop_source = str(crop_info["crop_source"])
        source_counts[crop_source] = source_counts.get(crop_source, 0) + 1
        if crop_info["face_confidence"] is not None:
            detected_confidences.append(float(crop_info["face_confidence"]))

        cropped_row = dict(row)
        cropped_row["original_color_rel_path"] = row["color_rel_path"]
        cropped_row["original_depth_rel_path"] = row["depth_rel_path"]
        cropped_row["color_rel_path"] = str(output_rgb_path.relative_to(paths.project_root))
        cropped_row["depth_rel_path"] = str(output_depth_path.relative_to(paths.project_root))
        cropped_row["crop_source"] = crop_source
        cropped_row["face_detected"] = bool(crop_info["face_detected"])
        cropped_row["face_confidence"] = crop_info["face_confidence"]
        cropped_row["face_bbox_x"] = crop_info["face_bbox_x"]
        cropped_row["face_bbox_y"] = crop_info["face_bbox_y"]
        cropped_row["face_bbox_w"] = crop_info["face_bbox_w"]
        cropped_row["face_bbox_h"] = crop_info["face_bbox_h"]
        cropped_row["crop_x"] = crop_x
        cropped_row["crop_y"] = crop_y
        cropped_row["crop_w"] = crop_w
        cropped_row["crop_h"] = crop_h
        cropped_rows.append(cropped_row)

    cropped_manifest = pd.DataFrame.from_records(cropped_rows)
    cropped_manifest.to_csv(cropped_manifest_path, index=False)

    report = {
        "num_samples": int(len(cropped_manifest)),
        "num_detected_faces": int(cropped_manifest["face_detected"].sum()),
        "num_fallback_full_frame": int((cropped_manifest["crop_source"] == "full_frame_fallback").sum()),
        "crop_sources": source_counts,
        "mean_face_confidence": float(np.mean(detected_confidences)) if detected_confidences else None,
        "mean_crop_width": float(cropped_manifest["crop_w"].mean()),
        "mean_crop_height": float(cropped_manifest["crop_h"].mean()),
        "yunet_model_path": str(model_path),
        "yunet_model_url": YUNET_MODEL_URL,
        "config": {
            "input_width": config.input_width,
            "input_height": config.input_height,
            "score_threshold": config.score_threshold,
            "nms_threshold": config.nms_threshold,
            "top_k": config.top_k,
            "margin": config.margin,
            "min_box_fraction": config.min_box_fraction,
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return cropped_manifest


def ensure_dpadd_cropped_manifest(
    *,
    paths: PathConfig,
    force: bool = False,
    model_path: Path | None = None,
    config: FaceCropConfig | None = None,
) -> pd.DataFrame:
    return build_dpadd_cropped_manifest(
        paths=paths,
        force=force,
        model_path=model_path,
        config=config,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate YuNet-cropped DPADD assets and manifest.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root that contains data/raw/DPADD.",
    )
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--yunet-model-path", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--margin", type=float, default=0.35)
    parser.add_argument("--score-threshold", type=float, default=0.6)
    parser.add_argument("--min-box-fraction", type=float, default=0.04)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = build_dpadd_paths(
        project_root=args.project_root,
        dataset_root=args.dataset_root,
        manifest_dir=args.manifest_dir,
        processed_dir=args.processed_dir,
    )
    config = FaceCropConfig(
        margin=args.margin,
        score_threshold=args.score_threshold,
        min_box_fraction=args.min_box_fraction,
    )
    manifest = build_dpadd_cropped_manifest(
        paths=paths,
        force=args.force,
        model_path=args.yunet_model_path,
        config=config,
    )
    report_path = dpadd_face_crop_report_path(paths)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    print(f"dpadd cropped: wrote {len(manifest)} rows to {dpadd_cropped_manifest_path(paths)}")
    print(f"dpadd face crop report: {report_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

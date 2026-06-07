from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from src.config import AugmentationConfig
from src.datasets.dpadd_loader import build_dpadd_all_loader
from src.models import create_model, model_input_mode
from src.training.common import _collect_inference_outputs, describe_device, get_device
from src.utils.dpadd_face_crop import FaceCropConfig
from src.utils.dpadd_manifest_tools import build_dpadd_paths
from src.utils.metrics import compute_classification_metrics
from src.utils.threshold_calibration import load_calibration_payload, metrics_at_threshold


def build_dpadd_evaluation_arg_parser(model_type: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Evaluate {model_type} on DPADD.")
    default_project_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=default_project_root)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--qdepth-reject-threshold",
        type=float,
        default=None,
        help="If set, force samples with qdepth below this value to spoof during evaluation.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--regenerate-manifest", action="store_true")
    parser.add_argument("--use-cropped", action="store_true")
    parser.add_argument("--regenerate-crops", action="store_true")
    parser.add_argument("--yunet-model-path", type=Path, default=None)
    parser.add_argument("--crop-margin", type=float, default=0.35)
    parser.add_argument("--crop-score-threshold", type=float, default=0.6)
    parser.add_argument("--crop-min-box-fraction", type=float, default=0.04)
    return parser


def _load_checkpoint(checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    return torch.load(checkpoint_path, map_location=device, weights_only=False)


def _build_model_from_checkpoint(model_type: str, checkpoint: dict[str, Any], device: torch.device):
    config = checkpoint.get("config", {})
    training_config = config.get("training", {})
    model = create_model(
        model_type,
        pretrained=False,
        dropout=float(training_config.get("dropout", 0.30)),
        hidden_dim=int(training_config.get("hidden_dim", 256)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def _format_dpadd_manifest_summary(manifest: pd.DataFrame) -> str:
    labels = manifest["label"].value_counts().sort_index().rename(index={0: "live", 1: "spoof"}).to_dict()
    attacks = manifest["attack_type"].value_counts().sort_index().to_dict()
    folders = manifest["folder"].value_counts().sort_index().to_dict()
    return (
        f"dpadd: samples={len(manifest)} subjects={manifest['subject_id'].nunique()} "
        f"labels={labels} attack_types={attacks} folders={folders}"
    )


def _build_prediction_frame(
    manifest: pd.DataFrame,
    outputs: dict[str, Any],
    *,
    threshold: float | None,
    qdepth_reject_threshold: float | None,
) -> pd.DataFrame:
    frame = manifest.reset_index(drop=True).copy()
    frame["score"] = outputs["y_score"]
    frame["raw_pred"] = outputs["y_pred"]
    frame["raw_pred_name"] = frame["raw_pred"].map({0: "live", 1: "spoof"})
    if threshold is not None:
        frame["calibrated_pred"] = (outputs["y_score"] >= float(threshold)).astype("int64")
        frame["calibrated_pred_name"] = frame["calibrated_pred"].map({0: "live", 1: "spoof"})
    if outputs.get("qdepth") is not None:
        frame["qdepth"] = outputs["qdepth"].reshape(-1)
    if qdepth_reject_threshold is not None and "qdepth" in frame:
        low_quality = frame["qdepth"].to_numpy() < float(qdepth_reject_threshold)
        frame["qdepth_reject_raw_pred"] = frame["raw_pred"].to_numpy(copy=True)
        frame.loc[low_quality, "qdepth_reject_raw_pred"] = 1
        frame["qdepth_reject_raw_pred_name"] = frame["qdepth_reject_raw_pred"].map({0: "live", 1: "spoof"})
        if "calibrated_pred" in frame:
            frame["qdepth_reject_calibrated_pred"] = frame["calibrated_pred"].to_numpy(copy=True)
            frame.loc[low_quality, "qdepth_reject_calibrated_pred"] = 1
            frame["qdepth_reject_calibrated_pred_name"] = frame["qdepth_reject_calibrated_pred"].map(
                {0: "live", 1: "spoof"}
            )
    return frame


@torch.no_grad()
def evaluate_dpadd_model(
    *,
    model_type: str,
    checkpoint_path: Path,
    project_root: Path,
    dataset_root: Path | None,
    manifest_dir: Path | None,
    processed_dir: Path | None,
    batch_size: int,
    num_workers: int,
    image_size: int,
    threshold: float | None,
    qdepth_reject_threshold: float | None,
    max_samples: int | None,
    regenerate_manifest: bool,
    use_cropped: bool,
    regenerate_crops: bool,
    yunet_model_path: Path | None,
    face_crop_config: FaceCropConfig | None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    device = get_device()
    checkpoint = _load_checkpoint(checkpoint_path, device=device)
    model = _build_model_from_checkpoint(model_type, checkpoint, device=device)
    paths = build_dpadd_paths(
        project_root=project_root,
        dataset_root=dataset_root,
        manifest_dir=manifest_dir,
        processed_dir=processed_dir,
    )
    augmentation_config = AugmentationConfig(image_size=image_size)
    loaders = build_dpadd_all_loader(
        paths=paths,
        augmentation_config=augmentation_config,
        mode=model_input_mode(model_type),
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        regenerate_manifest=regenerate_manifest,
        use_cropped=use_cropped,
        regenerate_crops=regenerate_crops,
        yunet_model_path=None if yunet_model_path is None else str(yunet_model_path),
        face_crop_config=face_crop_config,
        max_samples=max_samples,
    )
    manifest = loaders.manifests["all"]
    print(loaders.split_note)
    print(_format_dpadd_manifest_summary(manifest))
    print(describe_device(device))

    criterion = torch.nn.CrossEntropyLoss()
    outputs = _collect_inference_outputs(
        model=model,
        loader=loaders.all,
        device=device,
        criterion=criterion,
        model_type=model_type,
        desc="evaluate dpadd",
    )
    raw_metrics = outputs["metrics"]
    calibration_source = "missing"
    selected_threshold = threshold
    calibration_payload = None

    if selected_threshold is not None:
        calibration_source = "manual_override"
        calibration_payload = {"method": "manual", "threshold": float(selected_threshold)}
    else:
        calibration_payload = load_calibration_payload(checkpoint_path, checkpoint=checkpoint)
        if calibration_payload is not None:
            selected_threshold = float(calibration_payload["threshold"])
            calibration_source = "checkpoint_or_sidecar"

    calibrated_metrics = None
    if selected_threshold is not None:
        calibrated_metrics = metrics_at_threshold(
            y_true=outputs["y_true"],
            y_score=outputs["y_score"],
            threshold=float(selected_threshold),
        )
        calibrated_metrics["loss"] = raw_metrics["loss"]
        if "qdepth_mean" in raw_metrics:
            calibrated_metrics["qdepth_mean"] = raw_metrics["qdepth_mean"]
        if "qdepth_lt_0_3_ratio" in raw_metrics:
            calibrated_metrics["qdepth_lt_0_3_ratio"] = raw_metrics["qdepth_lt_0_3_ratio"]

    qdepth_reject_metrics = None
    qdepth = outputs.get("qdepth")
    if qdepth_reject_threshold is not None and qdepth is not None:
        low_quality = qdepth.reshape(-1) < float(qdepth_reject_threshold)
        raw_reject_pred = outputs["y_pred"].copy()
        raw_reject_pred[low_quality] = 1
        qdepth_reject_metrics = {
            "threshold": float(qdepth_reject_threshold),
            "reject_rate": float(low_quality.mean()),
            "raw": compute_classification_metrics(
                y_true=outputs["y_true"],
                y_pred=raw_reject_pred,
                y_score=outputs["y_score"],
            ),
        }
        if selected_threshold is not None:
            calibrated_reject_pred = (outputs["y_score"] >= float(selected_threshold)).astype("int64")
            calibrated_reject_pred[low_quality] = 1
            qdepth_reject_metrics["calibrated"] = compute_classification_metrics(
                y_true=outputs["y_true"],
                y_pred=calibrated_reject_pred,
                y_score=outputs["y_score"],
            )

    prediction_frame = _build_prediction_frame(
        manifest,
        outputs,
        threshold=selected_threshold,
        qdepth_reject_threshold=qdepth_reject_threshold,
    )
    results = {
        "checkpoint": str(checkpoint_path),
        "model_type": model_type,
        "dataset": "DPADD",
        "use_cropped": use_cropped,
        "num_samples": int(len(manifest)),
        "threshold": selected_threshold,
        "qdepth_reject_threshold": qdepth_reject_threshold,
        "calibration_source": calibration_source,
        "calibration": calibration_payload,
        "raw": raw_metrics,
        "calibrated": calibrated_metrics,
        "qdepth_reject": qdepth_reject_metrics,
    }
    return results, prediction_frame


def run_dpadd_evaluation_entrypoint(model_type: str) -> None:
    parser = build_dpadd_evaluation_arg_parser(model_type)
    args = parser.parse_args()
    results, prediction_frame = evaluate_dpadd_model(
        model_type=model_type,
        checkpoint_path=args.checkpoint,
        project_root=args.project_root,
        dataset_root=args.dataset_root,
        manifest_dir=args.manifest_dir,
        processed_dir=args.processed_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        threshold=args.threshold,
        qdepth_reject_threshold=args.qdepth_reject_threshold,
        max_samples=args.max_samples,
        regenerate_manifest=args.regenerate_manifest,
        use_cropped=args.use_cropped,
        regenerate_crops=args.regenerate_crops,
        yunet_model_path=args.yunet_model_path,
        face_crop_config=FaceCropConfig(
            margin=args.crop_margin,
            score_threshold=args.crop_score_threshold,
            min_box_fraction=args.crop_min_box_fraction,
        ),
    )
    rendered = json.dumps(results, indent=2)
    print(rendered)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        prediction_frame.to_csv(args.output_csv, index=False)

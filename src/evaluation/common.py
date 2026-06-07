from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from tqdm.auto import tqdm

from src.config import AugmentationConfig, LoaderConfig, PathConfig
from src.datasets.casia_surf_loader import build_casia_loaders
from src.models import create_model, model_input_mode
from src.training.common import (
    _collect_inference_outputs,
    _extract_logits,
    _format_active_split_summary,
    _move_batch,
    describe_device,
    get_device,
)
from src.utils.metrics import compute_classification_metrics
from src.utils.split_utils import format_split_report, load_split_report
from src.utils.threshold_calibration import (
    find_optimal_threshold,
    load_calibration_payload,
    metrics_at_threshold,
    save_calibration_payload,
)


def build_evaluation_arg_parser(model_type: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Evaluate {model_type} on CASIA-SURF.")
    default_project_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=default_project_root)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument(
        "--validation-source",
        choices=("test_split", "training_split", "official"),
        default="test_split",
        help=(
            "Default final mode evaluates on the same 20%%/80%% split of CASIA Testing "
            "used by training. Use 'official' for the original p1 dev/test protocol."
        ),
    )
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-level-split", action="store_true")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--qdepth-reject-threshold",
        type=float,
        default=None,
        help="If set, force samples with qdepth below this value to spoof during evaluation.",
    )
    parser.add_argument(
        "--calibration-method",
        choices=("eer", "min_hter", "youden"),
        default="min_hter",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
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


def _save_calibration_to_checkpoint(checkpoint_path: Path, payload: dict[str, Any]) -> Path:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint["calibration"] = payload
    torch.save(checkpoint, checkpoint_path)
    return save_calibration_payload(checkpoint_path, payload)


@torch.no_grad()
def evaluate_model(
    *,
    model_type: str,
    checkpoint_path: Path,
    split: str,
    paths: PathConfig,
    batch_size: int,
    num_workers: int,
    image_size: int,
    validation_source: str,
    validation_fraction: float,
    split_seed: int,
    split_by_subject: bool,
    threshold: float | None,
    qdepth_reject_threshold: float | None,
    calibration_method: str,
    max_samples: int | None,
) -> dict[str, Any]:
    device = get_device()
    checkpoint = _load_checkpoint(checkpoint_path, device=device)
    model = _build_model_from_checkpoint(model_type, checkpoint, device=device)

    loader_config = LoaderConfig(
        batch_size=batch_size,
        num_workers=num_workers,
        validation_source=validation_source,
        validation_fraction=validation_fraction,
        split_seed=split_seed,
        split_by_subject=split_by_subject,
        max_val_samples=max_samples if split == "val" else None,
        max_test_samples=max_samples if split == "test" else None,
    )
    augmentation_config = AugmentationConfig(image_size=image_size)
    loaders = build_casia_loaders(
        paths=paths,
        loader_config=loader_config,
        augmentation_config=augmentation_config,
        mode=model_input_mode(model_type),
        pin_memory_override=loader_config.pin_memory and device.type == "cuda",
    )
    split_report = load_split_report(paths.split_report_path())
    print("Official CASIA p1 manifest report:")
    print(format_split_report(split_report))
    print(loaders.split_note)
    print(_format_active_split_summary(loaders.manifests))
    print(describe_device(device))

    criterion = torch.nn.CrossEntropyLoss()
    loader = loaders.val if split == "val" else loaders.test
    outputs = _collect_inference_outputs(
        model=model,
        loader=loader,
        device=device,
        criterion=criterion,
        model_type=model_type,
        desc=f"evaluate {split}",
    )
    raw_metrics = outputs["metrics"]
    calibration_payload = None
    calibration_source = "missing"
    selected_threshold = threshold

    if selected_threshold is not None:
        calibration_source = "manual_override"
        calibration_payload = {
            "method": "manual",
            "threshold": float(selected_threshold),
        }
    else:
        calibration_payload = load_calibration_payload(checkpoint_path, checkpoint=checkpoint)
        if calibration_payload is not None:
            selected_threshold = float(calibration_payload["threshold"])
            calibration_source = "checkpoint_or_sidecar"
        elif split == "val":
            calibration_payload = find_optimal_threshold(
                y_true=outputs["y_true"],
                y_score=outputs["y_score"],
                method=calibration_method,
            )
            calibration_payload = {
                **calibration_payload,
                "split": "val",
                "validation_source": validation_source,
                "validation_fraction": validation_fraction,
                "split_seed": split_seed,
                "split_by_subject": split_by_subject,
                "checkpoint": str(checkpoint_path),
                "model_type": model_type,
                "num_samples": int(outputs["y_true"].shape[0]),
                "raw_metrics": raw_metrics,
            }
            selected_threshold = float(calibration_payload["threshold"])
            if max_samples is None:
                calibration_path = _save_calibration_to_checkpoint(checkpoint_path, calibration_payload)
                calibration_payload = {**calibration_payload, "calibration_path": str(calibration_path)}
                calibration_source = "computed_from_validation_and_saved"
            else:
                calibration_source = "computed_from_validation_subset_not_saved"

    calibrated_metrics = None
    qdepth_reject_metrics = None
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

    qdepth = outputs.get("qdepth")
    if qdepth_reject_threshold is not None and qdepth is not None:
        low_quality = qdepth < float(qdepth_reject_threshold)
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

    return {
        "checkpoint": str(checkpoint_path),
        "model_type": model_type,
        "split": split,
        "threshold": selected_threshold,
        "qdepth_reject_threshold": qdepth_reject_threshold,
        "calibration_source": calibration_source,
        "calibration": calibration_payload,
        "raw": raw_metrics,
        "calibrated": calibrated_metrics,
        "qdepth_reject": qdepth_reject_metrics,
    }


def run_evaluation_entrypoint(model_type: str) -> None:
    parser = build_evaluation_arg_parser(model_type)
    args = parser.parse_args()
    paths = PathConfig(
        project_root=args.project_root,
        dataset_root=args.dataset_root,
        manifest_dir=args.manifest_dir,
        processed_dir=args.processed_dir,
    )
    results = evaluate_model(
        model_type=model_type,
        checkpoint_path=args.checkpoint,
        split=args.split,
        paths=paths,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        validation_source=args.validation_source,
        validation_fraction=args.validation_fraction,
        split_seed=args.seed,
        split_by_subject=not args.sample_level_split,
        threshold=args.threshold,
        qdepth_reject_threshold=args.qdepth_reject_threshold,
        calibration_method=args.calibration_method,
        max_samples=args.max_samples,
    )
    rendered = json.dumps(results, indent=2)
    print(rendered)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")

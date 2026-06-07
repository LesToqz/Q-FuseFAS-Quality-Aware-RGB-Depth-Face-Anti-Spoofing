from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.config import AugmentationConfig
from src.datasets.dpadd_dataset import DPADDDataset
from src.datasets.multimodal_transforms import build_transforms
from src.models import create_model, model_input_mode
from src.training.common import (
    _collect_inference_outputs,
    _compute_class_weights,
    _run_epoch,
    _selection_metric_value,
    _higher_is_better,
    _is_better_metric,
    _model_encoders,
    _set_encoder_trainable_fraction,
    _set_module_trainable,
    configure_torch_runtime,
    describe_device,
    resolve_device,
    seed_everything,
)
from src.utils.dpadd_face_crop import FaceCropConfig, ensure_dpadd_cropped_manifest
from src.utils.dpadd_manifest_tools import build_dpadd_paths, ensure_dpadd_manifest
from src.utils.threshold_calibration import find_optimal_threshold, save_calibration_payload


def build_dpadd_training_arg_parser(model_type: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Fine-tune {model_type} on DPADD with LOSO.")
    default_project_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--project-root", type=Path, default=default_project_root)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--checkpoints-dir", type=Path, default=None)
    parser.add_argument("--logs-dir", type=Path, default=None)
    parser.add_argument("--experiment-name", type=str, default=f"dpadd_finetuned_{model_type}")
    parser.add_argument("--source-checkpoint", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument(
        "--best-metric",
        choices=("val_loss", "val_auc", "val_cal_hter", "val_cal_acc"),
        default="val_auc",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--use-cropped", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--regenerate-manifest", action="store_true")
    parser.add_argument("--regenerate-crops", action="store_true")
    parser.add_argument("--yunet-model-path", type=Path, default=None)
    parser.add_argument("--crop-margin", type=float, default=0.35)
    parser.add_argument("--crop-score-threshold", type=float, default=0.6)
    parser.add_argument("--crop-min-box-fraction", type=float, default=0.04)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    return parser


def _default_source_checkpoint(project_root: Path, model_type: str) -> Path:
    defaults = {
        "rgb_depth_qfuse": project_root / "checkpoints" / "qfuse_phase3" / "best.pt",
        "rgb_only": project_root / "checkpoints" / "rgb_only_casia_surf" / "best.pt",
    }
    try:
        return defaults[model_type]
    except KeyError as error:
        raise ValueError(f"No default DPADD source checkpoint for model_type={model_type!r}") from error


def _load_source_checkpoint(checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    return torch.load(checkpoint_path, map_location=device, weights_only=False)


def _build_model_from_source(model_type: str, checkpoint: dict[str, Any], device: torch.device) -> nn.Module:
    training_config = checkpoint.get("config", {}).get("training", {})
    model = create_model(
        model_type,
        pretrained=False,
        dropout=float(training_config.get("dropout", 0.50)),
        hidden_dim=int(training_config.get("hidden_dim", 256)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model


def _build_loader(
    dataset: DPADDDataset,
    *,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    shuffle: bool,
) -> torch.utils.data.DataLoader:
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def _apply_dpadd_capability(
    model: nn.Module,
    optimizer: AdamW,
    *,
    epoch: int,
    total_epochs: int,
    learning_rate: float,
) -> str:
    _set_module_trainable(model, True)
    if epoch <= min(3, total_epochs):
        stage_name = "head_only"
        encoder_fraction = 0.0
        lr_scale = 1.0
    elif epoch <= max(4, int(round(total_epochs * 0.7))):
        stage_name = "last_25_percent"
        encoder_fraction = 0.25
        lr_scale = 1.0
    else:
        stage_name = "last_50_percent"
        encoder_fraction = 0.50
        lr_scale = 1.0

    for encoder in _model_encoders(model):
        _set_encoder_trainable_fraction(encoder, encoder_fraction)
    if hasattr(model, "head") and isinstance(model.head, nn.Module):
        _set_module_trainable(model.head, True)

    scaled_lr = learning_rate * lr_scale
    for param_group in optimizer.param_groups:
        param_group["lr"] = scaled_lr
    return f"capability={stage_name} encoder_trainable={encoder_fraction:.0%} lr={scaled_lr:.2e}"


def _save_fold_checkpoint(
    *,
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: AdamW,
    scheduler: CosineAnnealingLR,
    epoch: int,
    metrics: dict[str, Any],
    model_type: str,
    heldout_subject: str,
    source_checkpoint: Path,
    config: dict[str, Any],
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "model_type": model_type,
            "heldout_subject": heldout_subject,
            "source_checkpoint": str(source_checkpoint),
            "config": config,
        },
        checkpoint_path,
    )


def _fold_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    metrics_to_aggregate = [
        "raw_accuracy",
        "raw_auc",
        "raw_hter",
        "cal_accuracy",
        "cal_auc",
        "cal_hter",
    ]
    summary: dict[str, Any] = {
        "num_folds": len(results),
        "folds": results,
    }
    for key in metrics_to_aggregate:
        values = np.asarray([float(item[key]) for item in results], dtype=np.float64)
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_std"] = float(values.std(ddof=0))
    return summary


def _calibrate_fold_checkpoint(
    *,
    checkpoint_path: Path,
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: nn.Module,
    model_type: str,
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    outputs = _collect_inference_outputs(
        model=model,
        loader=loader,
        device=device,
        criterion=criterion,
        model_type=model_type,
        desc="calibrate fold",
    )
    calibration = find_optimal_threshold(
        y_true=outputs["y_true"],
        y_score=outputs["y_score"],
        method="min_hter",
    )
    payload = {
        **calibration,
        "split": "heldout_subject",
        "num_samples": int(outputs["y_true"].shape[0]),
        "raw_metrics": outputs["metrics"],
    }
    calibration_path = save_calibration_payload(checkpoint_path, payload)
    return {**payload, "calibration_path": str(calibration_path)}


def train_dpadd_loso(model_type: str, args: argparse.Namespace) -> dict[str, Any]:
    project_root = args.project_root.resolve()
    paths = build_dpadd_paths(
        project_root=project_root,
        dataset_root=args.dataset_root,
        manifest_dir=args.manifest_dir,
        processed_dir=args.processed_dir,
    )
    if args.checkpoints_dir is None:
        checkpoints_dir = project_root / "checkpoints"
    else:
        checkpoints_dir = args.checkpoints_dir.resolve()
    if args.logs_dir is None:
        logs_dir = project_root / "logs"
    else:
        logs_dir = args.logs_dir.resolve()
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    device = resolve_device(args.device)
    configure_torch_runtime(device)

    face_crop_config = FaceCropConfig(
        margin=args.crop_margin,
        score_threshold=args.crop_score_threshold,
        min_box_fraction=args.crop_min_box_fraction,
    )
    if args.use_cropped:
        manifest = ensure_dpadd_cropped_manifest(
            paths=paths,
            force=args.regenerate_crops,
            model_path=args.yunet_model_path,
            config=face_crop_config,
        )
    else:
        manifest = ensure_dpadd_manifest(paths, force=args.regenerate_manifest)

    subjects = sorted(manifest["subject_id"].drop_duplicates().tolist())
    if len(subjects) < 2:
        raise ValueError("DPADD LOSO needs at least two subjects.")

    source_checkpoint_path = (
        args.source_checkpoint.resolve()
        if args.source_checkpoint is not None
        else _default_source_checkpoint(project_root, model_type)
    )
    source_checkpoint = _load_source_checkpoint(source_checkpoint_path, device=device)
    print(describe_device(device))
    print(
        f"DPADD LOSO fine-tuning ({'cropped' if args.use_cropped else 'raw'}): "
        f"samples={len(manifest)} subjects={len(subjects)} labels={manifest['label_name'].value_counts().to_dict()}"
    )
    print(f"Source checkpoint: {source_checkpoint_path}")

    experiment_dir = checkpoints_dir / args.experiment_name
    log_dir = logs_dir / args.experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    batch_pin_memory = device.type == "cuda"
    augmentation_config = AugmentationConfig(image_size=args.image_size)

    for fold_index, heldout_subject in enumerate(subjects, start=1):
        fold_name = f"fold_{fold_index}_{heldout_subject}"
        train_manifest = manifest.loc[manifest["subject_id"] != heldout_subject].reset_index(drop=True)
        val_manifest = manifest.loc[manifest["subject_id"] == heldout_subject].reset_index(drop=True)
        if train_manifest.empty or val_manifest.empty:
            raise ValueError(f"LOSO split for subject {heldout_subject!r} produced an empty partition.")

        train_dataset = DPADDDataset(
            manifest=train_manifest,
            paths=paths,
            transform=build_transforms(augmentation_config, train=True),
            mode=model_input_mode(model_type),
            max_samples=args.max_train_samples,
        )
        val_dataset = DPADDDataset(
            manifest=val_manifest,
            paths=paths,
            transform=build_transforms(augmentation_config, train=False),
            mode=model_input_mode(model_type),
            max_samples=args.max_val_samples,
        )
        train_loader = _build_loader(
            train_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=batch_pin_memory,
            shuffle=True,
        )
        val_loader = _build_loader(
            val_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=batch_pin_memory,
            shuffle=False,
        )

        model = _build_model_from_source(model_type, source_checkpoint, device=device)
        class_weights = _compute_class_weights(train_dataset.manifest).to(device)
        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=args.label_smoothing,
        )
        optimizer = AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, args.epochs),
            eta_min=args.learning_rate * 0.10,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

        fold_checkpoint_dir = experiment_dir / fold_name
        fold_log_dir = log_dir / fold_name
        fold_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        fold_log_dir.mkdir(parents=True, exist_ok=True)
        best_checkpoint = fold_checkpoint_dir / "best.pt"
        last_checkpoint = fold_checkpoint_dir / "last.pt"

        history: list[dict[str, Any]] = []
        best_metric_value = float("-inf") if _higher_is_better(args.best_metric) else float("inf")
        best_epoch = 0
        stale_epochs = 0

        print(
            f"\n[{fold_name}] train_samples={len(train_dataset)} val_samples={len(val_dataset)} "
            f"train_subjects={sorted(train_manifest['subject_id'].unique().tolist())}"
        )
        for epoch in range(1, args.epochs + 1):
            capability_note = _apply_dpadd_capability(
                model,
                optimizer,
                epoch=epoch,
                total_epochs=args.epochs,
                learning_rate=float(scheduler.get_last_lr()[0]),
            )
            train_metrics = _run_epoch(
                model=model,
                loader=train_loader,
                device=device,
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                model_type=model_type,
                use_amp=args.amp,
                max_grad_norm=args.max_grad_norm,
                desc=f"{fold_name} train {epoch}/{args.epochs}",
            )
            val_metrics = _run_epoch(
                model=model,
                loader=val_loader,
                device=device,
                criterion=criterion,
                optimizer=None,
                scaler=None,
                model_type=model_type,
                use_amp=False,
                max_grad_norm=args.max_grad_norm,
                desc=f"{fold_name} val {epoch}/{args.epochs}",
                calibrate_threshold=True,
            )
            selection_value = _selection_metric_value(val_metrics, args.best_metric)
            history_row = {
                "epoch": epoch,
                "heldout_subject": heldout_subject,
                "best_metric": args.best_metric,
                "selection_value": selection_value,
                **{f"train_{key}": value for key, value in train_metrics.items()},
                **{f"val_{key}": value for key, value in val_metrics.items()},
            }
            history.append(history_row)
            pd.DataFrame(history).to_csv(fold_log_dir / "history.csv", index=False)

            _save_fold_checkpoint(
                checkpoint_path=last_checkpoint,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics={"train": train_metrics, "val": val_metrics},
                model_type=model_type,
                heldout_subject=heldout_subject,
                source_checkpoint=source_checkpoint_path,
                config={
                    "model_type": model_type,
                    "heldout_subject": heldout_subject,
                    "epochs": args.epochs,
                    "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay,
                    "label_smoothing": args.label_smoothing,
                    "best_metric": args.best_metric,
                    "use_cropped": args.use_cropped,
                },
            )
            print(
                f"{fold_name} epoch={epoch} {capability_note} "
                f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
                f"val_auc={val_metrics['auc']:.4f} "
                f"val_cal_acc={val_metrics.get('calibrated_accuracy', float('nan')):.4f} "
                f"val_cal_hter={val_metrics.get('calibrated_hter', float('nan')):.4f}"
            )

            if _is_better_metric(selection_value, best_metric_value, args.best_metric):
                best_metric_value = selection_value
                best_epoch = epoch
                stale_epochs = 0
                _save_fold_checkpoint(
                    checkpoint_path=best_checkpoint,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    metrics={"train": train_metrics, "val": val_metrics},
                    model_type=model_type,
                    heldout_subject=heldout_subject,
                    source_checkpoint=source_checkpoint_path,
                    config={
                        "model_type": model_type,
                        "heldout_subject": heldout_subject,
                        "epochs": args.epochs,
                        "learning_rate": args.learning_rate,
                        "weight_decay": args.weight_decay,
                        "label_smoothing": args.label_smoothing,
                        "best_metric": args.best_metric,
                        "use_cropped": args.use_cropped,
                    },
                )
            else:
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    print(f"{fold_name} early stopping at epoch {epoch} after {args.patience} stale epochs.")
                    break

            scheduler.step()

        calibration_payload = _calibrate_fold_checkpoint(
            checkpoint_path=best_checkpoint,
            model=model,
            loader=val_loader,
            device=device,
            criterion=criterion,
            model_type=model_type,
        )
        summary_rows.append(
            {
                "fold": fold_name,
                "heldout_subject": heldout_subject,
                "best_epoch": best_epoch,
                "best_metric": args.best_metric,
                "best_metric_value": float(best_metric_value),
                "train_samples": int(len(train_dataset)),
                "val_samples": int(len(val_dataset)),
                "raw_accuracy": float(calibration_payload["raw_metrics"]["accuracy"]),
                "raw_auc": float(calibration_payload["raw_metrics"]["auc"]),
                "raw_hter": float(calibration_payload["raw_metrics"]["hter"]),
                "cal_accuracy": float(calibration_payload["metrics"]["accuracy"]),
                "cal_auc": float(calibration_payload["metrics"]["auc"]),
                "cal_hter": float(calibration_payload["metrics"]["hter"]),
                "threshold": float(calibration_payload["threshold"]),
                "checkpoint": str(best_checkpoint),
                "calibration_path": str(calibration_payload["calibration_path"]),
            }
        )

    summary = _fold_summary(summary_rows)
    pd.DataFrame(summary_rows).to_csv(log_dir / "fold_summary.csv", index=False)
    (log_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def run_dpadd_training_entrypoint(model_type: str) -> None:
    parser = build_dpadd_training_arg_parser(model_type)
    args = parser.parse_args()
    summary = train_dpadd_loso(model_type, args)
    print(json.dumps(summary, indent=2))

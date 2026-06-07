from __future__ import annotations

import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from src.config import AugmentationConfig, ExperimentConfig, LoaderConfig, PathConfig, TrainingConfig
from src.datasets.casia_surf_loader import CASIALoaders, build_casia_loaders
from src.models import create_model, model_input_mode
from src.utils.metrics import compute_classification_metrics
from src.utils.split_utils import format_split_report, load_split_report
from src.utils.threshold_calibration import find_optimal_threshold, save_calibration_payload


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return resolve_device("auto")


def resolve_device(requested_device: str = "auto") -> torch.device:
    requested_device = requested_device.lower()
    if requested_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available. "
                f"torch={torch.__version__}, torch.version.cuda={torch.version.cuda}"
            )
        return torch.device("cuda")
    if requested_device == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device selection: {requested_device}")


def configure_torch_runtime(device: torch.device) -> None:
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True


def describe_device(device: torch.device) -> str:
    if device.type != "cuda":
        return f"Using device: {device.type}"
    gpu_index = device.index if device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(gpu_index)
    total_gb = props.total_memory / (1024 ** 3)
    return (
        f"Using device: cuda:{gpu_index} "
        f"({torch.cuda.get_device_name(gpu_index)}, {total_gb:.1f} GB, CUDA {torch.version.cuda})"
    )


def build_training_arg_parser(model_type: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Train {model_type} on CASIA-SURF.")
    default_project_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--project-root", type=Path, default=default_project_root)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--checkpoints-dir", type=Path, default=None)
    parser.add_argument("--logs-dir", type=Path, default=None)
    parser.add_argument("--exports-dir", type=Path, default=None)
    parser.add_argument("--experiment-name", type=str, default=f"{model_type}_casia_surf")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.50)
    parser.add_argument("--label-smoothing", type=float, default=0.10)
    parser.add_argument(
        "--best-metric",
        choices=("val_loss", "val_auc", "val_cal_hter", "val_cal_acc"),
        default="val_auc",
        help="Metric used to save best.pt and drive early stopping.",
    )
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--weighted-sampler", action="store_true")
    parser.add_argument("--disable-class-weights", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--regenerate-manifests", action="store_true")
    parser.add_argument(
        "--validation-source",
        choices=("test_split", "training_split", "official"),
        default="test_split",
        help=(
            "Default final mode: train on 100%% CASIA Training, validate on 20%% "
            "of CASIA Testing, and reserve the remaining 80%% for test. "
            "Use 'training_split' for the earlier Training-only split or 'official' for p1 dev."
        ),
    )
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--sample-level-split", action="store_true")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--progressive-unfreeze", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--horizontal-flip-prob", type=float, default=0.50)
    parser.add_argument("--resized-crop-prob", type=float, default=0.75)
    parser.add_argument("--resized-crop-scale-min", type=float, default=0.75)
    parser.add_argument("--resized-crop-scale-max", type=float, default=1.0)
    parser.add_argument("--resized-crop-ratio-min", type=float, default=0.85)
    parser.add_argument("--resized-crop-ratio-max", type=float, default=1.15)
    parser.add_argument("--random-erasing-prob", type=float, default=0.25)
    parser.add_argument("--random-erasing-scale-min", type=float, default=0.02)
    parser.add_argument("--random-erasing-scale-max", type=float, default=0.12)
    parser.add_argument("--random-erasing-ratio-min", type=float, default=0.30)
    parser.add_argument("--random-erasing-ratio-max", type=float, default=3.30)
    parser.add_argument("--rgb-weaken-prob", type=float, default=0.10)
    parser.add_argument("--depth-dropout-prob", type=float, default=0.10)
    parser.add_argument("--depth-weaken-prob", type=float, default=0.15)
    return parser


def build_experiment_config(args: argparse.Namespace, model_type: str) -> ExperimentConfig:
    paths = PathConfig(
        project_root=args.project_root,
        dataset_root=args.dataset_root,
        manifest_dir=args.manifest_dir,
        processed_dir=args.processed_dir,
        checkpoints_dir=args.checkpoints_dir,
        logs_dir=args.logs_dir,
        exports_dir=args.exports_dir,
    )
    augmentations = AugmentationConfig(
        image_size=args.image_size,
        horizontal_flip_prob=args.horizontal_flip_prob,
        resized_crop_prob=args.resized_crop_prob,
        resized_crop_scale=(args.resized_crop_scale_min, args.resized_crop_scale_max),
        resized_crop_ratio=(args.resized_crop_ratio_min, args.resized_crop_ratio_max),
        random_erasing_prob=args.random_erasing_prob,
        random_erasing_scale=(args.random_erasing_scale_min, args.random_erasing_scale_max),
        random_erasing_ratio=(args.random_erasing_ratio_min, args.random_erasing_ratio_max),
        rgb_weaken_prob=args.rgb_weaken_prob,
        depth_dropout_prob=args.depth_dropout_prob,
        depth_weaken_prob=args.depth_weaken_prob,
    )
    loader = LoaderConfig(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        weighted_sampler=args.weighted_sampler,
        regenerate_manifests=args.regenerate_manifests,
        validation_source=args.validation_source,
        validation_fraction=args.validation_fraction,
        split_by_subject=not args.sample_level_split,
        split_seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
    )
    training = TrainingConfig(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
        best_metric=args.best_metric,
        hidden_dim=args.hidden_dim,
        seed=args.seed,
        patience=args.patience,
        max_grad_norm=args.max_grad_norm,
        pretrained=args.pretrained,
        use_class_weights=not args.disable_class_weights,
        use_amp=args.amp,
        device=args.device,
        progressive_unfreeze=args.progressive_unfreeze,
    )
    return ExperimentConfig(
        model_type=model_type,
        experiment_name=args.experiment_name,
        paths=paths,
        augmentations=augmentations,
        loader=loader,
        training=training,
    )


def _autocast_context(device: torch.device, use_amp: bool):
    if use_amp and device.type == "cuda":
        return torch.autocast(device_type=device.type, dtype=torch.float16)
    return nullcontext()


def _move_batch(
    batch: dict[str, Any],
    device: torch.device,
    model_type: str,
) -> tuple[dict[str, Any], Tensor]:
    model_inputs: dict[str, Any] = {
        "rgb": batch["rgb"].to(device, non_blocking=True),
    }
    if model_input_mode(model_type) == "rgbd":
        model_inputs["depth"] = batch["depth"].to(device, non_blocking=True)
    labels = batch["label"].to(device, non_blocking=True)
    return model_inputs, labels


def _extract_logits(outputs: dict[str, Tensor] | Tensor) -> Tensor:
    if isinstance(outputs, dict):
        return outputs["logits"]
    return outputs


def _compute_class_weights(manifest: pd.DataFrame) -> Tensor:
    counts = manifest["label"].value_counts().sort_index()
    total = float(counts.sum())
    weights = [total / (2.0 * float(counts.get(label, 1))) for label in (0, 1)]
    return torch.tensor(weights, dtype=torch.float32)


def _add_calibrated_metric_fields(
    metrics: dict[str, Any],
    y_true: np.ndarray,
    y_score: np.ndarray,
    method: str = "min_hter",
) -> dict[str, Any] | None:
    try:
        calibration = find_optimal_threshold(y_true=y_true, y_score=y_score, method=method)
    except ValueError:
        return None

    calibrated_metrics = calibration["metrics"]
    metrics["calibrated_threshold"] = calibration["threshold"]
    for key in ("accuracy", "far", "frr", "hter", "apcer", "npcer", "acer", "precision", "recall", "f1_score"):
        metrics[f"calibrated_{key}"] = calibrated_metrics[key]
    return calibration


def _selection_metric_value(val_metrics: dict[str, Any], best_metric: str) -> float:
    metric_key = {
        "val_loss": "loss",
        "val_auc": "auc",
        "val_cal_hter": "calibrated_hter",
        "val_cal_acc": "calibrated_accuracy",
    }[best_metric]
    value = val_metrics.get(metric_key)
    if value is None:
        raise KeyError(f"Validation metrics do not contain required selection key {metric_key!r}.")
    return float(value)


def _higher_is_better(best_metric: str) -> bool:
    return best_metric in {"val_auc", "val_cal_acc"}


def _is_better_metric(candidate: float, current_best: float, best_metric: str) -> bool:
    if not np.isfinite(candidate):
        return False
    if _higher_is_better(best_metric):
        return candidate > current_best
    return candidate < current_best


def _format_active_split_summary(manifests: dict[str, pd.DataFrame]) -> str:
    lines = ["Active loader split used for this run:"]
    for split_name, manifest in manifests.items():
        labels = (
            manifest["label"]
            .value_counts()
            .sort_index()
            .rename(index={0: "live", 1: "spoof"})
            .to_dict()
        )
        partitions = manifest["partition"].value_counts().sort_index().to_dict()
        fake_attacks = (
            manifest.loc[manifest["label"] == 1, "attack_type"]
            .value_counts()
            .sort_index()
            .to_dict()
        )
        lines.append(
            f"{split_name}: samples={len(manifest)} subjects={manifest['subject_id'].nunique()} "
            f"partitions={partitions} labels={labels} fake_attacks={fake_attacks}"
        )
    return "\n".join(lines)


def _set_module_trainable(module: nn.Module, trainable: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = trainable


def _model_encoders(model: nn.Module) -> list[nn.Module]:
    encoders: list[nn.Module] = []
    for attr_name in ("rgb_encoder", "depth_encoder"):
        encoder = getattr(model, attr_name, None)
        if isinstance(encoder, nn.Module):
            encoders.append(encoder)
    return encoders


def _set_encoder_trainable_fraction(encoder: nn.Module, fraction: float) -> list[nn.Module]:
    _set_module_trainable(encoder, False)
    features = getattr(encoder, "features", None)
    if not isinstance(features, nn.Sequential):
        if fraction > 0.0:
            _set_module_trainable(encoder, True)
            return []
        return [encoder]

    blocks = list(features.children())
    trainable_count = int(round(len(blocks) * fraction))
    trainable_count = min(max(trainable_count, 0), len(blocks))
    frozen_blocks = blocks[: len(blocks) - trainable_count]
    trainable_blocks = blocks[len(blocks) - trainable_count :]

    for block in trainable_blocks:
        _set_module_trainable(block, True)
    return frozen_blocks if trainable_count > 0 else [encoder]


def apply_progressive_capability(
    model: nn.Module,
    optimizer: AdamW,
    epoch: int,
    total_epochs: int,
    base_learning_rate: float,
    enabled: bool,
) -> str:
    _set_module_trainable(model, True)
    frozen_modules: list[nn.Module] = []

    if not enabled:
        stage_name = "full"
        encoder_fraction = 1.0
        lr_scale = 1.0
    elif epoch <= min(total_epochs, max(5, int(round(total_epochs * 0.25)))):
        stage_name = "head_only"
        encoder_fraction = 0.0
        lr_scale = 0.05
    elif epoch <= max(2, int(round(total_epochs * 0.40))):
        stage_name = "last_25_percent"
        encoder_fraction = 0.25
        lr_scale = 0.10
    elif epoch <= max(3, int(round(total_epochs * 0.70))):
        stage_name = "last_50_percent"
        encoder_fraction = 0.50
        lr_scale = 0.30
    else:
        stage_name = "full"
        encoder_fraction = 1.0
        lr_scale = 1.0

    for encoder in _model_encoders(model):
        frozen_modules.extend(_set_encoder_trainable_fraction(encoder, encoder_fraction))

    if hasattr(model, "head") and isinstance(model.head, nn.Module):
        _set_module_trainable(model.head, True)

    scaled_lr = base_learning_rate * lr_scale
    for param_group in optimizer.param_groups:
        param_group["lr"] = scaled_lr
    model._frozen_modules = frozen_modules  # type: ignore[attr-defined]
    return (
        f"capability={stage_name} encoder_trainable={encoder_fraction:.0%} "
        f"lr={scaled_lr:.2e} cosine_base_lr={base_learning_rate:.2e}"
    )


def _keep_frozen_modules_in_eval(model: nn.Module) -> None:
    for module in getattr(model, "_frozen_modules", []):
        module.eval()


def _run_epoch(
    *,
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: AdamW | None,
    scaler: torch.amp.GradScaler | None,
    model_type: str,
    use_amp: bool,
    max_grad_norm: float,
    desc: str,
    calibrate_threshold: bool = False,
) -> dict[str, Any]:
    is_training = optimizer is not None
    model.train(is_training)
    if is_training:
        _keep_frozen_modules_in_eval(model)

    total_loss = 0.0
    total_samples = 0
    all_labels: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    qdepth_values: list[np.ndarray] = []

    iterator = tqdm(loader, desc=desc, leave=False)
    for batch in iterator:
        model_inputs, labels = _move_batch(batch, device, model_type)
        batch_size = int(labels.size(0))
        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            with _autocast_context(device, use_amp):
                outputs = model(**model_inputs)
                logits = _extract_logits(outputs)
                loss = criterion(logits, labels)

            if is_training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()

        probabilities = torch.softmax(logits.detach(), dim=1)[:, 1]
        predictions = torch.argmax(logits.detach(), dim=1)
        all_labels.append(labels.detach().cpu().numpy())
        all_preds.append(predictions.cpu().numpy())
        all_scores.append(probabilities.cpu().numpy())
        total_loss += float(loss.detach().cpu()) * batch_size
        total_samples += batch_size

        if isinstance(outputs, dict) and "qdepth" in outputs:
            qdepth_values.append(outputs["qdepth"].detach().cpu().numpy())

    y_true = np.concatenate(all_labels) if all_labels else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
    y_score = np.concatenate(all_scores) if all_scores else np.array([], dtype=np.float32)
    metrics = compute_classification_metrics(y_true=y_true, y_pred=y_pred, y_score=y_score)
    metrics["loss"] = total_loss / max(total_samples, 1)
    if calibrate_threshold:
        _add_calibrated_metric_fields(metrics, y_true=y_true, y_score=y_score)
    if qdepth_values:
        qdepth = np.concatenate(qdepth_values).reshape(-1)
        metrics["qdepth_mean"] = float(qdepth.mean())
        metrics["qdepth_lt_0_3_ratio"] = float((qdepth < 0.3).mean())
    return metrics


def _save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: AdamW,
    scheduler: CosineAnnealingLR,
    epoch: int,
    best_metric: str,
    best_metric_value: float,
    config: ExperimentConfig,
    metrics: dict[str, Any],
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
            "best_metric_value": best_metric_value,
            "model_type": config.model_type,
            "config": config.as_serializable_dict(),
            "metrics": metrics,
        },
        checkpoint_path,
    )


def _write_history(path: Path, history: list[dict[str, Any]]) -> None:
    pd.DataFrame(history).to_csv(path, index=False)


@torch.no_grad()
def _collect_inference_outputs(
    *,
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: nn.Module,
    model_type: str,
    desc: str,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_labels: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    qdepth_values: list[np.ndarray] = []

    for batch in tqdm(loader, desc=desc, leave=False):
        model_inputs, labels = _move_batch(batch, device, model_type)
        outputs = model(**model_inputs)
        logits = _extract_logits(outputs)
        loss = criterion(logits, labels)
        probabilities = torch.softmax(logits, dim=1)[:, 1]
        predictions = torch.argmax(logits, dim=1)
        batch_size = int(labels.size(0))

        total_loss += float(loss.detach().cpu()) * batch_size
        total_samples += batch_size
        all_labels.append(labels.detach().cpu().numpy())
        all_preds.append(predictions.detach().cpu().numpy())
        all_scores.append(probabilities.detach().cpu().numpy())
        if isinstance(outputs, dict) and "qdepth" in outputs:
            qdepth_values.append(outputs["qdepth"].detach().cpu().numpy())

    y_true = np.concatenate(all_labels) if all_labels else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
    y_score = np.concatenate(all_scores) if all_scores else np.array([], dtype=np.float32)
    metrics = compute_classification_metrics(y_true=y_true, y_pred=y_pred, y_score=y_score)
    metrics["loss"] = total_loss / max(total_samples, 1)
    qdepth = np.concatenate(qdepth_values).reshape(-1) if qdepth_values else None
    if qdepth_values:
        metrics["qdepth_mean"] = float(qdepth.mean())
        metrics["qdepth_lt_0_3_ratio"] = float((qdepth < 0.3).mean())
    return {
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_score": y_score,
        "qdepth": qdepth,
    }


def _save_checkpoint_calibration(
    *,
    checkpoint_path: Path,
    calibration: dict[str, Any],
) -> Path:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint["calibration"] = calibration
    torch.save(checkpoint, checkpoint_path)
    return save_calibration_payload(checkpoint_path, calibration)


def _calibrate_best_checkpoint(
    *,
    best_checkpoint: Path,
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: nn.Module,
    config: ExperimentConfig,
) -> dict[str, Any]:
    checkpoint = torch.load(best_checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    outputs = _collect_inference_outputs(
        model=model,
        loader=loader,
        device=device,
        criterion=criterion,
        model_type=config.model_type,
        desc="calibrate val",
    )
    calibration = find_optimal_threshold(
        y_true=outputs["y_true"],
        y_score=outputs["y_score"],
        method="min_hter",
    )
    payload = {
        **calibration,
        "split": "val",
        "validation_source": config.loader.validation_source,
        "validation_fraction": config.loader.validation_fraction,
        "split_seed": config.loader.split_seed,
        "split_by_subject": config.loader.split_by_subject,
        "checkpoint": str(best_checkpoint),
        "model_type": config.model_type,
        "num_samples": int(outputs["y_true"].shape[0]),
        "raw_metrics": outputs["metrics"],
    }
    calibration_path = _save_checkpoint_calibration(
        checkpoint_path=best_checkpoint,
        calibration=payload,
    )
    print(
        "calibration "
        f"method={payload['method']} threshold={payload['threshold']:.6f} "
        f"raw_acc={payload['raw_metrics']['accuracy']:.4f} "
        f"cal_acc={payload['metrics']['accuracy']:.4f} "
        f"cal_hter={payload['metrics']['hter']:.4f} "
        f"path={calibration_path}"
    )
    return {**payload, "calibration_path": str(calibration_path)}


def train_model(config: ExperimentConfig) -> dict[str, Any]:
    config.paths.ensure_dirs()
    seed_everything(config.training.seed)
    device = resolve_device(config.training.device)
    configure_torch_runtime(device)

    loaders: CASIALoaders = build_casia_loaders(
        paths=config.paths,
        loader_config=config.loader,
        augmentation_config=config.augmentations,
        mode=model_input_mode(config.model_type),
        regenerate_manifests=config.loader.regenerate_manifests,
        pin_memory_override=config.loader.pin_memory and device.type == "cuda",
    )
    split_report = load_split_report(config.paths.split_report_path())
    print("Official CASIA p1 manifest report:")
    print(format_split_report(split_report))
    print(loaders.split_note)
    print(_format_active_split_summary(loaders.manifests))
    print(describe_device(device))

    run_checkpoint_dir = config.paths.checkpoints_dir / config.experiment_name
    run_log_dir = config.paths.logs_dir / config.experiment_name
    run_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_log_dir.mkdir(parents=True, exist_ok=True)

    (run_checkpoint_dir / "config.json").write_text(
        json.dumps(config.as_serializable_dict(), indent=2),
        encoding="utf-8",
    )

    model = create_model(
        config.model_type,
        pretrained=config.training.pretrained,
        dropout=config.training.dropout,
        hidden_dim=config.training.hidden_dim,
    ).to(device)

    class_weights = None
    if config.training.use_class_weights:
        class_weights = _compute_class_weights(loaders.manifests["train"]).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=config.training.label_smoothing,
    )
    optimizer = AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, config.training.epochs),
        eta_min=config.training.learning_rate * 0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config.training.use_amp and device.type == "cuda")
    writer = SummaryWriter(log_dir=str(run_log_dir))

    history: list[dict[str, Any]] = []
    best_metric = config.training.best_metric
    best_metric_value = float("-inf") if _higher_is_better(best_metric) else float("inf")
    best_checkpoint = run_checkpoint_dir / "best.pt"
    last_checkpoint = run_checkpoint_dir / "last.pt"
    epochs_without_improvement = 0
    calibration_result: dict[str, Any] | None = None
    direction = "maximize" if _higher_is_better(best_metric) else "minimize"
    print(f"Best checkpoint selection: metric={best_metric} direction={direction}")

    try:
        for epoch in range(1, config.training.epochs + 1):
            scheduled_base_lrs = [float(lr) for lr in scheduler.get_last_lr()]
            scheduled_base_lr = scheduled_base_lrs[0]
            capability_note = apply_progressive_capability(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                total_epochs=config.training.epochs,
                base_learning_rate=scheduled_base_lr,
                enabled=config.training.progressive_unfreeze,
            )
            actual_lr = float(optimizer.param_groups[0]["lr"])
            train_metrics = _run_epoch(
                model=model,
                loader=loaders.train,
                device=device,
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                model_type=config.model_type,
                use_amp=config.training.use_amp,
                max_grad_norm=config.training.max_grad_norm,
                desc=f"train {epoch}/{config.training.epochs}",
            )
            val_metrics = _run_epoch(
                model=model,
                loader=loaders.val,
                device=device,
                criterion=criterion,
                optimizer=None,
                scaler=None,
                model_type=config.model_type,
                use_amp=False,
                max_grad_norm=config.training.max_grad_norm,
                desc=f"val {epoch}/{config.training.epochs}",
                calibrate_threshold=True,
            )
            selection_value = _selection_metric_value(val_metrics, best_metric)

            row = {
                "epoch": epoch,
                "learning_rate": actual_lr,
                "cosine_base_learning_rate": scheduled_base_lr,
                "best_metric": best_metric,
                "selection_value": selection_value,
                **{f"train_{key}": value for key, value in train_metrics.items()},
                **{f"val_{key}": value for key, value in val_metrics.items()},
            }
            history.append(row)
            _write_history(run_log_dir / "history.csv", history)

            for key, value in train_metrics.items():
                if isinstance(value, (int, float)):
                    writer.add_scalar(f"train/{key}", value, epoch)
            for key, value in val_metrics.items():
                if isinstance(value, (int, float)):
                    writer.add_scalar(f"val/{key}", value, epoch)
            writer.add_scalar("train/learning_rate", actual_lr, epoch)
            writer.add_scalar("train/cosine_base_learning_rate", scheduled_base_lr, epoch)

            _save_checkpoint(
                checkpoint_path=last_checkpoint,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_metric=best_metric,
                best_metric_value=best_metric_value,
                config=config,
                metrics={"train": train_metrics, "val": val_metrics},
            )

            calibrated_note = ""
            if "calibrated_accuracy" in val_metrics:
                calibrated_note = (
                    f" val_cal_threshold={val_metrics['calibrated_threshold']:.4f}"
                    f" val_cal_acc={val_metrics['calibrated_accuracy']:.4f}"
                    f" val_cal_hter={val_metrics['calibrated_hter']:.4f}"
                )
            print(
                f"epoch={epoch} "
                f"{capability_note} "
                f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f}"
                f"{calibrated_note} {best_metric}={selection_value:.4f}"
            )

            if _is_better_metric(selection_value, best_metric_value, best_metric):
                best_metric_value = selection_value
                epochs_without_improvement = 0
                _save_checkpoint(
                    checkpoint_path=best_checkpoint,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    best_metric=best_metric,
                    best_metric_value=best_metric_value,
                    config=config,
                    metrics={"train": train_metrics, "val": val_metrics},
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= config.training.patience:
                    print(f"Early stopping at epoch {epoch} after {config.training.patience} stale epochs.")
                    break

            for param_group, base_lr in zip(optimizer.param_groups, scheduled_base_lrs, strict=False):
                param_group["lr"] = base_lr
            scheduler.step()

        calibration_result = _calibrate_best_checkpoint(
            best_checkpoint=best_checkpoint,
            model=model,
            loader=loaders.val,
            device=device,
            criterion=criterion,
            config=config,
        )
    finally:
        writer.close()

    return {
        "best_checkpoint": str(best_checkpoint),
        "last_checkpoint": str(last_checkpoint),
        "log_dir": str(run_log_dir),
        "calibration": calibration_result,
    }


def run_training_entrypoint(model_type: str) -> None:
    parser = build_training_arg_parser(model_type)
    args = parser.parse_args()
    config = build_experiment_config(args, model_type=model_type)
    results = train_model(config)
    print(json.dumps(results, indent=2))

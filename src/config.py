from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@dataclass(slots=True)
class PathConfig:
    project_root: Path = field(default_factory=default_project_root)
    dataset_root: Path | None = None
    manifest_dir: Path | None = None
    processed_dir: Path | None = None
    checkpoints_dir: Path | None = None
    logs_dir: Path | None = None
    exports_dir: Path | None = None

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).resolve()
        self.dataset_root = (
            Path(self.dataset_root).resolve()
            if self.dataset_root
            else self.project_root / "data" / "raw" / "CASIA_SURF"
        )
        self.manifest_dir = (
            Path(self.manifest_dir).resolve()
            if self.manifest_dir
            else self.project_root / "data" / "manifests"
        )
        self.processed_dir = (
            Path(self.processed_dir).resolve()
            if self.processed_dir
            else self.project_root / "data" / "processed" / "casia_surf"
        )
        self.checkpoints_dir = (
            Path(self.checkpoints_dir).resolve()
            if self.checkpoints_dir
            else self.project_root / "checkpoints"
        )
        self.logs_dir = (
            Path(self.logs_dir).resolve()
            if self.logs_dir
            else self.project_root / "logs"
        )
        self.exports_dir = (
            Path(self.exports_dir).resolve()
            if self.exports_dir
            else self.project_root / "exports"
        )

    def ensure_dirs(self) -> None:
        for path in (
            self.manifest_dir,
            self.processed_dir,
            self.checkpoints_dir,
            self.logs_dir,
            self.exports_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def manifest_path(self, split: str) -> Path:
        manifest_name = {
            "train": "casia_train.csv",
            "val": "casia_val.csv",
            "dev": "casia_val.csv",
            "test": "casia_test.csv",
        }[split]
        return self.manifest_dir / manifest_name

    def split_report_path(self) -> Path:
        return self.processed_dir / "split_report.json"

    def as_serializable_dict(self) -> dict[str, str]:
        return {
            "project_root": str(self.project_root),
            "dataset_root": str(self.dataset_root),
            "manifest_dir": str(self.manifest_dir),
            "processed_dir": str(self.processed_dir),
            "checkpoints_dir": str(self.checkpoints_dir),
            "logs_dir": str(self.logs_dir),
            "exports_dir": str(self.exports_dir),
        }


@dataclass(slots=True)
class AugmentationConfig:
    image_size: int = 160
    horizontal_flip_prob: float = 0.50
    resized_crop_prob: float = 0.75
    resized_crop_scale: tuple[float, float] = (0.75, 1.0)
    resized_crop_ratio: tuple[float, float] = (0.85, 1.15)
    random_erasing_prob: float = 0.25
    random_erasing_scale: tuple[float, float] = (0.02, 0.12)
    random_erasing_ratio: tuple[float, float] = (0.30, 3.30)
    rgb_brightness_prob: float = 0.45
    rgb_contrast_prob: float = 0.45
    rgb_blur_prob: float = 0.20
    rgb_compression_prob: float = 0.30
    rgb_noise_prob: float = 0.25
    rgb_weaken_prob: float = 0.10
    depth_noise_prob: float = 0.35
    depth_invalid_mask_prob: float = 0.25
    depth_zero_patch_prob: float = 0.20
    depth_range_perturb_prob: float = 0.20
    depth_dropout_prob: float = 0.10
    depth_weaken_prob: float = 0.15
    invalid_threshold: float = 0.0
    depth_lower_percentile: float = 2.0
    depth_upper_percentile: float = 98.0


@dataclass(slots=True)
class LoaderConfig:
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    weighted_sampler: bool = False
    regenerate_manifests: bool = False
    validation_source: str = "test_split"
    validation_fraction: float = 0.20
    split_by_subject: bool = True
    split_seed: int = 42
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    max_test_samples: int | None = None


@dataclass(slots=True)
class TrainingConfig:
    epochs: int = 40
    learning_rate: float = 1e-4
    weight_decay: float = 1e-3
    dropout: float = 0.50
    label_smoothing: float = 0.10
    best_metric: str = "val_auc"
    hidden_dim: int = 256
    seed: int = 42
    patience: int = 15
    max_grad_norm: float = 1.0
    pretrained: bool = True
    use_class_weights: bool = True
    use_amp: bool = True
    device: str = "auto"
    progressive_unfreeze: bool = True


@dataclass(slots=True)
class ExperimentConfig:
    model_type: str
    experiment_name: str
    paths: PathConfig = field(default_factory=PathConfig)
    augmentations: AugmentationConfig = field(default_factory=AugmentationConfig)
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def as_serializable_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["paths"] = self.paths.as_serializable_dict()
        return payload

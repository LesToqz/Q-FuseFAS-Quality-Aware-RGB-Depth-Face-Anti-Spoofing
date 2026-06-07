from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from torch.utils.data import DataLoader

from src.config import AugmentationConfig, PathConfig
from src.datasets.dpadd_dataset import DPADDDataset
from src.datasets.multimodal_transforms import build_transforms
from src.utils.dpadd_manifest_tools import ensure_dpadd_manifest
from src.utils.dpadd_face_crop import FaceCropConfig, ensure_dpadd_cropped_manifest


@dataclass(slots=True)
class DPADDLoaders:
    all: DataLoader
    manifests: dict[str, pd.DataFrame]
    split_note: str


def _build_loader(
    dataset: DPADDDataset,
    *,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def build_dpadd_all_loader(
    *,
    paths: PathConfig,
    augmentation_config: AugmentationConfig,
    mode: str,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    regenerate_manifest: bool = False,
    use_cropped: bool = False,
    regenerate_crops: bool = False,
    yunet_model_path: str | None = None,
    face_crop_config: FaceCropConfig | None = None,
    max_samples: int | None = None,
) -> DPADDLoaders:
    if use_cropped:
        manifest = ensure_dpadd_cropped_manifest(
            paths=paths,
            force=regenerate_crops,
            model_path=None if yunet_model_path is None else paths.project_root / yunet_model_path,
            config=face_crop_config,
        )
    else:
        manifest = ensure_dpadd_manifest(paths, force=regenerate_manifest)
    dataset = DPADDDataset(
        manifest=manifest,
        paths=paths,
        transform=build_transforms(augmentation_config, train=False),
        mode=mode,
        max_samples=max_samples,
    )
    all_manifest = dataset.manifest
    loader = _build_loader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    split_note = (
        f"Using all DPADD samples for zero-shot evaluation ({'cropped' if use_cropped else 'raw'}): "
        f"samples={len(all_manifest)} subjects={all_manifest['subject_id'].nunique()}."
    )
    return DPADDLoaders(
        all=loader,
        manifests={"all": all_manifest},
        split_note=split_note,
    )

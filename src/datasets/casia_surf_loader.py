from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.config import AugmentationConfig, LoaderConfig, PathConfig
from src.datasets.casia_surf_dataset import CASIASURFDataset
from src.datasets.multimodal_transforms import build_transforms
from src.utils.manifest_tools import ensure_casia_manifests


@dataclass(slots=True)
class CASIALoaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    manifests: dict[str, pd.DataFrame]
    split_note: str


def _build_weighted_sampler(manifest: pd.DataFrame) -> WeightedRandomSampler:
    class_counts = manifest["label"].value_counts().sort_index().to_dict()
    sample_weights = manifest["label"].map(lambda label: 1.0 / class_counts[int(label)]).tolist()
    weights_tensor = torch.tensor(sample_weights, dtype=torch.double)
    return WeightedRandomSampler(weights=weights_tensor, num_samples=len(weights_tensor), replacement=True)


def _build_loader(
    manifest: pd.DataFrame,
    dataset: CASIASURFDataset,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    shuffle: bool,
    weighted_sampler: bool,
) -> DataLoader:
    sampler = _build_weighted_sampler(manifest) if weighted_sampler else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def _split_manifest(
    manifest: pd.DataFrame,
    validation_fraction: float,
    split_seed: int,
    split_by_subject: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError(f"validation_fraction must be between 0 and 1, got {validation_fraction}")

    if split_by_subject:
        subjects = manifest["subject_id"].drop_duplicates().sample(frac=1.0, random_state=split_seed)
        val_subject_count = max(1, int(round(len(subjects) * validation_fraction)))
        val_subjects = set(subjects.iloc[:val_subject_count].tolist())
        keep_manifest = manifest.loc[~manifest["subject_id"].isin(val_subjects)].copy()
        heldout_manifest = manifest.loc[manifest["subject_id"].isin(val_subjects)].copy()
    else:
        shuffled = manifest.sample(frac=1.0, random_state=split_seed)
        val_count = max(1, int(round(len(shuffled) * validation_fraction)))
        heldout_manifest = shuffled.iloc[:val_count].copy()
        keep_manifest = shuffled.iloc[val_count:].copy()

    keep_manifest = keep_manifest.reset_index(drop=True)
    heldout_manifest = heldout_manifest.reset_index(drop=True)
    if keep_manifest.empty or heldout_manifest.empty:
        raise ValueError("Manifest split produced an empty partition.")
    return keep_manifest, heldout_manifest


def build_casia_loaders(
    paths: PathConfig,
    loader_config: LoaderConfig,
    augmentation_config: AugmentationConfig,
    mode: str,
    regenerate_manifests: bool = False,
    pin_memory_override: bool | None = None,
) -> CASIALoaders:
    manifests = ensure_casia_manifests(paths, force=regenerate_manifests)
    pin_memory = loader_config.pin_memory if pin_memory_override is None else pin_memory_override
    test_manifest_source = manifests["test"]
    if loader_config.validation_source == "test_split":
        train_manifest_source = manifests["train"]
        test_manifest_source, val_manifest_source = _split_manifest(
            manifests["test"],
            validation_fraction=loader_config.validation_fraction,
            split_seed=loader_config.split_seed,
            split_by_subject=loader_config.split_by_subject,
        )
        split_kind = "subject" if loader_config.split_by_subject else "sample"
        split_note = (
            "Using final CASIA split: train=100% of Training folder "
            f"({len(train_manifest_source)} rows), val={len(val_manifest_source)} and "
            f"test={len(test_manifest_source)} from Testing folder "
            f"({loader_config.validation_fraction:.0%}/{1.0 - loader_config.validation_fraction:.0%} "
            f"{split_kind} split, seed={loader_config.split_seed}). "
            "Official Val folder is not used."
        )
    elif loader_config.validation_source == "training_split":
        train_manifest_source, val_manifest_source = _split_manifest(
            manifests["train"],
            validation_fraction=loader_config.validation_fraction,
            split_seed=loader_config.split_seed,
            split_by_subject=loader_config.split_by_subject,
        )
        split_kind = "subject" if loader_config.split_by_subject else "sample"
        split_note = (
            f"Using CASIA Training folder only: train={len(train_manifest_source)} "
            f"val={len(val_manifest_source)} ({1.0 - loader_config.validation_fraction:.0%}/"
            f"{loader_config.validation_fraction:.0%} {split_kind} split, seed={loader_config.split_seed})."
        )
    elif loader_config.validation_source == "official":
        train_manifest_source = manifests["train"]
        val_manifest_source = manifests["val"]
        test_manifest_source = manifests["test"]
        split_note = "Using official CASIA-SURF p1 train/dev split."
    else:
        raise ValueError(
            "Unsupported validation_source. Use 'test_split', 'training_split', or 'official', "
            f"got {loader_config.validation_source!r}."
        )

    train_dataset = CASIASURFDataset(
        train_manifest_source,
        paths=paths,
        transform=build_transforms(augmentation_config, train=True),
        mode=mode,
        max_samples=loader_config.max_train_samples,
    )
    val_dataset = CASIASURFDataset(
        val_manifest_source,
        paths=paths,
        transform=build_transforms(augmentation_config, train=False),
        mode=mode,
        max_samples=loader_config.max_val_samples,
    )
    test_dataset = CASIASURFDataset(
        test_manifest_source,
        paths=paths,
        transform=build_transforms(augmentation_config, train=False),
        mode=mode,
        max_samples=loader_config.max_test_samples,
    )

    train_manifest = train_dataset.manifest
    val_manifest = val_dataset.manifest
    test_manifest = test_dataset.manifest

    train_loader = _build_loader(
        manifest=train_manifest,
        dataset=train_dataset,
        batch_size=loader_config.batch_size,
        num_workers=loader_config.num_workers,
        pin_memory=pin_memory,
        shuffle=True,
        weighted_sampler=loader_config.weighted_sampler,
    )
    val_loader = _build_loader(
        manifest=val_manifest,
        dataset=val_dataset,
        batch_size=loader_config.batch_size,
        num_workers=loader_config.num_workers,
        pin_memory=pin_memory,
        shuffle=False,
        weighted_sampler=False,
    )
    test_loader = _build_loader(
        manifest=test_manifest,
        dataset=test_dataset,
        batch_size=loader_config.batch_size,
        num_workers=loader_config.num_workers,
        pin_memory=pin_memory,
        shuffle=False,
        weighted_sampler=False,
    )
    return CASIALoaders(
        train=train_loader,
        val=val_loader,
        test=test_loader,
        manifests={
            "train": train_manifest,
            "val": val_manifest,
            "test": test_manifest,
        },
        split_note=split_note,
    )

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import PathConfig
from src.utils.split_utils import build_split_report, save_split_report

PROTOCOL_FILES = {
    "train": "CASIA_SURF@p1_image_train.txt",
    "val": "CASIA_SURF@p1_image_dev.txt",
    "test": "CASIA_SURF@p1_image_test.txt",
}

PARTITION_TO_SPLIT = {
    "Training": "train",
    "Val": "val",
    "Testing": "test",
}


@dataclass(slots=True)
class ManifestRecord:
    sample_id: str
    split: str
    partition: str
    part_group: str
    label: int
    label_name: str
    subject_id: str
    capture_id: str
    attack_type: str
    frame_id: str
    color_rel_path: str
    depth_rel_path: str
    color_exists: bool
    depth_exists: bool

    def as_dict(self) -> dict[str, str | int | bool]:
        return {
            "sample_id": self.sample_id,
            "split": self.split,
            "partition": self.partition,
            "part_group": self.part_group,
            "label": self.label,
            "label_name": self.label_name,
            "subject_id": self.subject_id,
            "capture_id": self.capture_id,
            "attack_type": self.attack_type,
            "frame_id": self.frame_id,
            "color_rel_path": self.color_rel_path,
            "depth_rel_path": self.depth_rel_path,
            "color_exists": self.color_exists,
            "depth_exists": self.depth_exists,
        }


def normalize_protocol_path(raw_path: str) -> Path:
    protocol_path = Path(raw_path.strip().replace("\\", "/"))
    if protocol_path.parts and protocol_path.parts[0] == "CASIA_SURF":
        protocol_path = Path(*protocol_path.parts[1:])
    return protocol_path


def derive_depth_path(color_path: Path) -> Path:
    parts = list(color_path.parts)
    try:
        color_index = parts.index("color")
    except ValueError as error:
        raise ValueError(f"Protocol path does not contain a color folder: {color_path}") from error
    parts[color_index] = "depth"
    return Path(*parts)


def sample_id_for(split: str, subject_id: str, capture_id: str, frame_id: str) -> str:
    raw = f"{split}:{subject_id}:{capture_id}:{frame_id}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return f"{split}_{subject_id}_{frame_id}_{digest}"


def parse_protocol_line(paths: PathConfig, split: str, line: str) -> ManifestRecord:
    raw_path, raw_label = line.rsplit(" ", 1)
    label = int(raw_label)
    color_dataset_rel_path = normalize_protocol_path(raw_path)
    depth_dataset_rel_path = derive_depth_path(color_dataset_rel_path)
    color_abs = paths.dataset_root / color_dataset_rel_path
    depth_abs = paths.dataset_root / depth_dataset_rel_path

    parts = color_dataset_rel_path.parts
    if len(parts) < 7:
        raise ValueError(f"Unexpected CASIA-SURF path shape: {color_dataset_rel_path}")

    partition = parts[1]
    part_group = parts[2]
    subject_id = parts[3]
    capture_id = parts[4]
    frame_id = Path(parts[-1]).stem
    label_name = "live" if label == 0 else "fake"
    attack_type = "real" if label == 0 else capture_id.replace(".rssdk", "")
    expected_split = PARTITION_TO_SPLIT[partition]
    if expected_split != split:
        raise ValueError(
            f"Protocol split mismatch: line belongs to {expected_split} but is read from {split}"
        )

    return ManifestRecord(
        sample_id=sample_id_for(split, subject_id, capture_id, frame_id),
        split=split,
        partition=partition,
        part_group=part_group,
        label=label,
        label_name=label_name,
        subject_id=subject_id,
        capture_id=capture_id,
        attack_type=attack_type,
        frame_id=frame_id,
        color_rel_path=str(color_abs.relative_to(paths.project_root)),
        depth_rel_path=str(depth_abs.relative_to(paths.project_root)),
        color_exists=color_abs.exists(),
        depth_exists=depth_abs.exists(),
    )


def build_manifest_dataframe(paths: PathConfig, split: str) -> pd.DataFrame:
    protocol_path = paths.dataset_root / "protocol" / PROTOCOL_FILES[split]
    if not protocol_path.exists():
        raise FileNotFoundError(f"Missing CASIA-SURF protocol file: {protocol_path}")

    records = [
        parse_protocol_line(paths, split, line.strip()).as_dict()
        for line in protocol_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    df = pd.DataFrame.from_records(records)
    if not df["color_exists"].all() or not df["depth_exists"].all():
        missing = df.loc[~df["color_exists"] | ~df["depth_exists"], [
            "color_rel_path",
            "depth_rel_path",
        ]]
        raise FileNotFoundError(
            "CASIA-SURF protocol references missing RGB/depth files. "
            f"First mismatches: {missing.head(5).to_dict(orient='records')}"
        )
    return df


def build_casia_manifests(paths: PathConfig, force: bool = False) -> dict[str, pd.DataFrame]:
    paths.ensure_dirs()
    manifest_paths = {
        split: paths.manifest_path(split)
        for split in ("train", "val", "test")
    }
    if (
        not force
        and all(path.exists() for path in manifest_paths.values())
        and paths.split_report_path().exists()
    ):
        return {split: pd.read_csv(path) for split, path in manifest_paths.items()}

    manifests = {
        split: build_manifest_dataframe(paths, split)
        for split in ("train", "val", "test")
    }
    for split, df in manifests.items():
        df.to_csv(manifest_paths[split], index=False)
    split_report = build_split_report(manifests)
    save_split_report(split_report, paths.split_report_path())
    return manifests


def ensure_casia_manifests(paths: PathConfig, force: bool = False) -> dict[str, pd.DataFrame]:
    return build_casia_manifests(paths, force=force)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate CASIA-SURF RGB+Depth manifests.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root that contains data/raw/CASIA_SURF.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional override for CASIA-SURF dataset root.",
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=None,
        help="Optional override for output manifest directory.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate manifests even when CSV files already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = PathConfig(
        project_root=args.project_root,
        dataset_root=args.dataset_root,
        manifest_dir=args.manifest_dir,
    )
    manifests = build_casia_manifests(paths, force=args.force)
    report_path = paths.split_report_path()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    for split, df in manifests.items():
        print(
            f"{split}: wrote {len(df)} rows to {paths.manifest_path(split)} "
            f"(labels={df['label'].value_counts().sort_index().to_dict()})"
        )
    print(f"split report: {report_path}")
    for warning in report["warnings"]:
        print(f"warning: {warning}")


if __name__ == "__main__":
    main()


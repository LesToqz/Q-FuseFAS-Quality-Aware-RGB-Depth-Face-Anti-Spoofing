from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PathConfig

DPADD_MANIFEST_NAME = "dpadd_all.csv"
DPADD_REPORT_NAME = "dpadd_report.json"
DPADD_CROPPED_MANIFEST_NAME = "dpadd_cropped_all.csv"
DPADD_FACE_CROP_REPORT_NAME = "dpadd_face_crop_report.json"
DPADD_LIVE_ATTACK_CODES = frozenset({"c"})
DPADD_ATTACK_CODE_TO_TYPE = {
    "a": "spoof_attack_a",
    "b": "spoof_attack_b",
    "c": "live",
}


def build_dpadd_paths(
    *,
    project_root: Path,
    dataset_root: Path | None = None,
    manifest_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> PathConfig:
    return PathConfig(
        project_root=project_root,
        dataset_root=dataset_root if dataset_root is not None else project_root / "data" / "raw" / "DPADD",
        manifest_dir=manifest_dir if manifest_dir is not None else project_root / "data" / "manifests",
        processed_dir=processed_dir if processed_dir is not None else project_root / "data" / "processed" / "dpadd",
    )


def dpadd_manifest_path(paths: PathConfig) -> Path:
    return paths.manifest_dir / DPADD_MANIFEST_NAME


def dpadd_report_path(paths: PathConfig) -> Path:
    return paths.processed_dir / DPADD_REPORT_NAME


def dpadd_cropped_manifest_path(paths: PathConfig) -> Path:
    return paths.manifest_dir / DPADD_CROPPED_MANIFEST_NAME


def dpadd_face_crop_report_path(paths: PathConfig) -> Path:
    return paths.processed_dir / DPADD_FACE_CROP_REPORT_NAME


@dataclass(slots=True)
class DPADDManifestRecord:
    sample_id: str
    subject_id: str
    label: int
    label_name: str
    attack_type: str
    attack_code: str
    distance: str
    background: str
    position: str
    folder: str
    color_rel_path: str
    depth_rel_path: str
    color_exists: bool
    depth_exists: bool

    def as_dict(self) -> dict[str, str | int | bool]:
        return {
            "sample_id": self.sample_id,
            "subject_id": self.subject_id,
            "label": self.label,
            "label_name": self.label_name,
            "attack_type": self.attack_type,
            "attack_code": self.attack_code,
            "distance": self.distance,
            "background": self.background,
            "position": self.position,
            "folder": self.folder,
            "color_rel_path": self.color_rel_path,
            "depth_rel_path": self.depth_rel_path,
            "color_exists": self.color_exists,
            "depth_exists": self.depth_exists,
        }


def _sample_core_from_name(path: Path) -> tuple[str, str]:
    parts = path.stem.split("_")
    if len(parts) != 6:
        raise ValueError(f"Unexpected DPADD filename shape: {path.name}")
    modality = parts[-1]
    if modality not in {"c", "d"}:
        raise ValueError(f"Unexpected DPADD modality suffix in {path.name}")
    return "_".join(parts[:-1]), modality


def _parse_sample_core(sample_core: str) -> tuple[str, str, str, str, str]:
    parts = sample_core.split("_")
    if len(parts) != 5:
        raise ValueError(f"Unexpected DPADD sample core: {sample_core}")
    subject_id, attack_code, distance, background, position = parts
    return subject_id, attack_code, distance, background, position


def _label_from_attack_code(attack_code: str) -> tuple[int, str]:
    if attack_code not in DPADD_ATTACK_CODE_TO_TYPE:
        raise ValueError(f"Unknown DPADD attack code: {attack_code}")
    label = 0 if attack_code in DPADD_LIVE_ATTACK_CODES else 1
    label_name = "live" if label == 0 else "spoof"
    return label, label_name


def _record_for_color_file(paths: PathConfig, color_path: Path) -> DPADDManifestRecord:
    folder = color_path.parent.name
    sample_core, modality = _sample_core_from_name(color_path)
    if modality != "c":
        raise ValueError(f"Expected an RGB file ending in '_c.png', got {color_path.name}")

    depth_path = color_path.with_name(f"{sample_core}_d.npy")
    subject_id, attack_code, distance, background, position = _parse_sample_core(sample_core)
    label, label_name = _label_from_attack_code(attack_code)

    return DPADDManifestRecord(
        sample_id=f"dpadd_{folder}_{sample_core}",
        subject_id=subject_id,
        label=label,
        label_name=label_name,
        attack_type=DPADD_ATTACK_CODE_TO_TYPE[attack_code],
        attack_code=attack_code,
        distance=distance,
        background=background,
        position=position,
        folder=folder,
        color_rel_path=str(color_path.relative_to(paths.project_root)),
        depth_rel_path=str(depth_path.relative_to(paths.project_root)),
        color_exists=color_path.exists(),
        depth_exists=depth_path.exists(),
    )


def build_dpadd_manifest_dataframe(paths: PathConfig) -> pd.DataFrame:
    color_files = sorted(paths.dataset_root.glob("*/*_c.png"))
    if not color_files:
        raise FileNotFoundError(f"No DPADD RGB files were found under {paths.dataset_root}")

    records = [_record_for_color_file(paths, color_path).as_dict() for color_path in color_files]
    df = pd.DataFrame.from_records(records).sort_values(
        by=["folder", "subject_id", "attack_code", "distance", "background", "position"],
    )
    df = df.reset_index(drop=True)

    if not df["color_exists"].all() or not df["depth_exists"].all():
        missing = df.loc[~df["color_exists"] | ~df["depth_exists"], ["color_rel_path", "depth_rel_path"]]
        raise FileNotFoundError(
            "DPADD references missing RGB/depth files. "
            f"First mismatches: {missing.head(5).to_dict(orient='records')}"
        )

    expected_depth_files = {path.relative_to(paths.project_root) for path in paths.dataset_root.glob("*/*_d.npy")}
    manifest_depth_files = {Path(path_str) for path_str in df["depth_rel_path"].tolist()}
    extra_depth = sorted(str(path) for path in expected_depth_files - manifest_depth_files)
    if extra_depth:
        raise ValueError(f"DPADD contains depth files without matching RGB files: {extra_depth[:5]}")

    return df


def build_dpadd_report(manifest: pd.DataFrame) -> dict[str, Any]:
    return {
        "num_samples": int(len(manifest)),
        "num_subjects": int(manifest["subject_id"].nunique()),
        "labels": manifest["label_name"].value_counts().sort_index().to_dict(),
        "attack_types": manifest["attack_type"].value_counts().sort_index().to_dict(),
        "folders": manifest["folder"].value_counts().sort_index().to_dict(),
        "distances": manifest["distance"].value_counts().sort_index().to_dict(),
        "backgrounds": manifest["background"].value_counts().sort_index().to_dict(),
        "positions": manifest["position"].value_counts().sort_index().to_dict(),
    }


def build_dpadd_manifest(paths: PathConfig, force: bool = False) -> pd.DataFrame:
    paths.ensure_dirs()
    manifest_path = dpadd_manifest_path(paths)
    report_path = dpadd_report_path(paths)

    if not force and manifest_path.exists() and report_path.exists():
        return pd.read_csv(manifest_path)

    manifest = build_dpadd_manifest_dataframe(paths)
    manifest.to_csv(manifest_path, index=False)
    report_path.write_text(json.dumps(build_dpadd_report(manifest), indent=2), encoding="utf-8")
    return manifest


def ensure_dpadd_manifest(paths: PathConfig, force: bool = False) -> pd.DataFrame:
    return build_dpadd_manifest(paths, force=force)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate DPADD RGB+Depth manifest.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root that contains data/raw/DPADD.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional override for DPADD dataset root.",
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=None,
        help="Optional override for output manifest directory.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Optional override for processed/report directory.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate the manifest even if dpadd_all.csv already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = build_dpadd_paths(
        project_root=args.project_root,
        dataset_root=args.dataset_root,
        manifest_dir=args.manifest_dir,
        processed_dir=args.processed_dir,
    )
    manifest = build_dpadd_manifest(paths, force=args.force)
    report = json.loads(dpadd_report_path(paths).read_text(encoding="utf-8"))

    print(
        f"dpadd: wrote {len(manifest)} rows to {dpadd_manifest_path(paths)} "
        f"(labels={manifest['label'].value_counts().sort_index().to_dict()})"
    )
    print(f"dpadd report: {dpadd_report_path(paths)}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

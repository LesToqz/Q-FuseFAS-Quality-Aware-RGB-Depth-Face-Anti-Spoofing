from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from src.config import PathConfig
from src.datasets.multimodal_transforms import CASIAMultimodalTransform


class CASIASURFDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        manifest: pd.DataFrame | str | Path,
        paths: PathConfig,
        transform: CASIAMultimodalTransform,
        mode: str = "rgbd",
        max_samples: int | None = None,
    ) -> None:
        if mode not in {"rgb", "rgbd"}:
            raise ValueError(f"Unsupported mode: {mode}")

        if isinstance(manifest, (str, Path)):
            manifest_df = pd.read_csv(manifest)
        else:
            manifest_df = manifest.copy()

        if max_samples is not None:
            manifest_df = self._limit_manifest(manifest_df, max_samples=max_samples)
        else:
            manifest_df = manifest_df.reset_index(drop=True)

        self.paths = paths
        self.manifest = manifest_df
        self.transform = transform
        self.mode = mode

    @staticmethod
    def _limit_manifest(manifest_df: pd.DataFrame, max_samples: int) -> pd.DataFrame:
        if max_samples >= len(manifest_df):
            return manifest_df.reset_index(drop=True)

        grouped = {
            int(label): group.sample(
                n=min(len(group), max_samples // 2),
                random_state=42,
            )
            for label, group in manifest_df.groupby("label")
        }
        limited = pd.concat(grouped.values(), axis=0)
        if len(limited) < max_samples:
            remaining = manifest_df.drop(index=limited.index)
            need = max_samples - len(limited)
            if need > 0 and not remaining.empty:
                limited = pd.concat(
                    [limited, remaining.sample(n=min(need, len(remaining)), random_state=42)],
                    axis=0,
                )
        return limited.sort_index().reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.manifest.iloc[index]
        color_path = self.paths.project_root / row["color_rel_path"]
        depth_path = self.paths.project_root / row["depth_rel_path"]

        with Image.open(color_path) as rgb_image:
            rgb_image = rgb_image.convert("RGB")
        with Image.open(depth_path) as depth_image:
            depth_image = depth_image.convert("RGB")

        rgb_tensor, depth_tensor = self.transform(rgb_image, depth_image)
        sample = {
            "label": int(row["label"]),
            "sample_id": row["sample_id"],
            "subject_id": row["subject_id"],
            "attack_type": row["attack_type"],
            "rgb": rgb_tensor,
        }
        if self.mode == "rgbd":
            sample["depth"] = depth_tensor
        return sample

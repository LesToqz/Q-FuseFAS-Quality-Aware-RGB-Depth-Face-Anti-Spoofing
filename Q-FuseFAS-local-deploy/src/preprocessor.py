from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(slots=True)
class PreprocessorConfig:
    image_size: int = 160
    bbox_margin: float = 0.2
    depth_lower_percentile: float = 2.0
    depth_upper_percentile: float = 98.0
    imagenet_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    depth_invalid_threshold: float = 0.0

    @classmethod
    def from_mapping(cls, payload: dict[str, Any] | None) -> "PreprocessorConfig":
        payload = payload or {}
        mean = payload.get("imagenet_mean", [0.485, 0.456, 0.406])
        std = payload.get("imagenet_std", [0.229, 0.224, 0.225])
        return cls(
            image_size=int(payload.get("image_size", 160)),
            bbox_margin=float(payload.get("bbox_margin", 0.2)),
            depth_lower_percentile=float(payload.get("depth_lower_percentile", 2.0)),
            depth_upper_percentile=float(payload.get("depth_upper_percentile", 98.0)),
            imagenet_mean=(float(mean[0]), float(mean[1]), float(mean[2])),
            imagenet_std=(float(std[0]), float(std[1]), float(std[2])),
            depth_invalid_threshold=float(payload.get("depth_invalid_threshold", 0.0)),
        )


@dataclass(slots=True)
class PreprocessedInputs:
    rgb_tensor: np.ndarray
    depth_tensor: np.ndarray
    crop_box: tuple[int, int, int, int]
    valid_depth_ratio: float


class Preprocessor:
    def __init__(self, config: dict[str, Any] | PreprocessorConfig) -> None:
        self.config = (
            config if isinstance(config, PreprocessorConfig) else PreprocessorConfig.from_mapping(config)
        )
        self._mean = np.asarray(self.config.imagenet_mean, dtype=np.float32).reshape(1, 1, 3)
        self._std = np.asarray(self.config.imagenet_std, dtype=np.float32).reshape(1, 1, 3)

    def _expand_box(
        self,
        face_box: tuple[int, int, int, int],
        image_width: int,
        image_height: int,
    ) -> tuple[int, int, int, int]:
        x, y, w, h = face_box
        side = max(w, h) * (1.0 + (2.0 * self.config.bbox_margin))
        center_x = x + (w * 0.5)
        center_y = y + (h * 0.5)
        left = int(np.floor(center_x - (side * 0.5)))
        top = int(np.floor(center_y - (side * 0.5)))
        right = int(np.ceil(center_x + (side * 0.5)))
        bottom = int(np.ceil(center_y + (side * 0.5)))
        left = max(left, 0)
        top = max(top, 0)
        right = min(right, image_width)
        bottom = min(bottom, image_height)
        if right <= left or bottom <= top:
            return 0, 0, image_width, image_height
        return left, top, right - left, bottom - top

    def _preprocess_rgb(self, rgb_crop_bgr: np.ndarray) -> np.ndarray:
        rgb_crop = cv2.cvtColor(rgb_crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb_crop,
            (self.config.image_size, self.config.image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        normalized = (resized.astype(np.float32) / 255.0 - self._mean) / self._std
        chw = np.transpose(normalized, (2, 0, 1))
        return np.expand_dims(chw.astype(np.float32), axis=0)

    def _preprocess_depth(self, depth_crop: np.ndarray) -> tuple[np.ndarray, float]:
        depth_float = depth_crop.astype(np.float32)
        valid_mask = depth_float > self.config.depth_invalid_threshold
        valid_ratio = float(valid_mask.mean()) if valid_mask.size else 0.0

        normalized = np.zeros_like(depth_float, dtype=np.float32)
        valid_values = depth_float[valid_mask]
        if valid_values.size > 0:
            lower = float(np.percentile(valid_values, self.config.depth_lower_percentile))
            upper = float(np.percentile(valid_values, self.config.depth_upper_percentile))
            if upper > lower:
                normalized = np.clip((depth_float - lower) / (upper - lower), 0.0, 1.0)
            else:
                normalized = valid_mask.astype(np.float32)
            normalized[~valid_mask] = 0.0

        resized = cv2.resize(
            normalized,
            (self.config.image_size, self.config.image_size),
            interpolation=cv2.INTER_NEAREST,
        )
        repeated = np.repeat(resized[:, :, None], 3, axis=2)
        chw = np.transpose(repeated, (2, 0, 1))
        return np.expand_dims(chw.astype(np.float32), axis=0), valid_ratio

    def preprocess(
        self,
        color_bgr: np.ndarray,
        depth_mm: np.ndarray,
        face_box: tuple[int, int, int, int],
    ) -> PreprocessedInputs:
        image_height, image_width = color_bgr.shape[:2]
        crop_box = self._expand_box(face_box, image_width=image_width, image_height=image_height)
        x, y, w, h = crop_box
        rgb_crop = color_bgr[y : y + h, x : x + w]
        depth_crop = depth_mm[y : y + h, x : x + w]
        if rgb_crop.size == 0 or depth_crop.size == 0:
            raise RuntimeError("Computed crop box is empty after clamping.")

        rgb_tensor = self._preprocess_rgb(rgb_crop)
        depth_tensor, valid_ratio = self._preprocess_depth(depth_crop)
        return PreprocessedInputs(
            rgb_tensor=rgb_tensor,
            depth_tensor=depth_tensor,
            crop_box=crop_box,
            valid_depth_ratio=valid_ratio,
        )


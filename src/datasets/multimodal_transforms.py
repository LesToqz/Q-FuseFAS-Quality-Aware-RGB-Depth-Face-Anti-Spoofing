from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as torch_f
from PIL import Image, ImageEnhance, ImageFilter
from torchvision.transforms import functional as tv_f

from src.config import AugmentationConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _jpeg_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def _add_rgb_noise(image: Image.Image, sigma: float) -> Image.Image:
    array = np.asarray(image, dtype=np.float32)
    noise = np.random.normal(0.0, sigma, size=array.shape)
    array = np.clip(array + noise, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def _normalize_depth_array(
    depth_array: np.ndarray,
    valid_mask: np.ndarray,
    lower_percentile: float,
    upper_percentile: float,
) -> np.ndarray:
    if not valid_mask.any():
        return np.zeros_like(depth_array, dtype=np.float32)
    valid_values = depth_array[valid_mask]
    lower = float(np.percentile(valid_values, lower_percentile))
    upper = float(np.percentile(valid_values, upper_percentile))
    if upper <= lower:
        lower = float(valid_values.min())
        upper = float(valid_values.max())
    scale = max(upper - lower, 1.0)
    normalized = np.clip((depth_array - lower) / scale, 0.0, 1.0).astype(np.float32)
    normalized[~valid_mask] = 0.0
    return normalized


def _resize_depth_tensor(depth_tensor: torch.Tensor, mask_tensor: torch.Tensor, size: int) -> torch.Tensor:
    depth_tensor = torch_f.interpolate(
        depth_tensor.unsqueeze(0),
        size=(size, size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)
    mask_tensor = torch_f.interpolate(
        mask_tensor.unsqueeze(0),
        size=(size, size),
        mode="nearest",
    ).squeeze(0)
    return depth_tensor * mask_tensor


def _sample_resized_crop(
    width: int,
    height: int,
    scale: tuple[float, float],
    ratio: tuple[float, float],
) -> tuple[int, int, int, int]:
    area = height * width
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))

    for _ in range(10):
        target_area = area * random.uniform(scale[0], scale[1])
        aspect_ratio = math.exp(random.uniform(log_ratio[0], log_ratio[1]))
        crop_width = int(round(math.sqrt(target_area * aspect_ratio)))
        crop_height = int(round(math.sqrt(target_area / aspect_ratio)))
        if 0 < crop_width <= width and 0 < crop_height <= height:
            top = random.randint(0, height - crop_height)
            left = random.randint(0, width - crop_width)
            return top, left, crop_height, crop_width

    in_ratio = width / height
    if in_ratio < ratio[0]:
        crop_width = width
        crop_height = int(round(crop_width / ratio[0]))
    elif in_ratio > ratio[1]:
        crop_height = height
        crop_width = int(round(crop_height * ratio[1]))
    else:
        crop_width = width
        crop_height = height
    top = max((height - crop_height) // 2, 0)
    left = max((width - crop_width) // 2, 0)
    return top, left, crop_height, crop_width


def _sample_random_erasing(
    width: int,
    height: int,
    scale: tuple[float, float],
    ratio: tuple[float, float],
) -> tuple[int, int, int, int] | None:
    area = height * width
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))

    for _ in range(10):
        erase_area = area * random.uniform(scale[0], scale[1])
        aspect_ratio = math.exp(random.uniform(log_ratio[0], log_ratio[1]))
        erase_width = int(round(math.sqrt(erase_area * aspect_ratio)))
        erase_height = int(round(math.sqrt(erase_area / aspect_ratio)))
        if 0 < erase_width < width and 0 < erase_height < height:
            top = random.randint(0, height - erase_height)
            left = random.randint(0, width - erase_width)
            return top, left, erase_height, erase_width
    return None


@dataclass(slots=True)
class CASIAMultimodalTransform:
    config: AugmentationConfig
    train: bool

    def __call__(self, rgb_image: Image.Image, depth_image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        rgb_image, depth_image = self._apply_synced_geometry(rgb_image, depth_image)
        rgb_tensor = self._transform_rgb(rgb_image)
        depth_tensor = self._transform_depth(depth_image)
        if self.train:
            rgb_tensor, depth_tensor = self._apply_synced_random_erasing(rgb_tensor, depth_tensor)
        return rgb_tensor, depth_tensor

    def _apply_synced_geometry(
        self,
        rgb_image: Image.Image,
        depth_image: Image.Image,
    ) -> tuple[Image.Image, Image.Image]:
        rgb_image = rgb_image.convert("RGB")
        depth_image = depth_image.convert("RGB")
        if not self.train:
            return rgb_image, depth_image

        if random.random() < self.config.horizontal_flip_prob:
            rgb_image = tv_f.hflip(rgb_image)
            depth_image = tv_f.hflip(depth_image)

        if random.random() < self.config.resized_crop_prob:
            width, height = rgb_image.size
            top, left, crop_height, crop_width = _sample_resized_crop(
                width=width,
                height=height,
                scale=self.config.resized_crop_scale,
                ratio=self.config.resized_crop_ratio,
            )
            crop_box = (left, top, left + crop_width, top + crop_height)
            target_size = (self.config.image_size, self.config.image_size)
            rgb_image = rgb_image.crop(crop_box).resize(target_size, resample=Image.BILINEAR)
            depth_image = depth_image.crop(crop_box).resize(target_size, resample=Image.NEAREST)

        return rgb_image, depth_image

    def _apply_synced_random_erasing(
        self,
        rgb_tensor: torch.Tensor,
        depth_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if random.random() >= self.config.random_erasing_prob:
            return rgb_tensor, depth_tensor

        _, height, width = rgb_tensor.shape
        erase_box = _sample_random_erasing(
            width=width,
            height=height,
            scale=self.config.random_erasing_scale,
            ratio=self.config.random_erasing_ratio,
        )
        if erase_box is None:
            return rgb_tensor, depth_tensor

        top, left, erase_height, erase_width = erase_box
        rgb_tensor[:, top : top + erase_height, left : left + erase_width] = 0.0
        depth_tensor[:, top : top + erase_height, left : left + erase_width] = 0.0
        return rgb_tensor, depth_tensor

    def _transform_rgb(self, image: Image.Image) -> torch.Tensor:
        image = image.convert("RGB")
        if self.train:
            if random.random() < self.config.rgb_brightness_prob:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))
            if random.random() < self.config.rgb_contrast_prob:
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))
            if random.random() < self.config.rgb_blur_prob:
                image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.35, 1.0)))
            if random.random() < self.config.rgb_compression_prob:
                image = _jpeg_roundtrip(image, quality=random.randint(35, 85))
            if random.random() < self.config.rgb_noise_prob:
                image = _add_rgb_noise(image, sigma=random.uniform(3.0, 9.0))
            if random.random() < self.config.rgb_weaken_prob:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.55, 0.85))
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.65, 0.9))

        image = image.resize((self.config.image_size, self.config.image_size), resample=Image.BILINEAR)
        rgb_tensor = tv_f.pil_to_tensor(image).float() / 255.0
        rgb_tensor = tv_f.normalize(rgb_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        return rgb_tensor

    def _transform_depth(self, image: Image.Image) -> torch.Tensor:
        depth_array = np.asarray(image.convert("L"), dtype=np.float32)
        valid_mask = depth_array > self.config.invalid_threshold

        if self.train and valid_mask.any():
            if random.random() < self.config.depth_noise_prob:
                sigma = random.uniform(2.0, 8.0)
                depth_array[valid_mask] = np.clip(
                    depth_array[valid_mask] + np.random.normal(0.0, sigma, size=valid_mask.sum()),
                    0.0,
                    255.0,
                )
            if random.random() < self.config.depth_invalid_mask_prob:
                drop_mask = np.random.rand(*depth_array.shape) < random.uniform(0.03, 0.12)
                depth_array[drop_mask] = 0.0
                valid_mask = depth_array > self.config.invalid_threshold
            if random.random() < self.config.depth_zero_patch_prob:
                height, width = depth_array.shape
                patch_h = max(4, int(height * random.uniform(0.10, 0.25)))
                patch_w = max(4, int(width * random.uniform(0.10, 0.25)))
                top = random.randint(0, max(height - patch_h, 0))
                left = random.randint(0, max(width - patch_w, 0))
                depth_array[top : top + patch_h, left : left + patch_w] = 0.0
                valid_mask = depth_array > self.config.invalid_threshold
            if random.random() < self.config.depth_range_perturb_prob:
                scale = random.uniform(0.85, 1.15)
                bias = random.uniform(-10.0, 10.0)
                depth_array[valid_mask] = np.clip(depth_array[valid_mask] * scale + bias, 0.0, 255.0)

        normalized = _normalize_depth_array(
            depth_array=depth_array,
            valid_mask=valid_mask,
            lower_percentile=self.config.depth_lower_percentile,
            upper_percentile=self.config.depth_upper_percentile,
        )
        depth_tensor = torch.from_numpy(normalized).unsqueeze(0)
        mask_tensor = torch.from_numpy(valid_mask.astype(np.float32)).unsqueeze(0)
        depth_tensor = _resize_depth_tensor(depth_tensor, mask_tensor, self.config.image_size)

        if self.train:
            if random.random() < self.config.depth_dropout_prob:
                depth_tensor.zero_()
            elif random.random() < self.config.depth_weaken_prob:
                depth_tensor.mul_(random.uniform(0.25, 0.65))

        depth_tensor = depth_tensor.repeat(3, 1, 1)
        return depth_tensor.clamp_(0.0, 1.0)


def build_transforms(config: AugmentationConfig, train: bool) -> CASIAMultimodalTransform:
    return CASIAMultimodalTransform(config=config, train=train)

from __future__ import annotations

import torch
from torch import Tensor


def _grayscale_depth(depth: Tensor) -> Tensor:
    if depth.ndim != 4:
        raise ValueError(f"Expected a 4D tensor, got shape {tuple(depth.shape)}")
    return depth[:, :1]


def collect_qdepth_cues(depth: Tensor, invalid_threshold: float = 0.02) -> dict[str, Tensor]:
    gray = _grayscale_depth(depth).clamp(0.0, 1.0)
    valid = (gray > invalid_threshold).float()
    denom = valid.sum(dim=(1, 2, 3)).clamp_min(1.0)

    valid_ratio = valid.mean(dim=(1, 2, 3))
    valid_values = gray * valid
    mean = valid_values.sum(dim=(1, 2, 3)) / denom
    centered = (gray - mean.view(-1, 1, 1, 1)) * valid
    variance = (centered.square().sum(dim=(1, 2, 3)) / denom).clamp_min(0.0)
    std = variance.sqrt()
    variance_score = (std / 0.20).clamp(0.0, 1.0)

    grad_x = torch.zeros_like(gray)
    grad_y = torch.zeros_like(gray)
    grad_x[:, :, :, 1:] = (gray[:, :, :, 1:] - gray[:, :, :, :-1]).abs()
    grad_y[:, :, 1:, :] = (gray[:, :, 1:, :] - gray[:, :, :-1, :]).abs()
    edge_strength = ((grad_x + grad_y) * 0.5 * valid).sum(dim=(1, 2, 3)) / denom
    edge_score = (edge_strength / 0.15).clamp(0.0, 1.0)

    out_of_range = ((gray < 0.05) | (gray > 0.95)).float() * valid
    out_of_range_ratio = out_of_range.sum(dim=(1, 2, 3)) / denom
    range_score = (1.0 - out_of_range_ratio).clamp(0.0, 1.0)

    return {
        "valid_ratio": valid_ratio,
        "zero_ratio": 1.0 - valid_ratio,
        "variance_score": variance_score,
        "edge_score": edge_score,
        "out_of_range_ratio": out_of_range_ratio,
        "range_score": range_score,
    }


def compute_qdepth(depth: Tensor, invalid_threshold: float = 0.02) -> Tensor:
    cues = collect_qdepth_cues(depth, invalid_threshold=invalid_threshold)
    qdepth = (
        0.40 * cues["valid_ratio"]
        + 0.25 * cues["variance_score"]
        + 0.20 * cues["edge_score"]
        + 0.15 * cues["range_score"]
    ).clamp(0.0, 1.0)
    return qdepth.unsqueeze(1)

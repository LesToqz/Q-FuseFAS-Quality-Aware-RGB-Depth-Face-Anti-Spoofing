from __future__ import annotations

import torch
from torch import Tensor, nn

from src.models.common import ClassificationHead, MobileNetV3Encoder


class RGBDepthBaselineModel(nn.Module):
    def __init__(
        self,
        *,
        pretrained: bool,
        dropout: float,
        hidden_dim: int,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.rgb_encoder = MobileNetV3Encoder(pretrained=pretrained)
        self.depth_encoder = MobileNetV3Encoder(pretrained=pretrained)
        self.head = ClassificationHead(
            input_dim=self.rgb_encoder.feature_dim + self.depth_encoder.feature_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            num_classes=num_classes,
        )

    def forward(self, rgb: Tensor, depth: Tensor) -> dict[str, Tensor]:
        rgb_features = self.rgb_encoder(rgb)
        depth_features = self.depth_encoder(depth)
        fused = torch.cat([rgb_features, depth_features], dim=1)
        logits = self.head(fused)
        return {
            "logits": logits,
            "rgb_features": rgb_features,
            "depth_features": depth_features,
            "fused_features": fused,
        }

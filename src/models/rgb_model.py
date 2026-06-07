from __future__ import annotations

from torch import Tensor, nn

from src.models.common import ClassificationHead, MobileNetV3Encoder


class RGBOnlyModel(nn.Module):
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
        self.head = ClassificationHead(
            input_dim=self.rgb_encoder.feature_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            num_classes=num_classes,
        )

    def forward(self, rgb: Tensor) -> dict[str, Tensor]:
        rgb_features = self.rgb_encoder(rgb)
        logits = self.head(rgb_features)
        return {
            "logits": logits,
            "rgb_features": rgb_features,
        }


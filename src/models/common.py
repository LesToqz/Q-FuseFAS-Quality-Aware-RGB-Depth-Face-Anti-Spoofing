from __future__ import annotations

import warnings

from torch import Tensor, nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class MobileNetV3Encoder(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            backbone = mobilenet_v3_small(weights=weights)
        except Exception as error:
            warnings.warn(
                f"Falling back to randomly initialized MobileNetV3-Small because pretrained "
                f"weights could not be loaded: {error}",
                stacklevel=2,
            )
            backbone = mobilenet_v3_small(weights=None)

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.feature_dim = backbone.classifier[0].in_features

    def forward(self, x: Tensor) -> Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return x.flatten(1)


class ClassificationHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float, num_classes: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


from __future__ import annotations

import torch
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def build_model(num_classes: int, pretrained: bool = True) -> torch.nn.Module:
    """EfficientNet-B0 (ImageNet) with a fresh classification head."""
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, num_classes)
    return model


def gradcam_target_layer(model: torch.nn.Module) -> torch.nn.Module:
    """Last conv block: highest-level spatial features, still 7x7 resolution."""
    return model.features[-1]  # type: ignore[index]

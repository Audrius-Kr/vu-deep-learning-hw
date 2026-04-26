"""Bendras ResNet-18 klasifikatorius (mokymas, inferencija, embedding)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import models

from config import BACKBONE_NAME, NUM_CLASSES


def load_training_checkpoint(path: Path, map_location: Any) -> dict:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def build_classifier(num_classes: int = NUM_CLASSES) -> nn.Module:
    if BACKBONE_NAME != "resnet18":
        raise ValueError(f"Unsupported backbone: {BACKBONE_NAME}")
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    m = models.resnet18(weights=weights)
    in_features = m.fc.in_features
    m.fc = nn.Linear(in_features, num_classes)
    return m


def backbone_forward_until_embedding(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """ResNet-18: avgpool išvestis (B, 512)."""
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)
    x = model.avgpool(x)
    return torch.flatten(x, 1)

# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Convolutional classifiers and frozen pretrained visual encoders."""

import torch
from torch import nn
from torchvision import models

from config import N_CLASSES, DINO_ID, DINO_REVISION

# ========================= 01. Convolutional Models ==========================
def make_cnn():
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2),
        nn.Linear(128, N_CLASSES),
    )

def make_classifier(name, pretrained=True):
    if name == "small_cnn":
        return make_cnn()
    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, N_CLASSES)
        return model
    raise ValueError(f"Unknown convolutional classifier: {name}")

# ======================== 02. Frozen Vision Encoders =========================
class DinoFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import Dinov2Model
        self.backbone = Dinov2Model.from_pretrained(
            DINO_ID, revision=DINO_REVISION, use_safetensors=True)

    def forward(self, images):
        return self.backbone(pixel_values=images).last_hidden_state[:, 0]

def make_encoder(name):
    if name == "vit_b16":
        encoder = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        width = encoder.hidden_dim
        encoder.heads = nn.Identity()
    elif name == "dinov2_small":
        encoder = DinoFeatures()
        width = encoder.backbone.config.hidden_size
    else:
        raise ValueError(f"Unknown encoder: {name}")
    encoder.requires_grad_(False)
    return encoder.eval(), width

def linear_head(width):
    return nn.Linear(width, N_CLASSES)

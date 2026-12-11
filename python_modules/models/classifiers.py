"""Reusable torchvision transfer classifiers and frozen encoder factories."""
from torch import nn
from torchvision import models


def transfer_classifier(name: str, num_classes: int, *, pretrained: bool = True,
                        freeze_backbone: bool = False, dropout: float | None = None):
    """Build an official RGB backbone with a configurable output head.

    The upstream stage geometry is fixed by the selected published model;
    changing internal layer counts would define a different architecture.
    """
    if num_classes < 1 or (dropout is not None and not 0 <= dropout < 1):
        raise ValueError("Invalid output classes or head dropout.")
    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        width, attr = model.fc.in_features, "fc"
    elif name == "densenet121":
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        width, attr = model.classifier.in_features, "classifier"
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        width, attr = model.classifier[-1].in_features, "classifier"
    else:
        raise ValueError(f"Unsupported transfer model: {name}")
    if freeze_backbone:
        model.requires_grad_(False)
    head = nn.Linear(width, num_classes)
    if name == "efficientnet_b0":
        model.classifier[-1] = head
        if dropout is not None:
            model.classifier[0] = nn.Dropout(dropout)
    else:
        setattr(model, attr, head if dropout is None else nn.Sequential(nn.Dropout(dropout), head))
    return model


class DinoFeatures(nn.Module):
    """Frozen DINOv2 pooled CLS embedding."""
    def __init__(self, model_id: str, revision: str):
        super().__init__()
        from transformers import Dinov2Model
        self.backbone = Dinov2Model.from_pretrained(model_id, revision=revision, use_safetensors=True)

    def forward(self, images):
        return self.backbone(pixel_values=images).last_hidden_state[:, 0]


def frozen_encoder(name, *, dino_id=None, dino_revision=None):
    if name == "vit_b16":
        encoder = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        width = encoder.hidden_dim
        encoder.heads = nn.Identity()
    elif name == "dinov2_small":
        if not dino_id or not dino_revision:
            raise ValueError("Provide a pinned DINOv2 identity.")
        encoder = DinoFeatures(dino_id, dino_revision)
        width = encoder.backbone.config.hidden_size
    else:
        raise ValueError(f"Unknown encoder: {name}")
    encoder.requires_grad_(False)
    return encoder.eval(), width


def linear_head(width: int, num_classes: int, *, dropout: float = 0.0):
    if min(width, num_classes) < 1 or not 0 <= dropout < 1:
        raise ValueError("Invalid head shape or dropout.")
    linear = nn.Linear(width, num_classes)
    return nn.Sequential(nn.Dropout(dropout), linear) if dropout else linear

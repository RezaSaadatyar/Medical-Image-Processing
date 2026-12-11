# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Thin PathMNIST adapters for canonical shared classifiers."""
from config import N_CLASSES, DINO_ID, DINO_REVISION
from python_modules.models.cnn import CNN
from python_modules.models.classifiers import (transfer_classifier, frozen_encoder,
                                               linear_head as shared_linear_head)


def make_cnn(**kwargs):
    return CNN(input_channels=kwargs.pop("input_channels", 3),
               num_classes=kwargs.pop("num_classes", N_CLASSES), **kwargs)


def make_classifier(name, pretrained=True, **kwargs):
    if name in ("small_cnn", "small_cnn_weighted"):
        return make_cnn(**kwargs)
    family = "resnet18" if name == "resnet18_frozen" else name
    return transfer_classifier(family, N_CLASSES, pretrained=pretrained,
        freeze_backbone=name == "resnet18_frozen", **kwargs)


def make_encoder(name):
    return frozen_encoder(name, dino_id=DINO_ID, dino_revision=DINO_REVISION)


def linear_head(width, **kwargs):
    return shared_linear_head(width, N_CLASSES, **kwargs)

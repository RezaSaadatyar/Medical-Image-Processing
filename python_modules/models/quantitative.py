# ==================== Presented by: Reza Saadatyar (2026) ====================
"""PyTorch inverse model for fixed-length quantitative MRI fingerprints."""

from torch import nn


# ======================== 01. Bounded Regression ============================
class FingerprintInverse(nn.Sequential):
    """Map an excitation sequence to two parameters scaled to [0, 1]."""

    def __init__(self, length, hidden=(64, 32), activation="relu", normalization="none", dropout=0.0):
        if length < 1 or any(width < 1 for width in hidden) or not 0 <= dropout < 1:
            raise ValueError("Invalid inverse architecture.")
        if normalization not in ("none", "batch", "layer"):
            raise ValueError("Unknown normalisation.")
        activations = dict(relu=nn.ReLU, gelu=nn.GELU, silu=nn.SiLU, tanh=nn.Tanh)
        if activation not in activations:
            raise ValueError("Unknown activation.")

        layers = []
        previous = length
        for width in hidden:
            layers.append(nn.Linear(previous, width))
            if normalization == "batch":
                layers.append(nn.BatchNorm1d(width))
            elif normalization == "layer":
                layers.append(nn.LayerNorm(width))
            layers.append(activations[activation]())
            if dropout:
                layers.append(nn.Dropout(dropout))
            previous = width
        layers.extend((nn.Linear(previous, 2), nn.Sigmoid()))
        super().__init__(*layers)

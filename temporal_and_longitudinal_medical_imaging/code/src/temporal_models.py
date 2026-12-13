# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Map the study's cine comparison to the reusable PyTorch models."""
from models.temporal import CineRegressor, FrameEncoder, VideoCNN, norm_layer
from temporal_config import FRAMES


def build_model(name, **kwargs):
    if name == "cnn_3d":
        return VideoCNN(**kwargs)
    return CineRegressor(name, **{"frames": FRAMES, **kwargs})

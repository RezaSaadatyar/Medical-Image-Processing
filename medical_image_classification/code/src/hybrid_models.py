# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Combine compatible frozen vision and handcrafted representations."""

import numpy as np
import torch
from torch.utils.data import TensorDataset
from PIL import Image
from extended_models import moment_texture
from image_preprocessing import apply_corruption
from image_models import make_classifier
from training import extract_features, restore_model
from data_loader import make_loader


# =================== 01. Align and Combine Hybrid Features ===================
def hybrid_features(source, labels, vit, device, checkpoint, corruption=None,
                    *, cnn_fit_id=None):
    """Concatenate L2-normalised ViT, compact CNN and Hu/GLCM blocks."""
    cnn = restore_model("small_cnn", make_classifier("small_cnn", False),
                        checkpoint, device, expected_fit_id=cnn_fit_id)
    backbone = cnn[:-2]  # Remove Dropout and classifier, retain Flatten.
    local = extract_features(backbone,
        make_loader(source, labels, 64, 128, corruption=corruption), device)
    vz, vy, vi = vit.tensors
    cz, cy, ci = local.tensors
    if not (torch.equal(vy, cy) and torch.equal(vi, ci)
            and torch.equal(vi, torch.arange(len(labels)))):
        raise ValueError("Hybrid embedding IDs or labels differ.")
    rows = []
    for image in source.images:
        if corruption is not None:
            image = np.asarray(apply_corruption(Image.fromarray(image), corruption))
        rows.append(moment_texture(image))
    moments = torch.from_numpy(np.stack(rows))
    blocks = [torch.nn.functional.normalize(x, dim=1) for x in (vz, cz, moments)]
    return TensorDataset(torch.cat(blocks, dim=1), vy, vi)

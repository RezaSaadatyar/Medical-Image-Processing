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
                    *, cnn_fit_id=None, cnn_state=None):
    """Concatenate L2-normalised ViT, compact CNN and Hu/GLCM blocks."""
    if cnn_state is None:
        cnn = restore_model("cnn", make_classifier("cnn", False),
                            checkpoint, device, expected_fit_id=cnn_fit_id)
    else:
        if cnn_state["fit_id"] != cnn_fit_id:
            raise ValueError("CNN identity changed during hybrid feature extraction.")
        cnn = make_classifier("cnn", False, **cnn_state["model_configuration"])
        cnn.load_state_dict(cnn_state["state_dict"], strict=True)
        cnn.to(device).eval()
    # Keep Flatten even when the optional head dropout is disabled.
    backbone = cnn[:-1]
    local = extract_features(backbone,
        make_loader(source, labels, 64, 128, corruption=corruption), device)
    vz, vy, vi = vit.tensors
    cz, cy, ci = local.tensors
    if not (torch.equal(vy, cy) and torch.equal(vi, ci)
            and torch.equal(vi, torch.arange(len(labels)))):
        raise ValueError("Hybrid embedding IDs or labels differ.")
    rows = []
    for image in source.imgs:
        if corruption is not None:
            image = np.asarray(apply_corruption(Image.fromarray(image), corruption))
        rows.append(moment_texture(image))
    moments = torch.from_numpy(np.stack(rows))
    blocks = [torch.nn.functional.normalize(x, dim=1) for x in (vz, cz, moments)]
    return TensorDataset(torch.cat(blocks, dim=1), vy, vi)

# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Train, select and restore classifiers without using Test for selection."""

import random
from uuid import uuid4
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import SEED, WEIGHT_DECAY, recipe
from evaluation import metrics, prediction_table

# ===================== 01. Reproducibility and Inference =====================
def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    zs, ys, ids = [], [], []
    for x, y, idx in loader:
        z = model(x.to(device, non_blocking=True))
        zs.append(z.float().cpu().numpy())
        ys.append(y.numpy())
        ids.append(idx.numpy())
    if not zs:
        raise ValueError("Empty evaluation loader.")
    return np.concatenate(ids), np.concatenate(ys), np.concatenate(zs)

@torch.inference_mode()
def extract_features(encoder, loader, device):
    encoder.to(device).eval()
    feats, labels, ids = [], [], []
    for x, y, idx in loader:
        feats.append(encoder(x.to(device, non_blocking=True)).float().cpu())
        labels.append(y)
        ids.append(idx)
    return TensorDataset(torch.cat(feats), torch.cat(labels), torch.cat(ids))

def feature_loader(dataset, batch, shuffle=False):
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(SEED))

# ==================== 02. Validation-Selected Checkpoints ====================
def fit_model(name, model, train_loader, val_loader, device, checkpoint,
              *, cnn_fit_id=None):
    if name in ("vit_cnn_moments", "vit_cnn") and not cnn_fit_id:
        raise ValueError("The hybrid head requires the fitted CNN identity.")
    cfg = recipe(name)
    model.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=WEIGHT_DECAY)
    weights = None
    if name == "small_cnn_weighted":
        counts = np.bincount(train_loader.dataset.labels, minlength=9)
        if (counts == 0).any():
            raise ValueError("Class weighting requires all training classes.")
        weights = torch.as_tensor(counts.sum() / (len(counts)*counts),
                                  dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    best_score, best_state, history = -1.0, None, []
    for epoch in range(1, cfg["epochs"] + 1):
        started = perf_counter()
        model.train()
        if name == "resnet18_frozen":
            model.eval()  # Preserve frozen BatchNorm statistics.
            model.fc.train()
        total_loss, seen = 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss.")
            loss.backward()
            optimiser.step()
            normaliser = float(weights[y].sum().item()) if weights is not None else len(y)
            total_loss += loss.item() * normaliser
            seen += normaliser
        ids, labels, logits = predict(model, val_loader, device)
        scores = metrics(labels, logits)
        history.append({"model": name, "epoch": epoch,
                        "elapsed_seconds": perf_counter() - started,
                        "train_loss": total_loss / seen, **scores})
        print(name, epoch, "validation macro F1:", round(scores["macro_f1"], 5))
        if scores["macro_f1"] > best_score:
            best_score = scores["macro_f1"]
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            best_epoch = epoch
    if best_state is None:
        raise RuntimeError("No valid checkpoint selected.")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".tmp")
    fit_id = uuid4().hex
    torch.save({"state_dict": best_state, "recipe": cfg,
                "best_epoch": best_epoch, "fit_id": fit_id,
                "cnn_fit_id": cnn_fit_id}, temporary)
    temporary.replace(checkpoint)
    model.load_state_dict(best_state)
    ids, y, z = predict(model, val_loader, device)
    return pd.DataFrame(history), prediction_table(name, "val", ids, y, z,
                                                   fit_id=fit_id)

def _read_checkpoint(name, checkpoint):
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing trained weights: {checkpoint}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["recipe"] != recipe(name):
        raise ValueError(f"{name}: checkpoint configuration differs from current recipe.")
    if not isinstance(saved.get("fit_id"), str) or not saved["fit_id"]:
        raise ValueError(f"{name}: checkpoint lacks fit identity; rerun its producer.")
    return saved


def checkpoint_identity(name, checkpoint):
    """Return the fitted model identity and any CNN dependency."""
    saved = _read_checkpoint(name, checkpoint)
    return saved["fit_id"], saved.get("cnn_fit_id")


def restore_model(name, model, checkpoint, device, *, expected_fit_id=None,
                  expected_cnn_fit_id=None):
    saved = _read_checkpoint(name, checkpoint)
    if expected_fit_id is not None and saved["fit_id"] != expected_fit_id:
        raise ValueError(f"{name}: checkpoint differs from Validation predictions.")
    if (expected_cnn_fit_id is not None
            and saved.get("cnn_fit_id") != expected_cnn_fit_id):
        raise ValueError(f"{name}: CNN dependency changed; rerun Notebook 04.")
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()



def save_configured_fit(name, model, val_loader, device, checkpoint, *,
                        best_epoch, configuration=None):
    """Save a fitted benchmark-compatible or explicitly exploratory CNN.

    A non-default configuration is recorded in the recipe and cannot silently
    pass the existing benchmark restore checks.
    """
    cfg = recipe(name)
    if configuration is not None:
        cfg = {**cfg, "exploratory_configuration": configuration}
    fit_id = uuid4().hex
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".tmp")
    torch.save({"state_dict": {k: v.detach().cpu().clone() for k,v in model.state_dict().items()},
                "recipe": cfg, "best_epoch": best_epoch, "fit_id": fit_id,
                "cnn_fit_id": None}, temporary)
    temporary.replace(checkpoint)
    ids, y, z = predict(model, val_loader, device)
    return prediction_table(name, "val", ids, y, z, fit_id=fit_id)

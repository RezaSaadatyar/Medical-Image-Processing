"""Prepare frozen feature inputs for independently runnable classification heads."""

from hashlib import sha256
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset, TensorDataset

from config import FEATURE_BATCH, LOW_LABEL_FRACTION, SEED
from data_loader import make_loader
from evaluation import reconcile, require_matching_fit
from hybrid_models import hybrid_features
from image_models import make_encoder
from training import read_hybrid_checkpoint, extract_features, seed_everything


def prepare_encoder_data(name, training_data, validation_data, *,
                         cache, device, output_dir, checkpoint_dir, dataset_signature=None,
                         manifest_path=None, image_size=224):
    """Reuse frozen features within a notebook session and retain their provenance."""
    if image_size != 224:
        raise ValueError("The fixed pretrained encoder protocol requires 224-pixel inputs.")
    if dataset_signature is None:
        from pathlib import Path
        dataset_signature = sha256(Path(manifest_path).read_bytes()).hexdigest()
    train_source, train_y = training_data
    val_source, val_y = validation_data
    encoder_name = "dinov2_small" if name == "dinov2_small" else "vit_b16"
    encoder_key = (encoder_name, dataset_signature)
    if encoder_key not in cache:
        seed_everything()
        print(f"Extracting {encoder_name} features for Training and Validation ...", flush=True)
        encoder, _ = make_encoder(encoder_name)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        train = extract_features(encoder, make_loader(train_source, train_y, 224, FEATURE_BATCH), device)
        val = extract_features(encoder, make_loader(val_source, val_y, 224, FEATURE_BATCH), device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = perf_counter() - started
        peak = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else np.nan
        cache[encoder_key] = (train, val, elapsed, peak)
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    train, val, elapsed, peak = cache[encoder_key]
    cnn_fit_id, hybrid_seconds = None, 0
    if name in ("vit_cnn_moments", "vit_cnn"):
        checkpoint = checkpoint_dir / "cnn.pt"
        cnn_state = read_hybrid_checkpoint(checkpoint, dataset_signature)
        cnn_fit_id = cnn_state["fit_id"]
        saved = pd.read_csv(output_dir / "02_validation_predictions.csv", dtype={"fit_id": str})
        saved = reconcile(saved[saved.model.eq("cnn")], val_y, "val")
        require_matching_fit(saved, cnn_fit_id, "cnn")
        hybrid_key = (encoder_key, cnn_fit_id)
        if hybrid_key not in cache:
            print("Extracting compact CNN and Hu/GLCM features ...", flush=True)
            started = perf_counter()
            hybrid_train = hybrid_features(train_source, train_y, train, device, checkpoint,
                                           cnn_fit_id=cnn_fit_id, cnn_state=cnn_state)
            hybrid_val = hybrid_features(val_source, val_y, val, device, checkpoint,
                                         cnn_fit_id=cnn_fit_id, cnn_state=cnn_state)
            cache[hybrid_key] = (hybrid_train, hybrid_val, perf_counter() - started)
        train, val, hybrid_seconds = cache[hybrid_key]
        if name == "vit_cnn":
            train = TensorDataset(train.tensors[0][:, :-13], *train.tensors[1:])
            val = TensorDataset(val.tensors[0][:, :-13], *val.tensors[1:])

    width = val.tensors[0].shape[1]
    subset_signature = ""
    if name == "vit_b16_lowlabels":
        ids, _ = train_test_split(np.arange(len(train_y)), train_size=LOW_LABEL_FRACTION,
                                  stratify=train_y, random_state=SEED)
        train = Subset(train, ids.tolist())
        subset_signature = ":" + sha256(np.asarray(train.indices, dtype=np.int64).tobytes()).hexdigest()
    signature = f"{dataset_signature}:{name}:{len(train)}{subset_signature}"
    resources = {
        "model": name, "labelled_head_train": len(train), "embedding_width": width,
        "shared_encoder_extraction_seconds": elapsed,
        "encoder_patches_per_second": (len(train_y) + len(val_y)) / elapsed,
        "encoder_peak_allocated_mib": peak, "additional_hybrid_seconds": hybrid_seconds,
    }
    return (train, val), width, signature, cnn_fit_id, resources

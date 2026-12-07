# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Acquire official PathMNIST and preserve split-local patch identifiers."""

from hashlib import sha256
from pathlib import Path

import medmnist
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from config import SOURCE_SIZE, N_CLASSES, SEED
from image_preprocessing import image_transform

# ======================= 01. Source Records and Labels =======================
def class_names():
    labels = medmnist.INFO["pathmnist"]["label"]
    return [labels[str(i)] for i in range(N_CLASSES)]

def exact_disjoint_indices(train_images, val_images, test_images):
    """Keep Test intact; remove cross-split pixel matches from development."""
    def keys(images):
        return [sha256(image.tobytes()).digest() for image in images]

    test_keys = set(keys(test_images))
    val_keys = keys(val_images)
    val_ids = np.asarray([i for i, key in enumerate(val_keys)
                          if key not in test_keys], dtype=np.int64)
    blocked = test_keys | {val_keys[i] for i in val_ids}
    train_ids = np.asarray([i for i, key in enumerate(keys(train_images))
                            if key not in blocked], dtype=np.int64)
    if not len(train_ids) or not len(val_ids) or not len(test_images):
        raise ValueError("An image-disjoint partition is empty.")
    return train_ids, val_ids


def select_source_rows(data, labels, indices):
    """Select original rows in order, without copying an unchanged partition."""
    ids = np.asarray(indices)
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu"
            or ids[0] < 0 or ids[-1] >= len(labels)
            or np.any(np.diff(ids) <= 0)):
        raise ValueError("Invalid source row indices.")
    if len(ids) != len(labels):
        data.images = data.images[ids]
        data.labels = data.labels[ids]
        labels = labels[ids]
    return data, labels


def load_source(split, directory, manifest=None):
    """Use the publisher split; no training-dependent operation here."""
    if split not in {"train", "val", "test"}:
        raise ValueError("Unknown PathMNIST split.")
    Path(directory).mkdir(parents=True, exist_ok=True)
    data = medmnist.PathMNIST(split=split, root=str(directory),
                            size=SOURCE_SIZE, download=True)
    labels = np.asarray(data.labels).reshape(-1).astype(np.int64)
    if (len(data.images) != len(labels) or not len(labels)
            or data.images.shape[1:] != (SOURCE_SIZE, SOURCE_SIZE, 3)
            or not np.isin(labels, np.arange(N_CLASSES)).all()):
        raise ValueError(f"Invalid image or label schema in {split}.")
    if manifest is not None:
        rows = manifest[manifest.split.eq(split)].sort_values("sample_id")
        if ("source_sample_id" not in rows
                or not np.array_equal(rows.sample_id, np.arange(len(rows)))
                or not rows.dataset.eq("pathmnist").all()
                or not rows.source_size.eq(SOURCE_SIZE).all()):
            raise ValueError(f"{split}: invalid cohort rows; run Notebook 01.")
        data, labels = select_source_rows(data, labels,
                                          rows.source_sample_id.to_numpy())
        if not np.array_equal(rows.label, labels):
            raise ValueError(f"{split}: cohort labels differ from source.")
    return data, labels


def prepare_development(directory):
    """Construct development cohorts without using Test targets or scores."""
    train, train_y = load_source("train", directory)
    val, val_y = load_source("val", directory)
    test = medmnist.PathMNIST(split="test", root=str(directory),
                              size=SOURCE_SIZE, download=True)
    train_ids, val_ids = exact_disjoint_indices(train.images, val.images,
                                               test.images)
    counts = {"train_source_patches": len(train_y),
              "val_source_patches": len(val_y),
              "train_excluded_exact_matches": len(train_y) - len(train_ids),
              "val_excluded_exact_matches": len(val_y) - len(val_ids)}
    del test
    train, train_y = select_source_rows(train, train_y, train_ids)
    val, val_y = select_source_rows(val, val_y, val_ids)
    return train, train_y, train_ids, val, val_y, val_ids, counts


def class_support(labels, split):
    return pd.DataFrame({"split": split, "label": range(N_CLASSES),
                         "class": class_names(),
                         "patches": np.bincount(labels, minlength=N_CLASSES)})

# ========================= 02. Indexed Image Dataset =========================
class IndexedImages(Dataset):
    """Return image, integer class and retained-cohort row index."""
    def __init__(self, source, labels, size, augment=False, corruption=None):
        self.source = source
        self.labels = labels
        self.transform = image_transform(size, augment, corruption)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image, _ = self.source[index]
        return self.transform(image), int(self.labels[index]), index

def make_loader(source, labels, size, batch, *, shuffle=False,
                augment=False, corruption=None, workers=2):
    data = IndexedImages(source, labels, size, augment, corruption)
    return DataLoader(data, batch_size=batch, shuffle=shuffle,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(SEED))

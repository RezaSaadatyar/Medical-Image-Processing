# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Acquire official PathMNIST and preserve split-local patch identifiers."""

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

def load_source(split, directory):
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
    return data, labels

def class_support(labels, split):
    return pd.DataFrame({"split": split, "label": range(N_CLASSES),
                         "class": class_names(),
                         "patches": np.bincount(labels, minlength=N_CLASSES)})

# ========================= 02. Indexed Image Dataset =========================
class IndexedImages(Dataset):
    """Return image, integer class and source split-local index."""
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

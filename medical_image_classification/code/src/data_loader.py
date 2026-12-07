# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Acquire official PathMNIST and preserve split-local patch identifiers."""

from copy import copy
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

def grouped_partition_rows(images):
    """Assign every source row once; keep exact pixel groups in one split.

    Existing publisher assignments are preserved unless a group spans splits.
    Test has priority over Validation, which has priority over Training.
    """
    splits = ("test", "val", "train")
    owners, keys = {}, {}
    for split in splits:
        keys[split] = [sha256(image.tobytes()).digest()
                       for image in images[split]]
        for key in keys[split]:
            owners.setdefault(key, split)
    records = []
    for target in splits:
        # Retain original target rows first, then any reassigned rows.
        for source in (target, *(s for s in splits if s != target)):
            for index, key in enumerate(keys[source]):
                if owners[key] == target:
                    records.append((target, source, index))
    rows = pd.DataFrame(records, columns=["split", "source_split",
                                          "source_sample_id"])
    rows["sample_id"] = rows.groupby("split", sort=False).cumcount()
    if len(rows) != sum(len(images[s]) for s in splits):
        raise ValueError("Source row allocation is incomplete.")
    if set(rows.split) != set(splits):
        raise ValueError("A modelling partition is empty.")
    return rows


def assemble_partition(sources, rows, split):
    """Reconstruct the assigned cohort in modelling-row order."""
    rows = rows.sort_values("sample_id")
    if (rows.empty or not np.array_equal(rows.sample_id, np.arange(len(rows)))
            or rows[["source_split", "source_sample_id"]].duplicated().any()):
        raise ValueError(f"{split}: invalid source row mapping.")
    images, labels = [], []
    # Rows are grouped by publisher source, preserving their recorded order.
    for _, block in rows.groupby((rows.source_split !=
                                  rows.source_split.shift()).cumsum(), sort=False):
        source = sources[block.source_split.iloc[0]]
        ids = block.source_sample_id.to_numpy()
        if (ids.dtype.kind not in "iu" or ids[0] < 0
                or ids[-1] >= len(source.images) or np.any(np.diff(ids) <= 0)):
            raise ValueError(f"{split}: invalid publisher row indices.")
        complete = len(ids) == len(source.images)
        images.append(source.images if complete else source.images[ids])
        labels.append(source.labels if complete else source.labels[ids])
    data = copy(sources[rows.source_split.iloc[0]])
    data.images = images[0] if len(images) == 1 else np.concatenate(images)
    data.labels = labels[0] if len(labels) == 1 else np.concatenate(labels)
    return data


def raw_pathmnist(split, directory):
    if split not in {"train", "val", "test"}:
        raise ValueError("Unknown PathMNIST split.")
    Path(directory).mkdir(parents=True, exist_ok=True)
    return medmnist.PathMNIST(split=split, root=str(directory),
                              size=SOURCE_SIZE, download=True)


def path_labels(data):
    labels = np.asarray(data.labels).reshape(-1).astype(np.int64)
    if (len(data.images) != len(labels) or not len(labels)
            or data.images.shape[1:] != (SOURCE_SIZE, SOURCE_SIZE, 3)
            or not np.isin(labels, np.arange(N_CLASSES)).all()):
        raise ValueError("Invalid PathMNIST image or label schema.")
    return labels


def load_source(split, directory, manifest=None):
    if manifest is None:
        data = raw_pathmnist(split, directory)
    else:
        rows = manifest[manifest.split.eq(split)].sort_values("sample_id")
        if ("source_split" not in rows or "source_sample_id" not in rows
                or not rows.dataset.eq("pathmnist").all()
                or not rows.source_size.eq(SOURCE_SIZE).all()
                or not rows.source_split.isin(["train", "val", "test"]).all()):
            raise ValueError(f"{split}: invalid cohort mapping; run Notebook 01.")
        sources = {s: raw_pathmnist(s, directory)
                   for s in rows.source_split.unique()}
        data = assemble_partition(sources, rows, split)
        if split != "test" and not np.array_equal(rows.label, path_labels(data)):
            raise ValueError(f"{split}: cohort labels differ from source.")
    return data, path_labels(data)


def prepare_development(directory):
    """Allocate exact image groups before fitting; do not use Test targets."""
    sources = {s: raw_pathmnist(s, directory) for s in ("train", "val", "test")}
    rows = grouped_partition_rows({s: data.images for s, data in sources.items()})
    rows["dataset"] = "pathmnist"
    rows["source_size"] = SOURCE_SIZE
    rows["patient_id_available"] = False
    rows["label"] = pd.Series(pd.NA, index=rows.index, dtype="Int64")
    train = assemble_partition(sources, rows[rows.split.eq("train")], "train")
    val = assemble_partition(sources, rows[rows.split.eq("val")], "val")
    train_y, val_y = path_labels(train), path_labels(val)
    rows.loc[rows.split.eq("train"), "label"] = train_y
    rows.loc[rows.split.eq("val"), "label"] = val_y
    counts = {f"{s}_source_patches": len(data.images) for s, data in sources.items()}
    counts.update({f"{s}_assigned_patches": int(rows.split.eq(s).sum())
                   for s in sources})
    counts["reassigned_patches"] = int(rows.split.ne(rows.source_split).sum())
    return train, train_y, val, val_y, rows, counts


def assert_disjoint_images(train, val, test):
    rows = grouped_partition_rows({"train": train, "val": val, "test": test})
    if rows.split.ne(rows.source_split).any():
        raise ValueError("Exact image groups span modelling partitions; regenerate Notebook 01.")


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

# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Classical binary segmentation and explicit overlap definitions."""

import numpy as np
from scipy import ndimage as ndi
from skimage import morphology, measure, segmentation, feature

# =================== 01. Thresholds and Connected Regions ====================
def seed_region(image, seed, tolerance=0.12):
    """Flood from one row/column seed, comparing to its original intensity."""
    x = np.asarray(image, dtype=float)
    if not (0 <= seed[0] < x.shape[0] and 0 <= seed[1] < x.shape[1]):
        raise ValueError("Seed is outside the image.")
    return segmentation.flood(x, seed, tolerance=tolerance, connectivity=1)

def watershed_labels(mask):
    """Split touching foreground using distance maxima as provisional markers."""
    mask = np.asarray(mask, dtype=bool)
    distance = ndi.distance_transform_edt(mask)
    peaks = feature.peak_local_max(distance, min_distance=14,
                                   labels=mask.astype(np.uint8))
    markers = np.zeros(mask.shape, dtype=np.int32)
    for i, (r, c) in enumerate(peaks, start=1):
        markers[r, c] = i
    if mask.any() and not markers.any():
        raise ValueError("Foreground exists but no watershed marker found.")
    return segmentation.watershed(-distance, markers, mask=mask), distance

# ================ 02. Binary Overlap and Region Measurements =================
def overlap(reference, estimate):
    """Dice, IoU, precision and recall with undefined cases kept as NaN."""
    a, b = np.asarray(reference, bool), np.asarray(estimate, bool)
    if a.shape != b.shape:
        raise ValueError("Masks must share a grid.")
    tp = int((a & b).sum())
    fp = int((~a & b).sum())
    fn = int((a & ~b).sum())
    def ratio(n, d):
        return n / d if d else np.nan
    return {"dice": ratio(2 * tp, 2 * tp + fp + fn),
            "iou": ratio(tp, tp + fp + fn),
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "foreground_pixels": int(b.sum())}

def clean_mask(mask):
    """Apply a fixed disk opening/closing and remove very small components."""
    foot = morphology.disk(2)
    opened = morphology.binary_opening(mask, foot)
    closed = morphology.binary_closing(opened, foot)
    # Explicit area filtering avoids version-specific size parameter semantics.
    labels = measure.label(closed, connectivity=1)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= 32
    keep[0] = False
    return keep[labels]

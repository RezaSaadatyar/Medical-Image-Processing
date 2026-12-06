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
    if mask.ndim != 2 or not mask.size:
        raise ValueError("Expected a non-empty 2D mask.")
    distance = ndi.distance_transform_edt(mask)
    components = measure.label(mask, connectivity=1)
    peaks = feature.peak_local_max(distance, min_distance=14,
                                   labels=components, exclude_border=False)
    markers = np.zeros(mask.shape, dtype=np.int32)
    for i, (r, c) in enumerate(peaks, start=1):
        markers[r, c] = i
    # Every connected foreground component needs at least one marker.
    next_label = len(peaks) + 1
    for component in measure.regionprops(components):
        coords = component.coords
        rr, cc = coords.T
        if not markers[rr, cc].any():
            r, c = coords[np.argmax(distance[rr, cc])]
            markers[r, c] = next_label
            next_label += 1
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
    opened = morphology.opening(np.asarray(mask, dtype=bool), foot, mode="ignore")
    closed = morphology.closing(opened, foot, mode="ignore")
    # Explicit area filtering avoids version-specific size parameter semantics.
    labels = measure.label(closed, connectivity=1)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= 32
    keep[0] = False
    return keep[labels]

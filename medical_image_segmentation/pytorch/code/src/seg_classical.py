# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Classical segmentation methods and explicitly non-oracle seeds."""

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, filters, morphology, segmentation


CLASSICAL_METHODS = ("otsu", "region_growing", "watershed", "graph_cut", "active_contour", "morphology")


def _graph_cut(smooth, threshold):
    """Use intensity-based unary costs and contrast-sensitive Potts edges."""
    import maxflow

    probability = np.clip(1 / (1 + np.exp(-12 * (smooth - threshold))), 1e-6, 1 - 1e-6)
    graph = maxflow.Graph[float]()
    nodes = graph.add_grid_nodes(smooth.shape)
    graph.add_grid_tedges(nodes, -np.log(1 - probability), -np.log(probability))
    for axis in (0, 1):
        left = [slice(None), slice(None)]
        right = left.copy()
        left[axis] = slice(None, -1)
        right[axis] = slice(1, None)
        left, right = tuple(left), tuple(right)
        weights = .8 * np.exp(-((smooth[left] - smooth[right]) / .12)**2)
        for u, v, weight in zip(nodes[left].ravel(), nodes[right].ravel(), weights.ravel()):
            graph.add_edge(int(u), int(v), float(weight), float(weight))
    graph.maxflow()
    return ~graph.get_grid_segments(nodes)


def classical_masks(image, *, method=None):
    """Return all original slice baselines, or compute only the requested method."""
    if method is not None and method not in CLASSICAL_METHODS:
        raise ValueError(f"Unknown classical method: {method}")
    image = np.asarray(image, float)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected a finite scalar image.")
    smooth = filters.gaussian(image, sigma=1, preserve_range=True)
    cutoff = filters.threshold_otsu(smooth)
    threshold = smooth > cutoff
    selected = CLASSICAL_METHODS if method is None else (method,)
    masks, labels = {}, None
    for name in selected:
        if name == "otsu":
            masks[name] = threshold
        elif name == "region_growing":
            seed = np.unravel_index(np.argmax(smooth), smooth.shape)
            masks[name] = segmentation.flood(smooth, seed, tolerance=.20, connectivity=1)
        elif name == "watershed":
            distance = ndi.distance_transform_edt(threshold)
            peaks = feature.peak_local_max(distance, min_distance=5, labels=threshold.astype(int))
            markers = np.zeros(image.shape, int)
            for i, position in enumerate(peaks, 1):
                markers[tuple(position)] = i
            labels = (segmentation.watershed(-distance, markers, mask=threshold)
                      if len(peaks) else np.zeros_like(markers))
            masks[name] = labels > 0
        elif name == "graph_cut":
            masks[name] = _graph_cut(smooth, cutoff)
        elif name == "active_contour":
            masks[name] = segmentation.morphological_chan_vese(
                smooth, num_iter=25, init_level_set=threshold).astype(bool)
        else:
            masks[name] = morphology.binary_closing(
                morphology.binary_opening(threshold, morphology.disk(1)), morphology.disk(2))
    return masks, labels


def classical_volume(volume, method):
    """Reassemble independently predicted slices into a volume."""
    return np.stack([classical_masks(image, method=method)[0][method] for image in volume])


def evaluate_classical(root, protocol, validation, method, mask_dir):
    """Evaluate one non-learning baseline, using Validation for scoring only."""
    import pandas as pd
    from seg_data import native_mask_metrics, spacing_zyx
    from seg_metrics import binary_metrics

    mask_dir.mkdir(parents=True, exist_ok=True)
    rows, example = [], None
    for case_id, image, reference, affine in validation:
        mask = classical_volume(image, method).astype(np.uint8)
        if example is None:
            example = mask
        np.savez_compressed(mask_dir / f"{case_id}_{method}.npz", mask=mask, affine=affine,
                            case_id=case_id, source=protocol["source"], axis_order="ZYX")
        rows.append({
            "case_id": case_id, "model": method, "split": "validation",
            "source": protocol["source"], **binary_metrics(reference, mask, spacing_zyx(affine)),
            **native_mask_metrics(root, protocol, case_id, mask, affine),
        })
    if not rows:
        raise ValueError("Empty Validation partition.")
    return pd.DataFrame(rows), example

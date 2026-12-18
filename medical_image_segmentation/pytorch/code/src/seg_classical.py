# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Classical segmentation methods and explicitly non-oracle seeds."""

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, filters, morphology, segmentation


CLASSICAL_METHODS = ("otsu", "region_growing", "watershed", "graph_cut", "active_contour", "morphology")


def _graph_cut(smooth, threshold, *, unary_scale=12., pair_weight=.8, contrast_scale=.12):
    """Use intensity-based unary costs and contrast-sensitive Potts edges."""
    import maxflow

    probability = np.clip(1 / (1 + np.exp(-unary_scale * (smooth - threshold))), 1e-6, 1 - 1e-6)
    graph = maxflow.Graph[float]()
    nodes = graph.add_grid_nodes(smooth.shape)
    graph.add_grid_tedges(nodes, -np.log(1 - probability), -np.log(probability))
    for axis in (0, 1):
        left = [slice(None), slice(None)]
        right = left.copy()
        left[axis] = slice(None, -1)
        right[axis] = slice(1, None)
        left, right = tuple(left), tuple(right)
        weights = pair_weight * np.exp(-((smooth[left] - smooth[right]) / contrast_scale)**2)
        for u, v, weight in zip(nodes[left].ravel(), nodes[right].ravel(), weights.ravel()):
            graph.add_edge(int(u), int(v), float(weight), float(weight))
    graph.maxflow()
    return ~graph.get_grid_segments(nodes)


def classical_masks(image, *, method=None, sigma=1., flood_tolerance=.20,
                    connectivity=1, min_distance=5, unary_scale=12.,
                    pair_weight=.8, contrast_scale=.12, contour_iterations=100,
                    opening_radius=1, closing_radius=2):
    """Return all original slice baselines, or compute only the requested method."""
    if method is not None and method not in CLASSICAL_METHODS:
        raise ValueError(f"Unknown classical method: {method}")
    image = np.asarray(image, float)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected a finite scalar image.")
    smooth = filters.gaussian(image, sigma=sigma, preserve_range=True)
    cutoff = filters.threshold_otsu(smooth)
    threshold = smooth > cutoff
    selected = CLASSICAL_METHODS if method is None else (method,)
    masks, labels = {}, None
    for name in selected:
        if name == "otsu":
            masks[name] = threshold
        elif name == "region_growing":
            seed = np.unravel_index(np.argmax(smooth), smooth.shape)
            masks[name] = segmentation.flood(smooth, seed, tolerance=flood_tolerance, connectivity=connectivity)
        elif name == "watershed":
            distance = ndi.distance_transform_edt(threshold)
            peaks = feature.peak_local_max(distance, min_distance=min_distance, labels=threshold.astype(int))
            markers = np.zeros(image.shape, int)
            for i, position in enumerate(peaks, 1):
                markers[tuple(position)] = i
            labels = (segmentation.watershed(-distance, markers, mask=threshold)
                      if len(peaks) else np.zeros_like(markers))
            masks[name] = labels > 0
        elif name == "graph_cut":
            masks[name] = _graph_cut(smooth, cutoff, unary_scale=unary_scale,
                                     pair_weight=pair_weight, contrast_scale=contrast_scale)
        elif name == "active_contour":
            masks[name] = segmentation.morphological_chan_vese(
                smooth, num_iter=contour_iterations, init_level_set=threshold).astype(bool)
        else:
            masks[name] = morphology.closing(
                morphology.opening(threshold, morphology.disk(opening_radius), mode="ignore"),
                morphology.disk(closing_radius), mode="ignore")
    return masks, labels


def classical_volume(volume, method, **settings):
    """Reassemble independently predicted slices into a volume."""
    return np.stack([classical_masks(image, method=method, **settings)[0][method] for image in volume])


def evaluate_classical(root, protocol, validation, method, mask_dir, **settings):
    """Evaluate one non-learning baseline, using Validation for scoring only."""
    import pandas as pd
    from seg_data import native_mask_metrics, spacing_zyx
    from seg_metrics import binary_metrics

    mask_dir.mkdir(parents=True, exist_ok=True)
    rows, example = [], None
    for case_id, image, reference, affine in validation:
        mask = classical_volume(image, method, **settings).astype(np.uint8)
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


def run_classical_candidate(root, protocol, validation, method, mask_dir, output_dir, settings):
    """Run one classical method and retain its actual settings and aligned case table."""
    from seg_csv import read_metadata, write_metadata, start_protocol
    from pathlib import Path

    output_dir = Path(output_dir)
    start_protocol(output_dir, protocol)
    path = output_dir / "01_configuration.csv"
    config = read_metadata(path)
    config["methods"].pop(method, None)
    write_metadata(path, config)
    table, example = evaluate_classical(root, protocol, validation, method, mask_dir, **settings)
    table.to_csv(output_dir / f"01_{method}_validation_metrics.csv", index=False)
    record = dict(method=method, settings=settings, source=protocol["source"],
                  grid=protocol["shape"], case_ids=[str(case) for case, *_ in validation])
    config["methods"][method] = record
    write_metadata(path, config)
    return table, example


def collect_classical_candidates(protocol, validation, mask_dir, output_dir):
    """Assemble current case-aligned methods and the same fixed example masks."""
    from seg_csv import read_metadata, start_protocol
    import pandas as pd
    from pathlib import Path

    output_dir = Path(output_dir)
    expected = [str(case) for case, *_ in validation]
    tables, examples = [], {}
    start_protocol(output_dir, protocol)
    methods = read_metadata(output_dir / "01_configuration.csv")["methods"]
    for method in CLASSICAL_METHODS:
        if method not in methods or not (mask_dir / f"{expected[0]}_{method}.npz").is_file():
            print(f"Awaiting current {method} results.")
            return None
        record = methods[method]
        if (record["method"] != method or record["source"] != protocol["source"]
                or record["grid"] != protocol["shape"] or record["case_ids"] != expected):
            raise ValueError(f"Incompatible classical candidate: {method}")
        table = pd.read_csv(output_dir / f"01_{method}_validation_metrics.csv", dtype={"case_id": str})
        if table.case_id.tolist() != expected or not table.model.eq(method).all():
            raise ValueError(f"Case alignment differs for {method}")
        case, image, _, affine = validation[0]
        with np.load(mask_dir / f"{case}_{method}.npz", allow_pickle=False) as saved:
            if (saved["mask"].shape != image.shape or not np.allclose(saved["affine"], affine)
                    or str(saved["case_id"]) != str(case)):
                raise ValueError("Saved classical mask differs from the current case grid.")
            examples[method] = saved["mask"].copy()
        tables.append(table)
    metrics = pd.concat(tables, ignore_index=True)
    metrics.to_csv(output_dir / "01_classical_validation_metrics.csv", index=False)
    return metrics, examples

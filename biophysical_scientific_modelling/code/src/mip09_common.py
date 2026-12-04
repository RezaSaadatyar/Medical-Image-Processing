# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Numerical errors, governed synthetic exports and current stage outputs."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd


# ========================= 01. Numerical Comparisons =========================
def field_errors(prediction, reference):
    """RMS, maximum and relative Euclidean errors on aligned finite arrays."""
    a, b = np.asarray(prediction, float), np.asarray(reference, float)
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Aligned, nonempty, finite numerical fields are required.')
    e = a - b
    denom = np.linalg.norm(b.ravel())
    return {'rmse': float(np.sqrt(np.mean(e**2))),
            'linf': float(np.max(np.abs(e))),
            'relative_l2': float(np.linalg.norm(e.ravel()) / denom) if denom else np.nan}


def observed_order(errors, spacings):
    """Pairwise empirical convergence orders; undefined for zero errors."""
    e, h = np.asarray(errors, float), np.asarray(spacings, float)
    if e.ndim != 1 or h.shape != e.shape or np.any(h <= 0) or np.any(np.diff(h) >= 0):
        raise ValueError('Use aligned errors and strictly decreasing positive spacings.')
    out = np.full(len(e), np.nan)
    ok = (e[:-1] > 0) & (e[1:] > 0) & np.isfinite(e[:-1]) & np.isfinite(e[1:])
    out[1:][ok] = np.log(e[:-1][ok] / e[1:][ok]) / np.log(h[:-1][ok] / h[1:][ok])
    return out


def timed(function, *args, **kwargs):
    start = perf_counter()
    value = function(*args, **kwargs)
    return value, perf_counter() - start


# ============================ 02. Output Ownership ===========================
def _atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def save_table(path, rows):
    return _atomic(path, lambda p: pd.DataFrame(rows).to_csv(p, index=False))


def save_arrays(path, **arrays):
    if any(np.asarray(value).dtype.hasobject for value in arrays.values()):
        raise ValueError('Object arrays are not a portable numerical interface.')
    return _atomic(path, lambda p: np.savez_compressed(p, **arrays))


def save_json(path, data):
    return _atomic(path, lambda p: p.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8'))


def save_checkpoint(path, model, configuration):
    import torch
    return _atomic(path, lambda p: torch.save({'state_dict': model.state_dict(), 'configuration': configuration}, p))


# =========================== 03. Evidence Interface ==========================
def physics_record(problem_id, quantity, value, units, *, frame, reference, method,
                   qc, uncertainty=None, source='analytic_synthetic', status='simulated'):
    """Minimal versioned research exchange; no patient identity or clinical claim."""
    if not all(isinstance(v, str) and v.strip() for v in
               (problem_id, quantity, units, frame, reference, method, source, qc)):
        raise ValueError('Explicit nonempty provenance and physical conventions are required.')
    if status not in {'simulated', 'estimated', 'observed'} or not np.isfinite(value):
        raise ValueError('Invalid evidence status or value.')
    if uncertainty is not None and (not np.isfinite(uncertainty) or uncertainty < 0):
        raise ValueError('Uncertainty must be finite and nonnegative.')
    return {'schema_version': 'mip09.physics.v1', 'problem_id': problem_id,
            'quantity': quantity, 'value': float(value), 'units': units,
            'frame': frame, 'source': source, 'reference': reference,
            'method': method, 'status': status, 'qc': qc,
            'uncertainty_sd': None if uncertainty is None else float(uncertainty),
            'acquisition_time': None, 'available_at': None}

# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Shared quantitative measurement contracts and numerical inverse diagnostics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


# =========================== 01. Output Contracts ============================
SCHEMA = 'mip08.biomarker.v1'
SYNTHETIC_STATUSES = {'synthetic_observed', 'synthetic_reference', 'synthetic_estimate'}
FIELDS = ('schema', 'sample_id', 'subject_id', 'study_id', 'visit_id', 'modality',
          'region', 'feature', 'definition', 'unit', 'value', 'reference_value',
          'uncertainty_sd', 'qc', 'status', 'source', 'source_version',
          'protocol', 'estimator', 'estimator_version', 'geometry',
          'acquisition_time', 'available_at', 'split')


def biomarker(sample_id, modality, region, feature, definition, unit, value,
              *, reference=np.nan, uncertainty=np.nan, qc='not_assessed',
              status='synthetic_estimate', protocol, estimator,
              geometry='not_applicable', subject_id=None, split='not_applicable'):
    """Return a teaching-only, unit-labelled row; unknown quantities stay missing."""
    if not all(str(x).strip() for x in (sample_id, modality, region, feature,
                                       definition, unit, protocol, estimator)):
        raise ValueError('Measurement identity, definition, unit and method required.')
    if status not in SYNTHETIC_STATUSES:
        raise ValueError('This writer is for synthetic teaching records only.')
    if not np.isfinite(value) and qc == 'valid':
        raise ValueError('Non-finite measurements cannot be marked valid.')
    if np.isfinite(uncertainty) and uncertainty < 0:
        raise ValueError('Uncertainty must be non-negative.')
    return dict(zip(FIELDS, (SCHEMA, str(sample_id), subject_id or str(sample_id),
                'MIP08', 'synthetic_visit', modality, region, feature, definition,
                unit, float(value), float(reference), float(uncertainty), qc,
                status, 'runtime synthetic reference', 'v1', protocol,
                estimator, 'v1', geometry, 'not_applicable',
                'not_applicable', split)))


def write_registry(directory, stage, rows):
    """Replace the producing stage's current synthetic biomarker table."""
    table = pd.DataFrame(rows, columns=FIELDS)
    validate_registry(table)
    return write_table(directory, f'{stage:02d}_biomarkers.csv', table)


def validate_registry(table):
    """Validate the same synthetic measurement contract on writing and restoration."""
    if tuple(table.columns) != FIELDS or table.empty:
        raise ValueError('A nonempty registry with the declared columns is required.')
    if (not table['schema'].eq(SCHEMA).all()
            or not table['status'].isin(SYNTHETIC_STATUSES).all()
            or not table['source'].eq('runtime synthetic reference').all()):
        raise ValueError('Registry requires the declared schema and synthetic provenance.')
    identities = ['sample_id', 'modality', 'region', 'feature', 'protocol', 'estimator']
    labels = table[identities + ['definition', 'unit', 'qc', 'source_version']]
    if labels.isna().any().any() or labels.apply(lambda column: column.astype(str).str.strip().eq('').any()).any():
        raise ValueError('Registry identity, definition, unit and QC must be present.')
    if table[identities].duplicated().any():
        raise ValueError('Registry requires distinct measurement identities.')
    values = pd.to_numeric(table['value'], errors='raise')
    uncertainty = pd.to_numeric(table['uncertainty_sd'], errors='raise')
    if np.any(table['qc'].eq('valid') & ~np.isfinite(values)) or (uncertainty < 0).any():
        raise ValueError('Invalid measurement or uncertainty in the synthetic registry.')


def write_table(directory, name, rows):
    target = Path(directory) / name
    table = pd.DataFrame(rows)
    temporary = target.with_suffix('.csv.tmp')
    table.to_csv(temporary, index=False)
    temporary.replace(target)
    return table


def write_metadata(directory, name, **values):
    target = Path(directory) / name
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(values, indent=2, allow_nan=False) + '\n')
    temporary.replace(target)


def read_authorised_npz(path, required):
    """Read an explicitly supplied local, non-pickled array bundle, never fallback."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Authorised input not found: {path}')
    with np.load(path, allow_pickle=False) as bundle:
        missing = set(required) - set(bundle.files)
        if missing:
            raise ValueError(f'Missing required fields: {sorted(missing)}')
        return {key: bundle[key] for key in required}


# ========================= 02. Numerical Diagnostics =========================
def finite(x, name='array'):
    x = np.asarray(x, dtype=float)
    if not x.size or not np.isfinite(x).all():
        raise ValueError(f'{name} must be finite and non-empty.')
    return x


def time_axis(t):
    t = finite(t, 'time')
    if t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError('Time must be a strictly increasing vector.')
    return t


def error_summary(reference, estimate):
    ref, est = np.asarray(reference, float), np.asarray(estimate, float)
    if ref.shape != est.shape or not np.isfinite(ref).all():
        raise ValueError('Aligned finite reference required.')
    valid = np.isfinite(est)
    delta = (est - ref)[valid]
    return dict(n=int(ref.size), n_valid=int(valid.sum()),
                bias=float(delta.mean()) if delta.size else np.nan,
                mae=float(np.abs(delta).mean()) if delta.size else np.nan,
                rmse=float(np.sqrt(np.mean(delta**2))) if delta.size else np.nan)


def bounded_fit(model, observation, initial, lower, upper, weights=None, *, max_nfev=200, ftol=1e-8, xtol=1e-8, gtol=1e-8):
    """Weighted least squares with local, scale-aware rank and covariance.

    Observation-domain weights are inverse standard deviations. Report the
    rank of the Jacobian scaled by the allowed parameter range. Standard
    errors are conditional local linear approximations, not posterior intervals.
    """
    y = finite(observation, 'observation').ravel()
    initial, lower, upper = map(finite, (initial, lower, upper))
    if initial.ndim != 1 or lower.shape != initial.shape or upper.shape != initial.shape:
        raise ValueError('Parameter and bound vectors must align.')
    scale = upper - lower
    if np.any(scale <= 0) or np.any(initial < lower) or np.any(initial > upper):
        raise ValueError('Invalid parameter bounds or initial values.')
    w = np.ones_like(y) if weights is None else finite(weights, 'weights').ravel()
    if w.shape != y.shape or np.any(w <= 0):
        raise ValueError('Positive observation weights required.')

    def residual(theta):
        pred = finite(model(theta), 'prediction').ravel()
        if pred.shape != y.shape:
            raise ValueError('Prediction and observation shapes differ.')
        return (pred - y) * w

    fit = least_squares(residual, initial, bounds=(lower, upper),
                        x_scale=scale, max_nfev=max_nfev, ftol=ftol, xtol=xtol, gtol=gtol)
    singular = np.linalg.svd(fit.jac * scale, compute_uv=False)
    rank = int(np.sum(singular > singular[0] * 1e-6)) if singular.size else 0
    condition = float(singular[0] / singular[-1]) if rank == len(initial) else np.inf
    boundary = bool(np.any(np.minimum(fit.x - lower, upper - fit.x) < 1e-4 * scale))
    sd = np.full(len(initial), np.nan)
    if rank == len(initial) and len(y) > rank and fit.success and not boundary:
        scaled_jac = fit.jac * scale
        covariance = np.linalg.pinv(scaled_jac.T @ scaled_jac, rcond=1e-12)
        covariance *= np.outer(scale, scale) * 2 * fit.cost / (len(y) - rank)
        sd = np.sqrt(np.maximum(np.diag(covariance), 0))
    qc = ('failed' if not fit.success else 'rank_deficient' if rank < len(initial)
          else 'at_bound' if boundary else 'ill_conditioned' if condition > 1e4
          else 'valid')
    return dict(theta=fit.x, sd=sd, rank=rank, condition=condition, qc=qc,
                residual_rmse=float(np.sqrt(np.mean((fit.fun / w)**2))),
                singular_values=singular)


def frame_average(t, signal, edges):
    """Trapezoidal integration on a piecewise-linear signal; frames may vary."""
    t, edges = time_axis(t), time_axis(edges)
    y = finite(signal, 'signal')
    if y.shape != t.shape or edges[0] < t[0] or edges[-1] > t[-1]:
        raise ValueError('Frames must lie inside the measured time support.')
    values = []
    for a, b in zip(edges[:-1], edges[1:]):
        grid = np.r_[a, t[(t > a) & (t < b)], b]
        vals = np.interp(grid, t, y)
        values.append(np.sum(np.diff(grid) * (vals[:-1] + vals[1:]) / 2) / (b-a))
    return np.asarray(values)


def exponential_convolution(t, input_curve, rate):
    """Stable convolution with exp(-rate*t), midpoint input on each interval."""
    t, x = time_axis(t), finite(input_curve)
    if x.shape != t.shape or not np.isfinite(rate) or rate < 0:
        raise ValueError('Invalid input curve or non-negative rate.')
    y = np.zeros_like(x)
    for i, dt in enumerate(np.diff(t), 1):
        gain = -np.expm1(-rate*dt)/rate if rate else dt
        y[i] = np.exp(-rate*dt)*y[i-1] + gain*(x[i-1]+x[i])/2
    return y


# ========================== 03. Authorised Data Boundary ======================
def read_authorised_experiment(array_path, metadata_path, *, modality, units,
                               required, protocol):
    """Require explicit source and acquisition context for a local real-data input.

    This validates the stated metadata contract, not legal permission, scanner
    calibration or reference validity. The caller is responsible for those.
    No identifiers or clinical data are logged or written to public outputs.
    """
    metadata_path = Path(metadata_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(f'Provide the authorised acquisition sidecar: {metadata_path}')
    meta = json.loads(metadata_path.read_text())
    fields = ('source', 'source_version', 'licence_or_access_terms', 'modality',
              'units', 'protocol', 'calibration_reference', 'reference_definition',
              'independent_unit', 'acquisition_frame')
    if not isinstance(meta, dict) or any(k not in meta or meta[k] is None or meta[k] == '' for k in fields):
        raise ValueError('Source, licence, protocol, calibration and reference metadata required.')
    if meta['modality'] != modality or meta['units'] != units or meta['protocol'] != protocol:
        raise ValueError('Incompatible modality, unit or acquisition model; do not silently convert.')
    return read_authorised_npz(array_path, required)


# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Explicit, checked image quality and training-fitted intensity utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from foundation_features import full_reference_quality


# ========================= 01. Array and Grid Checks =========================
def checked_image(image, *, name="image"):
    """Return a finite, non-empty 2D or 3D float image without rescaling it."""
    x = np.asarray(image, dtype=np.float64)
    if x.ndim not in (2, 3) or not x.size or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a finite, non-empty 2D or 3D array.")
    return x


def checked_pair(reference, estimate):
    """Require equal array grids; physical affine alignment is checked upstream."""
    a = checked_image(reference, name="reference")
    b = checked_image(estimate, name="estimate")
    if a.shape != b.shape:
        raise ValueError("Reference and estimate must have the same shape.")
    return a, b


def checked_affines(reference_affine, estimate_affine, atol_mm=1e-6):
    """Require compatible non-singular 4×4 index-to-world transforms in mm."""
    a, b = (np.asarray(m, dtype=float) for m in
            (reference_affine, estimate_affine))
    for m in (a, b):
        if (m.shape != (4, 4) or not np.isfinite(m).all()
                or not np.allclose(m[3], [0, 0, 0, 1])
                or np.linalg.matrix_rank(m[:3, :3]) != 3):
            raise ValueError("Expected a finite, invertible homogeneous affine.")
    if not np.allclose(a, b, atol=atol_mm, rtol=0):
        raise ValueError("Physical grids differ; align before comparison.")


# ==================== 02. Current Phantom Representation =====================
def load_reference_phantom(path):
    """Read the current MIP01.01 phantom and check its defined representation.

    Returns clean, noisy, boolean foreground mask and the phantom's seed.
    The row/column intensities are dimensionless and on the same known grid.
    No generation, legacy fallback or implicit source acquisition occurs.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Run MIP01.01 or restore its current output: {path}"
        )
    with np.load(path, allow_pickle=False) as source:
        clean = source["clean"].copy()
        noisy = source["noisy"].copy()
        mask = source["foreground_mask"].copy()
        seed = int(source["seed"])
        if (str(source["phantom_axes"]) != "row,column"
                or str(source["phantom_units"]) != "dimensionless"):
            raise ValueError("Expected the dimensionless row/column phantom.")
    clean, noisy = checked_pair(clean, noisy)
    if (clean.ndim != 2 or mask.dtype != bool or mask.shape != clean.shape
            or not mask.any() or mask.all()):
        raise ValueError("Expected an aligned nonempty binary foreground and background.")
    if min(clean.min(), noisy.min()) < 0 or max(clean.max(), noisy.max()) > 1:
        raise ValueError("Expected unit-range phantom intensities.")
    return clean, noisy, mask, seed
# ========================= 03. Quantitative Quality ==========================
def reference_quality(reference, estimate):
    """Return unit-range MSE, PSNR, reference SNR and SSIM on aligned arrays.

    Uses the established study implementation for arrays of at least 7 pixels
    along each axis (the default SSIM window). Undefined 0/0 SNR stays NaN;
    zero signal with nonzero error has SNR -inf dB. No rescaling or clipping.
    """
    a, b = checked_pair(reference, estimate)
    if min(a.shape) < 7:
        raise ValueError("Default SSIM requires at least 7 samples per axis.")
    out = full_reference_quality(a, b)
    if np.mean(a**2) == 0:
        out["reference_snr_db"] = (-np.inf if out["mse"] > 0 else np.nan)
    return out


def roi_signal_quality(image, foreground, background):
    """Return ROI mean, sample SD and explicitly defined SNR/CNR ratios.

    Foreground and background are non-overlapping boolean masks. SNR here is
    |mean foreground| / sample SD background. CNR is absolute mean difference
    divided by pooled unweighted ROI SD sqrt((sd_fg² + sd_bg²)/2). They are
    descriptive single-image proxies, not modality-calibrated scanner SNR.
    """
    x = checked_image(image)
    fg, bg = np.asarray(foreground), np.asarray(background)
    if (fg.dtype != bool or bg.dtype != bool or fg.shape != x.shape
            or bg.shape != x.shape or np.any(fg & bg)
            or fg.sum() < 2 or bg.sum() < 2):
        raise ValueError("Require aligned disjoint boolean ROIs of size >=2.")
    a, b = x[fg], x[bg]
    ma, mb = a.mean(), b.mean()
    sa, sb = a.std(ddof=1), b.std(ddof=1)
    pooled = np.hypot(sa, sb) / np.sqrt(2)
    def ratio(num, den):
        return float(num / den) if den > 0 else (np.inf if num > 0 else np.nan)
    return {"foreground_mean": float(ma), "background_mean": float(mb),
            "foreground_sd": float(sa), "background_sd": float(sb),
            "roi_snr": ratio(abs(ma), sb), "roi_cnr": ratio(abs(ma-mb), pooled)}


# ======================== 04. Training-fitted Scaling ========================
def fit_intensity_standardisation(training_images):
    """Fit population mean and SD on explicitly supplied training pixels only."""
    x = np.asarray(training_images, dtype=float)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Training pixels must be finite and non-empty.")
    mean, sd = float(x.mean()), float(x.std())
    if sd <= 0:
        raise ValueError("Training intensities have zero variance.")
    return mean, sd


def apply_intensity_standardisation(image, mean, sd):
    """Apply previously fitted scalar statistics, without refitting."""
    x = np.asarray(image, dtype=float)
    if (not x.size or not np.isfinite(x).all() or not np.isfinite(mean)
            or not np.isfinite(sd) or sd <= 0):
        raise ValueError("Invalid intensities or fitted scaling statistics.")
    return (x-mean)/sd

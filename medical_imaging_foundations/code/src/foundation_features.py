# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Teaching definitions for ROI features and full-reference image quality."""

import numpy as np
from skimage import measure, metrics

# ================= 01. Intensity and Shape in a Defined ROI ==================
def roi_features(image, mask, spacing=None):
    """First-order values and shape; physical area only with verified spacing."""
    x, m = np.asarray(image, float), np.asarray(mask, bool)
    if x.shape != m.shape or not m.any() or not np.isfinite(x[m]).all():
        raise ValueError("ROI must be non-empty and aligned with finite values.")
    values = x[m]
    p = measure.regionprops(m.astype(np.uint8))[0]
    out = {"area_pixels": int(m.sum()), "mean": float(values.mean()),
           "std_population": float(values.std()),
           "median": float(np.median(values)),
           "p10": float(np.percentile(values, 10)),
           "p90": float(np.percentile(values, 90)),
           "eccentricity_pixel_grid": float(p.eccentricity)}
    if spacing is not None:
        if (len(spacing) != 2 or not np.isfinite(spacing).all()
                or min(spacing) <= 0):
            raise ValueError("Expected positive row/column spacing.")
        out["area_mm2"] = float(m.sum() * spacing[0] * spacing[1])
    return out

# ====================== 02. Masked Co-occurrence Matrix ======================
def masked_glcm(image, mask, low=0.0, high=1.0, levels=16, offset=(0, 1)):
    """Count only pairs with both pixels in ROI; fixed equal-width bins."""
    x, m = np.asarray(image, float), np.asarray(mask, bool)
    if (x.ndim != 2 or x.shape != m.shape or not np.isfinite([low, high]).all()
            or high <= low or levels < 2):
        raise ValueError("Invalid ROI or discretisation.")
    if not np.isfinite(x).all():
        raise ValueError("Image must be finite.")
    dr, dc = offset
    nr, nc = x.shape
    if (dr == 0 and dc == 0) or abs(dr) >= nr or abs(dc) >= nc:
        raise ValueError("Offset must connect distinct in-bounds pixels.")
    q = np.floor(np.clip((x-low)/(high-low), 0, 1) * levels).astype(int)
    q = np.minimum(q, levels-1)
    rs, re = max(0, -dr), min(nr, nr-dr)
    cs, ce = max(0, -dc), min(nc, nc-dc)
    a, b = q[rs:re, cs:ce], q[rs+dr:re+dr, cs+dc:ce+dc]
    valid = m[rs:re, cs:ce] & m[rs+dr:re+dr, cs+dc:ce+dc]
    count = np.zeros((levels, levels), dtype=np.float64)
    np.add.at(count, (a[valid], b[valid]), 1)
    if not count.sum():
        raise ValueError("No within-ROI pairs for this offset.")
    return (count + count.T) / (2 * count.sum()), int(valid.sum())

def texture_summary(matrix):
    i, j = np.indices(matrix.shape)
    return {"contrast": float((matrix*(i-j)**2).sum()),
            "homogeneity": float((matrix/(1+(i-j)**2)).sum()),
            "angular_second_moment": float((matrix**2).sum())}

# ======================== 03. Full-Reference Quality =========================
def full_reference_quality(reference, image):
    """Metrics require aligned arrays and a known unit-range clean reference."""
    a, b = np.asarray(reference, float), np.asarray(image, float)
    if (a.ndim not in (2, 3) or a.shape != b.shape or not a.size
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Images must be finite, non-empty 2D or 3D arrays on the same grid.")
    if min(a.shape) < 7:
        raise ValueError("Default SSIM requires at least 7 samples per axis.")
    if min(a.min(), b.min()) < 0 or max(a.max(), b.max()) > 1:
        raise ValueError("This metric implementation expects [0, 1].")
    error = float(np.mean((a - b)**2))
    power = float(np.mean(a**2))
    return {"mse": error,
            "psnr_db": float(10*np.log10(1/error)) if error else np.inf,
            "reference_snr_db": (float(10*np.log10(power/error))
                                 if error and power else
                                 np.inf if power else -np.inf if error else np.nan),
            "ssim": float(metrics.structural_similarity(a, b, data_range=1.0))}

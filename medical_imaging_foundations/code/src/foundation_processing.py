# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Explicit intensity transforms, a known phantom and frequency filters."""

import numpy as np
from scipy import ndimage as ndi
from skimage import restoration

# ======================= 01. Intensity Representations =======================
def unit_scale(image, lower=None, upper=None):
    """Clip and linearly map a finite image to [0, 1]; no physical units."""
    x = np.asarray(image, dtype=float)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Image must be finite and non-empty.")
    lo = x.min() if lower is None else float(lower)
    hi = x.max() if upper is None else float(upper)
    if not np.isfinite([lo, hi]).all() or hi < lo:
        raise ValueError("Invalid intensity interval.")
    if hi == lo:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0, 1)

def display_window(image, centre, width):
    """Continuous display approximation, not the DICOM VOI LUT formula."""
    if width <= 0:
        raise ValueError("Window width must be positive.")
    return unit_scale(image, centre - width / 2, centre + width / 2)

# ====================== 02. Controlled Synthetic Image =======================
def make_phantom(size=192, seed=17):
    """Return clean/noisy arrays and the known union of two foreground ellipses."""
    if size < 64:
        raise ValueError("Use at least 64 pixels per side.")
    y, x = np.mgrid[-1:1:complex(0, size), -1:1:complex(0, size)]
    a = ((x + 0.29) / 0.34) ** 2 + (y / 0.40) ** 2 <= 1
    b = ((x - 0.31) / 0.27) ** 2 + ((y - 0.12) / 0.32) ** 2 <= 1
    mask = a | b
    clean = 0.10 + 0.08 * (x + 1) / 2 + 0.62 * mask
    clean += 0.035 * np.sin(20 * x) * np.cos(16 * y) * mask
    rng = np.random.default_rng(seed)
    noisy = np.clip(clean + rng.normal(0, 0.10, clean.shape), 0, 1)
    return clean, noisy, mask

# ============================ 03. Spatial Filters ============================
def spatial_filters(image):
    """Compare smoothers on the same [0, 1] image."""
    x = np.asarray(image, dtype=float)
    return {
        "input": x,
        "gaussian_sigma_1": ndi.gaussian_filter(x, sigma=1, mode="reflect"),
        "median_3": ndi.median_filter(x, size=3, mode="reflect"),
        "bilateral": restoration.denoise_bilateral(
            x, sigma_color=0.10, sigma_spatial=2, channel_axis=None),
    }

# ======================= 04. Frequency Representation ========================
def frequency_filter(image, cutoff=0.12):
    """Gaussian low-pass in cycles/pixel; signed high-pass is the residual."""
    x = np.asarray(image, dtype=float)
    if x.ndim != 2 or not 0 < cutoff <= 0.5:
        raise ValueError("Expected 2D image and cutoff in (0, 0.5].")
    fy = np.fft.fftfreq(x.shape[0])[:, None]
    fx = np.fft.fftfreq(x.shape[1])[None, :]
    radius2 = fx**2 + fy**2
    response = np.exp(-radius2 / (2 * cutoff**2))
    spectrum = np.fft.fft2(x)
    low = np.fft.ifft2(spectrum * response).real
    return low, x - low, np.log1p(np.abs(np.fft.fftshift(spectrum)))

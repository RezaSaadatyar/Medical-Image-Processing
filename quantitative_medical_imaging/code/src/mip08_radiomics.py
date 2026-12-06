# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Physical ROI measurements and explicitly discretised texture descriptors."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, binary_erosion, binary_dilation
from skimage.measure import marching_cubes, mesh_surface_area
from mip08_common import finite


# ======================= 01. Calibration and Geometry ========================
def to_hu(stored, slope, intercept):
    if not np.isfinite([slope, intercept]).all() or slope == 0:
        raise ValueError('Valid CT rescale slope and intercept required.')
    return finite(stored) * slope + intercept


def voxel_volume(affine):
    a = finite(affine, 'affine')
    if a.shape != (4, 4) or not np.allclose(a[3], [0, 0, 0, 1]):
        raise ValueError('A homogeneous voxel-to-world affine is required.')
    v = abs(np.linalg.det(a[:3, :3]))
    if v <= 1e-12:
        raise ValueError('Singular affine.')
    return float(v)


def density_from_calibration(hu, reference_hu, reference_density):
    """Illustrative two-point scanner-specific calibration, no extrapolation."""
    h, d = finite(reference_hu), finite(reference_density)
    x = finite(hu)
    if h.shape != d.shape or h.shape != (2,) or h[1] <= h[0] or d[1] <= d[0]:
        raise ValueError('Two ascending calibration pairs required.')
    if x.min() < h[0] or x.max() > h[1]:
        raise ValueError('Outside calibration support.')
    return np.interp(x, h, d)


def physical_roi(image, mask, affine):
    x, m = finite(image), np.asarray(mask, bool)
    if x.ndim != 3 or m.shape != x.shape or not m.any():
        raise ValueError('Non-empty aligned 3-D ROI required.')
    vv = voxel_volume(affine)
    # Padding closes the mesh for a contained ROI; truncated FOV is flagged.
    truncated = any(np.take(m, k, axis=i).any() for i in range(3) for k in (0, -1))
    vertices, faces, _, _ = marching_cubes(np.pad(m, 1).astype(float), .5)
    world = (vertices - 1) @ np.asarray(affine)[:3, :3].T
    area = mesh_surface_area(world, faces)
    volume = m.sum() * vv
    values = x[m]
    return dict(volume_mm3=float(volume), surface_mm2=float(area),
                sphericity=float(np.pi**(1/3)*(6*volume)**(2/3)/area),
                mean=float(values.mean()), std=float(values.std()),
                median=float(np.median(values)), p10=float(np.percentile(values, 10)),
                p90=float(np.percentile(values, 90)), qc='truncated' if truncated else 'valid')


def cross_section(mask, affine, index):
    """Area of axis-0 plane, axes 1 and 2 in world mm."""
    m = np.asarray(mask, bool)
    voxel_volume(affine)
    if m.ndim != 3 or not 0 <= index < m.shape[0]:
        raise ValueError('Invalid section.')
    a = np.asarray(affine)
    return float(m[index].sum() * np.linalg.norm(np.cross(a[:3, 1], a[:3, 2])))


# =========================== 02. Texture Features ============================
def glcm_features(image, mask, width=25., origin=-100., levels=16):
    """Symmetric pooled GLCM; three axial offsets, fixed HU bins, ROI pairs only.

    Reject values outside the declared discretisation range; do not silently
    clip, and do not claim IBSI reference compliance from this subset.
    """
    x, m = finite(image), np.asarray(mask, bool)
    if x.ndim != 3 or m.shape != x.shape or not m.any() or width <= 0 or levels < 2:
        raise ValueError('Invalid ROI or discretisation.')
    q = np.zeros(x.shape, dtype=int)
    q[m] = np.floor((x[m]-origin)/width).astype(int)
    if (q[m] < 0).any() or (q[m] >= levels).any():
        raise ValueError('ROI outside fixed discretisation range.')
    counts = np.zeros((levels, levels), dtype=float)
    for axis in range(3):
        a, b = [slice(None)]*3, [slice(None)]*3
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        keep = m[a] & m[b]
        np.add.at(counts, (q[a][keep], q[b][keep]), 1)
    counts += counts.T.copy()
    if not counts.sum():
        raise ValueError('No within-ROI neighbouring voxel pairs.')
    p = counts / counts.sum()
    i, j = np.indices(p.shape)
    return dict(contrast=float(np.sum((i-j)**2*p)),
                joint_energy=float(np.sum(p*p)),
                joint_entropy_bits=float(-np.sum(p[p>0]*np.log2(p[p>0])))), p


def phantom(seed=2026):
    """Known cuboid and internal CT-like tissue textures, synthetic HU."""
    rng = np.random.default_rng(seed)
    z, y, x = np.indices((20, 40, 40))
    mask = (z>=5)&(z<15)&(y>=10)&(y<30)&(x>=9)&(x<29)
    image = np.full(mask.shape, -80.)
    image[mask] = (45 + 12*np.sin(y[mask]/2) + rng.normal(0, 3, mask.sum()))
    affine = np.diag([2., .8, .8, 1.])
    return image, mask, affine


def perturb(image, mask, condition, rng):
    if condition == 'reference':
        return image.copy(), mask.copy()
    if condition == 'blur':
        return gaussian_filter(image, .8), mask.copy()
    if condition == 'noise':
        return image+rng.normal(0, 8, image.shape), mask.copy()
    if condition == 'calibration_offset':
        return image+15, mask.copy()
    if condition == 'erosion':
        return image.copy(), binary_erosion(mask)
    if condition == 'dilation':
        return image.copy(), binary_dilation(mask)
    raise ValueError(f'Unknown condition: {condition}')


# ========================== 03. Resolution Effects ===========================
def block_resample(image, mask, affine, factor=2):
    """Block-average intensities and majority-vote masks, preserving voxel FOV.

    The new voxel centre is at the old block centre. A tie counts as foreground;
    the returned occupancy quantifies the resulting partial-volume ambiguity.
    """
    x, m = finite(image), np.asarray(mask, bool)
    voxel_volume(affine)
    if x.ndim != 3 or m.shape != x.shape or not isinstance(factor, int) or factor < 2 or any(n % factor for n in x.shape):
        raise ValueError('Aligned 3-D arrays divisible by integer factor required.')
    shape = tuple(v for n in x.shape for v in (n//factor, factor))
    avg = x.reshape(shape).mean(axis=(1, 3, 5))
    occupancy = m.reshape(shape).mean(axis=(1, 3, 5))
    change = np.eye(4); change[:3,:3] *= factor; change[:3,3] = (factor-1)/2
    return avg, occupancy >= .5, np.asarray(affine) @ change, occupancy


def run_length_features(image, mask, width=25., origin=-100., levels=16):
    """Axis-1 GLRLM teaching subset; runs may not cross invalid ROI gaps."""
    x, m = finite(image), np.asarray(mask, bool)
    if x.ndim != 3 or m.shape != x.shape or not m.any() or width <= 0 or levels < 2:
        raise ValueError('Valid ROI and fixed bins required.')
    q = np.zeros(x.shape, dtype=int)
    q[m] = np.floor((x[m]-origin)/width).astype(int)
    if np.any((q[m] < 0) | (q[m] >= levels)):
        raise ValueError('ROI outside fixed discretisation range.')
    counts = np.zeros((levels, x.shape[1]), float)
    for i in range(x.shape[0]):
        for k in range(x.shape[2]):
            start = 0
            while start < x.shape[1]:
                if not m[i,start,k]: start += 1; continue
                g = q[i,start,k]; stop = start+1
                while stop < x.shape[1] and m[i,stop,k] and q[i,stop,k] == g:
                    stop += 1
                counts[g,stop-start-1] += 1; start = stop
    length = np.arange(1, counts.shape[1]+1)
    return dict(short_run_emphasis=float(np.sum(counts/length**2)/counts.sum()),
                long_run_emphasis=float(np.sum(counts*length**2)/counts.sum())), counts

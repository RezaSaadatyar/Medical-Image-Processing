# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent spectral mixture, affine and parallel-beam tomography exercises."""

import numpy as np
from scipy.optimize import nnls, linear_sum_assignment
from scipy.ndimage import gaussian_filter
from skimage.transform import radon, iradon
from skimage.feature import peak_local_max


# =================== 01. Spectral Axes and Known Mixtures ====================

def spectral_phantom(modality="IR", seed=17, size=24, bands=48):
    rng=np.random.default_rng(seed)
    if modality=="IR":
        axis=np.linspace(900,1800,bands)
        centres=[1100,1550]
        unit="cm^-1"
    elif modality=="MSI":
        axis=np.linspace(100,900,bands)
        centres=[300,700]
        unit="m/z"
    else:
        raise ValueError("IR and MSI require independent channel definitions.")
    sigma=(axis[-1]-axis[0])/18
    basis=np.exp(-.5*((axis[:,None]-centres)/sigma)**2)
    y,x=np.indices((size,size))/size
    a=np.stack([np.exp(-12*((x-.3)**2+(y-.4)**2)),
                np.exp(-12*((x-.7)**2+(y-.65)**2))],axis=-1)
    clean=a@basis.T
    drift=.025+.02*(axis-axis[0])/(axis[-1]-axis[0])
    cube=clean+drift+rng.normal(0,.01,clean.shape)
    return cube,axis,unit,basis,a,drift


def baseline_correct(cube, axis):
    """Linear baseline using two edge bands at each end (teaching assumption)."""
    x=np.asarray(axis,float)
    if x.ndim!=1 or len(x)<5 or not np.all(np.diff(x)>0) or cube.shape[-1]!=len(x):
        raise ValueError("Expected increasing calibrated spectral axis.")
    left=cube[...,:2].mean(-1)
    right=cube[...,-2:].mean(-1)
    t=(x-x[:2].mean())/(x[-2:].mean()-x[:2].mean())
    return cube-left[...,None]*(1-t)-right[...,None]*t


def unmix(cube, basis):
    cube,basis=np.asarray(cube,float),np.asarray(basis,float)
    if basis.ndim!=2 or cube.shape[-1]!=basis.shape[0] or np.linalg.matrix_rank(basis)<basis.shape[1]:
        raise ValueError("Incompatible or rank-deficient spectral basis.")
    coeff=np.stack([nnls(basis,v)[0] for v in cube.reshape(-1,cube.shape[-1])])
    return coeff.reshape(*cube.shape[:-1],basis.shape[1])


def align_spectrum(values, measured_axis, target_axis):
    """Interpolate only in measured support; do not invent unmeasured bands."""
    x,t=np.asarray(measured_axis,float),np.asarray(target_axis,float)
    if (x.ndim != 1 or t.ndim != 1 or x.size < 2 or not t.size
            or not np.isfinite(x).all() or not np.isfinite(t).all()
            or not np.all(np.diff(x) > 0) or not np.all(np.diff(t) > 0)
            or t[0] < x[0] or t[-1] > x[-1]):
        raise ValueError("Non-monotonic calibration or target outside support.")
    v=np.asarray(values,float)
    if not v.ndim or not v.size or v.shape[-1] != len(x) or not np.isfinite(v).all():
        raise ValueError("Spectral axis mismatch.")
    aligned=np.stack([np.interp(t,x,z) for z in v.reshape(-1,len(x))])
    return aligned.reshape(*v.shape[:-1],len(t))


# ============== 02. Landmark Alignment in Physical Coordinates ===============

def fit_affine(source,target):
    source,target=np.asarray(source,float),np.asarray(target,float)
    if (source.shape != target.shape or source.ndim != 2
            or source.shape[1] not in (2, 3)
            or not np.isfinite(source).all() or not np.isfinite(target).all()):
        raise ValueError("Matched landmarks required.")
    design=np.column_stack([source,np.ones(len(source))])
    if np.linalg.matrix_rank(design)<design.shape[1]:
        raise ValueError("Degenerate landmark geometry.")
    return np.linalg.lstsq(design,target,rcond=None)[0]


def apply_affine(points, matrix):
    x=np.asarray(points,float)
    return np.column_stack([x,np.ones(len(x))])@matrix


# ============ 03. Limited-angle Volumes and Rare-object Matching =============

def volume_phantom(seed=17,size=32,count=5):
    rng=np.random.default_rng(seed)
    coords=[]
    while len(coords)<count:
        p=rng.integers(5,size-5,3)
        if all(np.linalg.norm(p-q)>6 for q in coords):
            coords.append(p)
    impulse=np.zeros((size,size,size),float)
    impulse[tuple(np.array(coords).T)]=1
    volume=gaussian_filter(impulse,1.2)
    return volume/volume.max(),np.array(coords)


def tilt_forward(volume, angles):
    """Parallel beam about z; each z slice is a separate 2D projection."""
    return np.stack([radon(plane,theta=angles,circle=False) for plane in volume])


def tilt_reconstruct(projections, angles, size):
    return np.stack([iradon(sino,theta=angles,circle=False,output_size=size,
                            filter_name="ramp") for sino in projections])


def detect_centres(volume, threshold):
    response=gaussian_filter(volume,.8)-gaussian_filter(volume,2.0)
    points=peak_local_max(response,min_distance=3,threshold_abs=threshold,
                          exclude_border=False)
    return points,response


def match_centres(reference,prediction,spacing,tolerance):
    """Maximise admissible one-to-one matches, then minimise physical distance."""
    r,p=np.asarray(reference,float).reshape(-1,3),np.asarray(prediction,float).reshape(-1,3)
    scale=np.asarray(spacing,float)
    if (scale.shape != (3,) or not np.isfinite(scale).all() or (scale <= 0).any()
            or not np.isfinite(tolerance) or tolerance <= 0
            or not np.isfinite(r).all() or not np.isfinite(p).all()):
        raise ValueError("Positive z/y/x pitch and tolerance required.")
    distance=np.linalg.norm((r[:,None]-p[None,:])*scale,axis=-1)
    valid=distance<=tolerance
    cost=np.where(valid,distance/(tolerance*(min(len(r),len(p))+1)),2.)
    i,j=linear_sum_assignment(cost)
    keep=valid[i,j]
    tp=int(keep.sum())
    return dict(tp=tp,fp=len(p)-tp,fn=len(r)-tp,
                precision=tp/len(p) if len(p) else np.nan,
                recall=tp/len(r) if len(r) else np.nan,
                mean_error=float(distance[i[keep],j[keep]].mean()) if tp else np.nan)

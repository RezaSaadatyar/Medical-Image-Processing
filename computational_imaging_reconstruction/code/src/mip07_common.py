# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Common synthetic references, independent split and current output utilities."""
from pathlib import Path
import json
import subprocess
import platform
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity
import matplotlib.pyplot as plt


# ================================ 01. Phantom ================================
def phantom(n=64, seed=0):
    """Dimensionless ellipse phantom with a small inserted positive target."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-1:1:complex(0, n), -1:1:complex(0, n)]
    a = 0.65 + rng.uniform(-.05, .05)
    b = .82 + rng.uniform(-.04, .04)
    image = .45 * ((x/a)**2 + (y/b)**2 <= 1)
    image += .25 * (((x+.2)/.19)**2 + ((y-.1)/.31)**2 <= 1)
    image -= .18 * (((x-.15)/.16)**2 + ((y+.22)/.22)**2 <= 1)
    lesion = (x-rng.uniform(.08,.23))**2 + (y-rng.uniform(.12,.28))**2 <= .08**2
    image += .22 * lesion
    return image.astype(np.float32), lesion


# ============================ 02. Independent Ids ============================
def independent_ids(n=48, seed=2026):
    """Split independent synthetic objects before degradation or view creation."""
    if n < 5:
        raise ValueError('At least five independent objects required')
    ids = np.random.default_rng(seed).permutation(np.arange(n))
    a, b = int(.6*n), int(.8*n)
    return {'train': ids[:a], 'validation': ids[a:b], 'test': ids[b:]}


# =============================== 03. Fidelity ================================
def fidelity(reference, estimate, lesion=None, data_range=1.0):
    """Image-domain metrics on matched arrays; fixed physical/display range."""
    r, x = np.asarray(reference, float), np.asarray(estimate, float)
    if r.shape != x.shape or not np.isfinite(r).all() or not np.isfinite(x).all():
        raise ValueError('Finite matched images required')
    mse = float(np.mean((r-x)**2)); den = float(np.sum(r*r))
    out = dict(rmse=np.sqrt(mse), nmse=float(np.sum((r-x)**2))/den if den else np.nan,
               psnr=10*np.log10(data_range**2/mse) if mse else np.inf,
               ssim=structural_similarity(r,x,data_range=data_range))
    edge_r = np.stack(np.gradient(r)); edge_x = np.stack(np.gradient(x))
    out['gradient_rmse'] = float(np.sqrt(np.mean((edge_r-edge_x)**2)))
    if lesion is not None:
        mask = np.asarray(lesion, bool)
        if mask.shape != r.shape or not mask.any():
            raise ValueError('Matched nonempty lesion mask required')
        out['target_bias'] = float(np.mean(x[mask]-r[mask]))
    return out


# =========================== 04. Relative Residual ===========================
def relative_residual(predicted, measured):
    p, y = np.asarray(predicted), np.asarray(measured)
    if p.shape != y.shape: raise ValueError('Measurement shapes differ')
    den = np.linalg.norm(y.ravel())
    return float(np.linalg.norm((p-y).ravel()) / den) if den else np.nan


# ============================== 05. Write Table ==============================
def write_table(folder, name, rows):
    path = Path(folder)/name
    temp = path.with_suffix('.csv.tmp')
    frame = pd.DataFrame(rows)
    frame.to_csv(temp, index=False)
    temp.replace(path)
    return frame


# ============================ 06. Write Metadata =============================
def write_metadata(folder, name, **metadata):
    path = Path(folder)/name
    try:
        revision = subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    versions = {}
    for package in ('numpy','scipy','pandas','scikit-image','scikit-learn','torch','h5py','matplotlib'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    base = dict(schema_version='1.0', code_revision=revision, source='synthetic',
                python_version=platform.python_version(), package_versions=versions,
                clinical_validation=False, **metadata)
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(base,indent=2,allow_nan=False)+'\n'); temp.replace(path)


# ============================== 07. Show Images ==============================
def show_images(images, titles, path, cmap='gray'):
    fig, axes = plt.subplots(1,len(images),figsize=(3.2*len(images),3),squeeze=False)
    for ax, im, title in zip(axes.ravel(),images,titles):
        ax.imshow(im,cmap=cmap); ax.set_title(title); ax.axis('off')
    fig.tight_layout(); fig.savefig(path,dpi=160); plt.show(); plt.close(fig)


# ============================ 08. Bootstrap Mean =============================
def bootstrap_mean(values, seed=2026, draws=1000):
    """Conditional case-level interval, not retraining uncertainty."""
    x=np.asarray(values,float); x=x[np.isfinite(x)]
    if len(x)<2: return np.nan,np.nan
    sims=np.random.default_rng(seed).choice(x,(draws,len(x)),replace=True).mean(1)
    return tuple(np.quantile(sims,[.025,.975]))

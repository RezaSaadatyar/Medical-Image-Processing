# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Physical slide geometry, lazy WSI inspection and budget-aware tissue QC."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.color import rgb2lab, lab2rgb
from PIL import Image

from pathology_preprocessing import tissue_mask, optical_density


# ==================== 01. Coordinates and Slide Metadata =====================

def level0_xy(xy, downsample):
    """Map level-local (x, y) pixel origins to integer level-zero origins."""
    xy = np.asarray(xy, dtype=float)
    ds = np.asarray(downsample, dtype=float)
    if xy.shape[-1] != 2 or not np.isfinite(xy).all() or (xy < 0).any():
        raise ValueError("Expected finite non-negative x/y coordinates.")
    if not np.isfinite(ds).all() or (ds <= 0).any():
        raise ValueError("Invalid downsample.")
    return np.rint(xy * ds).astype(np.int64)


def physical_xy(xy0, mpp):
    """Physical displacement from slide origin, in micrometres; unknown stays NaN."""
    xy0 = np.asarray(xy0, float)
    if mpp is None:
        return np.full_like(xy0, np.nan, dtype=float)
    pitch = np.asarray(mpp, float)
    if pitch.shape != (2,) or not np.isfinite(pitch).all() or (pitch <= 0).any():
        raise ValueError("MPP must be positive (x, y), or None.")
    return xy0 * pitch


def inspect_wsi(path):
    """Read metadata and bounded thumbnail; never materialise a whole WSI."""
    import openslide

    with openslide.OpenSlide(str(Path(path))) as slide:
        props = slide.properties
        try:
            mpp = (float(props["openslide.mpp-x"]), float(props["openslide.mpp-y"]))
            if not np.isfinite(mpp).all() or min(mpp) <= 0:
                mpp = None
        except (KeyError, ValueError, TypeError):
            mpp = None
        rows = [{"level": level, "width": w, "height": h,
                 "downsample": float(slide.level_downsamples[level]),
                 "mpp_x_level0": np.nan if mpp is None else mpp[0],
                 "mpp_y_level0": np.nan if mpp is None else mpp[1]}
                for level, (w, h) in enumerate(slide.level_dimensions)]
        thumb = np.asarray(slide.get_thumbnail((768, 768)).convert("RGB"))
    return pd.DataFrame(rows), thumb


def assert_group_disjoint(table, group="donor_id"):
    if table[group].isna().any() or table["split"].isna().any():
        raise ValueError("Missing grouping or partition information.")
    if (table.groupby(group)["split"].nunique() > 1).any():
        raise ValueError(f"{group} crosses partitions.")


# ================ 02. Tissue Tiling and Stain Representation =================

def tile_table(mask, size, stride, downsample=1., mpp=None):
    """Full tiles only; edge pixels excluded explicitly; x/y order throughout."""
    mask = np.asarray(mask, bool)
    if mask.ndim != 2 or size <= 0 or stride <= 0:
        raise ValueError("Expected a 2D mask and positive tile size/stride.")
    rows = []
    h, w = mask.shape
    for y in range(0, h - size + 1, stride):
        for x in range(0, w - size + 1, stride):
            xy0 = level0_xy([x, y], downsample)
            end = level0_xy([x + size, y + size], downsample)
            xy_um = physical_xy(xy0, mpp)
            rows.append(dict(x=x, y=y, x0=xy0[0], y0=xy0[1],
                             width0=end[0]-xy0[0], height0=end[1]-xy0[1],
                             x_um=xy_um[0], y_um=xy_um[1],
                             tissue_fraction=mask[y:y+size, x:x+size].mean()))
    return pd.DataFrame(rows)


def stain_concentrations(rgb, basis):
    """Non-negative optical-density fit to a supplied 3 by K stain basis."""
    from scipy.optimize import nnls

    basis = np.asarray(basis, float)
    if basis.ndim != 2 or basis.shape[0] != 3 or np.linalg.matrix_rank(basis) < basis.shape[1]:
        raise ValueError("Stain basis must be identifiable and have three rows.")
    od = optical_density(rgb)
    values = np.stack([nnls(basis, v)[0] for v in od.reshape(-1, 3)])
    return values.reshape(*od.shape[:-1], basis.shape[1])


def fit_colour_reference(images):
    """Pass Training images only. Return CIELAB tissue mean and SD."""
    pixels = [rgb2lab(rgb)[tissue_mask(rgb)] for rgb in images]
    pixels = [p for p in pixels if len(p)]
    if not pixels:
        raise ValueError("No training tissue pixels.")
    x = np.concatenate(pixels)
    return np.stack([x.mean(0), np.maximum(x.std(0), 1e-3)])


def transfer_colour(rgb, reference):
    lab = rgb2lab(rgb)
    mask = tissue_mask(rgb)
    if mask.sum() < 10:
        return rgb.copy(), False
    values = lab[mask]
    lab[mask] = (values-values.mean(0))/np.maximum(values.std(0),1e-3)*reference[1]+reference[0]
    out = rgb.copy()
    out[mask] = np.rint(np.clip(lab2rgb(lab)[mask],0,1)*255).astype(np.uint8)
    return out, True


def qc_scores(rgb):
    """Algorithmic proxies, not expert artefact annotations."""
    x = np.asarray(rgb, float)/255.
    grey = x.mean(-1)
    return {"tissue_fraction": float(tissue_mask(rgb).mean()),
            "focus_proxy": float(ndi.laplace(grey).var()),
            "saturated_fraction": float(((x.min(-1)<.02)|(x.max(-1)>.98)).mean()),
            "dark_fraction": float((grey<.15).mean()),
            "blue_ink_proxy": float(((x[...,2]>.5)&(x[...,0]<.25)&(x[...,1]<.4)).mean())}


# ====================== 03. Offline Adaptive Selection =======================

def low_resolution_features(rgb, tiles, size, shrink=4):
    """Only overview pixels enter a selection policy; no hidden reference labels."""
    im = Image.fromarray(rgb)
    thumb = np.asarray(im.resize((im.width//shrink, im.height//shrink),
                                 Image.Resampling.BILINEAR))
    rows = []
    for row in tiles.itertuples():
        x, y = row.x//shrink, row.y//shrink
        crop = thumb[y:y+size//shrink, x:x+size//shrink]
        if not crop.size:
            raise ValueError("Empty overview tile.")
        od = optical_density(crop)
        rows.append([od.mean(), od.std(), tissue_mask(crop).mean(),
                     ndi.laplace(crop.mean(-1)/255.).var()])
    return np.asarray(rows)


def select_budget(features, budget, policy, seed=17, estimator=None):
    """Select exactly min(budget, n) unique candidate indices."""
    x = np.asarray(features)
    if x.ndim != 2 or budget < 1 or not len(x):
        raise ValueError("Invalid candidate matrix or budget.")
    k = min(budget, len(x))
    if policy == "uniform":
        return np.linspace(0, len(x)-1, k, dtype=int)
    if policy == "random":
        return np.random.default_rng(seed).choice(len(x), k, replace=False)
    if policy == "heuristic":
        scores = x[:, 1] * x[:, 2]
    elif policy == "learned" and estimator is not None:
        scores = estimator.predict_proba(x)[:, 1]
    else:
        raise ValueError("Unknown policy or missing Training-fitted estimator.")
    return np.argsort(-scores, kind="stable")[:k]


# ====================== 04. Lazy Real Slide Tile Reading ======================
def read_wsi_tiles(path, level=0, size=96, stride=96, budget=32):
    """Bounded overview-guided tile reads; private local source, no labels."""
    import openslide

    if min(size,stride,budget)<1:
        raise ValueError("Positive tile size, stride and read budget required.")
    rows, tiles = [], []
    with openslide.OpenSlide(str(Path(path))) as slide:
        if not 0 <= level < slide.level_count:
            raise ValueError("Requested WSI level is unavailable.")
        w,h = slide.level_dimensions[level]
        ds = float(slide.level_downsamples[level])
        try:
            pitch = (float(slide.properties["openslide.mpp-x"]),
                     float(slide.properties["openslide.mpp-y"]))
            if not np.isfinite(pitch).all() or min(pitch)<=0:
                pitch=None
        except (KeyError,ValueError,TypeError):
            pitch=None
        thumb=np.asarray(slide.get_thumbnail((768,768)).convert("RGB"))
        overview=tissue_mask(thumb)
        # Map selected thumbnail tissue points to full-tile grid locations.
        yy,xx=np.where(overview)
        if not len(xx) or w<size or h<size:
            return pd.DataFrame(), []
        gx=np.floor((xx+.5)*w/thumb.shape[1]/stride).astype(int)*stride
        gy=np.floor((yy+.5)*h/thumb.shape[0]/stride).astype(int)*stride
        candidates=np.unique(np.column_stack([gx,gy]),axis=0)
        candidates=candidates[(candidates[:,0]+size<=w)&(candidates[:,1]+size<=h)]
        if not len(candidates):
            return pd.DataFrame(), []
        indices=np.linspace(0,len(candidates)-1,min(budget,len(candidates)),dtype=int)
        for j,(x,y) in enumerate(candidates[indices]):
            x0,y0=level0_xy([x,y],ds)
            rgba=np.asarray(slide.read_region((int(x0),int(y0)),level,(size,size)))
            if rgba.shape!=(size,size,4):
                raise ValueError("Unexpected OpenSlide region dimensions.")
            alpha=rgba[...,3]
            rgb=np.where(alpha[...,None]>0,rgba[...,:3],255).astype(np.uint8)
            end=level0_xy([x+size,y+size],ds)
            physical=physical_xy([x0,y0],pitch)
            rows.append(dict(tile_id=f"local-wsi-{j}",level=level,x0=x0,y0=y0,
                             width0=end[0]-x0,height0=end[1]-y0,
                             mpp_x=np.nan if pitch is None else pitch[0],
                             mpp_y=np.nan if pitch is None else pitch[1],
                             x_um=physical[0],y_um=physical[1],downsample=ds,
                             valid_fraction=float((alpha>0).mean()),
                             coordinate_frame="OpenSlide level-zero xy",
                             annotation="unlabelled local source",**qc_scores(rgb)))
            tiles.append(rgb)
    return pd.DataFrame(rows),tiles

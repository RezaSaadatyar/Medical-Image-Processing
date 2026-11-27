# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Synthetic slide exercises and training-fitted stain normalisation."""

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2lab,lab2rgb

from pathology_config import SEED
from pathology_data import read_patch

# =============== 01. Tissue Mask, Pyramid and Patch Extraction ===============
def optical_density(rgb):
    return -np.log((np.asarray(rgb,np.float32)+1.)/256.)

def tissue_mask(rgb):
    od=optical_density(rgb)
    mask=(od.mean(-1)>.15)&(od.max(-1)-od.min(-1)>.08)
    return ndi.binary_closing(mask,iterations=2)

def synthetic_slide(seed=SEED):
    rng=np.random.default_rng(seed)
    y,x=np.indices((512,768))
    tissue=((x-380)/315)**2+((y-250)/200)**2<1
    rgb=np.full((*tissue.shape,3),245.,dtype=np.float32)
    rgb[tissue]=[224,164,190]
    for _ in range(1800):
        a,b=rng.integers(0,512),rng.integers(0,768)
        if tissue[a,b]:
            region=(slice(max(0,a-2),a+3),slice(max(0,b-2),b+3))
            rgb[region]=[86,48,132]
    return np.clip(rgb+rng.normal(0,3,rgb.shape),0,255).astype(np.uint8)

def pyramid(rgb):
    im=Image.fromarray(rgb)
    return [np.asarray(im.resize((max(1,im.width//s),max(1,im.height//s)),
                                  Image.Resampling.BILINEAR)) for s in (1,2,4,8)]

def tile_coordinates(mask,size=96,stride=96,min_tissue=.5):
    h,w=mask.shape
    return [(x,y,float(mask[y:y+size,x:x+size].mean()))
            for y in range(0,h-size+1,stride) for x in range(0,w-size+1,stride)
            if mask[y:y+size,x:x+size].mean()>=min_tissue]

# ============== 02. Train-Only Reinhard-Style Colour Statistics ==============
def fit_stain(cache,train):
    rng=np.random.default_rng(SEED)
    pixels=[]
    for patch in rng.choice(train.patch_id.to_numpy(),size=min(256,len(train)),replace=False):
        rgb=read_patch(cache,patch)
        lab=rgb2lab(rgb)
        selected=lab[tissue_mask(rgb)]
        if len(selected):
            pixels.append(selected[rng.choice(len(selected),size=min(256,len(selected)),replace=False)])
    if not pixels:
        raise ValueError("No Training tissue pixels.")
    x=np.concatenate(pixels)
    return np.stack([x.mean(0),np.maximum(x.std(0),1e-3)])

def normalise_stain(rgb,reference):
    lab=rgb2lab(rgb)
    mask=tissue_mask(rgb)
    if mask.sum()<10:
        return rgb.copy()
    x=lab[mask]
    lab[mask]=(x-x.mean(0))/np.maximum(x.std(0),1e-3)*reference[1]+reference[0]
    return np.rint(np.clip(lab2rgb(lab),0,1)*255).astype(np.uint8)

def stain_shift(rgb):
    od=optical_density(rgb)*np.array([1.25,.85,1.15],np.float32)
    return np.clip(np.rint(256*np.exp(-od)-1),0,255).astype(np.uint8)

def od_features(rgb):
    od=optical_density(rgb).reshape(-1,3)
    return np.concatenate([od.mean(0),od.std(0),np.quantile(od,[.1,.5,.9],axis=0).ravel(),
                           [tissue_mask(rgb).mean()]]).astype(np.float32)

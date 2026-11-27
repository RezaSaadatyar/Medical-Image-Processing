# ==================== Presented by: Reza Saadatyar (2026) ====================
"""MONAI segmentation models and common training/inference representations."""

import numpy as np
import torch
from monai.networks.nets import UNet, UNETR
from monai.inferers import sliding_window_inference

from volume_config import MODELS, PATCH, SLICES_PER_CASE, PATCHES_PER_CASE

# =========================== 01. Model Definitions ===========================
def build_model(name):
    if name not in MODELS:
        raise ValueError(name)
    if name in ("unet_2d","unet_25d"):
        return UNet(spatial_dims=2,in_channels=1 if name=="unet_2d" else 3,
                    out_channels=2,channels=(16,32,64,128),
                    strides=(2,2,2),num_res_units=2)
    if name=="unet_3d":
        return UNet(spatial_dims=3,in_channels=1,out_channels=2,
                    channels=(8,16,32,64),strides=(2,2,2),num_res_units=2)
    # Compact UNETR, trained from scratch; no foundation-model claim.
    return UNETR(in_channels=1,out_channels=2,img_size=PATCH,
                 feature_size=8,hidden_size=96,mlp_dim=192,num_heads=4,
                 norm_name="instance",res_block=True,dropout_rate=0.)

# ================== 02. Slice Context and Training Samples ===================
def slice_input(volume,z,name):
    if name=="unet_2d":
        return volume[z][None]
    if name=="unet_25d":
        indices=np.clip(np.array([z-1,z,z+1]),0,volume.shape[0]-1)
        return volume[indices]
    raise ValueError(name)

def patch_start(shape,patch,centre):
    return tuple(int(np.clip(c-n//2,0,s-n)) for s,n,c in zip(shape,patch,centre))

def training_samples(name,x,y,rng):
    """Use annotations only for Training sample selection, not inference."""
    if name in ("unet_2d","unet_25d"):
        positive=np.flatnonzero(y.any(axis=(1,2)))
        if not len(positive):
            raise ValueError("No foreground slices in Training case.")
        indices=np.concatenate([rng.choice(positive,SLICES_PER_CASE//2,replace=True),
                                rng.integers(0,len(x),SLICES_PER_CASE//2)])
        rng.shuffle(indices)
        for z in indices:
            yield slice_input(x,z,name),y[z]
        return
    foreground=np.argwhere(y>0)
    if not len(foreground):
        raise ValueError("No foreground voxels in Training case.")
    for i in range(PATCHES_PER_CASE):
        centre=(foreground[rng.integers(len(foreground))] if i<PATCHES_PER_CASE//2
                else [rng.integers(n) for n in x.shape])
        start=patch_start(x.shape,PATCH,centre)
        sl=tuple(slice(a,a+n) for a,n in zip(start,PATCH))
        yield x[sl][None],y[sl]

# ========================= 03. Full-Volume Inference =========================
@torch.inference_mode()
def infer_volume(model,name,volume,device):
    model.eval()
    if name in ("unet_2d","unet_25d"):
        pieces=[]
        for start in range(0,len(volume),8):
            x=np.stack([slice_input(volume,z,name)
                        for z in range(start,min(start+8,len(volume)))])
            logits=model(torch.from_numpy(x).float().to(device))
            pieces.append(logits.argmax(1).cpu().numpy().astype(np.uint8))
        return np.concatenate(pieces,axis=0)
    x=torch.from_numpy(volume).float()[None,None]
    logits=sliding_window_inference(x,PATCH,1,model,overlap=.5,
                                   mode="gaussian",sw_device=device,device="cpu")
    return logits.argmax(1)[0].numpy().astype(np.uint8)

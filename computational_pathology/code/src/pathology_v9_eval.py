# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Shared patch descriptors, batch construction and optional licensed encoders."""

import numpy as np
import torch
from skimage.feature import hog
from PIL import Image


# ============== 01. Shared Synthetic Patch and Batch Interfaces ==============

def patch_features(arr):
    rows=[]
    for image in arr:
        grey=image.mean(0)
        rows.append(np.r_[image.mean((1,2)),image.std((1,2)),
                          hog(grey,orientations=9,pixels_per_cell=(8,8),
                              cells_per_block=(2,2),feature_vector=True)])
    return np.stack(rows)


def batches(inputs,y,batch=16,shuffle=False):
    order=np.random.default_rng(17).permutation(len(y)) if shuffle else np.arange(len(y))
    return [([torch.from_numpy(x[idx]) for x in inputs],torch.from_numpy(y[idx]))
            for idx in (order[start:start+batch] for start in range(0,len(order),batch))]


def ece(labels,scores,bins=10):
    """Equal-width bins, including score 1 in the final bin."""
    y,p=np.asarray(labels,float),np.asarray(scores,float)
    if y.shape!=p.shape or not len(y) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError("Invalid probability evidence.")
    index=np.minimum((p*bins).astype(int),bins-1)
    return float(sum(np.mean(index==k)*abs(y[index==k].mean()-p[index==k].mean())
                     for k in range(bins) if np.any(index==k)))


# ================ 02. Optional Authorised Specialist Encoders ================

def load_foundation(name,device):
    """Load only explicitly requested publisher weights; caller must verify terms."""
    if name=="uni":
        import timm
        from timm.data import resolve_data_config, create_transform

        model=timm.create_model("hf-hub:MahmoodLab/UNI",pretrained=True,
                                init_values=1e-5,dynamic_img_size=True)
        transform=create_transform(**resolve_data_config(model.pretrained_cfg,model=model),
                                   is_training=False)
        encode=lambda m,x:m(x)
    elif name=="conch":
        from huggingface_hub import get_token
        from conch.open_clip_custom import create_model_from_pretrained

        token=get_token()
        if not token:
            raise RuntimeError("Authenticate privately after obtaining CONCH access.")
        model,transform=create_model_from_pretrained(
            "conch_ViT-B-16","hf_hub:MahmoodLab/conch",hf_auth_token=token)
        encode=lambda m,x:m.encode_image(x,proj_contrast=False,normalize=False)
    else:
        raise ValueError("Choose uni or conch; no silent proxy substitution.")
    model=model.to(device).eval()
    model.requires_grad_(False)
    return model,transform,encode


@torch.inference_mode()
def extract_foundation(model,transform,encode,cache,table,device,batch=16):
    from pathology_data import read_patch

    if table.patch_id.duplicated().any():
        raise ValueError("Duplicate patch identifiers.")
    parts=[]
    for start in range(0,len(table),batch):
        ids=table.patch_id.iloc[start:start+batch]
        x=torch.stack([transform(Image.fromarray(read_patch(cache,k))) for k in ids]).to(device)
        z=encode(model,x)
        if z.ndim!=2 or len(z)!=len(ids) or not torch.isfinite(z).all():
            raise ValueError("Unexpected specialist embedding interface.")
        parts.append(z.float().cpu().numpy())
    return np.concatenate(parts)

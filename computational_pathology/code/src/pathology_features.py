# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Fixed patch embeddings and private split-specific feature handoffs."""

import numpy as np
import torch

from pathology_config import BAG_SIZE
from pathology_data import read_patch
from pathology_preprocessing import normalise_stain, stain_shift, od_features
from pathology_models import frozen_encoder,encoder_input

# ======================= 01. Frozen Feature Extraction =======================
@torch.inference_mode()
def extract_features(cache,table,split,device,condition="clean"):
    if condition not in ("clean","shift"):
        raise ValueError(condition)
    if not table.split.eq(split).all():
        raise ValueError("Split mismatch.")
    reference=np.load(cache/"features"/"stain_reference.npy",allow_pickle=False)
    model=frozen_encoder(device)
    raw,norm,od=[],[],[]
    ids=table.patch_id.to_numpy(dtype=str)
    for start in range(0,len(ids),32):
        rgb=[read_patch(cache,k) for k in ids[start:start+32]]
        if condition=="shift":
            rgb=[stain_shift(x) for x in rgb]
        rgb=np.stack(rgb)
        od.extend(od_features(x) for x in rgb)
        normalised=np.stack([normalise_stain(x,reference) for x in rgb])
        raw.append(model(encoder_input(rgb,device)).cpu().numpy())
        norm.append(model(encoder_input(normalised,device)).cpu().numpy())
    target=cache/"features"/f"{split}_{condition}.npz"
    temp=target.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f,ids=ids,raw=np.concatenate(raw),
                            stain=np.concatenate(norm),od=np.stack(od))
    temp.replace(target)
    del model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return target

def load_features(cache,table,split,condition="clean"):
    path=cache/"features"/f"{split}_{condition}.npz"
    if not path.is_file():
        raise FileNotFoundError("Generate the named features in the producing notebook: "+str(path))
    with np.load(path,allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    if len(set(data["ids"]))!=len(data["ids"]) or set(data["ids"])!=set(table.patch_id):
        raise ValueError("Feature identities differ from the current partition.")
    indices={k:i for i,k in enumerate(data["ids"])}
    order=[indices[k] for k in table.patch_id]
    arrays={k:data[k][order] for k in ("raw","stain","od")}
    if any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Non-finite embeddings.")
    return arrays

# ========== 02. Build Matched Bags Without Instance Labels as Input ==========
def bag_arrays(table,features):
    if len(table)!=len(features):
        raise ValueError("Feature and row count mismatch.")
    x,y,ids,patients=[],[],[],[]
    for key,g in table.reset_index(drop=True).groupby("bag_id",sort=True):
        g=g.sort_values("instance")
        if len(g)!=BAG_SIZE or g.bag_label.nunique()!=1:
            raise ValueError("Invalid bag.")
        x.append(features[g.index])
        y.append(int(g.bag_label.iloc[0]))
        ids.append(key)
        patients.append(g.patient.iloc[0])
    return np.stack(x).astype(np.float32),np.asarray(y),ids,patients

# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Native-grid scoring, inference resource measurements and stress tests."""

from time import perf_counter

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter

from volume_data import load_prepared, native_prediction, spacing_mm
from volume_metrics import metrics
from volume_models import infer_volume
from volume_training import restore_model

# ==================== 01. Fixed Image-Only Perturbations =====================
def perturb(volume,condition):
    if condition=="clean":
        return volume
    if condition=="contrast_08":
        return np.clip(.8*volume+.1,0,1).astype(np.float32)
    if condition=="blur_1":
        return gaussian_filter(volume,1.).astype(np.float32)
    raise ValueError(condition)

# ======================== 02. Matched Case Evaluation ========================
def evaluate_model(name,cache,rows,device,condition="clean"):
    model=restore_model(name,cache,device)
    parameters=sum(p.numel() for p in model.parameters())
    records=[]
    for row in rows:
        x,y,affine=load_prepared(cache,row)
        x=perturb(x,condition)
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        started=perf_counter()
        pred=infer_volume(model,name,x,device)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
            peak=torch.cuda.max_memory_allocated(device)/1e6
        else:
            peak=np.nan
        elapsed=perf_counter()-started
        # Prepared masks are z,y,x; reverse physical spacings accordingly.
        prepared=metrics(y,pred,spacing_mm(affine)[::-1])
        native_label=nib.load(cache/row["label"])
        native=native_prediction(pred,affine,native_label)
        reference=np.asarray(native_label.dataobj)
        values=metrics(reference,native,spacing_mm(native_label.affine))
        records.append({"model":name,"case_id":row["case_id"],"split":row["split"],
                        "condition":condition,"parameters":parameters,
                        "inference_seconds":elapsed,"peak_gpu_mb":peak,
                        "prepared_dice":prepared["dice"],**values})
        print(name,row["case_id"],"native Dice:",round(values["dice"],4))
    del model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return pd.DataFrame(records)

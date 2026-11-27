# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Train-only supervised fitting and native-grid Validation checkpoint selection."""

from time import perf_counter

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from monai.losses import DiceCELoss

from volume_config import EPOCHS, LR, SEED, protocol, seed_everything
from volume_data import load_prepared, native_prediction
from volume_models import build_model, training_samples, infer_volume

# ======================== 01. Native-Grid Validation =========================
def native_dice(cache,row,model,name,device):
    x,_,affine=load_prepared(cache,row)
    prediction=infer_volume(model,name,x,device)
    label=nib.load(cache/row["label"])
    native=native_prediction(prediction,affine,label).astype(bool)
    truth=np.asarray(label.dataobj)>0
    return float(2*np.count_nonzero(native&truth)/(native.sum()+truth.sum()))

# ======================== 02. Fixed Training Schedule ========================
def fit_model(name,cache,train_rows,val_rows,device):
    if not train_rows or not val_rows:
        raise ValueError("Training and Validation must be nonempty.")
    seed_everything()
    rng=np.random.default_rng(SEED)
    model=build_model(name).to(device)
    optimiser=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
    loss_fn=DiceCELoss(to_onehot_y=True,softmax=True,include_background=False)
    batch_size=4 if name in ("unet_2d","unet_25d") else 1
    best=-np.inf
    checkpoint=cache/"checkpoints"/f"{name}.pt"
    history=[]
    for epoch in range(1,EPOCHS+1):
        model.train()
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        started=perf_counter()
        loss_sum,seen=0.,0
        for index in rng.permutation(len(train_rows)):
            x,y,_=load_prepared(cache,train_rows[int(index)])
            samples=list(training_samples(name,x,y,rng))
            for start in range(0,len(samples),batch_size):
                batch=samples[start:start+batch_size]
                inputs=torch.from_numpy(np.stack([a for a,b in batch])).float().to(device)
                target=torch.from_numpy(np.stack([b for a,b in batch])).long()[:,None].to(device)
                optimiser.zero_grad(set_to_none=True)
                loss=loss_fn(model(inputs),target)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite segmentation loss.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimiser.step()
                loss_sum+=loss.item()*len(batch)
                seen+=len(batch)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
            peak=torch.cuda.max_memory_allocated(device)/1e6
        else:
            peak=np.nan
        elapsed=perf_counter()-started
        values=[native_dice(cache,row,model,name,device) for row in val_rows]
        score=float(np.mean(values))
        history.append({"model":name,"epoch":epoch,"training_loss":loss_sum/seen,
                        "validation_native_dice":score,"training_seconds":elapsed,
                        "training_peak_gpu_mb":peak,"training_samples":seen})
        print(name,epoch,"Validation native Dice:",round(score,4))
        if score>best:
            best=score
            temp=checkpoint.with_suffix(".tmp")
            torch.save({"model":name,"protocol":protocol(),"epoch":epoch,
                        "state_dict":model.state_dict()},temp)
            temp.replace(checkpoint)
    if not np.isfinite(best):
        raise RuntimeError("No valid checkpoint selected.")
    del model,optimiser
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return pd.DataFrame(history)

def restore_model(name,cache,device):
    path=cache/"checkpoints"/f"{name}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Run the producing notebook or restore {path}.")
    obj=torch.load(path,map_location="cpu",weights_only=True)
    if obj["model"]!=name or obj["protocol"]!=protocol():
        raise ValueError("Checkpoint protocol differs.")
    model=build_model(name)
    model.load_state_dict(obj["state_dict"])
    return model.to(device).eval()

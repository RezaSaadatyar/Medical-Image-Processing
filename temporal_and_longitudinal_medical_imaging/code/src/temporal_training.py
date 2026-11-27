# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Train-only EF regression, Validation checkpoint selection and prediction."""

from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from temporal_config import EPOCHS,LR,protocol,seed_everything
from temporal_data import loader
from temporal_models import build_model

# ====================== 01. Matched Prediction Records =======================
@torch.inference_mode()
def predict(model,name,cache,rows,device,condition="clean"):
    model.eval()
    records=[]
    for x,y,ids in loader(cache,rows,condition=condition):
        estimates=model(x.to(device)).cpu().numpy()*100
        records.extend({"model":name,"patient_id":patient,"reference_ef":float(ref*100),
                        "prediction_ef":float(estimate),"condition":condition}
                       for patient,ref,estimate in zip(ids,y.numpy(),estimates))
    return pd.DataFrame(records)

def mean_prediction(mean,rows,condition="clean"):
    return pd.DataFrame([{"model":"train_mean","patient_id":r["patient_id"],
                         "reference_ef":r["ef"],"prediction_ef":mean,
                         "condition":condition} for r in rows])

# =============== 02. Fit on Training and Select on Validation ================
def fit_model(name,cache,train_rows,val_rows,device):
    seed_everything()
    model=build_model(name).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
    criterion=nn.SmoothL1Loss(beta=.1)
    train_loader=loader(cache,train_rows,shuffle=True)
    best=np.inf
    history=[]
    path=cache/"checkpoints"/f"{name}.pt"
    for epoch in range(1,EPOCHS+1):
        model.train()
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        started=perf_counter()
        total,seen=0.,0
        for x,y,_ in train_loader:
            opt.zero_grad(set_to_none=True)
            loss=criterion(model(x.to(device)),y.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total+=loss.item()*len(y)
            seen+=len(y)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        elapsed=perf_counter()-started
        val=predict(model,name,cache,val_rows,device)
        score=float(np.abs(val.reference_ef-val.prediction_ef).mean())
        history.append({"model":name,"epoch":epoch,"training_loss":total/seen,
                        "validation_mae_pp":score,"training_seconds":elapsed})
        print(name,epoch,"Validation MAE (pp):",round(score,3))
        if score<best:
            best=score
            temp=path.with_suffix(".tmp")
            torch.save({"model":name,"protocol":protocol(),"epoch":epoch,
                        "state_dict":model.state_dict()},temp)
            temp.replace(path)
    if not np.isfinite(best):
        raise RuntimeError("No valid Validation checkpoint.")
    del model,opt
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return pd.DataFrame(history)

def restore_model(name,cache,device):
    path=cache/"checkpoints"/f"{name}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Restore the selected checkpoint: {path}")
    obj=torch.load(path,map_location="cpu",weights_only=True)
    if obj["model"]!=name or obj["protocol"]!=protocol():
        raise ValueError("Checkpoint differs from current protocol.")
    model=build_model(name)
    model.load_state_dict(obj["state_dict"])
    return model.to(device).eval()

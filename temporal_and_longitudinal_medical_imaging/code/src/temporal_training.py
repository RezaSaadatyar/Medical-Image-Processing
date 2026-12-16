# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Train-only EF regression, Validation checkpoint selection and prediction."""

from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from temporal_config import checkpoint_directory, EPOCHS,LR,protocol,seed_everything
from temporal_data import loader
from temporal_models import build_model
from temporal_core import seed_all, select_metrics, optimizer_for, train_task, file_hash, preview_panels
from temporal_core import require_development_groups
from temporal_metrics import metrics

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
def fit_model(name,cache,train_rows,val_rows,device,*,options=None, model=None, optimizer=None):
    if any(row["split"] != "train" for row in train_rows) or any(row["split"] != "val" for row in val_rows):
        raise ValueError("Expected the declared Training and Validation partitions.")
    require_development_groups(((row["patient_id"], row["split"]) for row in (*train_rows, *val_rows)),
                               "Patient")
    cfg = dict(options or {})
    seed = cfg.get("seed", 17)
    names=select_metrics(cfg,("mae_pp","rmse_pp","bias_pp","r2"),"mae_pp")
    if model is None:
        seed_all(seed)
        model = build_model(name,**cfg.get("model_kwargs",{})).to(device)
    opt = optimizer if optimizer is not None else optimizer_for(model,cfg,LR,1e-4)
    loss_name=cfg.get("loss","smooth_l1")
    criterion={"smooth_l1":nn.SmoothL1Loss(beta=cfg.get("beta",.1)),"mse":nn.MSELoss(),"mae":nn.L1Loss()}[loss_name]
    train_loader=loader(cache,train_rows,shuffle=True,batch=cfg.get("batch",8),seed=seed)
    def train_epoch(update,epoch,rng):
        total=seen=0
        for x,y,_ in train_loader:
            x,y=x.to(device),y.to(device)
            total+=update(lambda:criterion(model(x),y))*len(y);seen+=len(y)
        return total/seen
    def evaluate(split):
        rows=train_rows if split=="train" else val_rows
        total=seen=0;ref=[];pred=[]
        for x,y,_ in loader(cache,rows,batch=cfg.get("batch",8)):
            y=y.to(device);z=model(x.to(device));total+=float(criterion(z,y))*len(y);seen+=len(y)
            ref.extend(y.cpu().numpy()*100);pred.extend(z.cpu().numpy()*100)
        return total/seen,metrics(ref,pred)
    # Private cine images are never written into publishable stage outputs.
    from core.training_config import preview_examples
    preview_selection, _ = preview_examples(len(val_rows), cfg, None)
    def preview(m, epoch):
        for index in preview_selection:
            x,y,_=next(iter(loader(cache,val_rows[index:index+1],batch=1)))
            m.eval()
            with torch.no_grad():p=float(m(x.to(device))[0])*100
            preview_panels([x[0,0,0],x[0,x.shape[1]//2,0],x[0,-1,0]],["First","Middle","Last"],
                           f"{name} | epoch {epoch} | reference EF {float(y[0])*100:.1f}, prediction {p:.1f}",
                           figsize=cfg.get("preview_figsize"))
    history=train_task(model,opt,device,checkpoint_directory(cache)/f"{name}.pt",cfg,epochs=EPOCHS,seed=seed,
        identity=dict(model=name,protocol=protocol(),rows=[(r,file_hash(cache/"prepared"/r["file"])) for r in [*train_rows,*val_rows]]),
        names=names,monitor="mae_pp",mode="min",train_epoch=train_epoch,evaluate=evaluate,preview=preview,
        best_metadata=dict(model=name,protocol=protocol(),model_kwargs=cfg.get("model_kwargs",{})),loaders=(train_loader,))
    return history.assign(model=name,training_loss=history.train_loss,validation_mae_pp=history.val_mae_pp)

def restore_model(name,cache,device):
    path=checkpoint_directory(cache)/f"{name}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Restore the selected checkpoint: {path}")
    obj=torch.load(path,map_location="cpu",weights_only=True)
    if obj["model"]!=name or obj["protocol"]!=protocol():
        raise ValueError("Checkpoint differs from current protocol.")
    model=build_model(name,**obj.get("model_kwargs",{}))
    model.load_state_dict(obj["state_dict"])
    return model.to(device).eval()



def score_cine_candidate(name, cache, rows, device, *, training_mean=None, conditions=("clean",)):
    """Score one frozen EF model or the Train-only mean on each declared condition."""
    if name == "train_mean":
        if training_mean is None:
            raise ValueError("The baseline requires the Training EF mean.")
        return pd.concat([mean_prediction(training_mean, rows, c) for c in conditions], ignore_index=True)
    model = restore_model(name, cache, device)
    return pd.concat([predict(model, name, cache, rows, device, c)
                      for c in conditions], ignore_index=True)


def preview_test_cine(cache, rows, predictions, name, *, figsize=(9, 3)):
    """Display a matched clean Test clip with its EF estimates in the private runtime."""
    from temporal_data import load_clip

    row = rows[0]
    record = predictions[predictions.model.eq(name) & predictions.patient_id.eq(row["patient_id"])]
    if row["split"] != "test" or len(record) != 1:
        raise ValueError("Expected one matching held-out cine prediction.")
    record = record.iloc[0]
    frames = load_clip(cache, row)
    preview_panels([frames[0], frames[len(frames) // 2], frames[-1]],
                   ["First input frame", "Middle input frame", "Last input frame"],
                   f"{name} | Test | reference EF {record.reference_ef:.1f}% | prediction {record.prediction_ef:.1f}%",
                   figsize=figsize)

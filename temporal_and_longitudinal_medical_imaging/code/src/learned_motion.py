# ==================== Presented by: Reza Saadatyar (2026) =====================
"""Small supervised flow baseline for independently generated image pairs."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from temporal_core import seed_all, fingerprint, select_metrics, optimizer_for, train_task, preview_panels
from temporal_models import norm_layer
from pathlib import Path
from motion import known_pair, block_flow, farneback, field_metrics, jacobian

class DenseFlowCNN(nn.Module):
    """Two-frame input; forward x/y displacement in pixels."""
    def __init__(self,channels=(24,32,32),normalization="none",dropout=0.):
        super().__init__()
        layers=[];previous=2
        for width in channels:
            layers.append(nn.Conv2d(previous,width,5,padding=2))
            if normalization!="none":layers.append(norm_layer(width,2,normalization))
            layers.append(nn.ReLU())
            if dropout:layers.append(nn.Dropout2d(dropout))
            previous=width
        self.net=nn.Sequential(*layers,nn.Conv2d(previous,2,3,padding=1))
    def forward(self,x):
        return self.net(x)

def pairs(seeds):
    return [(kind,seed,*known_pair(kind,seed=seed))
            for seed in seeds for kind in ("translation","rotation","shear","contrast")]

def fit_and_compare(device,checkpoint,epochs=5,*,options=None,output_dir=None):
    """Independent generator seeds; known transformations remain a limited domain."""
    cfg=dict(options or {});seed=cfg.get("seed",62);seed_all(seed)
    train=pairs(range(100,112)); val=pairs(range(200,204)); test=pairs(range(300,304))
    model=DenseFlowCNN(**cfg.get("model_kwargs",{})).to(device)
    opt=optimizer_for(model,cfg,.002)
    def tensors(row):
        _,_,a,b,ref,valid=row
        x=torch.tensor(np.stack([a,b])[None],dtype=torch.float32,device=device)
        r=torch.tensor(ref.transpose(2,0,1)[None],dtype=torch.float32,device=device)
        v=torch.tensor(valid[None],device=device)
        return x,r,v
    def loss(row):
        x,r,v=tensors(row)
        return ((model(x)-r).square().sum(1)+1e-6).sqrt()[v].mean()
    names=select_metrics(cfg,("epe","angular_deg","coverage","objective_epe"),"objective_epe")
    def train_epoch(update,epoch,rng):
        return float(np.mean([update(lambda:loss(train[i])) for i in rng.permutation(len(train))]))
    def evaluate(split):
        items=train if split=="train" else val
        vals=[];losses=[]
        for row in items:
            _,_,a,b,ref,valid=row;x,_,_=tensors(row)
            estimate=model(x)[0].cpu().numpy().transpose(1,2,0)
            vals.append(field_metrics(estimate,ref,valid));losses.append(float(loss(row)))
        return np.mean(losses),dict(pd.DataFrame(vals).mean().to_dict(),objective_epe=float(np.mean(losses)))
    from core.training_config import preview_examples, preview_path
    preview_selection, figure_dir = preview_examples(len(val), cfg, output_dir)
    def preview(m, epoch):
        for index in preview_selection:
            figure_path = preview_path(figure_dir, "02_motion", epoch, index=index if len(preview_selection)>1 else None)
            _,_,a,b,ref,valid=val[index];x,_,_=tensors(val[index]);m.eval()
            with torch.no_grad():pred=m(x)[0].cpu().numpy().transpose(1,2,0)
            preview_panels([a,b,np.linalg.norm(ref,axis=-1),np.linalg.norm(pred,axis=-1)],["First","Second","Reference flow magnitude","Predicted flow magnitude"],
                f"Motion | epoch {epoch}",figure_path)
    hist=train_task(model,opt,device,checkpoint,cfg,epochs=epochs,seed=seed,identity=fingerprint([train,val]),
        names=names,monitor="objective_epe",mode="min",train_epoch=train_epoch,evaluate=evaluate,preview=preview,
        best_metadata=dict(model_kwargs=cfg.get("model_kwargs",{})))
    model.eval(); records=[]
    with torch.inference_mode():
        for row in test:
            kind,seed,a,b,ref,valid=row
            x,_,_=tensors(row)
            learned=model(x)[0].cpu().numpy().transpose(1,2,0)
            block=block_flow(a,b)
            common=valid&np.isfinite(block).all(-1)
            for method,flow in (("identity",np.zeros_like(ref)),("block_ssd",block),
                                ("farneback",farneback(a,b)),("cnn",learned)):
                det=jacobian(flow)
                keep=common&np.isfinite(det)
                records.append({"seed":seed,"experiment":kind,"method":method,
                    **field_metrics(flow,ref,common),
                    "nonpositive_jacobian_fraction":float((det[keep]<=0).mean()) if keep.any() else np.nan})
    return hist,pd.DataFrame(records)


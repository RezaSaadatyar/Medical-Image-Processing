# ==================== Presented by: Reza Saadatyar (2026) =====================
"""Small supervised flow baseline for independently generated image pairs."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from temporal_core import seed_all, fingerprint, select_metrics, optimizer_for, train_task, preview_panels
from temporal_core import require_development_groups
from temporal_models import norm_layer
from pathlib import Path
from motion import known_pair, field_metrics, motion_method_evidence, prepare_motion_cases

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

def fit_motion(device, checkpoint, epochs=5, *, options=None, output_dir=None, development=None):
    """Independent generator seeds; known transformations remain a limited domain."""
    cfg=dict(options or {});seed=cfg.get("seed",62);seed_all(seed)
    train, val = development if development is not None else (pairs(range(100, 112)), pairs(range(200, 204)))
    require_development_groups(((row[1], split) for split, rows in (("train", train), ("val", val))
                                for row in rows), "Motion seed")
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
                f"Motion | epoch {epoch}", figure_path, figsize=cfg.get("preview_figsize"))
    hist=train_task(model,opt,device,checkpoint,cfg,epochs=epochs,seed=seed,identity=fingerprint([train,val]),
        names=names,monitor="objective_epe",mode="min",train_epoch=train_epoch,evaluate=evaluate,preview=preview,
        best_metadata=dict(model_kwargs=cfg.get("model_kwargs",{})))
    return model.eval(), hist


@torch.inference_mode()
def predict_motion(model, first, second, device):
    """Predict one forward field from two images on their common grid."""
    images = torch.tensor(np.stack([first, second])[None], dtype=torch.float32, device=device)
    return model(images)[0].cpu().numpy().transpose(1, 2, 0)


def fit_and_compare(device, checkpoint, epochs=5, *, options=None, output_dir=None):
    """Compatibility entry point for the original four-way held-out comparison."""
    model, history = fit_motion(device, checkpoint, epochs, options=options, output_dir=output_dir)
    cases = prepare_motion_cases(pairs(range(300, 304)))
    methods = ("identity", "block_ssd", "farneback", "cnn")
    table = pd.concat([
        motion_method_evidence(cases, method, predictor=lambda a, b: predict_motion(model, a, b, device))[0]
        for method in methods
    ], ignore_index=True)
    order = {case: i for i, case in enumerate(cases)}
    table["_case"] = [order[key] for key in zip(table.experiment, table.seed, strict=True)]
    return history, table.sort_values("_case", kind="stable").drop(
        columns=["_case", "unit", "reference_coverage"]).reset_index(drop=True)

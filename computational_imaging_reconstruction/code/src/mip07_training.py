"""Shared reconstruction training, task-specific metrics and trusted resume."""
from pathlib import Path
from hashlib import sha256
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from core.epoch_session import EpochSession
from core.callbacks import PredictionVisualizer
from core.checkpoint import atomic_torch_save, capture_rng, restore_rng
from core.history import plot_history
from mip07_common import fidelity,show_images
import matplotlib.pyplot as plt

def fingerprint(value):
    if isinstance(value,torch.Tensor):value=value.detach().cpu().numpy()
    if isinstance(value,np.ndarray):
        a=np.ascontiguousarray(value)
        return [list(a.shape),str(a.dtype),sha256(a.tobytes()).hexdigest()]
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {str(k):fingerprint(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [fingerprint(v) for v in value]
    return value

def metric_names(cfg,allowed,required):
    names=list(cfg.get("metrics",allowed))
    if len(names)!=len(set(names)) or set(names)-set(allowed):raise ValueError("Unknown/duplicate metrics.")
    return list(dict.fromkeys([required,*names]))

def image_metrics(reference,prediction):
    if np.iscomplexobj(reference) or np.iscomplexobj(prediction):
        return fidelity(np.abs(reference),np.abs(prediction))
    return fidelity(reference,prediction)

def average(rows):
    return pd.DataFrame(rows).mean(numeric_only=True).to_dict()

def optimizer_for(parameters,cfg,lr=.001):
    choices={"adam":torch.optim.Adam,"adamw":torch.optim.AdamW,"sgd":torch.optim.SGD}
    return choices[cfg.get("optimizer","adam").lower()](parameters,lr=cfg.get("lr",lr),**cfg.get("optimizer_kwargs",{}))

def norm(width,dim,kind):
    from math import gcd
    if kind=="none":return nn.Identity()
    if kind=="group":return nn.GroupNorm(gcd(width,4),width)
    if kind=="batch":return (nn.BatchNorm2d if dim==2 else nn.BatchNorm3d)(width)
    raise ValueError("Unknown normalization.")

def conv_layers(cin,cout,widths,dim=2,normalization="none",dropout=0.,activation=nn.ReLU):
    conv=nn.Conv2d if dim==2 else nn.Conv3d
    layers=[]
    if not widths or min(widths)<1 or not 0<=dropout<1:raise ValueError("Invalid widths/dropout.")
    for width in widths:
        layers+=[conv(cin,width,3,padding=1)]
        if normalization!="none":layers.append(norm(width,dim,normalization))
        layers.append(activation())
        if dropout:layers.append((nn.Dropout2d if dim==2 else nn.Dropout3d)(dropout))
        cin=width
    return nn.Sequential(*layers,conv(cin,cout,3,padding=1))

def fit_task(model,opt,cfg,*,train_epoch,evaluate,identity,names,epochs,seed,device,
             checkpoint=None,preview=None,monitor="loss",mode="min",fixed_budget=False,extra=None,amp_safe=True):
    """Train with independent development evaluation; preserve task selection semantics."""
    rng=np.random.default_rng(seed);callbacks=list(cfg.get("callbacks",[]))
    if preview and cfg.get("preview_every",1):
        def safe_preview(m,epoch):
            was=m.training; m.eval()
            try:preview(m,epoch)
            finally:m.train(was)
        callbacks.append(PredictionVisualizer(safe_preview,cfg.get("preview_every",1)))
    if fixed_budget and cfg.get("early_stopping") is not None:
        raise ValueError("Fixed-budget experiment has no early-stopping selection; use an explicit alternative protocol.")
    if cfg.get("mixed_precision",False) and not amp_safe:raise ValueError("AMP is not supported for this physics/adversarial loop.")
    amp=bool(cfg.get("mixed_precision",False) and torch.device(device).type=="cuda")
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    path=Path(checkpoint) if checkpoint is not None else None
    config=dict(identity=fingerprint(identity),architecture=repr(model),seed=seed,device=str(device),torch=str(torch.__version__),
        metrics=names,fixed_budget=fixed_budget,options={k:v for k,v in cfg.items() if k not in {"epochs","resume_training","callbacks","checkpoint_every","checkpoint_keep","verbose"}})
    session=EpochSession(model,opt,rng,path.with_suffix(".latest.pt") if path else None,config,
        monitor="val_"+monitor,mode=mode,log_keys={"train_loss","val_loss",*["train_"+n for n in names],*["val_"+n for n in names]},
        resume=cfg.get("resume_training",False),callbacks=callbacks,early_stopping=cfg.get("early_stopping"),
        reduce_lr=cfg.get("reduce_lr"),save_every=cfg.get("checkpoint_every",1),keep=cfg.get("checkpoint_keep",1),
        scaler=scaler,extra=extra,verbose=cfg.get("verbose",True))
    # GAN and original exact equilibrium use final budget, not a Validation-selected epoch.
    if fixed_budget:session.best.restore_best=False
    def update(closure):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=torch.device(device).type,enabled=amp):loss=closure()
        if not torch.isfinite(loss):raise ValueError("Non-finite loss.")
        scaler.scale(loss).backward()
        if cfg.get("max_grad_norm") is not None:
            scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),cfg["max_grad_norm"])
        scaler.step(opt);scaler.update()
        return float(loss.detach())
    total=cfg.get("epochs",epochs)
    for epoch in session.epochs(total):
        model.train();loss=train_epoch(update,epoch,rng)
        model.eval()
        # Fixed evaluation random stream, never advance the optimisation RNG.
        saved=capture_rng([])
        try:
            with torch.no_grad():
                torch.manual_seed(cfg.get("evaluation_seed",142));_,tr=evaluate("train")
                torch.manual_seed(cfg.get("evaluation_seed",142));vl,va=evaluate("validation")
        finally:restore_rng(saved,[])
        logs=dict(epoch=epoch,train_loss=float(loss),val_loss=float(vl),validation_loss=float(vl),
            **{"train_"+n:float(tr[n]) for n in names},**{"val_"+n:float(va[n]) for n in names})
        session.record(logs,total)
        if session.stop_training:
            if fixed_budget:raise RuntimeError("A callback stopped a fixed-budget experiment.")
            break
    selected=session.finish()
    if path:atomic_torch_save(dict(epoch=len(session.history) if fixed_budget else selected,state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},configuration=config),path)
    return session.history

def preview_image(arrays,labels,path):
    arrays=[np.abs(a) if np.iscomplexobj(a) else a for a in arrays]
    if path is not None:show_images(arrays,labels,path)
    else:
        fig,axes=plt.subplots(1,len(arrays),squeeze=False)
        for ax,a,label in zip(axes.flat,arrays,labels):ax.imshow(a,cmap="gray");ax.set_title(label);ax.axis("off")
        plt.show();plt.close(fig)

def report_history(history,path,title):
    table=pd.DataFrame(history)
    # Infinite PSNR is a valid exact case but not a finite chart coordinate.
    table=table.replace([np.inf,-np.inf],np.nan)
    fig=plot_history(table,title=title);fig.savefig(path,bbox_inches="tight");plt.show();plt.close(fig)

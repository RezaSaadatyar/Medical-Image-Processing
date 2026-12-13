"""Shared configurable temporal training; epoch-boundary reuse and reporting."""
from core.training_config import make_optimizer
from pathlib import Path
from hashlib import sha256
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt
from core.epoch_session import EpochSession
from core.callbacks import PredictionVisualizer
from core.checkpoint import atomic_torch_save
from core.history import save_history_plot
from core.training_config import training_identity_options

def training_options(callback_names, *, metrics, preview_count=1, preview_figsize=None,
                     patience=5, **overrides):
    """Map editable callback names to shared task settings."""
    enabled = set(callback_names)
    if unknown := enabled - {"csv_logger", "prediction_preview", "early_stopping", "lr_scheduler"}:
        raise ValueError(f"Unknown temporal callbacks: {', '.join(sorted(unknown))}")
    options = dict(
        checkpoint_dir=None, resume_from=None, preview_seed=None, preview_dir=None,
        metrics=list(metrics), early_stopping={"patience": patience} if "early_stopping" in enabled else None,
        reduce_lr={"patience": 3, "factor": .5} if "lr_scheduler" in enabled else None,
        callbacks=[], preview_every=int("prediction_preview" in enabled), preview_endpoints=True,
        preview_count=preview_count, preview_figsize=preview_figsize, resume_training=False,
        checkpoint_every=1, checkpoint_keep=2, mixed_precision=False, verbose=True,
    )
    if "csv_logger" not in enabled:
        options["csv_logger"] = False
    return {**options, **overrides}


def report_history(history, path, title=None, *, columns=2, figsize=None, show=True, metrics="all"):
    """Plot recorded Training and Validation channels using one shared Epoch label."""
    return save_history_plot(
        history, path, title, show=show, columns=columns, figsize=figsize, shared_labels=True,
        legend_subplot="loss", show_best_epoch=True, horizontal_pad=2, metrics=metrics,
        metric_labels={"macro_f1": "Macro F1", "segment_f1_at_50": "Segment F1 @ 0.50",
                       "mae_pp": "MAE (pp)", "rmse_pp": "RMSE (pp)",
                       "pck_at_05_diagonal": "PCK @ 5% diagonal", "epe": "Endpoint error (px)"},
    )


def collect_results(results, order, label="model"):
    """Require complete results before building shared comparison tables."""
    missing = [key for key in order if key not in results]
    if missing:
        raise ValueError(f"Complete these {label} cells before comparing: {', '.join(missing)}")
    return [results[key] for key in order]


def require_development_groups(assignments, group_label):
    """Allow repeated observations of a group within one partition only."""
    partitions = {}
    for group, split in assignments:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown partition for {group_label} {group!r}: {split!r}.")
        if group in partitions and partitions[group] != split:
            raise ValueError(f"{group_label} {group!r} occurs in multiple partitions.")
        partitions[group] = split
    if not {"train", "val"}.issubset(partitions.values()):
        raise ValueError("Training and Validation must both contain observations.")


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def fingerprint(obj):
    if isinstance(obj,np.ndarray):
        a=np.ascontiguousarray(obj)
        return [list(a.shape),str(a.dtype),sha256(a.tobytes()).hexdigest()] if not a.dtype.hasobject else fingerprint(a.tolist())
    if isinstance(obj,np.generic):return obj.item()
    if isinstance(obj,dict):return {str(k):fingerprint(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [fingerprint(v) for v in obj]
    if isinstance(obj,Path):return str(obj)
    return obj

def file_hash(path):
    h=sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def select_metrics(cfg,allowed,required):
    names=list(cfg.get("metrics",allowed))
    if len(names)!=len(set(names)) or set(names)-set(allowed):raise ValueError("Unknown or duplicate task metric.")
    return list(dict.fromkeys([required,*names]))

def optimizer_for(model,cfg,lr,weight_decay=.01):
    return make_optimizer(model.parameters(), name=cfg.get("optimizer", "adamw"),
                          lr=cfg.get("lr", lr), weight_decay=cfg.get("weight_decay", weight_decay),
                          kwargs=cfg.get("optimizer_kwargs"))

def train_task(model,opt,device,checkpoint,cfg,*,epochs,seed,identity,names,monitor,mode,
               train_epoch,evaluate,preview=None,best_metadata=None,loaders=(), retain_history=False):
    """Task adapters supply train_epoch(update, epoch, rng) and evaluate(split)."""
    checkpoint=Path(checkpoint);rng=np.random.default_rng(seed)
    amp=bool(cfg.get("mixed_precision",False) and torch.device(device).type=="cuda")
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    callbacks=list(cfg.get("callbacks",[]))
    total=cfg.get("epochs",epochs)
    endpoints = cfg.get("preview_endpoints", False)
    if preview and cfg.get("preview_every",1):
        callbacks.append(PredictionVisualizer(
            preview, cfg.get("preview_every", 1), last_epoch=total if endpoints else None,
            after_epoch_callbacks=endpoints, epochs=cfg.get("preview_epochs"),
        ))
    reporting_options = ("preview_endpoints", "preview_epochs", "preview_figsize", "preview_count",
                         "preview_seed", "preview_every", "display_every", "csv_logger")
    config=dict(identity=identity,seed=seed,metrics=names,device=str(device),torch=str(torch.__version__),
        options=training_identity_options(cfg, exclude=reporting_options),
        optimizer=type(opt).__qualname__, optimizer_defaults=opt.defaults)
    session=EpochSession(model,opt,rng,checkpoint.with_suffix(".latest.pt"),config,
        monitor="val_"+monitor,mode=mode,log_keys={"train_loss","val_loss",*["train_"+n for n in names],*["val_"+n for n in names]},
        resume=cfg.get("resume_training",False),callbacks=callbacks,early_stopping=cfg.get("early_stopping"),
        reduce_lr=cfg.get("reduce_lr"),save_every=cfg.get("checkpoint_every",1),keep=cfg.get("checkpoint_keep",1),
        scaler=scaler,verbose=cfg.get("verbose",True),loaders=loaders, csv_logger=cfg.get("csv_logger", True), experiment_name=checkpoint.stem, settings=cfg)
    def update(closure):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=torch.device(device).type,enabled=amp):
            loss=closure()
        if not torch.isfinite(loss):raise ValueError("Non-finite temporal loss.")
        scaler.scale(loss).backward()
        if cfg.get("max_grad_norm") is not None:
            scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),cfg["max_grad_norm"])
        scaler.step(opt);scaler.update()
        return float(loss.detach())
    for epoch in session.epochs(total):
        model.train();loss=train_epoch(update,epoch,rng)
        model.eval()
        with torch.no_grad():
            _,tr=evaluate("train");vl,va=evaluate("val")
        session.record(dict(epoch=epoch,train_loss=float(loss),val_loss=float(vl),
            lr=opt.param_groups[0]["lr"],**{"train_"+n:float(tr[n]) for n in names},
            **{"val_"+n:float(va[n]) for n in names}),total)
        if session.stop_training:break
    selected=session.finish()
    history = pd.DataFrame(session.history)
    history.attrs["selected_epoch"] = selected
    artifact = dict(best_metadata or {}, epoch=selected, state_dict=session.best.state)
    if retain_history:
        artifact.update(history=session.history, run_id=session.run_id)
    atomic_torch_save(artifact, checkpoint)
    return history


def preview_panels(arrays, labels, title, path=None, *, figsize=None):
    fig,axes=plt.subplots(1,len(arrays),figsize=figsize or (3.3*len(arrays),3.7),squeeze=False,layout="constrained")
    for ax,arr,label in zip(axes.flat,arrays,labels):
        arr=np.asarray(arr)
        if arr.ndim==3:arr=arr[arr.shape[0]//2]
        ax.imshow(arr,cmap="gray");ax.set_title(label);ax.axis("off")
    fig.suptitle(title)
    if path:fig.savefig(path,bbox_inches="tight")
    plt.show();plt.close(fig)

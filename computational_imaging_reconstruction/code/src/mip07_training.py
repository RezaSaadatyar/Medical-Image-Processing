"""Shared reconstruction training, task-specific metrics and trusted resume."""
from core.training_config import make_optimizer
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
import torch
from models.reconstruction import (conv_layers, norm)
from torch import nn
from core.epoch_session import EpochSession
from core.callbacks import EarlyStopping, PredictionVisualizer
from core.checkpoint import atomic_torch_save, capture_rng, restore_rng
from core.history import save_history_plot
from mip07_common import fidelity
import matplotlib.pyplot as plt
from core.training_config import training_identity_options


def training_settings(*, metrics, epochs, early_stopping=None, reduce_lr=None,
                      callbacks=(), resume_training=False, resume_from=None,
                      preview_count=1, preview_figsize=(9, 3), **options):
    """Build editable options for one model with first/last epoch previews."""
    return {
        "metrics": tuple(metrics),
        "epochs": epochs,
        "early_stopping": early_stopping,
        "reduce_lr": reduce_lr,
        "callbacks": list(callbacks),
        "resume_training": resume_training,
        "resume_from": resume_from,
        "preview_seed": None,
        "preview_every": 1,
        "preview_count": preview_count,
        "preview_figsize": preview_figsize,
        "preview_endpoints": True,
        "checkpoint_every": 1,
        "checkpoint_keep": 2,
        "mixed_precision": False,
        **options,
    }


def report_history(history, path, title=None, *, columns=2, figsize=None,
                   shared_labels=True, **options):
    """Plot all epoch metrics with one common Epoch axis label."""
    frame = pd.DataFrame(history).drop(columns="train_mse", errors="ignore")
    choices = dict(legend_subplot="loss", horizontal_pad=2,
                   show_best_epoch=True, best_epoch=history[-1].get("evaluation_epoch"))
    save_history_plot(frame, path, title, columns=columns, figsize=figsize,
                      shared_labels=shared_labels, **(choices | options))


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
    return make_optimizer(parameters, name=cfg.get("optimizer", "adam"),
                          lr=cfg.get("lr", lr), kwargs=cfg.get("optimizer_kwargs"))



def fit_task(model,opt,cfg,*,train_epoch,evaluate,identity,names,epochs,seed,device,
             checkpoint=None,preview=None,monitor="loss",mode="min",fixed_budget=False,extra=None,amp_safe=True):
    """Train with independent development evaluation; preserve task selection semantics."""
    rng=np.random.default_rng(seed);callbacks=list(cfg.get("callbacks",[]))
    total=cfg.get("epochs",epochs)
    if preview and cfg.get("preview_every",1):
        preview_seed = cfg.get("preview_seed")

        def safe_preview(m,epoch):
            # EpochSession isolates the callback RNG from optimisation.
            torch.manual_seed(seed if preview_seed is None else preview_seed)
            preview(m, epoch)
        endpoints = cfg.get("preview_endpoints", False)
        callbacks.append(PredictionVisualizer(
            safe_preview, cfg.get("preview_every", 1),
            last_epoch=total if endpoints else None, after_epoch_callbacks=endpoints,
            epochs=cfg.get("preview_epochs"),
        ))
    if fixed_budget and (cfg.get("early_stopping") is not None
                         or any(isinstance(item, EarlyStopping) for item in callbacks)):
        raise ValueError("Fixed-budget experiment has no early-stopping selection; use an explicit alternative protocol.")
    if cfg.get("mixed_precision",False) and not amp_safe:raise ValueError("AMP is not supported for this physics/adversarial loop.")
    amp=bool(cfg.get("mixed_precision",False) and torch.device(device).type=="cuda")
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    path=Path(checkpoint) if checkpoint is not None else None
    optimizer_settings = {"primary": (type(opt).__qualname__, opt.defaults)}
    optimizer_settings.update({name: (type(value).__qualname__, value.defaults)
                               for name, value in (extra or {}).items()
                               if isinstance(value, torch.optim.Optimizer)})
    config=dict(identity=fingerprint(identity),architecture=repr(model),seed=seed,device=str(device),torch=str(torch.__version__),
        optimizers=optimizer_settings,
        metrics=names,fixed_budget=fixed_budget,options=training_identity_options(
            cfg, exclude=("preview_endpoints", "preview_epochs", "preview_figsize", "preview_count",
                          "preview_seed", "preview_every", "csv_logger", "display_every")))
    session=EpochSession(model,opt,rng,path.with_suffix(".latest.pt") if path else None,config,
        monitor="val_"+monitor,mode=mode,log_keys={"train_loss","val_loss",*["train_"+n for n in names],*["val_"+n for n in names]},
        resume=cfg.get("resume_training",False),callbacks=callbacks,early_stopping=cfg.get("early_stopping"),
        reduce_lr=cfg.get("reduce_lr"),save_every=cfg.get("checkpoint_every",1),keep=cfg.get("checkpoint_keep",1),
        scaler=scaler,extra=extra,verbose=cfg.get("verbose",True), csv_logger=cfg.get("csv_logger", True),
        experiment_name=path.stem if path else None, settings=cfg, restore_best=not fixed_budget)
    def update(closure):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=torch.device(device).type,enabled=amp):loss=closure()
        if not torch.isfinite(loss):raise ValueError("Non-finite loss.")
        scaler.scale(loss).backward()
        if cfg.get("max_grad_norm") is not None:
            scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),cfg["max_grad_norm"])
        scaler.step(opt);scaler.update()
        return float(loss.detach())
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
    evaluation_epoch = len(session.history) if fixed_budget else selected
    if path:
        atomic_torch_save(dict(epoch=evaluation_epoch, state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                               configuration=config), path)
    return [dict(row, evaluation_epoch=evaluation_epoch) for row in session.history]

def preview_image(arrays, labels, path, *, epoch=None, figsize=None):
    """Show the same validation examples at each selected epoch."""
    if figsize is None:
        figsize = (3.2 * len(arrays), 3)
    fig, axes = plt.subplots(1, len(arrays), figsize=figsize, squeeze=False)
    try:
        for ax, array, label in zip(axes.flat, arrays, labels):
            ax.imshow(np.abs(array) if np.iscomplexobj(array) else array, cmap="gray")
            ax.set_title(label)
            ax.axis("off")
        if epoch is not None:
            fig.suptitle(f"Validation · epoch {epoch}")
        fig.tight_layout()
        if path is not None:
            fig.savefig(path, dpi=160)
        plt.show()
    finally:
        plt.close(fig)

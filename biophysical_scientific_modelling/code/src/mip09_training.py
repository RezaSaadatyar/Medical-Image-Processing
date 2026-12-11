"""Shared training lifecycle and trusted completed-case persistence for MIP09."""
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from uuid import uuid4
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.integrate import trapezoid
from core.epoch_session import EpochSession
from core.callbacks import PredictionVisualizer
from core.checkpoint import atomic_torch_save
from core.history import plot_history

FIELD_METRICS=("rmse","relative_l2","linf","residual_rmse","bc_max_error","integral_error")


def metric_names(names, allowed=FIELD_METRICS):
    names=tuple(names)
    if len(set(names))!=len(names) or set(names)-set(allowed):
        raise ValueError("Unknown or duplicate field metric.")
    return names


def field_metrics(pred, reference, raw_inputs, names=FIELD_METRICS):
    """Mean of independent case-level metrics; undefined relative L2 excluded."""
    names=metric_names(names); u,y,a=map(lambda x:np.asarray(x,float),(pred,reference,raw_inputs))
    if u.shape!=y.shape or a.shape!=(*y.shape,5) or u.ndim!=2 or not np.isfinite(u).all():
        raise ValueError("Aligned finite fields and physical inputs required.")
    e=u-y; result={}
    for name in names:
        if name=="rmse":v=np.sqrt(np.mean(e**2,axis=1))
        elif name=="linf":v=np.max(np.abs(e),axis=1)
        elif name=="relative_l2":
            d=np.linalg.norm(y,axis=1);v=np.divide(np.linalg.norm(e,axis=1),d,out=np.full(len(y),np.nan),where=d>0)
        elif name=="residual_rmse":
            h=a[:,1,4]-a[:,0,4]
            r=-a[:,1:-1,1]*(u[:,2:]-2*u[:,1:-1]+u[:,:-2])/h[:,None]**2-a[:,1:-1,0]
            v=np.sqrt(np.mean(r**2,axis=1))
        elif name=="bc_max_error":v=np.maximum(abs(u[:,0]-a[:,0,2]),abs(u[:,-1]-a[:,-1,3]))
        else:v=abs(trapezoid(e,a[:,:,4],axis=1))
        result[name]=float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else float("nan")
    return result


def fingerprint(value):
    if isinstance(value,torch.Tensor):value=value.detach().cpu().numpy()
    if isinstance(value,np.ndarray):
        a=np.ascontiguousarray(value);return [list(a.shape),str(a.dtype),sha256(a.tobytes()).hexdigest()]
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:fingerprint(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [fingerprint(v) for v in value]
    return value


def source_id():
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("mip09_*.py")}


def completed_fit(path, config, inputs, fit, *, resume=False):
    """Restore a completed numerical/classical fit only, never a partial iteration."""
    import joblib, scipy, sklearn
    path=Path(path)
    sig=joblib.hash((config,inputs,source_id(),np.__version__,scipy.__version__,sklearn.__version__))
    if resume and path.is_file():
        payload=joblib.load(path)
        if payload["signature"]!=sig:raise ValueError(f"Changed completed-fit identity: {path.name}")
        print(f"Restored {path.name}");return payload["value"]
    if not resume and path.exists():path.replace(path.with_suffix(path.suffix+".previous"))
    value=fit();path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:joblib.dump({"signature":sig,"value":value},tmp);tmp.replace(path)
    finally:tmp.unlink(missing_ok=True)
    return value


def fit_epochs(model, opt, options, *, train_epoch, evaluate, identity, epochs, seed, device,
               checkpoint=None, preview=None, amp_safe=True, loaders=(), physics=False):
    """Shared epoch engine for field regression and higher-derivative objectives.

    Validation loss is data loss, preserving the original selection protocol.
    PINN training additionally records the composite objective and collocation loss.
    """
    cfg=dict(options or {});rng=np.random.default_rng(seed)
    names=metric_names(cfg.get("metrics",FIELD_METRICS))
    monitor=cfg.get("monitor","val_loss");mode=cfg.get("mode","min")
    if not monitor.startswith("val_"):raise ValueError("Independent validation monitor required.")
    amp=bool(cfg.get("mixed_precision",False))
    if amp and not amp_safe:raise ValueError("AMP is disabled for spectral FFT and higher-derivative PINN.")
    amp=amp and torch.device(device).type=="cuda"
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    callbacks=list(cfg.get("callbacks",[]))
    if preview is not None and cfg.get("preview_every",1):
        def safe_preview(m,e):
            was=m.training;m.eval()
            try:preview(m,e)
            finally:m.train(was)
        callbacks.append(PredictionVisualizer(safe_preview,cfg.get("preview_every",1)))
    path=Path(checkpoint) if checkpoint is not None else None
    if path and not cfg.get("resume_training",False) and path.exists():path.replace(path.with_suffix(path.suffix+".previous"))
    signature=dict(data=fingerprint(identity),architecture=repr(model),seed=seed,device=str(device),
        source=source_id(),torch=str(torch.__version__),options={k:v for k,v in cfg.items()
            if k not in ("epochs","callbacks","resume_training","checkpoint_every","checkpoint_keep","verbose")})
    keys={"epoch","lr","elapsed_seconds","train_loss","val_loss","train_mse","val_mse","validation_mse"}
    keys.update(prefix+n for prefix in ("train_","val_") for n in names)
    if physics:keys.update(("train_objective","scaled_physics_mse","train_scaled_physics_mse","val_scaled_physics_mse"))
    session=EpochSession(model,opt,rng,path,signature,monitor=monitor,mode=mode,log_keys=keys,
        resume=cfg.get("resume_training",False),callbacks=callbacks,early_stopping=cfg.get("early_stopping"),
        reduce_lr=cfg.get("reduce_lr"),save_every=cfg.get("checkpoint_every",1),keep=cfg.get("checkpoint_keep",2),
        scaler=scaler,loaders=loaders,verbose=cfg.get("verbose",True))
    def update(closure):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=torch.device(device).type,enabled=amp):loss=closure()
        if not torch.isfinite(loss):raise FloatingPointError("Non-finite training loss.")
        scaler.scale(loss).backward()
        if cfg.get("gradient_clip") is not None:
            scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),cfg["gradient_clip"])
        scaler.step(opt);scaler.update()
        return float(loss.detach())
    total=cfg.get("epochs",epochs);start=perf_counter()
    if total<1:raise ValueError("Positive epoch budget required.")
    for epoch in session.epochs(total):
        tick=perf_counter();model.train();train_log=train_epoch(update,rng);model.eval()
        with torch.no_grad():tr=evaluate("train",names);va=evaluate("validation",names)
        row=dict(epoch=epoch,lr=float(opt.param_groups[0]["lr"]),elapsed_seconds=perf_counter()-tick,
            **{"train_"+k:v for k,v in tr.items()},**{"val_"+k:v for k,v in va.items()})
        row.update(train_log);row["validation_mse"]=row["val_mse"]
        session.record(row,total)
        if session.stop_training:break
    selected=session.finish()
    if path:atomic_torch_save({"epoch":selected,"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                                "configuration":signature},path.with_suffix(".best.pt"))
    return session.history,selected,perf_counter()-start


def optimizer_for(model,cfg,lr):
    cls={"adam":torch.optim.Adam,"adamw":torch.optim.AdamW,"sgd":torch.optim.SGD}[cfg.get("optimizer","adam")]
    return cls(model.parameters(),lr=cfg.get("lr",lr),**cfg.get("optimizer_kwargs",{}))


def loss_for(cfg):
    return {"mse":nn.MSELoss(),"mae":nn.L1Loss(),"smooth_l1":nn.SmoothL1Loss()}[cfg.get("loss","mse")]


def preview_field(x,forcing,reference,prediction,path,epoch):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    axes[0].plot(x,forcing);axes[0].set(xlabel="x",ylabel="Forcing",title="Fixed validation input")
    axes[1].plot(x,reference,label="Reference");axes[1].plot(x,prediction,"--",label="Prediction")
    axes[1].set(xlabel="x",ylabel="u",title=f"Epoch {epoch}");axes[1].legend()
    fig.tight_layout();fig.savefig(path,bbox_inches="tight");plt.show();plt.close(fig)


def history_plot(history,path,title):
    import matplotlib.pyplot as plt
    frame=pd.DataFrame(history).replace([np.inf,-np.inf],np.nan)
    fig=plot_history(frame,title=title);fig.savefig(path,bbox_inches="tight");plt.show();plt.close(fig)

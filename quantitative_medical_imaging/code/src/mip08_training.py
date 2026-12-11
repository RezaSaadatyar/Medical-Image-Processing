"""Configurable training and completed-estimator persistence for quantitative imaging."""
from pathlib import Path
from uuid import uuid4
from hashlib import sha256
import joblib
import numpy as np
import matplotlib.pyplot as plt
from mip08_common import error_summary

DEFAULT_METRICS = ("bias","mae","rmse")


def parameter_metrics(names, lower, upper, parameters=("T1","T2")):
    """Independent physical-unit metrics from complete epoch predictions."""
    names = tuple(names)
    if len(set(names)) != len(names) or set(names)-set(DEFAULT_METRICS):
        raise ValueError("Select unique metrics from bias, mae, rmse.")
    lower, upper = np.asarray(lower), np.asarray(upper)
    if lower.shape != upper.shape or lower.shape != (len(parameters),) or np.any(upper<=lower):
        raise ValueError("Invalid parameter bounds.")
    result = {}
    for j, label in enumerate(parameters):
        for name in names:
            def metric(y, z, j=j, name=name):
                return error_summary(lower[j]+(upper[j]-lower[j])*y[:,j],
                                     lower[j]+(upper[j]-lower[j])*z[:,j])[name]
            result[f"{label}_{name}_s"] = metric
    return result


def selected_errors(reference, estimate, metrics=DEFAULT_METRICS):
    """Retain sample denominators; select only requested error metrics."""
    names=tuple(metrics)
    if len(set(names))!=len(names) or set(names)-set(DEFAULT_METRICS):
        raise ValueError("Unknown or repeated error metric.")
    values=error_summary(reference,estimate)
    return {k:values[k] for k in ("n","n_valid",*names)}


def completed_fit(path, configuration, inputs, fit, *, resume=False):
    """Atomically persist a completed synthetic estimator, not mid-fit state.

    Only load trusted local files. A changed data/config/source/version identity
    requires a fresh run. Interrupted fits are repeated from their beginning.
    """
    import sklearn
    path=Path(path)
    source_dir=Path(__file__).parent
    source={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(source_dir.glob("mip08_*.py"))}
    identity=joblib.hash((configuration,inputs,source,sklearn.__version__,np.__version__))
    if resume and path.is_file():
        payload=joblib.load(path)
        if payload.get("identity")!=identity:
            raise ValueError(f"Completed estimator identity changed: {path.name}")
        print(f"Restored completed estimator: {path.name}")
        return payload["estimator"]
    if not resume and path.is_file():
        path.replace(path.with_suffix(path.suffix+".previous"))
    estimator=fit()
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        joblib.dump(dict(identity=identity,estimator=estimator),temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved completed estimator: {path.name}")
    return estimator


def regression_preview(model, signals, reference, lower, upper, output_dir, epoch,
                       *, count=4, device="cpu"):
    """Fixed development fingerprints and physical parameter predictions."""
    import torch
    count=min(count,len(signals))
    if count<1:raise ValueError("Preview requires a development sample.")
    was=model.training
    try:
        model.eval()
        with torch.no_grad():
            estimate=np.asarray(lower)+(np.asarray(upper)-lower)*model(
                torch.as_tensor(signals[:count],dtype=torch.float32,device=device)).cpu().numpy()
    finally:
        model.train(was)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    axes[0].plot(signals[:count].T);axes[0].set(xlabel="Excitation",ylabel="Normalised signal",title="Development inputs")
    for j,name in enumerate(("T1","T2")):
        axes[j+1].plot(reference[:count,j],"o-",label="Reference")
        axes[j+1].plot(estimate[:,j],"s--",label="Prediction")
        axes[j+1].set(xlabel="Fixed sample",ylabel="Seconds",title=name);axes[j+1].legend()
    fig.suptitle(f"Development preview — epoch {epoch}");fig.tight_layout()
    fig.savefig(Path(output_dir)/f"02_inverse_preview_{epoch:03d}.png",bbox_inches="tight")
    plt.show();plt.close(fig)


def fit_inverse(model, train, validation, lower, upper, *, options, device, seed, checkpoint, output_dir):
    """Fit a bounded inverse with the shared Trainer and explicit configuration."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from core.trainer import Trainer
    from core.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger, PredictionVisualizer
    from core.checkpoint import atomic_torch_save
    from core.history import plot_history
    cfg=dict(options)
    if not cfg.get("resume_training",False):
        # A fresh experiment must not package stale previews from an earlier run.
        for old in Path(output_dir).glob("02_inverse_preview_*.png"):old.unlink()
    lower,upper=np.asarray(lower),np.asarray(upper)
    metric_map=parameter_metrics(cfg.get("metrics",DEFAULT_METRICS),lower,upper)
    batch=int(cfg.get("batch_size",64))
    if batch<1:raise ValueError("Positive batch size required.")
    def loader(pair,shuffle):
        x,y=pair
        dataset=TensorDataset(torch.as_tensor(x,dtype=torch.float32),
            torch.as_tensor((y-lower)/(upper-lower),dtype=torch.float32))
        if shuffle and any(isinstance(m,nn.BatchNorm1d) for m in model.modules()) and (batch==1 or len(dataset)%batch==1):
            raise ValueError("BatchNorm requires at least two samples per training batch.")
        return DataLoader(dataset,batch_size=batch,shuffle=shuffle,
            generator=torch.Generator().manual_seed(seed) if shuffle else None)
    tl,vl=loader(train,True),loader(validation,False)
    optimizer={"adam":torch.optim.Adam,"adamw":torch.optim.AdamW,"sgd":torch.optim.SGD}[cfg.get("optimizer","adam")]
    model.to(device)
    opt=optimizer(model.parameters(),lr=cfg.get("lr",.002),**cfg.get("optimizer_kwargs",{}))
    loss={"mse":nn.MSELoss(),"mae":nn.L1Loss(),"smooth_l1":nn.SmoothL1Loss()}[cfg.get("loss","mse")]
    monitor=cfg.get("monitor","val_loss"); mode=cfg.get("mode","min")
    if not monitor.startswith("val_"):raise ValueError("Model selection must use independent Validation.")
    best=ModelCheckpoint(monitor,mode)
    callbacks=[best,*cfg.get("callbacks",[]),CSVLogger(Path(output_dir)/"02_training_history.csv")]
    if cfg.get("early_stopping") is not None:callbacks.append(EarlyStopping(**dict({"monitor":monitor,"mode":mode},**cfg["early_stopping"])))
    if cfg.get("reduce_lr") is not None:callbacks.append(ReduceLROnPlateau(**dict({"monitor":monitor,"mode":mode},**cfg["reduce_lr"])))
    if cfg.get("preview_every",1):
        callbacks.append(PredictionVisualizer(lambda m,e:regression_preview(m,*validation,lower,upper,output_dir,e,
            count=cfg.get("preview_count",4),device=device),cfg.get("preview_every",1)))
    source={p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("mip08_*.py")}
    identity=joblib.hash((train,validation,lower,upper,seed,torch.__version__,source,{
        k:v for k,v in cfg.items() if k not in ("resume_training","epochs","callbacks","checkpoint_every","checkpoint_keep","verbose")}))
    trainer=Trainer(model=model,loss=loss,optimizer=opt,metrics=metric_map,callbacks=callbacks,device=device,
        mixed_precision=cfg.get("mixed_precision",False),gradient_clip=cfg.get("gradient_clip"),
        resume_checkpoint=checkpoint,resume_training=cfg.get("resume_training",False),
        checkpoint_every=cfg.get("checkpoint_every",1),checkpoint_keep=cfg.get("checkpoint_keep",2),
        experiment_id=identity,verbose=cfg.get("verbose",True))
    hist=trainer.fit(tl,vl,epochs=cfg.get("epochs",40))
    # The shared checkpoint callback restores the selected model before Test.
    atomic_torch_save(best.state,Path(checkpoint).with_name("02_inverse_state.pt"))
    if not hist.empty:
        fig=plot_history(hist,title="qMRI inverse — scaled loss and physical parameter metrics")
        fig.savefig(Path(output_dir)/"02_training.png",bbox_inches="tight");plt.show();plt.close(fig)
    if cfg.get("preview_every",1):
        regression_preview(model,*validation,lower,upper,output_dir,best.best_epoch,count=cfg.get("preview_count",4),device=device)
    model.eval()
    return trainer,hist,best.best_epoch

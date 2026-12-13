"""Configurable training and completed-estimator persistence for quantitative imaging."""
from pathlib import Path
from core.classical_resume import completed_estimator
from hashlib import sha256
import joblib
import numpy as np
import matplotlib.pyplot as plt
from mip08_common import error_summary
from core.training_config import retain_epoch_previews, training_identity_options

DEFAULT_METRICS = ("bias","mae","rmse")


def parameter_metrics(names, lower, upper, parameters=("T1","T2")):
    """Independent physical-unit metrics from complete epoch predictions."""
    names = tuple(names)
    if len(set(names)) != len(names) or set(names)-set(DEFAULT_METRICS):
        raise ValueError("Select unique metrics from bias, mae, rmse.")
    lower, upper = np.asarray(lower), np.asarray(upper)
    if (lower.shape != upper.shape or lower.shape != (len(parameters),)
            or not np.isfinite(lower).all() or not np.isfinite(upper).all()
            or np.any(upper <= lower)):
        raise ValueError("Invalid parameter bounds.")
    result = {}
    for j, label in enumerate(parameters):
        for name in names:
            def metric(y, z, j=j, name=name):
                return error_summary(lower[j]+(upper[j]-lower[j])*y[:,j],
                                     lower[j]+(upper[j]-lower[j])*z[:,j])[name]
            result[f"{label}_{name}_s"] = metric
    return result


def validate_fingerprints(pair, lower, upper, split, *, feature_count=None):
    """Require aligned finite signals and targets representable by the inverse."""
    signals, targets = map(np.asarray, pair)
    if (signals.ndim != 2 or min(signals.shape) == 0
            or targets.shape != (len(signals), len(lower))):
        raise ValueError(f"{split} requires a nonempty signal matrix and matching parameter targets.")
    if feature_count is not None and signals.shape[1] != feature_count:
        raise ValueError(f"{split} needs {feature_count} excitation values per signal.")
    if not np.isfinite(signals).all() or not np.isfinite(targets).all():
        raise ValueError(f"{split} signals and targets must be finite.")
    if np.any((targets < lower) | (targets > upper)):
        raise ValueError(f"{split} targets fall outside the configured parameter bounds.")
    return signals, targets


def selected_errors(reference, estimate, metrics=DEFAULT_METRICS):
    """Retain sample denominators; select only requested error metrics."""
    names=tuple(metrics)
    if len(set(names))!=len(names) or set(names)-set(DEFAULT_METRICS):
        raise ValueError("Unknown or repeated error metric.")
    values=error_summary(reference,estimate)
    return {k:values[k] for k in ("n","n_valid",*names)}


def parameter_recovery(reference, estimate, parameters, units, metrics=DEFAULT_METRICS):
    """Return one physical-unit error row for each parameter column."""
    return [
        dict(parameter=name, unit=unit, **selected_errors(reference[:, j], estimate[:, j], metrics))
        for j, (name, unit) in enumerate(zip(parameters, units, strict=True))
    ]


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
    return completed_estimator(path, identity, fit, resume=resume,
                               identity_key="identity", value_key="estimator")


def regression_preview(model, signals, reference, lower, upper, output_dir, epoch,
                       *, count=4, device="cpu", figsize=(12, 3.5)):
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
    fig,axes=plt.subplots(1,3,figsize=figsize)
    axes[0].plot(signals[:count].T);axes[0].set(xlabel="Excitation",ylabel="Normalised signal",title="Development inputs")
    for j,name in enumerate(("T1","T2")):
        axes[j+1].plot(reference[:count,j],"o-",label="Reference")
        axes[j+1].plot(estimate[:,j],"s--",label="Prediction")
        axes[j+1].set(xlabel="Fixed sample",ylabel="Seconds",title=name);axes[j+1].legend()
    fig.suptitle(f"Development preview — epoch {epoch}");fig.tight_layout()
    if output_dir is not None:
        fig.savefig(Path(output_dir)/f"02_inverse_preview_{epoch:03d}.png",bbox_inches="tight")
    plt.show();plt.close(fig)


def fit_inverse(model, train, validation, lower, upper, *, options, device, seed, checkpoint,
                output_dir, optimizer=None, criterion=None):
    """Fit a bounded inverse with the shared Trainer and explicit configuration."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from core.trainer import Trainer
    from core.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger, PredictionVisualizer
    from core.checkpoint import atomic_torch_save
    from core.history import save_history_plot
    from core.training_config import (make_optimizer, checkpoint_locations, preview_examples,
                                      selection_options)
    cfg=dict(options)
    epochs = cfg.get("epochs", 40)
    lower,upper=np.asarray(lower),np.asarray(upper)
    metric_map=parameter_metrics(cfg.get("metrics",DEFAULT_METRICS),lower,upper)
    train = validate_fingerprints(train, lower, upper, "Training")
    validation = validate_fingerprints(validation, lower, upper, "Validation",
                                       feature_count=train[0].shape[1])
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
    model.to(device)
    opt = optimizer if optimizer is not None else make_optimizer(
        model.parameters(), name=cfg.get("optimizer", "adam"),
        lr=cfg.get("lr", .002), kwargs=cfg.get("optimizer_kwargs"))
    loss = criterion if criterion is not None else {
        "mse": nn.MSELoss(), "mae": nn.L1Loss(), "smooth_l1": nn.SmoothL1Loss()
    }[cfg.get("loss", "mse")]
    log_keys = {"val_loss", *("val_" + name for name in metric_map)}
    monitor, mode = selection_options(cfg, "val_loss", "min", log_keys)
    callbacks = list(cfg.get("callbacks", []))
    selectors = [callback for callback in callbacks if isinstance(callback, ModelCheckpoint)]
    if len(selectors) > 1 or (selectors and (
            selectors[0].monitor, selectors[0].mode, selectors[0].restore_best
    ) != (monitor, mode, True)):
        raise ValueError("Use one checkpoint callback matching Validation selection.")
    best = selectors[0] if selectors else ModelCheckpoint(monitor, mode)
    callbacks = [best, *[callback for callback in callbacks if callback is not best]]
    if cfg.get("csv_logger", True) and not any(isinstance(cb, CSVLogger) for cb in callbacks):
        callbacks.append(CSVLogger(Path(output_dir) / "02_training_history.csv"))
    if cfg.get("early_stopping") is not None:callbacks.append(EarlyStopping(**dict({"monitor":monitor,"mode":mode},**cfg["early_stopping"])))
    if cfg.get("reduce_lr") is not None:callbacks.append(ReduceLROnPlateau(**dict({"monitor":monitor,"mode":mode},**cfg["reduce_lr"])))
    indices, figure_dir = preview_examples(len(validation[0]), cfg, output_dir, default_count=4)
    if indices:
        preview_validation = tuple(values[indices] for values in validation)

        def show(model, epoch):
            regression_preview(model, *preview_validation, lower, upper, figure_dir, epoch,
                               count=len(indices), device=device,
                               figsize=cfg.get("preview_figsize", (12, 3.5)))

        # This callback runs after early stopping, before the best weights are restored.
        callbacks.append(PredictionVisualizer(show, cfg.get("preview_every", 1), epochs="first_last"))
    source={p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("mip08_*.py")}
    module_file = Path(__file__).resolve().parents[3] / "python_modules/models/quantitative.py"
    source[module_file.name] = sha256(module_file.read_bytes()).hexdigest()
    identity_options = training_identity_options(cfg, exclude=("preview_figsize", "history_figsize"))
    identity = joblib.hash((train, validation, lower, upper, seed, torch.__version__, source,
                            identity_options, repr(loss), type(opt).__qualname__, opt.defaults))
    latest, resume_from = checkpoint_locations(checkpoint, cfg)
    trainer=Trainer(model=model,loss=loss,optimizer=opt,metrics=metric_map,callbacks=callbacks,device=device,
        mixed_precision=cfg.get("mixed_precision",False),gradient_clip=cfg.get("gradient_clip"),
        resume_checkpoint=latest,resume_training=cfg.get("resume_training",False),resume_from=resume_from,
        checkpoint_every=cfg.get("checkpoint_every",1),checkpoint_keep=cfg.get("checkpoint_keep",2),
        experiment_id=identity,verbose=cfg.get("verbose",True))
    hist=trainer.fit(tl,vl,epochs=epochs)
    # The shared checkpoint callback restores the selected model before Test.
    atomic_torch_save(best.state, latest.with_name("02_inverse_state.pt"))
    # An endpoint from a shorter run becomes an intermediate figure after extension.
    endpoints = {1, int(hist["epoch"].iloc[-1])} if indices else set()
    retain_epoch_previews(figure_dir, "02_inverse", endpoints, output_dir=output_dir)
    if not hist.empty:
        save_history_plot(hist, Path(output_dir) / "02_training.png", "qMRI inverse metrics",
                          figsize=cfg.get("history_figsize"), shared_labels=True,
                          legend_subplot="loss", horizontal_pad=2,
                          show_best_epoch=True, best_epoch=best.best_epoch)
    model.eval()
    return trainer,hist,best.best_epoch

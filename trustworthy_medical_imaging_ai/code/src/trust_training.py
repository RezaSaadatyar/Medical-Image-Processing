"""Reusable ERM, Group DRO and IRMv1 trainer; stateful group weights are resumable."""
from pathlib import Path
from core.classical_resume import completed_estimator
from hashlib import sha256
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from core.epoch_session import EpochSession
from core.callbacks import PredictionVisualizer
from core.checkpoint import atomic_torch_save
from core.history import save_history_plot
from trust_models import TinyCNN,tensor_images,group_dro_weights,irm_penalty
from core.training_config import (make_optimizer, preview_examples, preview_path,
                                  retain_epoch_previews, training_identity_options)

METRICS=("accuracy","balanced_accuracy","macro_f1","macro_precision","macro_recall","macro_specificity","auroc","ap","nll","brier","ece")


def digest(a):
    a=np.ascontiguousarray(a)
    if a.dtype.hasobject:raise ValueError("Use typed arrays for fit identity.")
    return [list(a.shape),str(a.dtype),sha256(a.tobytes()).hexdigest()]


def selected_metrics(p,y,names=METRICS):
    from trust_study import _labels,bins
    from sklearn.metrics import balanced_accuracy_score,f1_score,precision_score,recall_score,roc_auc_score,average_precision_score
    p,y=_labels(p,y);names=tuple(names)
    if p.shape[1]!=2:raise ValueError("Binary reference requires ordered [0,1] columns.")
    if len(set(names))!=len(names) or set(names)-set(METRICS):raise ValueError("Unknown or duplicate metrics.")
    pred=p.argmax(1)
    def specificity():
        values=[(pred[y!=k]!=k).mean() for k in range(2) if (y!=k).any()]
        return np.mean(values) if values else np.nan
    funcs=dict(accuracy=lambda:(pred==y).mean(),
        nll=lambda:-np.log(np.clip(p[np.arange(len(y)),y],1e-15,1)).mean(),
        brier=lambda:((p-np.eye(2)[y])**2).sum(1).mean(),
        ece=lambda:sum(n*abs(c-a) for _,n,c,a in bins(p,y))/len(y),
        balanced_accuracy=lambda:balanced_accuracy_score(y,pred),
        macro_f1=lambda:f1_score(y,pred,labels=[0,1],average="macro",zero_division=0),
        macro_precision=lambda:precision_score(y,pred,labels=[0,1],average="macro",zero_division=0),
        macro_recall=lambda:recall_score(y,pred,labels=[0,1],average="macro",zero_division=0),
        macro_specificity=specificity,
        auroc=lambda:roc_auc_score(y,p[:,1]) if len(np.unique(y))==2 else np.nan,
        ap=lambda:average_precision_score(y,p[:,1]) if len(np.unique(y))==2 else np.nan)
    return {k:float(funcs[k]()) for k in names}


def held_out_classification_metrics(probabilities, labels, history, settings, *, model, condition="clean"):
    """Recompute the monitored cross-entropy and prediction metrics on a fixed cohort."""
    from core.test_metric_reporting import history_metric_names, test_metric_rows
    from trust_study import _labels

    p, y = _labels(probabilities, labels)
    names = history_metric_names(history)
    values = selected_metrics(p, y, [name for name in names if name != "loss"])
    log_p = np.log(np.clip(p, np.finfo(p.dtype).tiny, 1.))
    smoothing = settings.get("label_smoothing", 0.)
    values["loss"] = float(-(1 - smoothing) * log_p[np.arange(len(y)), y].mean()
                           - smoothing * log_p.mean())
    return test_metric_rows(names, values, model=model, condition=condition)


class GroupState(nn.Module):
    """Independent optimisation state, not part of the inference CNN."""
    def __init__(self,n,device):
        super().__init__()
        self.register_buffer("weights",torch.full((n,),1/max(n,1),device=device))


def completed_fit(path,config,inputs,fit,*,resume=False):
    """Trusted local cache for batch solvers; only completed candidates are reusable."""
    import joblib,sklearn
    path=Path(path)
    signature=joblib.hash((config,inputs,sklearn.__version__,np.__version__,
                           {p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}))
    return completed_estimator(path, signature, fit, resume=resume)


def train_model(x,y,device="cpu",seed=731,epochs=5,environment=None,method="erm",batch_size=64,
                *,validation=None,options=None,model_options=None,checkpoint=None,output_dir=None,tag="cnn",
                identity=None,loss_fn=None):
    """Fixed-budget training by default; optional validation-selected restoration.
    Train objective is ERM/DRO/IRM; validation loss is unpenalised held-out CE.
    """
    cfg=dict(options or {});architecture=dict(model_options or {})
    epochs=cfg.get("epochs",epochs);batch_size=cfg.get("batch_size",batch_size)
    if method not in ("erm","dro","irm") or epochs<1 or batch_size<2:raise ValueError("Invalid training protocol.")
    if validation is None:raise ValueError("Provide a development-only validation split.")
    if loss_fn is not None and identity is None:raise ValueError("Versioned identity required for a custom loss.")
    if method=="irm" and loss_fn is not None:raise ValueError("IRM uses CE to define its classifier-scale penalty.")
    if method=="irm" and cfg.get("mixed_precision",False):raise ValueError("IRM higher-order penalty requires full precision.")
    if cfg.get("gradient_clip") is not None and cfg["gradient_clip"]<=0:raise ValueError("Positive clip required.")
    names=tuple(cfg.get("metrics",METRICS))
    if len(set(names))!=len(names) or set(names)-set(METRICS):raise ValueError("Unknown or duplicate metrics.")
    eta=cfg.get("dro_eta",.1);penalty=cfg.get("irm_weight",1.)
    if eta<0 or penalty<0:raise ValueError("Nonnegative DRO step and IRM penalty required.")
    if method=="irm" and cfg.get("label_smoothing",0.):raise ValueError("IRM penalty requires unsmoothed CE.")
    device=torch.device(device);torch.manual_seed(seed)
    rng=np.random.default_rng(seed);model=TinyCNN(**architecture).to(device)
    if cfg.get("print_model", False):
        print(model)
        print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    opt = make_optimizer(model.parameters(), name=cfg.get("optimizer", "adam"),
                         lr=cfg.get("lr", .002), kwargs=cfg.get("optimizer_kwargs"))
    amp=bool(cfg.get("mixed_precision",False) and device.type=="cuda")
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    vx, vy = validation
    y, vy = np.asarray(y), np.asarray(vy)
    if any(labels.shape != (len(images),) or set(np.unique(labels)) != {0, 1}
           for images, labels in ((x, y), (vx, vy))):
        raise ValueError("Training and Validation require aligned one-dimensional labels with both classes.")
    xx=tensor_images(x,device);yy=torch.as_tensor(y,dtype=torch.long,device=device)
    vv=tensor_images(vx,device);vy_t=torch.as_tensor(vy,dtype=torch.long,device=device)
    if method!="erm":
        if environment is None or len(environment)!=len(y):raise ValueError("Aligned environment labels required.")
        groups=[np.flatnonzero(np.asarray(environment)==g) for g in np.unique(environment)]
        if len(groups)<2 or min(map(len,groups))<2:raise ValueError("At least two supported environments required.")
    else:groups=[]
    state=GroupState(len(groups),device)
    def ce(z,t):return loss_fn(z,t) if loss_fn else F.cross_entropy(z,t,label_smoothing=cfg.get("label_smoothing",0.))
    def evaluate(a,b):
        model.eval();parts=[];total=0.
        with torch.no_grad():
            for u,t in zip(a.split(batch_size),b.split(batch_size)):
                z=model(u);total+=float(ce(z,t))*len(t);parts.append(z.softmax(1).cpu().numpy())
        return dict(loss=total/len(b),**selected_metrics(np.concatenate(parts),b.cpu().numpy(),names))
    path=Path(checkpoint) if checkpoint else None
    callbacks=list(cfg.get("callbacks",[]))
    preview_indices, figure_dir = preview_examples(len(vv), cfg, output_dir, default_count=4)
    if preview_indices and (output_dir is not None or figure_dir is not None):
        def preview(m,e):
            import matplotlib.pyplot as plt
            with torch.no_grad():p=m(vv[list(preview_indices)]).softmax(1).cpu().numpy()
            n = len(p)
            fig, axs = plt.subplots(1, n, figsize=cfg.get("preview_figsize") or (3*n, 3), squeeze=False)
            for i, (index, ax) in enumerate(zip(preview_indices, axs[0], strict=True)):
                ax.imshow(vx[index],cmap="gray",vmin=0,vmax=1)
                ax.set_title(f"True {vy[index]} / predicted {p[i].argmax()}\nConfidence {p[i].max():.2f}");ax.axis("off")
            fig.suptitle(f"{tag} | fixed development examples | epoch {e}");fig.tight_layout()
            path = preview_path(figure_dir, tag, e)
            if path is not None:
                fig.savefig(path, bbox_inches="tight")
            plt.show()
            plt.close(fig)
        callbacks.append(PredictionVisualizer(preview, cfg.get("preview_every", 1),
                                             last_epoch=epochs, after_epoch_callbacks=True))
    config=dict(method=method,seed=seed,architecture=architecture,device=str(device),torch=str(torch.__version__),
        source={p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")},
        arrays=[digest(a) for a in (x,y,vx,vy)],environment=digest(environment) if environment is not None else None,
        batch_size=batch_size,identity=identity,custom_loss=loss_fn is not None,
        options=training_identity_options(cfg, exclude=("history_figsize", "preview_figsize", "print_model")))
    keys={"epoch","lr","elapsed_seconds","objective","steps","train_loss","val_loss",*["train_"+k for k in names],*["val_"+k for k in names]}
    # The default protocol evaluates final-budget weights and saves the best weights separately.
    restore_best = cfg.get("restore_best", False)
    session=EpochSession(model,opt,rng,path,config,monitor=cfg.get("monitor","val_loss"),mode=cfg.get("monitor_mode","min"),
        log_keys=keys,resume=cfg.get("resume_training",False),callbacks=callbacks,early_stopping=cfg.get("early_stopping"),
        reduce_lr=cfg.get("reduce_lr"),save_every=cfg.get("checkpoint_every",1),keep=cfg.get("checkpoint_keep",2),
        scaler=scaler,extra={"groups":state},verbose=cfg.get("verbose",True), csv_logger=cfg.get("csv_logger", True), experiment_name=tag, settings=cfg,
        restore_best=restore_best)
    for epoch in session.epochs(epochs):
        tick=perf_counter();model.train();values=[]
        if method=="erm":
            batches=[[idx] for idx in np.array_split(rng.permutation(len(y)),max(1,int(np.ceil(len(y)/batch_size))))]
        else:
            size=min(map(len,groups));each=max(1,batch_size//len(groups))
            parts=[np.array_split(rng.permutation(g)[:size],max(1,int(np.ceil(size/each)))) for g in groups]
            batches=list(zip(*parts))
        for pieces in batches:
            opt.zero_grad(set_to_none=True)
            indices=np.concatenate(pieces)
            with torch.autocast(device_type=device.type,enabled=amp):
                logits=model(xx[indices]); targets=yy[indices]
                z=torch.split(logits,[len(i) for i in pieces]);t=torch.split(targets,[len(i) for i in pieces])
                losses=torch.stack([ce(a,b) for a,b in zip(z,t)])
                if method=="dro":
                    new_weights=group_dro_weights(state.weights,losses,eta)
                    value=(new_weights*losses).sum()
                elif method=="irm":value=losses.mean()+penalty*torch.stack([irm_penalty(a,b) for a,b in zip(z,t)]).mean()
                else:value=losses.mean()
            if not torch.isfinite(value):raise FloatingPointError("Nonfinite training objective.")
            scaler.scale(value).backward()
            if cfg.get("gradient_clip") is not None:
                scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),cfg["gradient_clip"])
            old=scaler.get_scale();scaler.step(opt);scaler.update()
            if method=="dro" and scaler.get_scale()>=old:state.weights.copy_(new_weights)
            values.append(float(value.detach()))
        tr=evaluate(xx,yy);va=evaluate(vv,vy_t)
        row=dict(epoch=epoch,lr=float(opt.param_groups[0]["lr"]),elapsed_seconds=perf_counter()-tick,
                 objective=float(np.mean(values)),steps=len(values),train_loss=tr["loss"],val_loss=va["loss"],
                 **{"train_"+k:tr[k] for k in names},**{"val_"+k:va[k] for k in names})
        session.record(row,epochs)
        if session.stop_training:break
    best=session.finish();model.eval()
    if session.path:
        atomic_torch_save(dict(epoch=best, model=session.best.state, architecture=architecture),
                          session.path.with_suffix(".best.pt"))
    endpoints = {1, session.history[-1]["epoch"]} if preview_indices else set()
    retain_epoch_previews(figure_dir, tag, endpoints, output_dir=output_dir)
    history=[dict(r,best_epoch=best,selected_epoch=best if restore_best else len(session.history)) for r in session.history]
    if output_dir:
        save_history_plot(history, Path(output_dir) / f"{tag}_history.png", tag,
                          figsize=cfg.get("history_figsize"), shared_labels=True)
    return model,history

"""Reusable pathology training, metric selection and trusted local resume."""
from core.training_config import make_optimizer
from pathlib import Path
from core.classical_resume import completed_estimator
from hashlib import sha256
from time import perf_counter
import numpy as np
import torch
from torch import nn
from core.epoch_session import EpochSession
from core.callbacks import PredictionVisualizer
from core.checkpoint import atomic_torch_save
from core.history import save_history_plot
from pathology_metrics import metrics as binary_metrics
from core.training_config import preview_examples, preview_path, retain_epoch_previews, training_identity_options

BINARY_METRICS=("accuracy","ap","auroc","balanced_accuracy","f1","sensitivity","specificity","precision","brier")
INSTANCE_METRICS=("dice","iou","precision","recall","distance_mae","radial_mae")


def select_metrics(requested,allowed,required=()):
    names=tuple(requested)
    if len(set(names))!=len(names) or set(names)-set(allowed):raise ValueError("Unknown or duplicate metric.")
    return tuple(dict.fromkeys((*required,*names)))


def fingerprint(v):
    if isinstance(v,torch.Tensor):v=v.detach().cpu().numpy()
    if isinstance(v,np.ndarray):
        a=np.ascontiguousarray(v)
        if a.dtype.hasobject:return [list(a.shape),str(a.dtype),fingerprint(a.tolist())]
        return [list(a.shape),str(a.dtype),sha256(a.tobytes()).hexdigest()]
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {str(k):fingerprint(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [fingerprint(x) for x in v]
    return v


def source_identity():
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("pathology_*.py")}


def completed_fit(path,config,inputs,fit,*,resume=False):
    """Atomic completed classical estimator reuse; no artificial epochs."""
    import joblib,sklearn
    path=Path(path);signature=joblib.hash((config,inputs,source_identity(),sklearn.__version__,np.__version__))
    return completed_estimator(path, signature, fit, resume=resume)


def optimizer_for(model,cfg,default_weight_decay=.01):
    parameters = (p for p in model.parameters() if p.requires_grad)
    return make_optimizer(parameters, name=cfg.get("optimizer", "adamw"),
                          lr=cfg.get("lr", .001), weight_decay=default_weight_decay,
                          kwargs=cfg.get("optimizer_kwargs"))


def binary_objective(cfg,device):
    weight=cfg.get("pos_weight")
    w=torch.tensor(float(weight),device=device) if weight is not None else None
    if cfg.get("loss","bce")=="bce":return nn.BCEWithLogitsLoss(pos_weight=w)
    if cfg["loss"]=="focal":
        gamma=cfg.get("focal_gamma",2.)
        if gamma<0:raise ValueError("Focal gamma must be nonnegative.")
        def focal(z,y):
            b=nn.functional.binary_cross_entropy_with_logits(z,y,pos_weight=w,reduction="none")
            p=torch.sigmoid(z);pt=torch.where(y.bool(),p,1-p)
            return ((1-pt)**gamma*b).mean()
        return focal
    raise ValueError("Unsupported binary loss.")


def run_epochs(model,opt,cfg,*,train_epoch,evaluate,identity,names,device,epochs,monitor,mode,
               checkpoint=None,preview=None,loaders=(),tag="model"):
    total = cfg.get("epochs", epochs)
    if total < 1:
        raise ValueError("Positive epoch count required.")
    model.to(device)
    if cfg.get("gradient_clip") is not None and cfg["gradient_clip"]<=0:raise ValueError("Positive gradient clip required.")
    amp=bool(cfg.get("mixed_precision",False) and torch.device(device).type=="cuda")
    scaler=torch.amp.GradScaler("cuda",enabled=amp);rng=np.random.default_rng(cfg.get("seed",17))
    callbacks=list(cfg.get("callbacks",[]))
    if preview and cfg.get("preview_every",1):
        callbacks.append(PredictionVisualizer(preview, cfg.get("preview_every", 1),
                                             last_epoch=total, after_epoch_callbacks=True))
    path=Path(checkpoint) if checkpoint else None
    ident=dict(data=fingerprint(identity),architecture=repr(model),source=source_identity(),device=str(device),
        torch=str(torch.__version__),metrics=names,
        options=training_identity_options(cfg, exclude=("preview_figsize",)))
    keys={"epoch","lr","elapsed_seconds","train_loss","val_loss","training_loss","validation_loss"}
    keys.update(p+n for p in ("train_","val_") for n in names)
    session=EpochSession(model,opt,rng,path,ident,monitor=monitor,mode=mode,log_keys=keys,
        resume=cfg.get("resume_training",False),callbacks=callbacks,early_stopping=cfg.get("early_stopping"),
        reduce_lr=cfg.get("reduce_lr"),save_every=cfg.get("checkpoint_every",1),keep=cfg.get("checkpoint_keep",2),
        scaler=scaler,loaders=loaders,verbose=cfg.get("verbose",True), csv_logger=cfg.get("csv_logger", True), experiment_name=tag, settings=cfg)
    def update(closure):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=torch.device(device).type,enabled=amp):loss=closure()
        if not torch.isfinite(loss):raise ValueError("Non-finite objective.")
        scaler.scale(loss).backward()
        if cfg.get("gradient_clip") is not None:
            scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),cfg["gradient_clip"])
        scaler.step(opt);scaler.update()
        return float(loss.detach())
    for e in session.epochs(total):
        tick=perf_counter();model.train();loss=train_epoch(update,rng)
        model.eval()
        with torch.no_grad():
            tr=evaluate("train",names);va=evaluate("val",names)
        row=dict(epoch=e,lr=float(opt.param_groups[0]["lr"]),elapsed_seconds=perf_counter()-tick,
                 train_loss=float(loss),val_loss=va["loss"],training_loss=float(loss),validation_loss=va["loss"],
                 **{"train_"+n:tr[n] for n in names},**{"val_"+n:va[n] for n in names})
        session.record(row,total)
        if session.stop_training:break
    selected=session.finish();model.eval()
    if session.path:
        atomic_torch_save(dict(epoch=selected,
                               state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                               configuration=ident), session.path.with_suffix(".best.pt"))
    return session.history,selected


def history_plot(history, output_dir, tag, *, figsize=None, shared_labels=True):
    save_history_plot(history, Path(output_dir) / f"{tag}_history.png", tag,
                      figsize=figsize, shared_labels=shared_labels)


def settings_for_export(settings):
    """Record model settings without serialising live callback instances."""
    return {key: str(value) if isinstance(value, Path) else value
            for key, value in settings.items() if key != "callbacks"}


def validation_preview(batches, config, output_dir, tag, draw):
    """Build a fixed preview and clean obsolete figures after a successful run."""
    indices, directory = preview_examples(len(batches), config, output_dir)
    wanted = set(indices)

    def show(model, epoch):
        for index, batch in enumerate(batches):
            if index in wanted:
                path = preview_path(directory, tag, epoch, index=index if len(indices)>1 else None)
                draw(model, epoch, batch, path)
            if index == max(wanted):
                break

    def finish(history):
        retain_epoch_previews(directory, tag,
                              {1, history[-1]["epoch"]} if indices else set(),
                              indices=indices if len(indices) > 1 else (None,),
                              output_dir=output_dir)

    return show if indices else None, finish


def binary_preview(model,forward,batch,device,path,epoch,*,figsize=(9,3)):
    import matplotlib.pyplot as plt
    x,y=batch
    with torch.no_grad():p=forward(model,[a.to(device) for a in x]).sigmoid().flatten().cpu().numpy()
    y=y.flatten().cpu().numpy()
    count=min(len(y),6);fig,axes=plt.subplots(1,2,figsize=figsize)
    a=x[0]
    if a.ndim==4 and a.shape[1] in (1,3):
        im=a[0].detach().cpu().permute(1,2,0).numpy().squeeze();axes[0].imshow(im,cmap="gray");axes[0].axis("off")
    elif a.ndim==5:
        im=a[0,0].detach().cpu().permute(1,2,0).numpy();axes[0].imshow(im);axes[0].axis("off")
    else:
        axes[0].axis("off");axes[0].text(.05,.5,f"Fixed development input\nTensor shape: {tuple(a.shape)}",transform=axes[0].transAxes)
    axes[0].set_title("Development input")
    axes[1].plot(np.arange(count),y[:count],"o",label="Reference")
    axes[1].plot(np.arange(count),p[:count],"s",label="Probability");axes[1].set(ylim=(-.05,1.05),xlabel="Unit",title=f"Epoch {epoch}");axes[1].legend()
    fig.tight_layout()
    if path is not None:fig.savefig(path,bbox_inches="tight")
    plt.show();plt.close(fig)


def train_binary(model,train_batches,val_batches,forward,device,epochs=5,*,options=None,checkpoint=None,output_dir=None,tag="binary",identity=None,adapter=None,optimizer=None,criterion=None):
    """Train only; AP selection mandatory under original development protocol."""
    cfg=dict(options or {});model.to(device)
    names=select_metrics(cfg.get("metrics",BINARY_METRICS),BINARY_METRICS,("ap",))
    opt = optimizer if optimizer is not None else optimizer_for(model, cfg)
    criterion = criterion if criterion is not None else binary_objective(cfg, device)
    adapter=adapter or (lambda x,y:(x,y))
    def unpack(batch):
        x,y=adapter(*batch);return [a.to(device) for a in x],y.float().to(device).reshape(-1)
    def train_epoch(update,rng):
        total,n=0.,0
        for batch in train_batches:
            x,y=unpack(batch);total+=update(lambda:criterion(forward(model,x).reshape(-1),y))*len(y);n+=len(y)
        if not n:raise ValueError("Empty training input.")
        return total/n
    def evaluate(split,names):
        ys=[];ps=[];total=0.;n=0
        for batch in (train_batches if split=="train" else val_batches):
            x,y=unpack(batch);z=forward(model,x).reshape(-1)
            total+=float(criterion(z,y))*len(y);n+=len(y);ys.extend(y.cpu().tolist());ps.extend(z.float().sigmoid().cpu().tolist())
        if not n:raise ValueError("Empty evaluation input.")
        return dict(loss=total/n,**{k:v for k,v in binary_metrics(ys,ps,names=names).items() if k in names})
    train_preview = finish_preview = None
    # Private data adapters keep the caller's existing export restriction.
    if output_dir is not None:
        train_preview, finish_preview = validation_preview(
            val_batches, cfg, output_dir, tag,
            lambda m, e, batch, target: binary_preview(
                m, forward, unpack(batch), device, target, e,
                figsize=cfg.get("preview_figsize", (9, 3)),
            ),
        )
    if identity is None:
        if not isinstance(train_batches,(list,tuple)) or not isinstance(val_batches,(list,tuple)):
            raise ValueError("DataLoader training requires explicit data identity.")
        identity=[train_batches,val_batches]
    loaders=tuple(v for v in (train_batches,val_batches) if isinstance(v,torch.utils.data.DataLoader))
    h,selected=run_epochs(model,opt,cfg,train_epoch=train_epoch,evaluate=evaluate,identity=[identity,{k:v for k,v in model.state_dict().items()}],names=names,
        device=device,epochs=epochs,monitor="val_ap",mode="max",checkpoint=checkpoint,preview=train_preview,loaders=loaders,tag=tag)
    if finish_preview is not None:
        finish_preview(h)
    return [dict(r,loss=r["train_loss"],validation_ap=r["val_ap"],training_seconds=r["elapsed_seconds"],selected_epoch=selected) for r in h]


@torch.inference_mode()
def evaluate_instances(model, loader, device, names, *, threshold=.5, weights=None):
    from pathology_v9_models import instance_loss

    model.eval()
    weights = weights or {}
    sums=np.zeros(7);total=0.;n=0
    for x,fg,d,r in loader:
        x,fg,d,r=[v.to(device) for v in (x,fg,d,r)];outputs=model(x)
        total+=float(instance_loss(outputs,fg,d,r,**weights))*len(x);n+=len(x)
        logits,dist,rad=outputs;truth=fg.bool();pred=logits.sigmoid()>=threshold;rm=truth[:,None].expand_as(rad)
        sums+=np.array([(pred&truth).sum().item(),(pred&~truth).sum().item(),(~pred&truth).sum().item(),
            (dist[truth]-d[truth]).abs().sum().item(),truth.sum().item(),(rad[rm]-r[rm]).abs().sum().item(),rm.sum().item()])
    if not n:
        raise ValueError("Empty instance evaluation input.")
    tp,fp,fn,de,dn,re,rn=sums
    values=dict(dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,
        precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn) if tp+fn else 0.,
        distance_mae=de/dn if dn else float("nan"),radial_mae=re/rn if rn else float("nan"))
    return dict(loss=total/n,**{k:values[k] for k in names})


def fit_instances(model,train_loader,val_loader,device,*,options,identity,checkpoint,output_dir,tag="03_instance",optimizer=None):
    from pathology_v9_models import instance_loss
    cfg = dict(options)
    model.to(device)
    opt = optimizer if optimizer is not None else optimizer_for(model, cfg)
    names=select_metrics(cfg.get("metrics",INSTANCE_METRICS),INSTANCE_METRICS)
    threshold=cfg.get("threshold",.5);weights=cfg.get("loss_weights",{})
    if not 0<threshold<1:raise ValueError("Threshold must be in (0,1).")
    def train_epoch(update,rng):
        total,n=0.,0
        for x,fg,d,r in train_loader:
            x,fg,d,r=[v.to(device) for v in (x,fg,d,r)]
            total+=update(lambda:instance_loss(model(x),fg,d,r,**weights))*len(x);n+=len(x)
        return total/n
    def evaluate(split,names):
        loader = train_loader if split == "train" else val_loader
        return evaluate_instances(model, loader, device, names, threshold=threshold, weights=weights)
    def draw(m, e, batch, path):
        import matplotlib.pyplot as plt
        x,fg,d,r=batch
        with torch.no_grad():z,dist,_=m(x[:1].to(device))
        fig,axes=plt.subplots(1,4,figsize=cfg.get("preview_figsize", (10, 3)))
        for ax,img,title in zip(axes,[x[0,0],fg[0],z[0].sigmoid().cpu(),dist[0].cpu()],["Input","Foreground reference","Probability","Distance prediction"]):
            ax.imshow(img.numpy(),cmap="gray");ax.set_title(title);ax.axis("off")
        fig.tight_layout()
        if path is not None:fig.savefig(path)
        plt.show();plt.close(fig)
    preview, finish_preview = validation_preview(val_loader, cfg, output_dir, tag, draw)
    history, selected = run_epochs(model,opt,cfg,train_epoch=train_epoch,evaluate=evaluate,identity=identity,names=names,device=device,
        epochs=8,monitor="val_loss",mode="min",checkpoint=checkpoint,preview=preview,loaders=(train_loader,val_loader),tag=tag)
    finish_preview(history)
    return history, selected

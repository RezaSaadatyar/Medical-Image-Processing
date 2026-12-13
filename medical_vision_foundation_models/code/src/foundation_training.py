"""Task-aware fit engine using the repository's epoch-session checkpoint contract."""
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from contextlib import contextmanager
import numpy as np
import torch
from torch import nn
from core.epoch_session import EpochSession
from core.callbacks import PredictionVisualizer
from core.checkpoint import atomic_torch_save
from core.history import save_history_plot
from core.training_config import preview_examples, preview_path, retain_epoch_previews, training_identity_options

CLASS_METRICS=("accuracy","balanced_accuracy","macro_f1","macro_precision","macro_recall")
TASK_METRICS={"classification":CLASS_METRICS,"denoising":("mse","mae"),"mae":("masked_mse","masked_mae"),
              "contrastive":("view_cosine",),"distillation":("view_cosine",),
              "segmentation":("dice","iou","precision","recall")}


def history_plot(history, path, title=None, *, figsize=None):
    """Plot every logged epoch, with a shared Epoch label."""
    save_history_plot(history, path, title, figsize=figsize, shared_labels=True)


def mask_scores(tp, fp, fn):
    """Pool foreground decisions across the cases of one evaluation condition."""
    return {
        "dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.,
        "precision": tp / (tp + fp) if tp + fp else 0.,
        "recall": tp / (tp + fn) if tp + fn else 0.,
    }


def mask_case_statistics(logits, target, cfg):
    from prompt_masks import loss as mask_loss

    truth = torch.as_tensor(target, device=logits.device).reshape_as(logits)
    value = mask_loss(logits, truth.float(), **cfg.get("loss_weights", {}))
    pred = logits.sigmoid() >= cfg.get("threshold", .5)
    truth = truth.bool()
    return dict(loss=float(value), tp=int((pred & truth).sum()),
                fp=int((pred & ~truth).sum()), fn=int((~pred & truth).sum()))


def objective(task, model, x, y, cfg):
    from vision_study import augment
    from representation_models import masked_loss, nt_xent
    from prompt_masks import loss as mask_loss
    strength=cfg.get("augmentation_strength",.08)
    if task=="classification":
        z=model(x); value=nn.functional.cross_entropy(z,y.long(),label_smoothing=cfg.get("label_smoothing",0.))
        return value,(y,z.argmax(1))
    if task=="denoising":
        z=model(augment(x,strength)); err=z-x
        value=err.abs().mean() if cfg.get("loss","mse")=="mae" else err.square().mean()
        return value,dict(mse=err.square().mean(),mae=err.abs().mean())
    if task=="mae":
        z,t,mask=model.reconstruct(x,cfg.get("mask_ratio",.75));err=(z-t)[mask]
        value=masked_loss(z,t,mask) if cfg.get("loss","mse")=="mse" else err.abs().mean()
        return value,dict(masked_mse=err.square().mean(),masked_mae=err.abs().mean())
    if task in ("contrastive","distillation"):
        a,b=augment(x,strength),augment(x,strength)
        if task=="contrastive":
            u,v=model(a),model(b); value=nt_xent(u,v,cfg.get("temperature",.2))
        else:
            value,u,v=model.loss(a,b,return_views=True)
        return value,dict(view_cosine=nn.functional.cosine_similarity(u.float(),v.float()).mean())
    if task=="segmentation":
        z=model(x); value=mask_loss(z,y,**cfg.get("loss_weights",{}))
        p=z.sigmoid()>=cfg.get("threshold",.5); t=y.bool()
        return value,(int((p&t).sum()),int((p&~t).sum()),int((~p&t).sum()))
    raise ValueError("Unsupported task.")

def digest(a):
    a=np.ascontiguousarray(a)
    return [list(a.shape),str(a.dtype),sha256(a.tobytes()).hexdigest()]

def state_id(model):
    return {k:digest(v.detach().cpu().numpy()) for k,v in model.state_dict().items()}

def train_loop(model,images,labels,device,loss_fn=None,epochs=3,batch=32,lr=.001,min_batch=1,
               *,validation=None,task="classification",options=None,checkpoint=None,output=None,
               tag="model",prepare=None,identity=None,preview=None,objective_fn=None,optimizer=None):
    """Epoch-boundary resume; train/validation evaluated on complete eligible batches."""
    from vision_study import tensor
    from probe_protocol import metrics
    cfg=dict(options or {});epochs=cfg.get("epochs",epochs);batch=cfg.get("batch_size",batch);lr=cfg.get("lr",lr)
    if validation is None:raise ValueError("Independent development validation is required.")
    if epochs<1 or batch<min_batch or cfg.get("gradient_clip",1) is not None and cfg.get("gradient_clip",1)<=0:
        raise ValueError("Invalid training controls.")
    if task not in TASK_METRICS:raise ValueError(task)
    if loss_fn is not None:raise ValueError("Use objective_fn (loss and task statistics) instead of the legacy loss-only callable.")
    if objective_fn is not None and not identity:raise ValueError("A custom objective requires explicit versioned identity.")
    names=tuple(cfg.get("metrics",TASK_METRICS[task]))
    if len(set(names))!=len(names) or set(names)-set(TASK_METRICS[task]):raise ValueError("Unknown or duplicate metrics.")
    if task in ("denoising","mae") and cfg.get("loss","mse") not in ("mse","mae"):raise ValueError("Unknown reconstruction loss.")
    if task=="segmentation" and not 0<cfg.get("threshold",.5)<1:raise ValueError("Invalid threshold.")
    if task=="distillation" and not 0<=cfg.get("ema_momentum",.99)<1:raise ValueError("Invalid EMA momentum.")
    device=torch.device(device);model.to(device);params=[p for p in model.parameters() if p.requires_grad]
    from core.training_config import make_optimizer
    opt = optimizer if optimizer is not None else make_optimizer(
        params, name=cfg.get("optimizer", "adamw"), lr=lr, kwargs=cfg.get("optimizer_kwargs"),
    )
    amp=bool(cfg.get("mixed_precision",False) and device.type=="cuda")
    scaler=torch.amp.GradScaler("cuda",enabled=amp);rng=np.random.default_rng(cfg.get("seed",42))
    prepare=prepare or (lambda a,y:(tensor(a,device),torch.as_tensor(y,device=device)))
    va,vy=validation
    def batches(a,y,shuffle=False):
        indices=torch.randperm(len(a)) if shuffle else torch.arange(len(a))
        chunks=list(indices.split(batch))
        if len(chunks)>1 and len(chunks[-1])<min_batch:
            chunks[-2]=torch.cat((chunks[-2],chunks[-1]));chunks.pop()
        for ix in chunks:
            if len(ix)>=min_batch:yield prepare(a[ix.numpy()],y[ix.numpy()])
    def compute(x,y):
        value,stats=(objective_fn(task,model,x,y,cfg) if objective_fn else objective(task,model,x,y,cfg))
        return value,stats
    @contextmanager
    def fixed_rng():
        devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=="cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(cfg.get("evaluation_seed",1234))
            yield
    def evaluate(a,y):
        model.eval();total=0.;count=0;ys=[];ps=[];sums={k:0. for k in names};tp=fp=fn=0
        with fixed_rng(),torch.no_grad():
            for x,target in batches(a,y):
                value,stats=compute(x,target);n=len(target);total+=float(value)*n;count+=n
                if task=="classification":
                    ys.extend(stats[0].cpu().tolist());ps.extend(stats[1].cpu().tolist())
                elif task=="segmentation":
                    t,f,g=stats;tp+=t;fp+=f;fn+=g
                else:
                    for k in names:sums[k]+=float(stats[k])*n
        if count==0:raise ValueError("No eligible evaluation samples.")
        if task=="classification":result=metrics(ys,ps,names=names)
        elif task=="segmentation":
            all_scores = mask_scores(tp, fp, fn)
            result={k:all_scores[k] for k in names}
        else:result={k:sums[k]/count for k in names}
        return dict(loss=total/count,**result)
    path=Path(checkpoint) if checkpoint else None
    indices, figure_dir = preview_examples(len(va), cfg, output)
    manages_previews = preview is None
    if preview is None and indices and (output is not None or figure_dir is not None):
        def draw(m, e, index):
            import matplotlib.pyplot as plt
            from vision_study import augment
            from representation_models import unpatchify
            x,y=prepare(va[index:index+1], vy[index:index+1])
            im=x[0,0].detach().cpu()
            if im.ndim==3:im=im[im.shape[0]//2]
            fig,axs=plt.subplots(1,3,figsize=cfg.get("preview_figsize", (9, 3)))
            axs[0].imshow(im,cmap="gray");axs[0].set_title("Fixed validation input")
            if task=="classification":
                p=m(x).softmax(1)[0].cpu();axs[1].bar(range(len(p)),p)
                axs[1].set_title(f"Reference {int(y[0])} | predicted {int(p.argmax())}")
                axs[2].axis("off")
            elif task in ("denoising","mae"):
                if task=="denoising":a=augment(x,cfg.get("augmentation_strength",.08));b=m(a)
                else:
                    z,t,mask=m.reconstruct(x,cfg.get("mask_ratio",.75))
                    a=t.clone();a[mask]=0;b=t.clone();b[mask]=z[mask]
                    height, width = x.shape[-2:]
                    a=unpatchify(a,height,width,m.patch_size);b=unpatchify(b,height,width,m.patch_size)
                for ax,img,title in zip(axs[1:],(a,b),("Corrupted / masked","Reconstructed")):
                    ax.imshow(img[0,0].cpu(),cmap="gray",vmin=0,vmax=1);ax.set_title(title);ax.axis("off")
            elif task=="segmentation":
                z=m(x).sigmoid()[0,0].cpu();t=y[0,0].cpu()
                if t.ndim==3:t=t[t.shape[0]//2];z=z[z.shape[0]//2]
                for ax,img,title in zip(axs[1:],(t,z),("Reference","Predicted probability")):
                    ax.imshow(img,cmap="gray",vmin=0,vmax=1);ax.set_title(title);ax.axis("off")
            else:
                enc=m.student.encoder if task=="distillation" else m.encoder
                a=augment(x,cfg.get("augmentation_strength",.08));axs[1].imshow(a[0,0].cpu(),cmap="gray")
                axs[1].set_title("Augmented view")
                axs[2].plot(enc(x)[0].cpu(),label="input");axs[2].plot(enc(a)[0].cpu(),label="view");axs[2].legend()
                axs[2].set_title("Representation")
            axs[0].axis("off");fig.suptitle(f"{tag} | epoch {e}");fig.tight_layout()
            filename = preview_path(figure_dir, tag, e, index=index if len(indices)>1 else None)
            if filename is not None:
                fig.savefig(filename, bbox_inches="tight")
            plt.show()
            plt.close(fig)

        def preview(m, epoch):
            for index in indices:
                draw(m, epoch, index)
    callbacks=list(cfg.get("callbacks",[]))
    if preview and indices and cfg.get("preview_every", 1):
        def show(m,e):
            with fixed_rng(),torch.no_grad():preview(m,e)
        callbacks.append(PredictionVisualizer(show, cfg.get("preview_every", 1),
                                             last_epoch=epochs, after_epoch_callbacks=True))
    keys={"epoch","lr","elapsed_seconds","train_loss","val_loss",*["train_"+n for n in names],*["val_"+n for n in names]}
    source={p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
    ident=dict(task=task,source=source,architecture=repr(model),initial=state_id(model),data=[digest(a) for a in (images,labels,va,vy)],
               identity=identity,custom_objective=objective_fn is not None,device=str(device),torch=str(torch.__version__),batch=batch,lr=lr,min_batch=min_batch,
               config=training_identity_options(cfg, exclude=("history_figsize", "preview_figsize")))
    session=EpochSession(model,opt,rng,path,ident,monitor=cfg.get("monitor","val_loss"),mode=cfg.get("monitor_mode","min"),
        log_keys=keys,resume=cfg.get("resume_training",False),callbacks=callbacks,early_stopping=cfg.get("early_stopping"),
        reduce_lr=cfg.get("reduce_lr"),save_every=cfg.get("checkpoint_every",1),keep=cfg.get("checkpoint_keep",2),
        scaler=scaler,verbose=cfg.get("verbose",True), csv_logger=cfg.get("csv_logger", True), experiment_name=tag, settings=cfg)
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
    for epoch in session.epochs(epochs):
        start=perf_counter();model.train();total=0.;count=0
        for x,y in batches(images,labels,cfg.get("shuffle",True)):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp):value,_=compute(x,y)
            if not torch.isfinite(value):raise FloatingPointError("Non-finite training objective.")
            scaler.scale(value).backward()
            if cfg.get("gradient_clip") is not None:
                scaler.unscale_(opt);nn.utils.clip_grad_norm_(params,cfg["gradient_clip"])
            old=scaler.get_scale();scaler.step(opt);scaler.update()
            if task=="distillation" and scaler.get_scale()>=old:model.ema(cfg.get("ema_momentum",.99))
            total+=float(value.detach())*len(y);count+=len(y)
        if not count:raise ValueError("No eligible training batch.")
        tr=evaluate(images,labels);v=evaluate(va,vy)
        row=dict(epoch=epoch,lr=float(opt.param_groups[0]["lr"]),elapsed_seconds=perf_counter()-start,
                 train_loss=total/count,val_loss=v["loss"],**{"train_"+k:tr[k] for k in names},**{"val_"+k:v[k] for k in names})
        session.record(row,epochs)
        if session.stop_training:break
    selected=session.finish();model.eval()
    if session.path:
        atomic_torch_save({"epoch": selected, "model": model.state_dict()}, session.path.with_suffix(".best.pt"))
    if manages_previews:
        retain_epoch_previews(figure_dir, tag,
                              {1, session.history[-1]["epoch"]} if indices else set(),
                              indices=indices if len(indices) > 1 else (None,), output_dir=output)
    rows=[dict(r,mean_batch_loss=r["train_loss"],selected_epoch=selected) for r in session.history]
    if output:
        history_plot(rows, Path(output) / f"{tag}_history.png", tag, figsize=cfg.get("history_figsize"))
    return rows,dict(seconds=sum(r["elapsed_seconds"] for r in rows),trainable=sum(p.numel() for p in params),
                     total=sum(p.numel() for p in model.parameters()),peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
                     device=str(device),batch=batch,epochs=len(rows),lr=lr,selected_epoch=selected)


class PretrainedClassifier(nn.Module):
    """Pinned pretrained encoder/head adapter; frozen encoder stays in eval mode."""
    def __init__(self,encoder,head):
        super().__init__();self.encoder=encoder;self.head=head
    def train(self,mode=True):
        super().train(mode)
        if not any(p.requires_grad for p in self.encoder.parameters()):self.encoder.eval()
        return self
    def forward(self,x):
        return self.head(self.encoder(pixel_values=x).last_hidden_state[:,0])

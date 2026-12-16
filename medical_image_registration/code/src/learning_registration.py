# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Compact VoxelMorph-inspired CNN and attention-assisted dense registration."""

from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from registration_config import (checkpoint_directory, EPOCHS, LR, SMOOTH_WEIGHT, MAX_DISPLACEMENT,
                                 protocol, seed_everything, INTEGRATION_STEPS,
                                 INVERSE_WEIGHT)
from registration_data import load_case
from registration_geometry import dice, warp
from registration_reporting import metric_names, registration_metrics, average_metrics, preview_registration, file_fingerprint
from core.epoch_session import EpochSession
from core.callbacks import PredictionVisualizer
from core.checkpoint import atomic_torch_save
from core.training_config import (make_optimizer, preview_examples, preview_path,
                                  retain_epoch_previews, training_identity_options)
from python_modules.models.registration import (DenseRegistration, conv_block, torch_warp,
                                               compose_fields_torch, integrate_velocity_torch)

def similarity_loss(fixed, warped, kind="ncc"):
    if kind=="mse":return F.mse_loss(fixed,warped)
    if kind=="mae":return F.l1_loss(fixed,warped)
    if kind!="ncc":raise ValueError("Unknown image similarity loss.")
    a = fixed.flatten(1)
    b = warped.flatten(1)
    a = a-a.mean(1,keepdim=True)
    b = b-b.mean(1,keepdim=True)
    return 1-F.cosine_similarity(a,b,dim=1,eps=1e-8).mean()

def smoothness(field, spacing_xyz):
    # Physical derivative of displacement along local orthogonal grid axes.
    spacing = field.new_tensor(np.asarray(spacing_xyz)[::-1].copy())
    physical = field*spacing[None,:,None,None,None]
    terms = [torch.diff(physical,dim=axis+2).square().mean()/spacing[axis].square()
             for axis in range(3)]
    return sum(terms)/3

def inverse_loss(forward, backward, spacing_xyz):
    grid = torch.stack(torch.meshgrid(*[
        torch.arange(n, device=forward.device, dtype=forward.dtype)
        for n in forward.shape[2:]], indexing="ij"), dim=0)[None]
    coords = grid + forward
    valid = torch.ones_like(coords[:, 0], dtype=torch.bool)
    for i, n in enumerate(forward.shape[2:]):
        valid = valid & (coords[:, i] >= 0) & (coords[:, i] <= n-1)
    spacing = forward.new_tensor(np.asarray(spacing_xyz)[::-1].copy())
    residual = compose_fields_torch(backward, forward) * spacing[None,:,None,None,None]
    squared = residual.square().sum(dim=1)
    # Penalise excursions as well as in-domain composition error.
    # Otherwise moving every sample outside the domain can yield zero loss.
    outside = torch.stack([coords[:, i] - coords[:, i].clamp(0, n-1)
                           for i, n in enumerate(forward.shape[2:])], dim=1)
    outside_mm = outside * spacing[None,:,None,None,None]
    return ((squared * valid).sum() / valid.sum().clamp_min(1)
            + outside_mm.square().sum(dim=1).mean())


def supervised_field_loss(predicted, reference, spacing_xyz):
    """Known synthetic displacement supervision in squared millimetres."""
    if predicted.shape != reference.shape:
        raise ValueError("Displacement supervision requires matched fields.")
    spacing = predicted.new_tensor(np.asarray(spacing_xyz)[::-1].copy())
    return ((predicted-reference)*spacing[None,:,None,None,None]).square().mean()


def soft_dice_loss(fixed_mask, moving_mask, field):
    """Optional differentiable binary-mask supervision, training masks only."""
    warped = torch_warp(moving_mask.float(), field)
    fixed = fixed_mask.float()
    return 1 - (2*(fixed*warped).sum()+1e-6)/(fixed.sum()+warped.sum()+1e-6)


def build_model(name, **kwargs):
    if name not in ("cnn_dense","attention_dense","cnn_svf"):
        raise ValueError(name)
    settings = {"max_displacement": MAX_DISPLACEMENT, "integration_steps": INTEGRATION_STEPS, **kwargs}
    return DenseRegistration(attention=name=="attention_dense",
                             stationary_velocity=name=="cnn_svf", **settings)


def inspect_model(name, **kwargs):
    """Check the configured model on one small synthetic input before training."""
    model = build_model(name, **kwargs)
    with torch.inference_mode():
        example = torch.zeros(1, 1, 16, 16, 16)
        field = model(example, example)
    return {
        "model": name,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "initial_max_abs_offset": float(field.abs().max()),
    }, tuple(field.shape)


def tensors(case,device):
    return tuple(torch.from_numpy(case[k]).float()[None,None].to(device)
                 for k in ("fixed","moving"))

@torch.inference_mode()
def predict_field(model,case,device):
    model.eval()
    fixed,moving = tensors(case,device)
    return model(fixed,moving)[0].cpu().numpy()

# ============= 03. Image-Only Training and Validation Selection ==============
def registration_objective(model, case, device, cfg):
    amp = bool(cfg.get("mixed_precision", False) and torch.device(device).type == "cuda")
    fixed,moving=tensors(case,device)
    # Use FP32 for resampling, integration and geometry even under AMP.
    with torch.autocast(device_type=torch.device(device).type,enabled=amp):
        raw=model.predict_parameters(fixed,moving)
    raw=raw.float()
    field=integrate_velocity_torch(raw,model.integration_steps) if model.stationary_velocity else raw
    sim=similarity_loss(fixed,torch_warp(moving,field),cfg.get("similarity","ncc"))
    reg=smoothness(field,case["spacing_xyz"])
    inv=field.new_zeros(())
    if model.stationary_velocity:
        with torch.autocast(device_type=torch.device(device).type,enabled=amp):
            reverse=model.predict_parameters(moving,fixed)
        backward=integrate_velocity_torch(reverse.float(),model.integration_steps)
        inv=.5*(inverse_loss(field,backward,case["spacing_xyz"])+inverse_loss(backward,field,case["spacing_xyz"]))
    loss=sim+cfg.get("smooth_weight",SMOOTH_WEIGHT)*reg+cfg.get("inverse_weight",INVERSE_WEIGHT)*inv
    return loss,sim,reg,inv,field

def fit_model(name, cache, train_rows, val_rows, device, *, options=None, output_dir=None,
              model_factory=build_model, model=None, optimizer=None):
    """Fit one model on Training pairs and restore the Validation-selected weights."""
    cfg=dict(options or {})
    if not train_rows or not val_rows or any(r["split"]!="train" for r in train_rows) or any(r["split"]!="val" for r in val_rows):
        raise ValueError("Expected distinct Train and Validation partitions.")
    seed = cfg.get("seed", 17)
    names=metric_names(cfg.get("metrics"))
    if model is None:
        seed_everything(seed)
        model = model_factory(name, **cfg.get("model_kwargs", {})).to(device)
    model_settings = getattr(model, "configuration", cfg.get("model_kwargs", {}))
    opt = optimizer if optimizer is not None else make_optimizer(
        model.parameters(), name=cfg.get("optimizer", "adamw"), lr=cfg.get("lr", LR),
        weight_decay=cfg.get("weight_decay", 1e-4), kwargs=cfg.get("optimizer_kwargs"),
    )
    parameter_names = {id(parameter): key for key, parameter in model.named_parameters()}
    optimizer_configuration = {
        "type": type(opt).__qualname__,
        "groups": [{**group, "params": [parameter_names[id(p)] for p in group["params"]]}
                   for group in opt.param_groups],
    }
    rng=np.random.default_rng(seed)
    checkpoint=checkpoint_directory(cache)/f"{name}.pt"
    epochs=cfg.get("epochs",EPOCHS)
    amp=bool(cfg.get("mixed_precision",False) and torch.device(device).type=="cuda")
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    callbacks=list(cfg.get("callbacks",[]))
    preview_cfg = {**cfg, "preview_dir": cfg.get("preview_dir") or cache / "spatial_v9"}
    indices, figure_dir = preview_examples(len(val_rows), preview_cfg, output_dir)
    preview_stem = f"04_{name}"
    displayed_epochs = []
    if indices:
        samples = [(index, load_case(cache, val_rows[index])) for index in indices]

        def preview(candidate, epoch):
            for index, sample in samples:
                path = preview_path(figure_dir, preview_stem, epoch,
                                    index=index if len(indices) > 1 else None)
                preview_registration(sample, predict_field(candidate, sample, device),
                                     title=f"{name} | Validation | epoch {epoch}", path=path,
                                     figsize=cfg.get("preview_figsize", (14, 7)))
            displayed_epochs.append(epoch)

        endpoints = cfg.get("preview_endpoints", False)
        callbacks.append(PredictionVisualizer(
            preview, cfg.get("preview_every", 1), last_epoch=epochs if endpoints else None,
            after_epoch_callbacks=endpoints, epochs=cfg.get("preview_epochs"),
        ))
    keys=["loss","similarity_loss","smoothness","inverse_mm2"]
    fingerprint=[(r,file_fingerprint(cache/"prepared"/r["file"])) for r in [*train_rows,*val_rows]]
    identity={"model":name,"protocol":protocol(),"cases":fingerprint,"metrics":names,
        "architecture": model_settings, "optimizer": optimizer_configuration,
        "torch":str(torch.__version__),"device":str(device),
        "options": training_identity_options(
            cfg, exclude=("preview_every", "preview_endpoints", "preview_epochs", "preview_seed",
                          "preview_figsize", "preview_count", "display_every"))}
    session=EpochSession(model,opt,rng,checkpoint.with_suffix(".latest.pt"),identity,
        monitor="val_dice",log_keys={p+k for p in ("train_","val_") for k in keys+names},
        resume=cfg.get("resume_training",False),callbacks=callbacks,early_stopping=cfg.get("early_stopping"),
        reduce_lr=cfg.get("reduce_lr"),save_every=cfg.get("checkpoint_every",1),
        keep=cfg.get("checkpoint_keep",1),scaler=scaler,verbose=cfg.get("verbose",True), csv_logger=cfg.get("csv_logger", True), experiment_name=name, settings=cfg)
    def evaluate(rows):
        model.eval();losses=[];metrics=[]
        with torch.no_grad():
            for row in rows:
                case=load_case(cache,row)
                *values,field=registration_objective(model, case, device, cfg)
                losses.append([float(v) for v in values])
                metrics.append(registration_metrics(case,field[0].cpu().numpy(),names))
        return dict(zip(keys,map(float,np.mean(losses,axis=0)))),average_metrics(metrics,names)
    for epoch in session.epochs(epochs):
        model.train();started=perf_counter();losses=[]
        for index in rng.permutation(len(train_rows)):
            case=load_case(cache,train_rows[int(index)])
            opt.zero_grad(set_to_none=True)
            loss,sim,reg,inv,field=registration_objective(model, case, device, cfg)
            if not torch.isfinite(loss):raise ValueError("Non-finite registration loss.")
            scaler.scale(loss).backward()
            if cfg.get("max_grad_norm",1.) is not None:
                scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),cfg.get("max_grad_norm",1.))
            scaler.step(opt);scaler.update()
            losses.append([float(v.detach()) for v in (loss,sim,reg,inv)])
            del loss,sim,reg,inv,field
        if torch.device(device).type=="cuda":torch.cuda.synchronize(device)
        elapsed=perf_counter()-started
        _,tr=evaluate(train_rows);vl,va=evaluate(val_rows)
        vals=dict(zip(keys,map(float,np.mean(losses,axis=0))))
        session.record({"model":name,"epoch":epoch,"training_seconds":elapsed,
            "validation_dice":va["dice"],"lr":opt.param_groups[0]["lr"],
            **{"train_"+k:v for k,v in dict(vals,**tr).items()},
            **{"val_"+k:v for k,v in dict(vl,**va).items()}},epochs)
        if session.stop_training:break
    selected=session.finish()
    atomic_torch_save({"model":name,"protocol":protocol(),"epoch":selected,
        "model_kwargs": model_settings,
        "objective_settings": {key: cfg[key] for key in (
            "similarity", "smooth_weight", "inverse_weight", "mixed_precision",
        ) if key in cfg},
        "state_dict":session.best.state},checkpoint)
    if not cfg.get("resume_training") or session.first_epoch <= len(session.history):
        retain_epoch_previews(figure_dir, preview_stem, displayed_epochs,
                              indices=indices if len(indices) > 1 else (None,), output_dir=output_dir)
    history = pd.DataFrame(session.history)
    history.attrs["selected_epoch"] = selected
    return history

def restore_model(name,cache,device):
    path = checkpoint_directory(cache)/f"{name}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Run Notebook 04 or restore {path}.")
    saved = torch.load(path,map_location="cpu",weights_only=True)
    if saved["model"] != name or saved["protocol"] != protocol():
        raise ValueError("Checkpoint protocol differs from current study.")
    model = build_model(name,**saved.get("model_kwargs",{}))
    model.load_state_dict(saved["state_dict"])
    model.objective_settings = saved.get("objective_settings")
    return model.to(device).eval()

def score_model(model,case,device):
    started = perf_counter()
    field = predict_field(model,case,device)
    return field,perf_counter()-started


# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Shared case-sampled training, sliding-window inference and validation selection."""

import sys
from core.training_config import make_optimizer as build_optimizer, training_identity_options
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4
import random
import time
from seg_csv import read_metadata, write_metadata
import subprocess
import numpy as np
import pandas as pd
import torch
from torch import nn
from seg_data import cases,checkpoint_directory,cache_root,spacing_zyx,native_mask_metrics
from seg_metrics import binary_metrics
from seg_models import make_model, final_logits, model_cost
from seg_losses import loss_value
from core.epoch_session import EpochSession
from core.checkpoint import array_identity, atomic_torch_save, checkpoint_digest
from core.history import plot_history
from seg_reporting import evaluate_epoch, make_mask_preview, metric_names, preview_mask, inference_case_metrics

# ================= 01. Controlled sampling and configuration =================
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def specification(model,mode="2d",width=12,loss="bce_dice",tag=None,**kwargs):
    return dict(dict(model=model,mode=mode,width=width,loss=loss,tag=tag or model,
                patch=[32,64,64],epochs=3,steps=24,batch=2 if mode!="3d" else 1,
                lr=.001,seed=2026), **kwargs)


def match_candidate_widths(shape):
    """Match the published architecture comparison to a width-12 U-Net."""
    base_cost, _ = model_cost(make_model(specification("unet")), shape)
    widths, rows = {}, []
    for name in ("unet", "unetpp", "resunet", "attention_unet", "resunetpp"):
        candidates = []
        for width in ((12,) if name == "unet" else (8, 12, 16, 20)):
            mac, parameters = model_cost(make_model(specification(name, width=width)), shape)
            candidates.append((abs(mac - base_cost), width, mac, parameters))
        _, width, mac, parameters = min(candidates)
        widths[name] = width
        rows.append({"model": name, "width": width, "mac_proxy": mac,
                     "parameters": parameters, "ratio_to_unet": mac / base_cost})
    widths["unetpp_no_ds"] = widths["unetpp"]
    widths["resunetpp_no_aspp"] = widths["resunetpp"]
    return widths, pd.DataFrame(rows)

def stack_slices(volume,z,mode):
    if mode=="2d": return volume[z:z+1]
    return volume[np.clip([z-1,z,z+1],0,volume.shape[0]-1)]

def sample_batch(training,spec,rng):
    """Uniform case sampling; half of draws may use Train-only foreground centres."""
    mode=spec["mode"]; xs=[];ys=[]
    for _ in range(spec["batch"]):
        _,x,y,_=training[int(rng.integers(len(training)))]
        coords=np.argwhere(y)
        centre=coords[int(rng.integers(len(coords)))] if len(coords) and rng.random()<.5 else np.array([rng.integers(s) for s in y.shape])
        if mode=="3d":
            patch=np.asarray(spec["patch"])
            start=np.clip(centre-patch//2,0,np.asarray(y.shape)-patch)
            sl=tuple(slice(int(a),int(a+b)) for a,b in zip(start,patch))
            a,b=x[sl][None],y[sl][None]
        else:
            z=int(centre[0]);a,b=stack_slices(x,z,mode),y[z:z+1]
        # Joint flip in spatial X/Y; intensity-only perturbation.
        for axis in (-1,-2):
            if rng.random()<.5: a,b=np.flip(a,axis),np.flip(b,axis)
        a=np.clip(a+rng.normal(0,.025,a.shape),0,1)
        xs.append(a.copy());ys.append(b.copy())
    return torch.tensor(np.stack(xs),dtype=torch.float32),torch.tensor(np.stack(ys),dtype=torch.float32)

# ======================== 02. Memory-aware inference =========================
@torch.no_grad()
def predict_volume(model,volume,spec,device,probability=True,mc=False):
    if not mc: model.eval()
    mode=spec["mode"]
    if mode=="3d":
        from monai.inferers import sliding_window_inference
        x=torch.from_numpy(volume[None,None]).float()
        logits=sliding_window_inference(x,roi_size=tuple(spec["patch"]),sw_batch_size=1,
                   predictor=lambda t:final_logits(model(t)),overlap=.25,mode="gaussian",
                   sw_device=device,device=torch.device("cpu"))[0,0]
    else:
        parts=[]
        for begin in range(0,volume.shape[0],8):
            x=np.stack([stack_slices(volume,z,mode) for z in range(begin,min(begin+8,volume.shape[0]))])
            parts.append(final_logits(model(torch.from_numpy(x).float().to(device)))[:,0].cpu())
        logits=torch.cat(parts)
    if spec.get("precision")=="fp32" and not torch.isfinite(logits).all():
        raise ValueError(f'Non-finite reconstructed logits: {spec["tag"]}')
    return logits.sigmoid().numpy() if probability else logits.numpy()

def score(model,observations,spec,device,threshold=.5,*,surface=True):
    rows=[]
    for case,x,y,a in observations:
        p=predict_volume(model,x,spec,device)
        rows.append({"case_id":case,"model":spec["tag"],**binary_metrics(y,p>=threshold,spacing_zyx(a),surface=surface)})
    return pd.DataFrame(rows)

def checkpoint_path(root,protocol,stage,tag):
    if not tag or Path(tag).name != tag or "\\" in tag or tag in {".", ".."}:
        raise ValueError("Expected a single model tag.")
    folder = checkpoint_directory(root, protocol["profile"])
    return folder/f"{stage:02d}_{tag}.pt"

# ================ 03. Validation-selected checkpoint training ================
def load_development_cases(root, manifest, protocol):
    """Load the shared case split once for independent model cells."""
    training = list(cases(root, manifest, protocol, "train"))
    validation = list(cases(root, manifest, protocol, "validation"))
    if not training or not validation:
        raise ValueError("Empty development partition.")
    return training, validation


def segmentation_options(callback_names, *, metrics=None, preview_count=1, preview_seed=None,
                         preview_figsize=(12, 3.5), early_stopping_patience=5, **settings):
    """Translate a model cell's callback choices into reusable training options."""
    known = {"csv_logger", "prediction_preview", "early_stopping", "lr_scheduler"}
    callbacks = set(callback_names)
    if unknown := callbacks - known:
        raise ValueError(f"Unknown segmentation callback names: {', '.join(sorted(unknown))}")
    return {
        "metrics": metrics,
        "csv_logger": "csv_logger" in callbacks,
        "preview_every": int("prediction_preview" in callbacks),
        "preview_endpoints": True,
        "preview_count": preview_count,
        "preview_seed": preview_seed,
        "preview_figsize": preview_figsize,
        "preview_dir": None,
        "early_stopping": {"patience": early_stopping_patience} if "early_stopping" in callbacks else None,
        "reduce_lr": {"patience": 3, "factor": .5} if "lr_scheduler" in callbacks else None,
        "checkpoint_keep": 2,
        **settings,
    }


def fit_candidate(root,manifest,protocol,spec,device,stage,*, options=None, output_dir=None,
                  development_cases=None, model_factory=make_model, model=None, optimizer=None):
    options = dict(options or {})
    names = metric_names(options.get("metrics"))
    training_options = {**options, **{k: spec[k] for k in (
        "monitor", "monitor_mode", "checkpoint_dir", "resume_from", "resume_training"
    ) if k in spec}}
    custom_loss = options.get("loss_fn")
    if custom_loss is not None and not options.get("loss_id"):
        raise ValueError("Specify loss_id for a custom loss used in training and validation.")

    def objective(logits, target, kind, **kwargs):
        if custom_loss is not None:
            return custom_loss(logits, target)
        return loss_value(logits, target, kind, **kwargs)
    if device.type != "cuda":
        raise RuntimeError("Select a GPU runtime for neural segmentation training.")
    if model is None:
        seed_all(spec["seed"])
    rng=np.random.default_rng(spec["seed"])
    if development_cases is None:
        development_cases = load_development_cases(root, manifest, protocol)
    training, validation = development_cases
    model = model_factory(spec).to(device) if model is None else model.to(device)
    opt = make_optimizer(model,spec) if optimizer is None else optimizer
    if {id(p) for group in opt.param_groups for p in group["params"]} != {id(p) for p in model.parameters()}:
        raise ValueError("Optimizer parameters do not belong to this segmentation model.")
    precision=spec.get("precision","amp_fp16")
    if precision not in {"amp_fp16","fp32"}:
        raise ValueError(f"Unsupported training precision: {precision}")
    amp=device.type=="cuda" and precision=="amp_fp16"
    max_grad_norm=spec.get("max_grad_norm")
    if max_grad_norm is not None and (not np.isfinite(max_grad_norm) or max_grad_norm<=0):
        raise ValueError("max_grad_norm must be finite and positive.")
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    path=checkpoint_path(root,protocol,stage,spec["tag"])
    if output_dir is not None:
        candidate_record_path(output_dir, stage, spec["tag"]).unlink(missing_ok=True)
    callbacks=list(options.get("callbacks", ()))
    preview = make_mask_preview(
        validation, options, f"{stage:02d}_{spec['tag']}",
        lambda candidate, image: predict_volume(candidate, image, spec, device),
        epochs=spec["epochs"], output_dir=output_dir,
    )
    if preview is not None:
        callbacks.append(preview)
    session=EpochSession(model,opt,rng,path.with_suffix(".latest.pt"),
        {"spec":training_identity_options(spec),"protocol":protocol,
         **({"loss_id": options["loss_id"]} if custom_loss is not None else {}),
         "development_cases": {
             role: [(case, array_identity(image), array_identity(mask), array_identity(affine))
                    for case, image, mask, affine in observations]
             for role, observations in (("train", training), ("validation", validation))
         }, "metrics":names, "optimizer":spec.get("optimizer","adamw"),
         "preview": (options.get("preview_count", 1), options.get("preview_seed")),
         "device":str(device),"torch":str(torch.__version__)},
        monitor="val_dice",log_keys={"train_loss","val_loss",*["train_"+n for n in names],*["val_"+n for n in names]},
        resume=training_options.get("resume_training", False),callbacks=callbacks,
        early_stopping=options.get("early_stopping"),reduce_lr=options.get("reduce_lr"),
        save_every=options.get("checkpoint_every",1),keep=options.get("checkpoint_keep",1),scaler=scaler,
        verbose=options.get("verbose",True), csv_logger=options.get("csv_logger", True), experiment_name=spec["tag"], settings=training_options)
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
    start=time.perf_counter()
    for epoch in session.epochs(spec["epochs"]):
        model.train()
        losses=[]
        for step in range(1,spec["steps"]+1):
            x,y=sample_batch(training,spec,rng);x,y=x.to(device),y.to(device)
            context=f'{spec["tag"]}, epoch {epoch}, step {step}, {precision}'
            if not amp and (not torch.isfinite(x).all() or not torch.isfinite(y).all()):
                raise ValueError(f"Non-finite training input or target: {context}")
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp,dtype=torch.float16):
                output=model(x)
                if not amp:
                    outputs=output if isinstance(output,(tuple,list)) else (output,)
                    if not all(torch.isfinite(z).all() for z in outputs):
                        raise ValueError(f"Non-finite model logits: {context}")
                loss=objective(output,y,spec["loss"],**spec.get("loss_kwargs",{}))
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training objective: {context}")
            scaler.scale(loss).backward()
            if max_grad_norm is not None:
                scaler.unscale_(opt)
                try:
                    nn.utils.clip_grad_norm_(model.parameters(),max_grad_norm,error_if_nonfinite=True)
                except RuntimeError as exc:
                    raise ValueError(f"Non-finite gradient norm: {context}") from exc
            scaler.step(opt);scaler.update()
            losses.append(float(loss.detach()))
        train_logs=evaluate_epoch(model,training,spec,device,names,predict_volume,objective)
        val_logs=evaluate_epoch(model,validation,spec,device,names,predict_volume,objective)
        logs={"model":spec["tag"],"epoch":epoch,"train_loss":float(np.mean(losses)),
              "train_inference_loss":train_logs.pop("loss"),"val_loss":val_logs.pop("loss"),
              **{"train_"+k:v for k,v in train_logs.items()},**{"val_"+k:v for k,v in val_logs.items()},
              "validation_dice":val_logs["dice"],"lr":opt.param_groups[0]["lr"]}
        session.record(logs,spec["epochs"])
        if session.stop_training: break
    selected_epoch=session.finish()
    history=session.history
    best_state=session.best.state
    # One prespecified threshold grid, Validation only; Test remains unseen.
    selected_logits=[predict_volume(model,x,spec,device,probability=False) for _,x,_,_ in validation]
    probabilities=[torch.from_numpy(z).sigmoid().numpy() for z in selected_logits]
    candidates=[]
    for threshold in (.3,.4,.5,.6,.7):
        dice=[binary_metrics(y,p>=threshold,surface=False)["dice"] for (_,_,y,_),p in zip(validation,probabilities)]
        candidates.append((float(np.nanmean(dice)),threshold))
    threshold=max(candidates,key=lambda v:(v[0],-abs(v[1]-.5)))[1]
    folder=cache_root(root,protocol["profile"])/"validation_masks"/f'{stage:02d}_{spec["tag"]}'
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for (case,_,y,a),p,z in zip(validation,probabilities,selected_logits):
        mask=(p>=threshold).astype(np.uint8)
        np.savez_compressed(folder/f"{case}.npz",mask=mask,affine=a,case_id=case,
                            source=protocol["source"],threshold=threshold,axis_order="ZYX")
        rows.append({"case_id":case,"model":spec["tag"],"loss":inference_case_metrics(z,y,spacing_zyx(a),[],spec,objective)["loss"],
                     **binary_metrics(y,mask,spacing_zyx(a)),
                     **native_mask_metrics(root,protocol,case,mask,a)})
    final=pd.DataFrame(rows)
    final["split"]="validation";final["source"]=protocol["source"]
    path=checkpoint_path(root,protocol,stage,spec["tag"])
    record=dict({k:v for k,v in spec.items() if k not in {"checkpoint_dir","resume_from"}},selection_monitor=session.best.monitor,selection_mode=session.best.mode,
                loss_id=options.get("loss_id"),training_metrics=names,callback_configuration=[{"type":type(c).__name__,"settings":c.configuration()} for c in session.callbacks],training_options={k:v for k,v in options.items() if k in {"early_stopping","reduce_lr","preview_every","resume_training","checkpoint_every","checkpoint_keep","verbose","display_every"}},stage=stage,threshold=threshold,selected_epoch=selected_epoch,
                source=protocol["source"],grid=protocol["shape"],
                case_assignments=manifest[["case_id","split"]].sort_values("case_id").to_dict("records"),
                parameters=sum(p.numel() for p in model.parameters()),
                elapsed_seconds=time.perf_counter()-start,
                peak_cuda_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type=="cuda" else None,
                checkpoint=path.name,
                torch_version=str(torch.__version__),numpy_version=np.__version__,
                git_commit=subprocess.run(["git","-C",str(root),"rev-parse","HEAD"],
                              capture_output=True,text=True,check=True).stdout.strip())
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        atomic_torch_save(best_state, staged)
        with staged.open("rb") as stream:
            record["checkpoint_sha256"] = checkpoint_digest(stream)
        if output_dir is not None and "google.colab" in sys.modules:
            # The stage ZIP must contain the exact checkpoint recorded in the manifest.
            destination = output_dir / f"{stage:02d}_weight_{spec['tag']}.pt"
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
            try:
                copyfile(staged, temporary)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        staged.replace(path)
    del model,opt
    if device.type=="cuda": torch.cuda.empty_cache()
    history_table = pd.DataFrame(history)
    history_table.attrs["selected_epoch"] = selected_epoch
    if output_dir is not None:
        save_candidate_result(output_dir, stage, spec["tag"], record, history_table, final)
    return record,history_table,final

def export_programme(results, tags, stage, output_dir):
    """Write the complete model comparison consumed by the held-out notebook."""
    missing = [tag for tag in tags if tag not in results]
    if missing:
        print("Run the remaining model cells before exporting:", ", ".join(missing))
        return None
    records, histories, validations = zip(*(results[tag] for tag in tags))
    history = pd.concat(histories, ignore_index=True)
    validation = pd.concat(validations, ignore_index=True)
    prefix = f"{stage:02d}"
    write_metadata(output_dir / f"{prefix}_model_config.csv", records)
    history.to_csv(output_dir / f"{prefix}_training_history.csv", index=False)
    validation.to_csv(output_dir / f"{prefix}_validation_metrics.csv", index=False)
    return list(records), history, validation


def save_validation_example(root, manifest, protocol, record, device, validation_case, path):
    """Save the selected checkpoint's example without adding a training preview."""
    model = load_candidate(root, manifest, protocol, record, device)
    _, image, reference, _ = validation_case
    probability = predict_volume(model, image, record, device)
    preview_mask(image, reference, probability, record["threshold"], path=path,
                 slice_index=image.shape[0] // 2, show=False, figsize=(11, 3))


def fit_programme(root,manifest,protocol,specs,device,stage,output_dir,*,options=None):
    records=[];histories=[];metrics=[]
    for spec in specs:
        print(f'Training {spec["tag"]} ({spec.get("precision","amp_fp16")})',flush=True)
        record,h,v=fit_candidate(root,manifest,protocol,spec,device,stage,options=options,output_dir=output_dir)
        records.append(record);histories.append(h);metrics.append(v)
        import matplotlib.pyplot as plt
        fig=plot_history(h.drop(columns=["train_inference_loss"],errors="ignore"),title=spec["tag"])
        fig.savefig(output_dir/f"{stage:02d}_{spec['tag']}_history.png",bbox_inches="tight")
        plt.show();plt.close(fig)
        print(v.select_dtypes("number").mean().to_string())
    prefix=f"{stage:02d}"
    write_metadata(output_dir / f"{prefix}_model_config.csv", records)
    pd.concat(histories,ignore_index=True).to_csv(output_dir/f"{prefix}_training_history.csv",index=False)
    result=pd.concat(metrics,ignore_index=True)
    result.to_csv(output_dir/f"{prefix}_validation_metrics.csv",index=False)
    return records,pd.concat(histories,ignore_index=True),result

def make_optimizer(model,spec):
    return build_optimizer(model.parameters(), name=spec.get("optimizer", "adamw"),
                           lr=spec["lr"], kwargs=spec.get("optimizer_kwargs"))

def load_candidate(root,manifest,protocol,record,device):
    expected=manifest[["case_id","split"]].sort_values("case_id").to_dict("records")
    if record["source"]!=protocol["source"] or record["grid"]!=protocol["shape"] or record["case_assignments"]!=expected:
        raise ValueError("Incompatible source, grid or case assignment.")
    path=checkpoint_path(root,protocol,record["stage"],record["tag"])
    if not path.is_file():
        raise FileNotFoundError(f"Restore local-only checkpoint {path} or rerun its producing stage.")
    with path.open("rb") as stream:
        expected_digest = record.get("checkpoint_sha256")
        if expected_digest is not None:
            if checkpoint_digest(stream) != expected_digest:
                raise ValueError(f"Checkpoint differs from the recorded fit for {record['tag']}. "
                                 "Restore its matching stage ZIP or rerun the producing stage.")
            stream.seek(0)
        state = torch.load(stream, map_location=device, weights_only=True)
    model=make_model(record).to(device)
    model.load_state_dict(state)
    model.eval()
    return model



def candidate_record_path(output_dir, stage, tag):
    """Local completion record for a single current candidate."""
    return Path(output_dir) / f"{stage:02d}_{tag}_record.csv"


def save_candidate_result(output_dir, stage, tag, record, history, validation):
    """Save one completed candidate; write its record only after both tables."""
    prefix = f"{stage:02d}_{tag}"
    output_dir = Path(output_dir)
    history.to_csv(output_dir / f"{prefix}_training_history.csv", index=False)
    validation.to_csv(output_dir / f"{prefix}_validation_metrics.csv", index=False)
    path = candidate_record_path(output_dir, stage, tag)
    write_metadata(path, record)


def compare_current_candidates(root, manifest, protocol, tags, stage, output_dir):
    """Assemble compatible current candidate tables, not historical evidence."""
    results = {}
    expected = set(manifest.loc[manifest.split.eq("validation"), "case_id"])
    output_dir = Path(output_dir)
    for tag in tags:
        prefix = f"{stage:02d}_{tag}"
        path = candidate_record_path(output_dir, stage, tag)
        if not path.is_file():
            print(f"Awaiting current {tag} results.")
            return None
        record = read_metadata(path)
        if record["stage"] != stage or record["tag"] != tag:
            raise ValueError("Candidate record identity differs.")
        model = load_candidate(root, manifest, protocol, record, torch.device("cpu"))
        del model
        history = pd.read_csv(output_dir / f"{prefix}_training_history.csv")
        validation = pd.read_csv(output_dir / f"{prefix}_validation_metrics.csv")
        if (set(validation.case_id) != expected or validation.case_id.duplicated().any()
                or not validation.model.eq(tag).all() or not validation.source.eq(protocol["source"]).all()
                or not history.model.eq(tag).all() or record["selected_epoch"] not in history.epoch.values):
            raise ValueError(f"Incompatible current development evidence: {tag}")
        results[tag] = record, history, validation
    return export_programme(results, tags, stage, output_dir)


class SegmentationTrainer:
    """Study adapter for case-sampled dense segmentation, not a second epoch engine.

    The existing fit_candidate loop handles full-volume inference, case-mean
    metrics and Validation-only threshold selection. EpochSession supplies
    the shared callback and checkpoint lifecycle. The caller constructs the
    seeded model and native optimiser explicitly; spec records their settings.
    """

    def __init__(self, model, optimizer, *, spec, device, callbacks, metrics):
        self.model, self.optimizer = model, optimizer
        self.spec, self.device = dict(spec), device
        self.callbacks, self.metrics = list(callbacks), list(metrics)
        self.record, self.validation = None, None

    def fit(self, root, manifest, protocol, development_cases, *, stage, output_dir,
            epochs, display_every=1, resume_training=False, checkpoint_every=1):
        """Return complete history; restore the selected model and save its record."""
        self.spec["epochs"] = epochs
        self.record, history, self.validation = fit_candidate(
            root, manifest, protocol, self.spec, self.device, stage,
            model=self.model, optimizer=self.optimizer,
            development_cases=development_cases, output_dir=output_dir,
            options=dict(metrics=self.metrics, callbacks=self.callbacks,
                         csv_logger=False, preview_every=0,
                         display_every=display_every, resume_training=resume_training,
                         checkpoint_every=checkpoint_every, checkpoint_keep=2),
        )
        return history

    def evaluate(self):
        """Return the complete selected-checkpoint Validation case table.

        The full inference pass was already performed by fit_candidate when
        choosing the Validation threshold and saving native-grid metrics.
        """
        if self.validation is None:
            raise RuntimeError("Fit the candidate before evaluation.")
        return self.validation.copy()

    def predict(self, volume):
        """Return foreground probabilities on a Z,Y,X input grid."""
        if self.record is None:
            raise RuntimeError("Fit the candidate before prediction.")
        return predict_volume(self.model, volume, self.spec, self.device)

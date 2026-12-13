# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Validation-fitted calibration, failure analysis and paired case statistics."""

from time import perf_counter

import numpy as np
import torch
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import minimize_scalar
from scipy.special import expit
from skimage.measure import euler_number
from sklearn.metrics import roc_auc_score,average_precision_score
from seg_metrics import binary_metrics, probability_metrics, match_instances
from seg_losses import loss_value
from seg_reporting import DEFAULT_METRICS, inference_case_metrics
from seg_data import spacing_zyx, native_mask_metrics
from seg_training import predict_volume,load_candidate

# =========== 01. Calibration and uncertainty on independent cases ============
def temperature_fit(logits,references,seed=2026,max_voxels=20000):
    """Equal-size case samples; scalar NLL minimisation on Validation only."""
    rng=np.random.default_rng(seed);zs=[];ys=[]
    for z,y in zip(logits,references):
        if z.shape!=y.shape:raise ValueError("Logit/reference mismatch.")
        n=min(z.size,max_voxels)
        idx=rng.choice(z.size,n,replace=False)
        zs.append(z.ravel()[idx]);ys.append(y.ravel()[idx])
    z=np.concatenate(zs).astype(np.float64);y=np.concatenate(ys)
    def nll(log_t):
        v=z/np.exp(log_t)
        return float(np.mean(np.logaddexp(0,v)-y*v))
    result=minimize_scalar(nll,bounds=(-3,3),method="bounded")
    if not result.success:raise RuntimeError("Validation temperature fitting failed.")
    return float(np.exp(result.x))

def entropy_score(prob):
    p=np.clip(prob,1e-6,1-1e-6)
    entropy=-p*np.log(p)-(1-p)*np.log(1-p)
    return float(np.quantile(entropy,.95))

def topology_metrics(reference,prediction):
    a,b=np.asarray(reference,bool),np.asarray(prediction,bool)
    return {"reference_components":int(ndi.label(a)[1]),
            "predicted_components":int(ndi.label(b)[1]),
            "reference_euler":int(euler_number(a,connectivity=1)),
            "predicted_euler":int(euler_number(b,connectivity=1))}

def component_size_detection(reference,prediction,spacing,threshold=.1):
    """Connected-component detection proxy, not lesion truth for organ labels."""
    labels,n=ndi.label(reference);pred,_=ndi.label(prediction)
    _,_,pairs=match_instances(labels,pred,threshold)
    matched={int(i) for i,_,_ in pairs}
    counts=np.bincount(labels.ravel(),minlength=n+1)
    return [{"component_id":i,"reference_voxels":int(counts[i]),
             "reference_volume_mm3":float(counts[i]*np.prod(spacing)),
             "detected":i in matched} for i in range(1,n+1)]

def perturb_volume(x,seed):
    """Controlled contrast/noise stress; not observed cross-site shift."""
    rng=np.random.default_rng(seed)
    return np.clip(.25+.5*x+rng.normal(0,.12,x.shape),0,1).astype(np.float32)

# ======================== 02. Frozen model evaluation ========================
def development_metric_names(record):
    """Old candidate records use the documented default development metrics."""
    return ("loss", *record.get("training_metrics", DEFAULT_METRICS))


def evaluate_candidate(root,manifest,protocol,record,validation,test,device, *,
                       preview_count=0, preview_figsize=(12, 3.5)):
    model=load_candidate(root,manifest,protocol,record,device)
    val_logits=[predict_volume(model,x,record,device,probability=False) for _,x,_,_ in validation]
    temperature=temperature_fit(val_logits,[y for _,_,y,_ in validation])
    val_unc=[entropy_score(expit(z/temperature)) for z in val_logits]
    alarm=float(np.quantile(val_unc,.8))
    rows=[];bins=[];objects=[];validation_rows=[]
    tag=f'{record["stage"]:02d}_{record["tag"]}'
    for (case,x,y,a),z,unc in zip(validation,val_logits,val_unc):
        dice=binary_metrics(y,expit(z)>=record["threshold"],surface=False)["dice"]
        validation_rows.append({"case_id":case,"model":tag,"dice":dice,"uncertainty":unc,
                                "failure":bool(dice<.6) if np.isfinite(dice) else np.nan,
                                "alarm":unc>=alarm})
    for k,(case,x,y,a) in enumerate(test):
        for condition,volume in (("clean",x),("contrast_noise",perturb_volume(x,2026+k))):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            started = perf_counter()
            z=predict_volume(model,volume,record,device,probability=False)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak = torch.cuda.max_memory_allocated(device)
            else:
                peak = None
            inference_seconds = perf_counter() - started
            raw=expit(z);cal=expit(z/temperature)
            mask=raw>=record["threshold"]
            if condition == "clean" and k < preview_count:
                from seg_reporting import preview_mask
                preview_mask(x, y, raw, record["threshold"], title=f"{tag} | Test | {case}",
                             figsize=preview_figsize)
            spacing=spacing_zyx(a)
            metrics=binary_metrics(y,mask,spacing)
            names = development_metric_names(record)
            objective = None if record.get("loss_id") else loss_value
            aligned = inference_case_metrics(z, y, spacing, names, record, objective)
            development = {f"development_{name}": aligned[name] for name in names if name in aligned}
            unc=entropy_score(cal)
            probability,curve=probability_metrics(y,cal)
            raw_probability,_=probability_metrics(y,raw)
            rows.append({"case_id":case,"model":tag,"condition":condition,"source":protocol["source"],
                         **metrics,**development,**topology_metrics(y,mask),
                         **native_mask_metrics(root,protocol,case,mask,a),
                         "inference_seconds":inference_seconds,"inference_peak_cuda_bytes":peak,
                         "brier_raw":raw_probability["brier"],"ece_raw":raw_probability["ece"],
                         "brier_calibrated":probability["brier"],"ece_calibrated":probability["ece"],
                         "uncertainty":unc,"failure":bool(metrics["dice"]<.6) if np.isfinite(metrics["dice"]) else np.nan,
                         "alarm":unc>=alarm,"silent_failure":bool(metrics["dice"]<.6 and unc<alarm) if np.isfinite(metrics["dice"]) else np.nan})
            for bin_id,n,conf,rate in curve:
                bins.append({"case_id":case,"model":tag,"condition":condition,"bin":bin_id,
                             "voxels":n,"mean_probability":conf,"foreground_fraction":rate})
            if protocol["profile"]=="synthetic":
                for item in component_size_detection(y,mask,spacing):
                    objects.append({"case_id":case,"model":tag,"condition":condition,**item})
    return rows,bins,objects,validation_rows,{"model":tag,"temperature":temperature,
            "validation_uncertainty_p80":alarm,"failure_dice_threshold":.6,
            "segmentation_threshold_raw":record["threshold"]}

# =========== 03. Paired bootstrap and failure-detection summaries ============
def paired_intervals(table,baseline,draws=2000,seed=2026):
    """Resample exact-image groups of paired differences; conditional on fitted models."""
    clean=table[table.condition=="clean"]
    pivot=clean.pivot(index="case_id",columns="model",values="dice")
    if baseline not in pivot:raise ValueError("Declared baseline absent.")
    if "exact_group" in clean:
        groups=clean[["case_id","exact_group"]].drop_duplicates().set_index("case_id")["exact_group"]
        if not groups.index.is_unique or groups.isna().any():
            raise ValueError("Invalid paired image-group membership.")
    else:
        groups=pd.Series(pivot.index,index=pivot.index)
    rng=np.random.default_rng(seed);out=[]
    for name in pivot:
        if name==baseline:continue
        paired=(pivot[name]-pivot[baseline]).dropna()
        delta=paired.groupby(groups.reindex(paired.index)).mean().to_numpy()
        row={"model":name,"baseline":baseline,"pairs":len(paired),"independent_groups":len(delta),
             "mean_dice_difference":np.nan,"ci_low":np.nan,"ci_high":np.nan}
        if len(delta):
            row["mean_dice_difference"]=float(delta.mean())
        if len(delta)>=2:
            samples=rng.choice(delta,(draws,len(delta)),replace=True).mean(1)
            row["ci_low"],row["ci_high"]=np.percentile(samples,[2.5,97.5])
        out.append(row)
    return pd.DataFrame(out)

def failure_summary(table):
    rows=[]
    for (model,condition),g in table.groupby(["model","condition"]):
        g=g.dropna(subset=["failure","uncertainty"])
        failure=g.failure.astype(bool)
        alarm=g.alarm.astype(bool)
        rows.append({"model":model,"condition":condition,"cases":len(g),
                     "failures":int(failure.sum()),"alarms":int(alarm.sum()),
                     "silent_failures":int((failure&~alarm).sum()),
                     "failure_auroc":roc_auc_score(failure,g.uncertainty) if failure.nunique()==2 else np.nan,
                     "failure_auprc":average_precision_score(failure,g.uncertainty) if failure.nunique()==2 else np.nan})
    return pd.DataFrame(rows)

def risk_coverage(table):
    rows=[]
    for (model,condition),g in table.groupby(["model","condition"]):
        g=g.dropna(subset=["dice","uncertainty"]).sort_values("uncertainty",kind="stable")
        for k in range(1,len(g)+1):
            rows.append({"model":model,"condition":condition,"coverage":k/len(g),
                         "mean_dice_error":float((1-g.dice.iloc[:k]).mean()),"retained_cases":k})
    return pd.DataFrame(rows)

# ================ 04. Independent annotated tumour benchmark =================
def lesion_component_metrics(reference,prediction,spacing,threshold=.1):
    """Six-connected components of tumour masks, not independent lesion IDs."""
    a,_=ndi.label(reference)
    b,_=ndi.label(prediction)
    refs,preds,pairs=match_instances(a,b,threshold)
    mapping={int(i):(int(j),iou) for i,j,iou in pairs}
    counts=np.bincount(a.ravel())
    volume=float(np.prod(spacing))
    tp=len(pairs);fp=len(preds)-tp;fn=len(refs)-tp
    row={"lesion_tp":tp,"lesion_fp":fp,"lesion_fn":fn,
         "lesion_sensitivity":tp/len(refs) if len(refs) else np.nan,
         "lesion_precision":tp/len(preds) if len(preds) else np.nan,
         "lesion_f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan}
    lesions=[{"reference_component_id":int(i),"reference_volume_mm3":float(counts[i]*volume),
              "matched_prediction_id":mapping.get(int(i),(None,np.nan))[0],
              "matched_iou":mapping.get(int(i),(None,np.nan))[1],
              "detected":int(i) in mapping} for i in refs]
    return row,lesions


def run_lung_benchmark(root, output_dir, device, *, options=None, model_overrides=None,
                       history_columns=2, history_figsize=None, preview_count=1,
                       preview_figsize=(12, 3.5)):
    """Train a separate 3D U-Net on MSD Lung and evaluate native tumour masks."""
    import json
    from pathlib import Path
    from seg_data import prepare_manifest, read_native_pair, reproject_mask, cases
    from seg_training import specification, fit_candidate, seed_all
    from seg_models import make_model
    from python_modules.core.model_summary import model_summary
    manifest,protocol=prepare_manifest(root,"msd_lung")
    manifest.to_csv(output_dir/"07_lung_case_manifest.csv",index=False)
    (output_dir/"07_lung_protocol.json").write_text(json.dumps(protocol,indent=2))
    spec=specification("unet",mode="3d",width=8,tag="lung_unet_3d")
    spec.update({"epochs":12, "steps":80, "batch":1, **(model_overrides or {})})
    if spec["tag"] != "lung_unet_3d":
        raise ValueError("The independent Lung experiment has a reserved tag.")
    seed_all(spec["seed"])
    model = make_model(spec).to(device)
    model_summary(model, input_size=(1, 1, *spec["patch"]))
    from seg_training import make_optimizer
    optimizer = make_optimizer(model, spec)
    record,history,val=fit_candidate(root,manifest,protocol,spec,device,7,options=options,
                                     output_dir=output_dir,model=model,optimizer=optimizer)
    del model, optimizer
    (output_dir/"07_lung_model_config.json").write_text(json.dumps(record,indent=2))
    history.to_csv(output_dir/"07_lung_training_history.csv",index=False)
    from seg_reporting import plot_segmentation_history
    plot_segmentation_history(history, path=output_dir / "07_lung_training_curves.png",
                              title="Independent Lung benchmark", columns=history_columns,
                              figsize=history_figsize)
    val.to_csv(output_dir/"07_lung_validation_metrics.csv",index=False)
    model=load_candidate(root,manifest,protocol,record,device)
    raw=Path(root)/"data"/"raw"/"msd"/protocol["task"]
    rows=[];lesions=[]
    for role in ("validation","test"):
        for index,(case,x,y,a) in enumerate(cases(root,manifest,protocol,role)):
            _,label=read_native_pair(raw,case)
            truth=np.asarray(label.dataobj).transpose(2,1,0)
            spacing=spacing_zyx(label.affine)
            development = {}
            if role=="validation":
                mask=reproject_mask(y,a,label.shape,label.affine)
                condition="reference_roundtrip"
            else:
                logits = predict_volume(model, x, record, device, probability=False)
                p = expit(logits)
                if index < preview_count:
                    from seg_reporting import preview_mask
                    preview_mask(x, y, p, record["threshold"], title=f"Lung | Test | {case}",
                                 figsize=preview_figsize)
                names = development_metric_names(record)
                objective = None if record.get("loss_id") else loss_value
                aligned = inference_case_metrics(logits, y, spacing_zyx(a), names, record, objective)
                development = {f"development_{name}": aligned[name] for name in names if name in aligned}
                mask=reproject_mask((p>=record["threshold"]).astype(np.uint8),a,label.shape,label.affine)
                condition="model_prediction"
            object_row,details=lesion_component_metrics(truth,mask,spacing)
            keys={"case_id":case,"source":protocol["source"],"split":role,"condition":condition,
                  "exact_group":manifest.set_index("case_id").loc[case,"exact_group"]}
            rows.append(dict(keys, **binary_metrics(truth, mask, spacing), **object_row, **development))
            lesions.extend(dict(keys,**item) for item in details)
    table=pd.DataFrame(rows);objects=pd.DataFrame(lesions)
    table.to_csv(output_dir/"07_lung_native_case_metrics.csv",index=False)
    objects.to_csv(output_dir/"07_lung_native_lesion_components.csv",index=False)
    return table,objects

# ==================== 05. External spleen transfer evaluation ===================
def evaluate_external_spleen(root,manifest,protocol,record,device,output_dir):
    """Evaluate a frozen spleen model on explicitly verified AMOS22 CT pairs.

    Source-specific metadata must establish CT modality and label 1 = spleen.
    Never infer modality from image intensity or treat MRI as CT. The input
    CSV is local-only; do not copy source personal metadata into outputs.
    """
    from pathlib import Path
    from hashlib import sha256
    import nibabel as nib
    from nibabel.processing import resample_from_to
    from seg_data import reproject_mask
    if protocol["profile"]!="msd":raise ValueError("External spleen transfer requires the MSD spleen protocol.")
    folder=Path(root)/"data"/"raw"/"amos22"
    index=folder/"verified_ct_spleen_pairs.csv"
    if not index.is_file():
        raise FileNotFoundError(f"Prepare the verified AMOS CT image/label pairs in {index} using the provider metadata.")
    table=pd.read_csv(index,dtype=str)
    required={"case_id","image","label","modality","spleen_label"}
    if not required.issubset(table) or table.empty or table.case_id.duplicated().any():
        raise ValueError("Expected unique AMOS case IDs and verified image/label paths.")
    if table[list(required)].isna().any().any() or set(table.modality.str.upper())!={"CT"} or set(table.spleen_label)!={"1"}:
        raise ValueError("Expected CT-only AMOS pairs with spleen label 1.")
    if table.image.duplicated().any() or table.label.duplicated().any():raise ValueError("Repeated external paths.")
    def resolved(name):
        p=(folder/name).resolve()
        if not p.is_relative_to(folder.resolve()) or not p.is_file():
            raise ValueError("Missing or invalid external pair path.")
        return p
    model=load_candidate(root,manifest,protocol,record,device)
    internal=set(manifest.exact_group.astype(str));seen=set();rows=[];excluded=[]
    for item in table.sort_values("case_id").itertuples(index=False):
        image=nib.load(resolved(item.image));label=nib.load(resolved(item.label))
        if len(image.shape)!=3 or image.shape!=label.shape or not np.allclose(image.affine,label.affine,atol=1e-4,rtol=0):
            raise ValueError(f"Unaligned external image/label: {item.case_id}")
        if any(z.header.get_xyzt_units()[0]!="mm" for z in (image,label)):
            raise ValueError(f"Unverified external physical units: {item.case_id}")
        spacing=spacing_zyx(image.affine)
        canon=nib.as_closest_canonical(image)
        data=np.ascontiguousarray(canon.get_fdata(dtype=np.float32))
        if not np.isfinite(data).all():raise ValueError("Non-finite external CT.")
        digest=sha256(str(data.shape).encode());digest.update(memoryview(data).cast("B"));group=digest.hexdigest()
        if group in internal or group in seen:
            excluded.append({"case_id":item.case_id,"reason":"exact_internal_image" if group in internal else "duplicate_external_image"})
            continue
        seen.add(group)
        truth=(np.asarray(label.dataobj).T==1).astype(np.uint8)
        if not truth.any():
            excluded.append({"case_id":item.case_id,"reason":"no_annotated_spleen"});continue
        target=tuple(reversed(protocol["shape"]))
        transform=np.eye(4);transform[:3,:3]=np.diag((np.asarray(canon.shape)-1)/(np.asarray(target)-1))
        affine=canon.affine@transform
        x=resample_from_to(canon,(target,affine),order=1).get_fdata(dtype=np.float32)
        lo,hi=protocol.get("window_hu",[-150,250]);x=np.clip((x-lo)/(hi-lo),0,1).T.copy()
        p=predict_volume(model,x,record,device)
        hard=(p>=record["threshold"]).astype(np.uint8)
        mask=reproject_mask(hard,affine,label.shape,label.affine)
        rows.append({"case_id":item.case_id,"source":"AMOS22_CT","exact_group":group,
                     "model":record["tag"],"threshold":record["threshold"],
                     **binary_metrics(truth,mask,spacing)})
    result=pd.DataFrame(rows)
    pd.DataFrame(excluded,columns=["case_id","reason"]).to_csv(output_dir/"07_external_amos_exclusions.csv",index=False)
    if result.empty:raise ValueError("No usable independent external CT pairs.")
    result.to_csv(output_dir/"07_external_amos_native_metrics.csv",index=False)
    return result


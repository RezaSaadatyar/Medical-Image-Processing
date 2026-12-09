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
def evaluate_candidate(root,manifest,protocol,record,validation,test,device):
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
            spacing=spacing_zyx(a)
            metrics=binary_metrics(y,mask,spacing)
            unc=entropy_score(cal)
            probability,curve=probability_metrics(y,cal)
            raw_probability,_=probability_metrics(y,raw)
            rows.append({"case_id":case,"model":tag,"condition":condition,"source":protocol["source"],
                         **metrics,**topology_metrics(y,mask),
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

# ================== 04. Independent annotated tumour benchmark =================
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


def run_lung_benchmark(root,output_dir,device):
    """Train a separate 3D U-Net on MSD Lung and evaluate native tumour masks."""
    import json
    from pathlib import Path
    from seg_data import prepare_manifest, read_native_pair, reproject_mask
    from seg_training import specification, fit_candidate
    manifest,protocol=prepare_manifest(root,"msd_lung")
    manifest.to_csv(output_dir/"07_lung_case_manifest.csv",index=False)
    (output_dir/"07_lung_protocol.json").write_text(json.dumps(protocol,indent=2))
    spec=specification("unet",mode="3d",width=8,tag="lung_unet_3d")
    spec.update(epochs=12,steps=80,batch=1)
    record,history,val=fit_candidate(root,manifest,protocol,spec,device,7)
    (output_dir/"07_lung_model_config.json").write_text(json.dumps(record,indent=2))
    history.to_csv(output_dir/"07_lung_training_history.csv",index=False)
    val.to_csv(output_dir/"07_lung_validation_metrics.csv",index=False)
    model=load_candidate(root,manifest,protocol,record,device)
    raw=Path(root)/"data"/"raw"/"msd"/protocol["task"]
    rows=[];lesions=[]
    for role in ("validation","test"):
        for case,x,y,a in cases(root,manifest,protocol,role):
            _,label=read_native_pair(raw,case)
            truth=np.asarray(label.dataobj).transpose(2,1,0)
            spacing=spacing_zyx(label.affine)
            if role=="validation":
                mask=reproject_mask(y,a,label.shape,label.affine)
                condition="reference_roundtrip"
            else:
                p=predict_volume(model,x,record,device)
                mask=reproject_mask((p>=record["threshold"]).astype(np.uint8),a,label.shape,label.affine)
                condition="model_prediction"
            object_row,details=lesion_component_metrics(truth,mask,spacing)
            keys={"case_id":case,"source":protocol["source"],"split":role,"condition":condition,
                  "exact_group":manifest.set_index("case_id").loc[case,"exact_group"]}
            rows.append(dict(keys,**binary_metrics(truth,mask,spacing),**object_row))
            lesions.extend(dict(keys,**item) for item in details)
    table=pd.DataFrame(rows);objects=pd.DataFrame(lesions)
    table.to_csv(output_dir/"07_lung_native_case_metrics.csv",index=False)
    objects.to_csv(output_dir/"07_lung_native_lesion_components.csv",index=False)
    return table,objects

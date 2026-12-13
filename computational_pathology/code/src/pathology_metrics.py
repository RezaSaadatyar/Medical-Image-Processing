# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Separate patch and bag metrics with clustered paired uncertainty."""

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score,roc_auc_score,
                             balanced_accuracy_score,f1_score,precision_score,
                             recall_score,brier_score_loss)

# ============= 01. Binary Classification and Threshold Selection =============
def binary_inputs(y, p):
    """Require aligned one-dimensional binary labels and probabilities."""
    labels = np.asarray(y)
    scores = np.asarray(p, dtype=float)
    if (labels.ndim != 1 or labels.shape != scores.shape or labels.dtype.kind not in "bifu"
            or set(labels) != {0, 1} or not np.isfinite(scores).all()
            or ((scores < 0) | (scores > 1)).any()):
        raise ValueError("Expected complete binary labels and finite scores.")
    return labels.astype(int, copy=False), scores


def metrics(y,p,threshold=.5,*,names=None):
    y, p = binary_inputs(y, p)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Decision threshold must lie in [0, 1].")
    pred=p>=threshold
    functions={"accuracy":lambda:float((pred==y).mean()),
        "ap":lambda:average_precision_score(y,p),"auroc":lambda:roc_auc_score(y,p),
        "balanced_accuracy":lambda:balanced_accuracy_score(y,pred),
        "f1":lambda:f1_score(y,pred,zero_division=0),"sensitivity":lambda:recall_score(y,pred),
        "specificity":lambda:recall_score(y,pred,pos_label=0),
        "precision":lambda:precision_score(y,pred,zero_division=0),"brier":lambda:brier_score_loss(y,p)}
    selected=tuple(functions) if names is None else tuple(names)
    if len(set(selected))!=len(selected) or set(selected)-set(functions):raise ValueError("Unknown or duplicate binary metric.")
    return {"n":len(y),"positives":int(y.sum()),**{k:float(functions[k]()) for k in selected}}


def threshold_on_validation(y,p):
    y, p = binary_inputs(y, p)
    grid = np.arange(101, dtype=float) / 100.
    return float(max(grid, key=lambda t: (f1_score(y, p >= t, zero_division=0), t)))

def reconcile(predictions,reference,models,unit):
    expected={(name,str(k)) for name in models for k in reference[unit]}
    actual=list(zip(predictions.model,predictions[unit].astype(str)))
    if len(actual)!=len(set(actual)) or set(actual)!=expected:
        raise ValueError("Incomplete or duplicate model/unit prediction records.")
    labels=reference.set_index(unit).label
    if not np.array_equal(predictions.label.to_numpy(),predictions[unit].map(labels).to_numpy()):
        raise ValueError("Reference labels differ.")
    if not predictions.patient.astype(str).eq(predictions[unit].map(
            reference.set_index(unit).patient).astype(str)).all():
        raise ValueError("Patient linkage differs.")
    if not np.isfinite(predictions.score).all() or not predictions.score.between(0,1).all():
        raise ValueError("Invalid score.")
    return predictions

def ranking(predictions,models):
    rows=[]
    for i,name in enumerate(models):
        g=predictions[predictions.model.eq(name)]
        threshold=threshold_on_validation(g.label,g.score)
        rows.append({"model":name,"priority":i,"threshold":threshold,
                     **metrics(g.label,g.score,threshold)})
    result=pd.DataFrame(rows).sort_values(["ap","priority"],ascending=[False,True])
    result["primary"]=result.model.eq(result.model.iloc[0])
    return result

def evaluate(predictions,thresholds):
    return pd.DataFrame([{"model":name,**metrics(g.label,g.score,thresholds[name])}
                         for name,g in predictions.groupby("model",sort=False)])

# ============ 02. Paired Patient Bootstrap for Bag AP Difference =============
def paired_bootstrap(table,primary,baseline,reps=1000,seed=17):
    wide=table.pivot(index=["patient","bag_id","label"],columns="model",values="score")
    if wide[[primary,baseline]].isna().any().any():
        raise ValueError("Missing matched predictions.")
    patients=wide.index.get_level_values("patient").unique().to_numpy()
    groups=[np.flatnonzero(wide.index.get_level_values("patient")==p) for p in patients]
    y=wide.index.get_level_values("label").to_numpy()
    a,b=wide[primary].to_numpy(),wide[baseline].to_numpy()
    rng=np.random.default_rng(seed)
    values=[]
    for _ in range(reps):
        idx=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
        if len(np.unique(y[idx]))==2:
            values.append(average_precision_score(y[idx],a[idx])-average_precision_score(y[idx],b[idx]))
    lo,hi=np.percentile(values,[2.5,97.5]) if values else (np.nan,np.nan)
    return {"primary":primary,"baseline":baseline,"patients":len(patients),
            "valid_replicates":len(values),"ap_difference":average_precision_score(y,a)-
             average_precision_score(y,b),"lower_95":lo,"upper_95":hi}


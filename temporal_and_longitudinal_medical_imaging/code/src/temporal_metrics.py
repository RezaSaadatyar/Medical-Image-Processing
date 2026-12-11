# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Patient-level EF regression, paired descriptive uncertainty and reconciliation."""

import numpy as np
import pandas as pd

# ========================== 01. Regression Metrics ===========================
def metrics(reference,prediction):
    y,p=np.asarray(reference,float),np.asarray(prediction,float)
    if y.shape!=p.shape or y.ndim!=1 or not len(y) or not (
            np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("Expected complete finite matched predictions.")
    error=p-y
    denom=np.sum((y-y.mean())**2)
    return {"n":len(y),"mae_pp":float(np.abs(error).mean()),
            "rmse_pp":float(np.sqrt(np.mean(error**2))),
            "bias_pp":float(error.mean()),
            "r2":float(1-np.sum(error**2)/denom) if denom else np.nan}

def reconcile(table,rows,models,condition="clean"):
    expected={(m,r["patient_id"]) for m in models for r in rows}
    actual=list(zip(table.model,table.patient_id))
    if len(actual)!=len(set(actual)) or set(actual)!=expected:
        raise ValueError("Incomplete or duplicate model/patient prediction.")
    labels={r["patient_id"]:r["ef"] for r in rows}
    if not np.allclose(table.reference_ef,table.patient_id.map(labels),atol=1e-4,rtol=0):
        raise ValueError("Reference labels differ from manifest.")
    if not table.condition.eq(condition).all() or not np.isfinite(table.prediction_ef).all():
        raise ValueError("Unexpected prediction condition or nonfinite values.")
    return table

def summary(table):
    return pd.DataFrame([{"model":name,**metrics(g.reference_ef,g.prediction_ef)}
                         for name,g in table.groupby("model",sort=False)])

# ======================= 02. Paired Patient Bootstrap ========================
def paired_mae_difference(table,primary,baseline="mean_pool",reps=2000,seed=17):
    error=table.assign(ae=abs(table.prediction_ef-table.reference_ef)).pivot(
        index="patient_id",columns="model",values="ae")
    delta=(error[primary]-error[baseline]).to_numpy()
    if not np.isfinite(delta).all():
        raise ValueError("Bootstrap requires complete paired predictions.")
    rng=np.random.default_rng(seed)
    estimates=delta[rng.integers(0,len(delta),size=(reps,len(delta)))].mean(1)
    lo,hi=np.percentile(estimates,[2.5,97.5])
    return {"primary":primary,"baseline":baseline,"difference_mae_pp":float(delta.mean()),
            "lower_95":float(lo),"upper_95":float(hi),"patients":len(delta)}


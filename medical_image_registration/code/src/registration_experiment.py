# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Evaluate matched case IDs using a shared field convention."""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from registration_config import MODELS
from registration_data import load_case
from registration_geometry import evaluate_field
from classical_registration import classical_field

# ================ 01. Prespecified Moving-Image Perturbations ================
def perturb(case,condition):
    result = dict(case)
    x = case["moving"]
    if condition == "clean":
        return result
    if condition == "contrast_0.8":
        result["moving"] = np.clip(.8*x+.1,0,1).astype(np.float32)
    elif condition == "blur_1":
        result["moving"] = gaussian_filter(x,1).astype(np.float32)
    else:
        raise ValueError(condition)
    return result

# ================ 02. Per-Case Evaluation and Reconciliation =================
def evaluate_candidate(name,cache,rows,device=None,condition="clean"):
    if name not in MODELS:
        raise ValueError(name)
    if name in ("cnn_dense","attention_dense"):
        from learning_registration import restore_model,score_model
        model = restore_model(name,cache,device)
    records = []
    for row in rows:
        case = perturb(load_case(cache,row),condition)
        if name in ("cnn_dense","attention_dense"):
            field,elapsed = score_model(model,case,device)
        else:
            field,elapsed = classical_field(name,case)
        records.append({"model":name,"case_id":row["case_id"],
                        "split":row["split"],"condition":condition,
                        "registration_seconds":elapsed,**evaluate_field(case,field)})
        print(name,row["case_id"],"Dice:",round(records[-1]["dice"],4))
    return pd.DataFrame(records)

def reconcile(table,rows,models):
    expected = {(m,r["case_id"]) for m in models for r in rows}
    actual = list(zip(table.model,table.case_id))
    if len(actual)!=len(set(actual)) or set(actual)!=expected:
        raise ValueError("Saved rows do not match every requested model/case.")
    if not table.split.eq(rows[0]["split"]).all() or not table.condition.eq("clean").all():
        raise ValueError("Expected clean results from the declared split.")
    if not np.isfinite(table.dice).all():
        raise ValueError("Undefined Dice prevents complete comparison.")
    return table

def summary(table):
    return table.groupby("model",sort=False).agg(
        cases=("case_id","size"),mean_dice=("dice","mean"),
        median_dice=("dice","median"),mean_asd_mm=("asd_mm","mean"),
        asd_defined_cases=("asd_mm","count"),mean_hd95_mm=("hd95_mm","mean"),
        hd95_defined_cases=("hd95_mm","count"),
        mean_ncc=("ncc","mean"),mean_nonpositive_jacobian_fraction=(
            "nonpositive_jacobian_fraction","mean"),
        mean_out_of_bounds_fraction=("out_of_bounds_fraction","mean"),
        median_registration_seconds=("registration_seconds","median")
    ).reset_index()

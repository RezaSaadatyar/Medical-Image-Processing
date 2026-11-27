# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Per-volume overlap, physical surface distances and volume measurements."""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

# ====================== 01. Binary Segmentation Metrics ======================
def metrics(reference,prediction,spacing_xyz):
    a,b = np.asarray(reference,bool),np.asarray(prediction,bool)
    spacing = np.asarray(spacing_xyz,float)
    if a.shape!=b.shape or a.ndim!=3 or spacing.shape!=(3,) or (
            not np.isfinite(spacing).all() or (spacing<=0).any()):
        raise ValueError("Expected aligned 3D masks and positive xyz spacing.")
    if not a.any():
        raise ValueError("Expected nonempty reference spleen.")
    tp,fp,fn = int((a&b).sum()),int((~a&b).sum()),int((a&~b).sum())
    asd,hd95 = np.nan,np.nan
    if b.any():
        union=a|b
        bounds=[]
        for axis in range(3):
            indices=np.flatnonzero(union.any(axis=tuple(i for i in range(3) if i!=axis)))
            bounds.append(slice(max(0,int(indices[0])-1),min(a.shape[axis],int(indices[-1])+2)))
        crop=tuple(bounds)
        ac,bc=a[crop],b[crop]
        structure = ndi.generate_binary_structure(3,1)
        sa = ac & ~ndi.binary_erosion(ac,structure=structure)
        sb = bc & ~ndi.binary_erosion(bc,structure=structure)
        da = ndi.distance_transform_edt(~sa,sampling=spacing)[sb]
        db = ndi.distance_transform_edt(~sb,sampling=spacing)[sa]
        asd = float((da.mean()+db.mean())/2)
        hd95 = float(max(np.percentile(da,95),np.percentile(db,95)))
    voxel_ml = np.prod(spacing)/1000
    ref_ml,pred_ml = a.sum()*voxel_ml,b.sum()*voxel_ml
    return {"dice":2*tp/(2*tp+fp+fn),"iou":tp/(tp+fp+fn),
            "precision":tp/(tp+fp) if tp+fp else np.nan,"recall":tp/(tp+fn),
            "asd_mm":asd,"hd95_mm":hd95,"reference_ml":float(ref_ml),
            "prediction_ml":float(pred_ml),"absolute_volume_error_ml":float(abs(pred_ml-ref_ml)),
            "relative_volume_error":float((pred_ml-ref_ml)/ref_ml),
            "empty_prediction":bool(not b.any())}

# ====================== 02. Matched Case-Level Evidence ======================
def reconcile(table,rows,models,split):
    expected = {(m,r["case_id"]) for m in models for r in rows}
    actual = list(zip(table.model,table.case_id))
    if len(actual)!=len(set(actual)) or set(actual)!=expected:
        raise ValueError("Incomplete or duplicate model/case evidence.")
    if not table.split.eq(split).all() or not table.condition.eq("clean").all():
        raise ValueError("Wrong split or perturbation in current evidence.")
    if not np.isfinite(table.dice).all():
        raise ValueError("Dice must be defined for every reference case.")
    return table

def summary(table):
    return table.groupby("model",sort=False).agg(
        cases=("case_id","size"),mean_dice=("dice","mean"),
        median_dice=("dice","median"),mean_iou=("iou","mean"),
        mean_asd_mm=("asd_mm","mean"),asd_defined_cases=("asd_mm","count"),
        mean_hd95_mm=("hd95_mm","mean"),hd95_defined_cases=("hd95_mm","count"),
        mean_abs_volume_error_ml=("absolute_volume_error_ml","mean"),
        empty_predictions=("empty_prediction","sum"),
        median_inference_seconds=("inference_seconds","median"),
        mean_peak_gpu_mb=("peak_gpu_mb","mean")).reset_index()

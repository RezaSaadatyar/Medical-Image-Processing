# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Explicit overlap, physical boundary, object and probability metrics."""

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

# ================= 01. Binary overlap and surface distances ==================
def ratio(n,d):
    return float(n/d) if d else float("nan")

def binary_metrics(reference, prediction, spacing=None, *, surface=True):
    """Undefined denominators remain NaN; empty-empty is recorded separately.

    Surface distances are symmetric voxel-centre distances; spacing follows
    array axes. Without spacing, units are grid elements, not millimetres.
    """
    a,b=np.asarray(reference),np.asarray(prediction)
    if a.shape!=b.shape or not np.isin(a,[0,1]).all() or not np.isin(b,[0,1]).all():
        raise ValueError("Expected aligned binary masks.")
    a,b=a.astype(bool),b.astype(bool)
    tp,fp,fn,tn=[int(z.sum()) for z in (a&b,~a&b,a&~b,~a&~b)]
    out={"dice":ratio(2*tp,2*tp+fp+fn),"iou":ratio(tp,tp+fp+fn),
         "accuracy":ratio(tp+tn,tp+tn+fp+fn),"recall":ratio(tp,tp+fn),"sensitivity":ratio(tp,tp+fn),"specificity":ratio(tn,tn+fp),
         "precision":ratio(tp,tp+fp),"empty_reference":not a.any(),
         "empty_prediction":not b.any(),"reference_size":tp+fn,
         "prediction_size":tp+fp,"absolute_size_error":abs(fp-fn),
         "tp":tp,"fp":fp,"fn":fn,"tn":tn,
         "signed_size_error":fp-fn,"relative_size_error":ratio(fp-fn,tp+fn),
         "surface_defined":bool(surface and a.any() and b.any())}
    unit="grid_elements" if spacing is None else "mm"
    if spacing is not None:
        spacing=np.asarray(spacing,float)
        if spacing.shape!=(a.ndim,) or not np.isfinite(spacing).all() or (spacing<=0).any():
            raise ValueError("Invalid physical spacing.")
        if a.ndim==3:
            voxel_volume=float(np.prod(spacing))
            out.update(reference_volume_mm3=(tp+fn)*voxel_volume,
                       prediction_volume_mm3=(tp+fp)*voxel_volume,
                       absolute_volume_error_mm3=abs(fp-fn)*voxel_volume,
                       signed_volume_error_mm3=(fp-fn)*voxel_volume)
        else:
            out["absolute_volume_error_mm3"]=np.nan
    out["surface_unit"]=unit
    out["hd95"]=out["assd"]=np.nan
    if surface and a.any() and b.any():
        # Crop to the union bounding box plus one voxel, preserving all surfaces.
        # This avoids full native-volume distance transforms for small organs.
        union = a | b
        bounds = []
        for axis in range(a.ndim):
            indices = np.flatnonzero(union.any(axis=tuple(i for i in range(a.ndim) if i != axis)))
            bounds.append(slice(max(0, int(indices[0])-1),
                                min(a.shape[axis], int(indices[-1])+2)))
        ac, bc = a[tuple(bounds)], b[tuple(bounds)]
        sa=ac & ~ndi.binary_erosion(ac,border_value=0)
        sb=bc & ~ndi.binary_erosion(bc,border_value=0)
        d1=ndi.distance_transform_edt(~sb,sampling=spacing)[sa]
        d2=ndi.distance_transform_edt(~sa,sampling=spacing)[sb]
        # Max of directed 95th percentiles; equally weighted directed means.
        out["hd95"]=float(max(np.percentile(d1,95),np.percentile(d2,95)))
        out["assd"]=float((d1.mean()+d2.mean())/2)
    return out

# ===================== 02. One-to-one instance matching ======================
def match_instances(reference,prediction,threshold=.5):
    """One-to-one matching from a vectorised contingency table."""
    a,b=np.asarray(reference),np.asarray(prediction)
    if (a.shape!=b.shape or a.size==0 or not 0<threshold<=1
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or (a<0).any() or (b<0).any()
            or not np.equal(a,np.floor(a)).all() or not np.equal(b,np.floor(b)).all()):
        raise ValueError("Expected aligned non-negative integer instance IDs.")
    aa,na=np.unique(a[a>0],return_counts=True)
    bb,nb=np.unique(b[b>0],return_counts=True)
    if not len(aa) or not len(bb):
        return aa,bb,[]
    # Build the contingency only for overlapping foreground, not the full volume.
    overlap=(a>0)&(b>0)
    ac=np.searchsorted(aa,a[overlap])
    bc=np.searchsorted(bb,b[overlap])
    intersection=np.bincount(ac.astype(np.int64)*len(bb)+bc,minlength=len(aa)*len(bb)).reshape(len(aa),len(bb))
    union=na[:,None]+nb[None,:]-intersection
    scores=intersection/union
    valid=scores>=threshold
    rows,cols=linear_sum_assignment(-(valid*(1+scores/(max(scores.shape)+1))))
    matched=[(aa[i],bb[j],float(scores[i,j])) for i,j in zip(rows,cols) if valid[i,j]]
    return aa,bb,matched

def instance_metrics(reference,prediction,threshold=.5):
    aa,bb,pairs=match_instances(reference,prediction,threshold)
    matched=[s for _,_,s in pairs]
    tp=len(matched); fp=len(bb)-tp; fn=len(aa)-tp
    return {"object_tp":tp,"object_fp":fp,"object_fn":fn,
            "object_sensitivity":ratio(tp,tp+fn),"object_precision":ratio(tp,tp+fp),
            "object_f1":ratio(2*tp,2*tp+fp+fn),
            "panoptic_quality":ratio(sum(matched),tp+.5*fp+.5*fn)}

def component_metrics(reference,prediction,threshold=.1):
    """Connected-component proxy; not lesion diagnosis on organ masks."""
    return instance_metrics(ndi.label(reference)[0],ndi.label(prediction)[0],threshold)

# ====================== 03. Calibration and uncertainty ======================
def probability_metrics(reference,probability,bins=10):
    y,p=np.asarray(reference).ravel(),np.asarray(probability).ravel()
    if y.shape!=p.shape or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Invalid aligned binary probability inputs.")
    index=np.minimum((p*bins).astype(int),bins-1)
    rows=[]
    for k in range(bins):
        keep=index==k
        if keep.any():
            rows.append((k,int(keep.sum()),float(p[keep].mean()),float(y[keep].mean())))
    ece=sum(n*abs(conf-rate) for _,n,conf,rate in rows)/len(y)
    return {"brier":float(np.mean((p-y)**2)),"ece":float(ece)},rows

# ==================== 04. Physical annotation sensitivity =======================
def perturb_reference_mm(reference,spacing,radius_mm):
    """Controlled erosion/dilation in physical distance; not reader disagreement."""
    a=np.asarray(reference,dtype=bool)
    sp=np.asarray(spacing,dtype=float)
    if sp.shape!=(a.ndim,) or not np.isfinite(sp).all() or (sp<=0).any() or not np.isfinite(radius_mm) or radius_mm<=0:
        raise ValueError("Expected positive physical spacing and radius.")
    if not a.any():return a.copy(),a.copy()
    padded=np.pad(a,1,constant_values=False)
    inner=ndi.distance_transform_edt(padded,sampling=sp)[tuple(slice(1,-1) for _ in sp)]
    outer=ndi.distance_transform_edt(~a,sampling=sp)
    return a & (inner>radius_mm), a | (outer<=radius_mm)


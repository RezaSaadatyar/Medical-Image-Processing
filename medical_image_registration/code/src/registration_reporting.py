"""Shared case-level registration diagnostics and visualisation."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from registration_geometry import (warp,dice,ncc,mutual_information,surface_distances,
    jacobian_determinant,sampling_grid,physical_smoothness)
from core.history import plot_history

DEFAULT_METRICS=("dice","iou","ncc","mi_nats","asd_mm","hd95_mm",
                 "nonpositive_jacobian_fraction","out_of_bounds_fraction")
ALLOWED=DEFAULT_METRICS+("mse","mean_displacement_mm","physical_smoothness","mean_jacobian")

def metric_names(names=None):
    names=list(DEFAULT_METRICS if names is None else names)
    if len(names)!=len(set(names)) or set(names)-set(ALLOWED):
        raise ValueError("Unknown or duplicate registration metrics.")
    return list(dict.fromkeys(["dice",*names]))

def registration_metrics(case,field,names=None):
    names=metric_names(names)
    a=case["fixed_mask"]>0;b=warp(case["moving_mask"],field,0)>0
    out={"dice":dice(a,b)}
    if "iou" in names:
        union=(a|b).sum();out["iou"]=float((a&b).sum()/union) if union else float("nan")
    if set(names)&{"ncc","mi_nats","mse"}:
        aligned=warp(case["moving"],field)
        if "ncc" in names:out["ncc"]=ncc(case["fixed"],aligned)
        if "mi_nats" in names:out["mi_nats"]=mutual_information(case["fixed"],aligned)
        if "mse" in names:out["mse"]=float(np.mean((case["fixed"]-aligned)**2))
    spacing=np.asarray(case["spacing_xyz"])[::-1]
    if set(names)&{"asd_mm","hd95_mm"}:
        asd,hd=surface_distances(a,b,spacing);out.update(asd_mm=asd,hd95_mm=hd)
    if set(names)&{"mean_jacobian","nonpositive_jacobian_fraction"}:
        jac=jacobian_determinant(field);out.update(mean_jacobian=float(jac.mean()),
            nonpositive_jacobian_fraction=float((jac<=0).mean()))
    if "out_of_bounds_fraction" in names:
        grid=sampling_grid(field);inside=np.logical_and.reduce([(grid[i]>=0)&(grid[i]<=field.shape[i+1]-1) for i in range(3)])
        out["out_of_bounds_fraction"]=float((~inside).mean())
    if "mean_displacement_mm" in names:
        out["mean_displacement_mm"]=float(np.sqrt(((field*spacing[:,None,None,None])**2).sum(0)).mean())
    if "physical_smoothness" in names:out["physical_smoothness"]=physical_smoothness(field,spacing)
    return {n:float(out[n]) for n in names}

def average_metrics(rows,names):
    table=pd.DataFrame(rows)
    return {n:float(table[n].mean()) for n in names}

def file_fingerprint(path):
    h=sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def preview_registration(case,field,*,title=None,path=None):
    aligned=warp(case["moving"],field)
    predicted=warp(case["moving_mask"],field,0)>0
    z=int(np.argmax(case["fixed_mask"].sum((1,2))))
    fig,axes=plt.subplots(2,4,figsize=(14,7),layout="constrained")
    panels=[(case["fixed"],"Fixed","gray"),(case["moving"],"Moving","gray"),
        (aligned,"Registered","gray"),(abs(case["fixed"]-aligned),"Residual","magma"),
        (case["fixed_mask"],"Fixed reference","gray"),(case["moving_mask"],"Moving reference","gray"),
        (predicted,"Propagated mask","gray"),(jacobian_determinant(field),"Jacobian","coolwarm")]
    for ax,(image,label,cmap) in zip(axes.flat,panels):
        ax.imshow(image[z],cmap=cmap);ax.set_title(label);ax.axis("off")
    if title:fig.suptitle(title)
    if path:fig.savefig(path,bbox_inches="tight")
    plt.show();plt.close(fig)

def report_history(history,path,title):
    fig=plot_history(history,title=title)
    fig.savefig(path,bbox_inches="tight");plt.show();plt.close(fig)

# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Common detection metrics, monitoring and actual prediction panels."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from core.history import plot_history
from detection_evaluation import coco_metrics, froc_curve
from detection_data import read_image

DEFAULT_METRICS = ("ap_50_95", "ap50", "ap75", "ar100", "precision", "recall", "f1", "fp_per_image")

def metric_names(names=None):
    names=list(DEFAULT_METRICS if names is None else names)
    if len(names)!=len(set(names)) or set(names)-set(DEFAULT_METRICS):
        raise ValueError("Unknown or duplicate detection metrics.")
    # Prespecified AP is mandatory for research checkpoint selection.
    return list(dict.fromkeys(["ap_50_95",*names]))

def detection_metrics(rows, predictions, names=None, threshold=.5):
    names=metric_names(names)
    if not 0<=threshold<=1: raise ValueError("Threshold must be in [0,1].")
    out=coco_metrics(rows,predictions)
    r=froc_curve(rows,predictions,[threshold]).iloc[0]
    denom=2*r.tp+r.fp+r.fn
    out.update(precision=float(r.precision),recall=float(r.sensitivity),
               f1=float(2*r.tp/denom) if denom else float("nan"),
               fp_per_image=float(r.fp_per_image))
    return {n:float(out[n]) for n in names}

def optimizer_for(model, *, name="adamw", lr, weight_decay=1e-4, kwargs=None):
    choices={"adamw":torch.optim.AdamW,"adam":torch.optim.Adam,"sgd":torch.optim.SGD}
    if name.lower() not in choices: raise ValueError("Unsupported optimizer.")
    return choices[name.lower()]((p for p in model.parameters() if p.requires_grad),
        lr=lr,weight_decay=weight_decay,**(kwargs or {}))

def preview_boxes(cache, row, pred, *, threshold=.5, title=None, path=None):
    image=read_image(cache,row)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    for ax,label in zip(axes,["Input","Reference boxes","Predicted boxes"]):
        ax.imshow(image);ax.set_title(label);ax.axis("off")
    for box in row["boxes"]:
        x1,y1,x2,y2=box
        axes[1].add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor="lime",linewidth=2))
    for box,score in zip(pred["boxes"],pred["scores"]):
        if score<threshold: continue
        x1,y1,x2,y2=box
        axes[2].add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor="cyan",linewidth=2))
        axes[2].text(x1,y1,f"{score:.2f}",color="white",backgroundcolor="black",fontsize=8)
    if title: fig.suptitle(title)
    if path: fig.savefig(path,bbox_inches="tight")
    plt.show();plt.close(fig)

def report_history(history, path, title):
    fig=plot_history(history,title=title)
    fig.savefig(Path(path),bbox_inches="tight")
    plt.show();plt.close(fig)

def report_native_yolo(history,path):
    """Native columns vary by Ultralytics version; plot recorded channels only."""
    from math import ceil
    table=pd.DataFrame(history)
    names=[c for c in table if c.startswith(("train/","val/","metrics/"))]
    if not names: return
    groups=list(dict.fromkeys(n.split("/",1)[1] for n in names))
    fig,axes=plt.subplots(ceil(len(groups)/2),2,squeeze=False,figsize=(11,3*ceil(len(groups)/2)))
    for ax,group in zip(axes.flat,groups):
        for n in names:
            if n.endswith("/"+group): ax.plot(table["epoch"],table[n],label=n.split("/")[0])
        ax.set(xlabel="Epoch",title=group);ax.legend();ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(groups):]:ax.set_visible(False)
    fig.tight_layout();fig.savefig(path,bbox_inches="tight");plt.show();plt.close(fig)

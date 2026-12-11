"""Reusable segmentation metrics and actual image/reference/prediction panels."""
from pathlib import Path
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from seg_metrics import binary_metrics

DEFAULT_METRICS=("dice","iou","accuracy","sensitivity","specificity","precision")
def metric_names(names=None):
    names=list(DEFAULT_METRICS if names is None else names)
    if len(names)!=len(set(names)) or set(names)-set(DEFAULT_METRICS+("hd95","assd","recall")):
        raise ValueError("Unknown or repeated binary metric.")
    # Dice remains mandatory for the fixed scientific selection protocol.
    return list(dict.fromkeys(["dice",*names]))

def average_metrics(rows,names):
    return {name:float(pd.Series([r[name] for r in rows],dtype=float).mean()) for name in names}

def evaluate_epoch(model,observations,spec,device,names,predict,loss_fn):
    """Equal-case means; inference-grid objective, not deep-supervision training objective."""
    from seg_data import spacing_zyx
    rows=[]
    for _,x,y,a in observations:
        z=predict(model,x,spec,device,probability=False)
        # Evaluate on CPU to avoid retaining a complete 3D graph on GPU.
        loss=float(loss_fn(torch.from_numpy(z[None,None]),torch.from_numpy(y[None,None]).float(),spec["loss"],**spec.get("loss_kwargs",{})))
        row=binary_metrics(y,z>=0,spacing_zyx(a),surface=bool({"hd95","assd"}&set(names)))
        rows.append(dict(row,loss=loss))
    return average_metrics(rows,["loss",*names])

def preview_mask(image,reference,probability,threshold=.5,*,title=None,path=None,instance=False):
    if image.ndim==3:
        z=int(np.argmax(reference.sum(axis=(1,2))))
        image,reference,probability=image[z],reference[z],probability[z]
    fig,axes=plt.subplots(1,4,figsize=(12,3.5),layout="constrained")
    prediction=probability if instance else probability>=threshold
    for ax,arr,label in zip(axes,[image,reference,probability,prediction],
                           ["Input","Reference","Instance IDs" if instance else "Probability","Prediction"]):
        ax.imshow(arr,cmap="nipy_spectral" if instance and label!="Input" else "gray")
        ax.set_title(label);ax.axis("off")
    if title: fig.suptitle(title)
    if path: fig.savefig(Path(path),bbox_inches="tight")
    plt.show();plt.close(fig)


def metric_summary(table, group, names):
    """Report chosen observed metrics with both mean and valid sample count."""
    names = list(names)
    if not names or len(names) != len(set(names)) or set(names) - set(table.columns):
        raise ValueError("Select nonempty, unique metrics present in the evaluation table.")
    return table.groupby(group)[names].agg(["mean", "count"])

"""Shared case-level registration diagnostics and visualisation."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from registration_geometry import (warp,dice,ncc,mutual_information,surface_distances,
    jacobian_determinant,sampling_grid,physical_smoothness)
from core.history import save_history_plot
from registration_config import INVERSE_WEIGHT, LR, SMOOTH_WEIGHT

DEFAULT_METRICS=("dice","iou","ncc","mi_nats","asd_mm","hd95_mm",
                 "nonpositive_jacobian_fraction","out_of_bounds_fraction")
ALLOWED=DEFAULT_METRICS+("mse","mean_displacement_mm","physical_smoothness","mean_jacobian")


def training_options(callback_names, *, metrics=None, preview_count=1,
                     preview_figsize=(14, 7), patience=5, **overrides):
    """Turn the notebook's callback choices into a reusable training configuration."""
    enabled = set(callback_names)
    if unknown := enabled - {"csv_logger", "prediction_preview", "early_stopping", "lr_scheduler"}:
        raise ValueError(f"Unknown registration callbacks: {', '.join(sorted(unknown))}")
    options = dict(
        checkpoint_dir=None, resume_from=None, preview_seed=None, preview_dir=None,
        metrics=list(DEFAULT_METRICS if metrics is None else metrics),
        similarity="ncc", smooth_weight=SMOOTH_WEIGHT, inverse_weight=INVERSE_WEIGHT,
        optimizer="adamw", lr=LR, weight_decay=1e-4,
        early_stopping={"patience": patience} if "early_stopping" in enabled else None,
        reduce_lr={"patience": 3, "factor": .5} if "lr_scheduler" in enabled else None,
        callbacks=[], preview_every=int("prediction_preview" in enabled),
        preview_count=preview_count, preview_figsize=preview_figsize, preview_endpoints=True,
        resume_training=False, checkpoint_every=1, checkpoint_keep=2,
        mixed_precision=False, max_grad_norm=1., verbose=True,
    )
    if "csv_logger" not in enabled:
        options["csv_logger"] = False
    return {**options, **overrides}


def report_history(history, path, title=None, *, columns=2, figsize=None, show=True):
    """Plot all recorded Training and Validation channels with a shared Epoch label."""
    return save_history_plot(
        history, path, title, columns=columns, figsize=figsize, show=show, shared_labels=True,
        legend_subplot="loss", legend_location="best", show_best_epoch=True, horizontal_pad=2,
        metric_labels={"ncc": "NCC", "mi_nats": "MI (nats)", "iou": "IoU",
                       "asd_mm": "ASD (mm)", "hd95_mm": "HD95 (mm)", "inverse_mm2": "Inverse (mm²)"},
    )


def plot_iteration_trace(path, model, *, figsize=(9, 3.5)):
    """Show the optimizer objective by stage and case on the recorded iterations."""
    path = Path(path)
    if not path.is_file():
        return
    trace = pd.read_csv(path)
    if trace.empty:
        return
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    first_case = trace[trace.case_id.eq(trace.case_id.iloc[0])]
    for stage, group in first_case.groupby("stage", sort=False):
        ax.plot(group.index - first_case.index[0] + 1, group.metric_value,
                label=stage)
    ax.set(xlabel="Recorded optimizer step", ylabel="Objective", title=model)
    ax.legend()
    plt.show()
    plt.close(fig)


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


def show_validation_scores(results, names, title, path):
    """Display case means and plot only the comparable bounded diagnostics."""
    from IPython.display import display
    from core.history import plot_evaluation_results

    values = results.loc[:, list(names)]
    display(pd.DataFrame([values.mean(), values.count()], index=["Case mean", "Defined cases"]))
    bounded = [key for key in names if key in {
        "dice", "iou", "ncc", "nonpositive_jacobian_fraction", "out_of_bounds_fraction",
    }]
    if bounded:
        fig = plot_evaluation_results(values.mean().to_dict(), metrics=bounded,
                                      title=title, path=path, kind="bar")
        plt.close(fig)

def file_fingerprint(path):
    h=sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def preview_registration(case, field, *, title=None, path=None, figsize=(14, 7), show=True):
    aligned=warp(case["moving"],field)
    predicted=warp(case["moving_mask"],field,0)>0
    z=int(np.argmax(case["fixed_mask"].sum((1,2))))
    fig,axes=plt.subplots(2,4,figsize=figsize,layout="constrained")
    panels=[(case["fixed"],"Fixed","gray"),(case["moving"],"Moving","gray"),
        (aligned,"Registered","gray"),(abs(case["fixed"]-aligned),"Residual","magma"),
        (case["fixed_mask"],"Fixed reference","gray"),(case["moving_mask"],"Moving reference","gray"),
        (predicted,"Propagated mask","gray"),(jacobian_determinant(field),"Jacobian","coolwarm")]
    for ax, (image, label, cmap) in zip(axes.flat, panels, strict=True):
        if label == "Jacobian":
            visual = ax.imshow(image[z], cmap=cmap)
            fig.colorbar(visual, ax=ax, fraction=.046, label="det J")
        else:
            ax.imshow(image[z], cmap=cmap, vmin=0, vmax=1)
        ax.set_title(label)
        ax.axis("off")
    if title:fig.suptitle(title)
    if path:fig.savefig(path,bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


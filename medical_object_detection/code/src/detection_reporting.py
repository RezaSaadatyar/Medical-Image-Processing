# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Common detection metrics, monitoring and actual prediction panels."""
from core.training_config import make_optimizer
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from core.history import epoch_axis, save_history_plot
from detection_evaluation import coco_metrics, froc_curve
from detection_data import read_image

DEFAULT_METRICS = ("ap_50_95", "ap50", "ap75", "ar100", "precision", "recall", "f1", "fp_per_image")
SPATIAL_METRICS = {
    "coordinate": ["mean_error_px", "pck_3"], "heatmap2d": ["mean_error_px", "pck_3"],
    "gaze": ["mean_error_px", "pck_3"], "heatmap3d": ["voxel_dice", "voxel_iou"],
}


def training_options(callback_names, *, metrics=None, kind=None, preview_count=1,
                     preview_figsize=(12, 4), patience=5, **overrides):
    """Resolve model-cell callback choices and preserve the benchmark defaults."""
    enabled = set(callback_names)
    if unknown := enabled - {"csv_logger", "prediction_preview", "early_stopping", "lr_scheduler"}:
        raise ValueError(f"Unknown training callbacks: {', '.join(sorted(unknown))}")
    options = dict(
        checkpoint_dir=None, resume_from=None, preview_seed=None, preview_dir=None,
        early_stopping={"patience": patience} if "early_stopping" in enabled else None,
        reduce_lr={"patience": 3, "factor": .5} if "lr_scheduler" in enabled else None,
        callbacks=[], preview_every=int("prediction_preview" in enabled),
        preview_endpoints=True, preview_count=preview_count, preview_figsize=preview_figsize,
        resume_training=False, checkpoint_every=1, checkpoint_keep=2, mixed_precision=False,
        verbose=True,
    )
    if "csv_logger" not in enabled:
        options["csv_logger"] = False
    if kind is None:
        options.update(metrics=list(DEFAULT_METRICS if metrics is None else metrics),
                       metric_threshold=.5)
    else:
        options.update(optimizer="adamw", lr=.002, spatial_metrics={
            **SPATIAL_METRICS, kind: list(SPATIAL_METRICS[kind] if metrics is None else metrics),
        })
    return {**options, **overrides}


def report_history(history, path, title=None, *, columns=2, figsize=None, show=True):
    """Plot each recorded metric with a shared Epoch label."""
    return save_history_plot(
        history, path, title, columns=columns, figsize=figsize, show=show,
        shared_labels=True, legend_subplot="loss", legend_location="best",
        show_best_epoch=True, horizontal_pad=2,
        metric_labels={"ap_50_95": "AP50:95", "ap50": "AP50", "ap75": "AP75",
                       "ar100": "AR100", "fp_per_image": "FP per image",
                       "mean_error_px": "Mean error (px)", "pck_3": "PCK @ 3 px",
                       "voxel_iou": "Voxel IoU"},
    )

def metric_names(names=None):
    names=list(DEFAULT_METRICS if names is None else names)
    if len(names)!=len(set(names)) or set(names)-set(DEFAULT_METRICS):
        raise ValueError("Unknown or duplicate detection metrics.")
    # Prespecified AP is mandatory for research checkpoint selection.
    return list(dict.fromkeys(["ap_50_95",*names]))

def detection_metrics(rows, predictions, names=None, threshold=.5):
    names=metric_names(names)
    if not 0 <= threshold <= 1.000001:
        raise ValueError("Threshold must be in [0,1], or the no-detection sentinel 1.000001.")
    out=coco_metrics(rows,predictions)
    r=froc_curve(rows,predictions,[threshold]).iloc[0]
    denom=2*r.tp+r.fp+r.fn
    out.update(precision=float(r.precision),recall=float(r.sensitivity),
               f1=float(2*r.tp/denom) if denom else float("nan"),
               fp_per_image=float(r.fp_per_image))
    return {n:float(out[n]) for n in names}

def optimizer_for(model, *, name="adamw", lr, weight_decay=1e-4, kwargs=None):
    return make_optimizer(model.parameters(), name=name, lr=lr,
                          weight_decay=weight_decay, kwargs=kwargs)

def preview_boxes(cache, row, pred, *, threshold=.5, title=None, path=None,
                  figsize=(12, 4), show=True):
    image=read_image(cache,row)
    fig,axes=plt.subplots(1,3,figsize=figsize,layout="constrained")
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
    if show:
        plt.show()
    plt.close(fig)


def report_native_yolo(history, path, *, columns=2, figsize=None):
    """Native columns vary by Ultralytics version; plot recorded channels only."""
    from math import ceil
    table=pd.DataFrame(history)
    names=[c for c in table if c.startswith(("train/","val/","metrics/"))]
    if not names: return
    epochs, ticks = epoch_axis(table["epoch"])
    groups=list(dict.fromkeys(n.split("/",1)[1] for n in names))
    rows = ceil(len(groups) / columns)
    fig,axes=plt.subplots(rows,columns,squeeze=False,sharex=True,
                          figsize=figsize or (5.5*columns,3*rows),layout="constrained")
    for i, (ax,group) in enumerate(zip(axes.flat,groups)):
        for n in names:
            if n.endswith("/"+group): ax.plot(epochs,table[n],label=n.split("/")[0])
        ax.set(title=group);ax.grid(alpha=.2)
        if i == 0:
            ax.legend(loc="best")
        elif not any(n.startswith("train/") and n.endswith("/"+group) for n in names):
            ax.set_title(f"Validation: {group}")
        ax.set_xticks(ticks)
        ax.tick_params(labelbottom=i + columns >= len(groups))
    for ax in list(axes.flat)[len(groups):]:ax.set_visible(False)
    fig.supxlabel("Epoch")
    fig.savefig(path,bbox_inches="tight")
    plt.show()
    plt.close(fig)


def measure_call(device, operation, *args, **kwargs):
    """Measure one fit or inference call on the selected device."""
    from time import perf_counter

    on_cuda = torch.device(device).type == "cuda"
    if on_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    result = operation(*args, **kwargs)
    if on_cuda:
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) if on_cuda else None
    return result, elapsed, peak

def held_out_detector_metrics(path, rows, predictions, model, *, tiled=False):
    """Use the metric profile of the Validation prediction producer."""
    from python_modules.core.test_metric_reporting import test_metric_rows

    names, threshold = development_profile(path)
    scores = detection_metrics(rows, predictions, names, threshold)
    condition = f"{'tiled' if tiled else 'clean'}; confidence threshold {threshold:g}"
    if model not in ("yolo11n", "hog_sliding") and not tiled:
        return test_metric_rows(("loss", *names), scores, model=model, condition=condition,
                                unavailable={"loss": "The frozen box protocol stores proposals, not native detector losses."})
    if model == "yolo11n" and not tiled:
        history = pd.read_csv(Path(path).with_name("03_yolo11n_history.csv"))
        native_losses = [key for key in history if key.startswith("val/") and key.endswith("_loss")]
        return test_metric_rows((*names, *native_losses), scores, model=model, condition=condition,
                                unavailable={key: "Native loss requires the native Validation objective; frozen scoring returns boxes only." for key in native_losses})
    return test_metric_rows(names, scores, model=model, condition=condition)


def show_detection_scores(scores, title, path=None):
    """Display all scores, plotting only dimensionless bounded detection metrics."""
    from IPython.display import display
    from core.history import plot_evaluation_results
    display(pd.DataFrame([scores]))
    names = [name for name in scores if name in DEFAULT_METRICS and name != "fp_per_image"]
    if names:
        fig = plot_evaluation_results(scores, metrics=names, kind="bar",
                                      title=title, figsize=(10, 4), path=path)
        plt.close(fig)


def development_profile(path):
    """Read the actual metric profile of the current Validation producer."""
    import json
    profile = json.loads(Path(path).with_suffix(".checkpoint.json").read_text())
    return metric_names(profile["development_metrics"]), float(profile["development_threshold"])


def show_spatial_scores(scores, title, path=None):
    """Display all selected scores and plot only bounded, dimensionless metrics."""
    from IPython.display import display
    from core.history import plot_evaluation_results
    display(pd.DataFrame([scores]))
    names = [name for name in scores if name in ("pck_3", "voxel_dice", "voxel_iou")]
    if names:
        fig = plot_evaluation_results(scores, metrics=names, kind="bar",
                                      title=title, figsize=(7, 3.5), path=path)
        plt.close(fig)


def optimizer_configuration(optimizer, model):
    """Capture the actual optimiser and parameter groups before any update.

    Used for compatible local continuation and recording the fitted experiment,
    independently of reporting controls.
    """
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    actual = [id(p) for group in optimizer.param_groups for p in group["params"]]
    required = {id(p) for p in model.parameters() if p.requires_grad}
    if not required <= set(actual) <= set(names) or len(actual) != len(set(actual)):
        raise ValueError("Optimiser parameters do not match the trainable model.")
    groups = []
    for group in optimizer.param_groups:
        groups.append(dict(parameters=[names[id(p)] for p in group["params"]],
                           options={key: value for key, value in group.items() if key != "params"}))
    return dict(name=type(optimizer).__qualname__, defaults=dict(optimizer.defaults), groups=groups)


def scientific_training_settings(cfg):
    """Ignore presentation and filesystem controls when identifying a fit."""
    from core.training_config import training_identity_options
    return training_identity_options(cfg, exclude=("display_every", "preview_epochs",
        "preview_endpoints", "preview_every", "preview_count", "preview_figsize",
        "preview_seed", "csv_logger"))

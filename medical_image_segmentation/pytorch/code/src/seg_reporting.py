"""Reusable segmentation metrics and actual image/reference/prediction panels."""
from pathlib import Path
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from seg_metrics import binary_metrics
from core.callbacks import PredictionVisualizer
from core.history import epoch_axis, save_history_plot
from core.plot_style import save_figure
from core.training_config import preview_examples, preview_path

DEFAULT_METRICS=("dice","iou","accuracy","sensitivity","specificity","precision")
def metric_names(names=None):
    names=list(DEFAULT_METRICS if names is None else names)
    if len(names)!=len(set(names)) or set(names)-set(DEFAULT_METRICS+("hd95","assd","recall")):
        raise ValueError("Unknown or repeated binary metric.")
    # Dice remains mandatory for the fixed scientific selection protocol.
    return list(dict.fromkeys(["dice",*names]))

def average_metrics(rows,names):
    return {name:float(pd.Series([r[name] for r in rows],dtype=float).mean()) for name in names}

def inference_case_metrics(logits, reference, spacing, names, spec, loss_fn=None):
    """Measure an inference volume at the same threshold as Validation."""
    values = binary_metrics(reference, logits >= 0, spacing,
                            surface=bool({"hd95", "assd"} & set(names)))
    if loss_fn is not None:
        # Keep the whole-volume evaluation objective on CPU.
        values["loss"] = float(loss_fn(
            torch.from_numpy(logits[None, None]),
            torch.from_numpy(reference[None, None]).float(),
            spec["loss"], **spec.get("loss_kwargs", {}),
        ))
    return values


def evaluate_epoch(model, observations, spec, device, names, predict, loss_fn):
    """Equal-case means on the inference grid."""
    from seg_data import spacing_zyx

    rows = []
    for _, x, y, affine in observations:
        logits = predict(model, x, spec, device, probability=False)
        rows.append(inference_case_metrics(logits, y, spacing_zyx(affine), names, spec, loss_fn))
    return average_metrics(rows, ["loss", *names])


def preview_mask(image, reference, probability, threshold=.5, *, title=None, path=None,
                 instance=False, figsize=(12, 3.5), slice_index=None, show=True):
    if image.ndim==3:
        z = int(np.argmax(reference.sum(axis=(1, 2)))) if slice_index is None else slice_index
        image,reference,probability=image[z],reference[z],probability[z]
    fig,axes=plt.subplots(1,4,figsize=figsize,layout="constrained")
    prediction=probability if instance else probability>=threshold
    for ax,arr,label in zip(axes,[image,reference,probability,prediction],
                           ["Input","Reference","Instance IDs" if instance else "Probability","Prediction"]):
        ax.imshow(arr,cmap="nipy_spectral" if instance and label!="Input" else "gray")
        ax.set_title(label);ax.axis("off")
    if title: fig.suptitle(title)
    if path: fig.savefig(Path(path),bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def make_mask_preview(validation, options, tag, predict, *, epochs, output_dir=None,
                      instance=False, semantic_reference=False):
    """Use the same Validation cases for both endpoint previews."""
    indices, directory = preview_examples(len(validation), {"preview_every": 0, **options}, output_dir)
    if not indices:
        return None

    def draw(model, epoch):
        for index in indices:
            case, image, reference, *_ = validation[index]
            path = preview_path(directory, tag, epoch, index=index if len(indices) > 1 else None)
            preview_mask(
                image, reference > 0 if semantic_reference else reference, predict(model, image),
                title=f"{tag} | {case} | epoch {epoch}", path=path, instance=instance,
                figsize=options.get("preview_figsize", (12, 3.5)),
            )

    endpoints = options.get("preview_endpoints", False)
    return PredictionVisualizer(draw, options["preview_every"],
                                last_epoch=epochs if endpoints else None,
                                after_epoch_callbacks=endpoints)


def plot_segmentation_history(history, *, path, title=None, columns=2, figsize=None):
    """Display recorded Training and Validation curves with a shared Epoch label."""
    labels = {"dice": "Dice", "iou": "IoU", "hd95": "HD95", "assd": "ASSD",
              "object_f1": "Object F1", "panoptic_quality": "Panoptic quality"}
    save_history_plot(history, path, title, columns=columns, figsize=figsize,
                      metric_labels=labels, shared_labels=True)


def compare_segmentation_histories(history, model_labels, path, *, figsize=(12, 4)):
    """Compare the training objective and Validation Dice for completed models."""
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True, layout="constrained")
    epochs, ticks = epoch_axis(history.epoch)
    offset = int(epochs.iloc[0] - history.epoch.iloc[0])
    for tag, rows in history.groupby("model"):
        label = model_labels.get(tag, tag)
        axes[0].plot(rows.epoch + offset, rows.train_loss, label=label)
        axes[1].plot(rows.epoch + offset, rows.validation_dice, label=label)
    axes[0].set(title="Training objective", ylabel="Loss")
    axes[1].set(title="Validation at threshold 0.5", ylabel="Case-mean Dice")
    axes[0].legend(fontsize="small")
    axes[0].set_xticks(ticks)
    fig.supxlabel("Epoch")
    save_figure(fig, path)
    plt.show()
    plt.close(fig)


def metric_summary(table, group, names):
    """Report chosen observed metrics with both mean and valid sample count."""
    names = list(names)
    if not names or len(names) != len(set(names)) or set(names) - set(table.columns):
        raise ValueError("Select nonempty, unique metrics present in the evaluation table.")
    return table.groupby(group)[names].agg(["mean", "count"])

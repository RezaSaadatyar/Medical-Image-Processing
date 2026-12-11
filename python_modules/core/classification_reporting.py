"""Common classification sample and history displays; no training or test selection."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from .history import plot_history
from .classification_visualization import plot_classification_predictions


def plot_input_samples(images, labels, class_names, *, num_samples=8, seed=17, title="Input samples"):
    """Show actual unnormalised images with their observed labels."""
    labels = np.asarray(labels)
    if len(images) != len(labels) or not len(labels) or num_samples < 1:
        raise ValueError("Invalid input samples.")
    ids = np.random.default_rng(seed).choice(len(labels), min(num_samples,len(labels)), replace=False)
    cols = min(4, len(ids))
    fig, axes = plt.subplots((len(ids)+cols-1)//cols, cols, squeeze=False,
                             figsize=(3*cols, 3*((len(ids)+cols-1)//cols)))
    for ax, i in zip(axes.flat, ids):
        img = np.asarray(images[i]).squeeze()
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        ax.set_title(class_names[int(labels[i])], fontsize=9)
        ax.axis("off")
    for ax in list(axes.flat)[len(ids):]: ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def fixed_sample_indices(count, num_samples=8, seed=17):
    """Choose the same distinct observations for every preview of a split."""
    if count < 1 or num_samples < 1:
        raise ValueError("Choose at least one preview sample from a nonempty split.")
    return np.random.default_rng(seed).choice(count, min(num_samples, count), replace=False)


def classification_preview(dataset, images, labels, class_names, *, device, num_samples=8,
                           seed=17, title="Validation", output_dir=None, tag="classification",
                           sample_indices=None, plot_options=None):
    """Fixed development samples for raw-image and feature-based models."""
    import torch
    if len(dataset) != len(labels) or len(images) != len(labels) or num_samples < 1:
        raise ValueError("Preview dataset must align with raw images.")
    ids = (fixed_sample_indices(len(labels), num_samples, seed)
           if sample_indices is None else sample_indices)
    # Fixed preprocessing, no loader RNG consumption.
    fixed = torch.stack([dataset[int(i)][0] for i in ids])
    def preview(model, epoch):
        previous = model.training
        model.eval()
        try:
            with torch.inference_mode():
                logits = model(fixed.to(device)).float().cpu().numpy()
        finally:
            model.train(previous)
        fig = plot_classification_predictions(images[ids], np.asarray(labels)[ids], logits,
            class_names, num_samples=len(ids), seed=seed, title=f"{title} | Epoch {epoch}",
            **(plot_options or {}))
        if output_dir is not None:
            from .training_config import preview_path
            directory = Path(output_dir)
            directory.mkdir(parents=True, exist_ok=True)
            fig.savefig(preview_path(directory, tag, epoch), bbox_inches="tight")
        plt.show()
        plt.close(fig)
    return preview


def report_classification_fit(history, table, images, labels, class_names, *,
                              logit_columns, num_samples=8, seed=17, title=None,
                              output_dir=None, prefix=None, save_examples=False,
                              history_options=None, prediction_options=None,
                              sample_indices=None, prediction_title=None, show_examples=True):
    """Plot every recorded metric and actual aligned selected-model predictions."""
    fig = plot_history(history, title=title, **(history_options or {}))
    if output_dir is not None and prefix is not None:
        fig.savefig(Path(output_dir) / f"{prefix}_history.png", dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    if not show_examples:
        return
    logits = table[logit_columns].to_numpy()
    if sample_indices is not None:
        images, labels, logits = (
            np.asarray(values)[sample_indices] for values in (images, labels, logits)
        )
        num_samples = len(sample_indices)
    fig = plot_classification_predictions(
        images, labels, logits, class_names, num_samples=num_samples, seed=seed,
        title=title if prediction_title is None else prediction_title,
        **(prediction_options or {}))
    # Medical image examples stay in the notebook unless explicitly enabled.
    if save_examples and output_dir is not None and prefix is not None:
        fig.savefig(Path(output_dir) / f"{prefix}_predictions.png", dpi=160)
    plt.show()
    plt.close(fig)

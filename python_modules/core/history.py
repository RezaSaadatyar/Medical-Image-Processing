"""Dynamic train/validation curves inspired by the historical Keras helper."""
from math import ceil
import matplotlib.pyplot as plt
import pandas as pd


def plot_history(history, *, columns=2, figsize_per_axis=(5, 3), title=None):
    """Plot all recorded train metrics and their matching validation columns."""
    table = pd.DataFrame(history)
    if columns < 1 or "epoch" not in table or table.empty:
        raise ValueError("History must have epochs and a positive column count.")
    names = [c.removeprefix("train_") for c in table.columns if c.startswith("train_")]
    if not names:
        raise ValueError("No training metrics to plot.")
    cols = min(columns, len(names))
    rows = ceil(len(names) / cols)
    fig, axes = plt.subplots(rows, cols, squeeze=False,
                             figsize=(cols * figsize_per_axis[0], rows * figsize_per_axis[1]))
    for ax, name in zip(axes.flat, names):
        for prefix, label in (("train_", "Training"), ("val_", "Validation")):
            if prefix + name in table:
                ax.plot(table.epoch, table[prefix + name], marker="o", label=label)
        ax.set(xlabel="Epoch", ylabel=name.replace("_", " ").title())
        ax.grid(alpha=.2)
        ax.legend()
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig



def save_history_plot(history, path, title=None, *, show=True, **plot_options):
    """Save the shared plot and release the figure even if rendering fails."""
    table = pd.DataFrame(history).replace([float("inf"), float("-inf")], float("nan"))
    figure = plot_history(table, title=title, **plot_options)
    try:
        figure.savefig(path, bbox_inches="tight")
        if show:
            plt.show()
    finally:
        plt.close(figure)

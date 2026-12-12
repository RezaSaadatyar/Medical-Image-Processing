"""Dynamic train/validation curves inspired by the historical Keras helper."""
from math import ceil
import matplotlib.pyplot as plt
import pandas as pd


def epoch_axis(epochs):
    """Use completed, one-based epoch numbers and retain the endpoint ticks."""
    values = pd.to_numeric(pd.Series(epochs), errors="raise")
    if values.empty or not values.mod(1).eq(0).all() or values.min() < 0:
        raise ValueError("History requires nonnegative integer epoch indices.")
    values = values.astype(int)
    if values.min() == 0:
        values += 1
    unique = sorted(values.unique())
    stride = max(1, ceil((len(unique) - 1) / 7))
    ticks = sorted(set(unique[::stride]) | {unique[-1]})
    return values, ticks


def plot_history(history, *, columns=2, figsize_per_axis=(5, 3), figsize=None, title=None,
                 metric_labels=None, shared_labels=False):
    """Plot all recorded train metrics and their matching validation columns."""
    table = pd.DataFrame(history)
    if columns < 1 or "epoch" not in table or table.empty:
        raise ValueError("History must have epochs and a positive column count.")
    epochs, ticks = epoch_axis(table["epoch"])
    names = [c.removeprefix("train_") for c in table.columns if c.startswith("train_")]
    if not names:
        raise ValueError("No training metrics to plot.")
    cols = min(columns, len(names))
    rows = ceil(len(names) / cols)
    metric_labels = {} if metric_labels is None else metric_labels
    if figsize is None:
        figsize = (cols * figsize_per_axis[0], rows * figsize_per_axis[1])
    fig, axes = plt.subplots(rows, cols, squeeze=False,
                             sharex=shared_labels, figsize=figsize)
    legend = {}
    for i, name in enumerate(names):
        ax = axes.flat[i]
        for prefix, label in (("train_", "Training"), ("val_", "Validation")):
            if prefix + name in table:
                line, = ax.plot(epochs, table[prefix + name], marker="o", label=label)
                legend.setdefault(label, line)
        ax.set_ylabel(metric_labels.get(name, name.replace("_", " ").title()))
        ax.grid(alpha=.2)
        ax.set_xticks(ticks)
        if shared_labels:
            ax.tick_params(labelbottom=i + cols >= len(names))
        else:
            ax.set_xlabel("Epoch")
            ax.legend()
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    if title:
        fig.suptitle(title)
    if shared_labels:
        fig.legend(list(legend.values()), list(legend), loc="upper center",
                   bbox_to_anchor=(.5, .95 if title else 1), ncol=len(legend),
                   frameon=False)
        fig.supxlabel("Epoch")
        fig.tight_layout(rect=(0, .025, 1, .88 if title else .93))
    else:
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

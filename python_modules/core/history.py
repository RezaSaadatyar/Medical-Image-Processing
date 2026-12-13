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
    ticks = unique if len(unique) <= 8 else [unique[round(i * (len(unique) - 1) / 7)]
                                             for i in range(8)]
    return values, ticks


def plot_history(history, *, columns=2, figsize_per_axis=(5, 3), figsize=None, title=None,
                 metric_labels=None, shared_labels=False, metrics="all",
                 show_best_epoch=False, best_epoch=None,
                 legend=True, legend_subplot=None, legend_location="best",
                 horizontal_pad=None):
    """Plot all recorded train metrics and their matching validation columns."""
    table = pd.DataFrame(history)
    if columns < 1 or "epoch" not in table or table.empty:
        raise ValueError("History must have epochs and a positive column count.")
    epochs, ticks = epoch_axis(table["epoch"])
    names = [c.removeprefix("train_") for c in table.columns if c.startswith("train_")]
    if metrics != "all":
        selected = [metrics] if isinstance(metrics, str) else list(metrics)
        if len(set(selected)) != len(selected) or any(name not in names for name in selected):
            raise ValueError("Selected metrics must be unique recorded training metrics.")
        names = selected
    if not names:
        raise ValueError("No training metrics to plot.")
    if best_epoch is None:
        best_epoch = getattr(history, "attrs", {}).get("selected_epoch")
    if show_best_epoch and best_epoch is not None and best_epoch not in set(epochs):
        raise ValueError("Selected epoch is not present in the supplied history.")
    cols = min(columns, len(names))
    rows = ceil(len(names) / cols)
    metric_labels = {} if metric_labels is None else metric_labels
    if figsize is None:
        figsize = (cols * figsize_per_axis[0], rows * figsize_per_axis[1])
    fig, axes = plt.subplots(rows, cols, squeeze=False,
                             sharex=shared_labels, figsize=figsize)
    handles = {}
    for i, name in enumerate(names):
        ax = axes.flat[i]
        for prefix, label in (("train_", "Training"), ("val_", "Validation")):
            if prefix + name in table:
                line, = ax.plot(epochs, table[prefix + name], marker="o", label=label)
                handles.setdefault(label, line)
        ax.set_ylabel(metric_labels.get(name, name.replace("_", " ").title()))
        if show_best_epoch and best_epoch is not None:
            marker = ax.axvline(best_epoch, color="0.4", linestyle="--", label="Selected epoch")
            handles.setdefault("Selected epoch", marker)
        ax.grid(alpha=.2)
        ax.set_xticks(ticks)
        if shared_labels:
            ax.tick_params(labelbottom=i + cols >= len(names))
        else:
            ax.set_xlabel("Epoch")
            if legend and legend_subplot is None:
                ax.legend(loc=legend_location)
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    title_artist = fig.suptitle(title) if title else None
    if legend and legend_subplot is not None:
        index = names.index(legend_subplot) if legend_subplot in names else 0
        axes.flat[index].legend(list(handles.values()), list(handles), loc=legend_location)
    elif legend and shared_labels:
        fig.legend(list(handles.values()), list(handles), loc="upper center",
                   bbox_to_anchor=(.5, .95 if title else 1), ncol=len(handles),
                   frameon=False)
    if shared_labels:
        fig.supxlabel("Epoch")
        if legend_subplot is not None or not legend:
            # tight_layout already reserves space for suptitle and supxlabel.
            # Place the title just above the actual first row of axes rather
            # than reserving an additional fraction of the figure height.
            fig.tight_layout(pad=.8, w_pad=horizontal_pad)
            if title_artist is not None:
                axes_top = max(ax.get_position().y1 for ax in axes.flat if ax.get_visible())
                gap = 5 / (72 * fig.get_figheight())  # Five typographic points.
                title_artist.set_y(axes_top + gap)
                title_artist.set_verticalalignment("bottom")
        else:
            top = .88 if title else .93
            fig.tight_layout(rect=(0, .025, 1, top), w_pad=horizontal_pad)
    else:
        fig.tight_layout(w_pad=horizontal_pad)
    return fig



def save_history_plot(history, path, title=None, *, show=True, **plot_options):
    """Save the shared plot and release the figure even if rendering fails."""
    table = pd.DataFrame(history).replace([float("inf"), float("-inf")], float("nan"))
    table.attrs.update(getattr(history, "attrs", {}))
    figure = plot_history(table, title=title, **plot_options)
    try:
        figure.savefig(path, bbox_inches="tight")
        if show:
            plt.show()
    finally:
        plt.close(figure)


def plot_evaluation_results(results, *, metrics="all", title=None,
                            figsize=(10, 4), metric_labels=None, path=None, show=True,
                            kind="panels", show_values=True, decimals=4):
    """Plot selected scalar evaluation metrics without recalculating predictions.

    results maps metric names to scalar values; nonnumeric metadata is ignored.
    Metrics have independent axes, so loss and bounded scores are not conflated.
    Missing or undefined values are labelled explicitly. Return the figure.
    """
    from numbers import Real
    import math

    values = {key: float(value) for key, value in results.items()
              if isinstance(value, Real) and not isinstance(value, bool)}
    names = list(values) if metrics == "all" else ([metrics] if isinstance(metrics, str) else list(metrics))
    if not names or len(set(names)) != len(names) or any(key not in values for key in names):
        raise ValueError("Select unique numeric evaluation metrics.")
    labels = metric_labels or {}
    if kind == "bar":
        fig, ax = plt.subplots(figsize=figsize)
        numbers = [values[key] for key in names]
        positions = list(range(len(names)))
        bars = ax.bar(positions, [v if math.isfinite(v) else 0 for v in numbers], width=.68)
        ax.set_xticks(positions, [labels.get(key, key.replace("_", " ").title())
                                 for key in names], rotation=30, ha="right")
        ax.axhline(0, color="0.35", linewidth=.8)
        if show_values:
            for bar, value in zip(bars, numbers):
                ax.annotate(f"{value:.{decimals}f}" if math.isfinite(value) else "Undefined",
                            (bar.get_x() + bar.get_width()/2, value if math.isfinite(value) else 0),
                            xytext=(0, 4 if value >= 0 or not math.isfinite(value) else -4),
                            textcoords="offset points", ha="center",
                            va="bottom" if value >= 0 or not math.isfinite(value) else "top")
        ax.margins(y=.2)
        ax.set_ylabel("Metric value")
        ax.grid(axis="y", alpha=.2)
        if title:
            ax.set_title(title)
        fig.tight_layout()
        if path is not None:
            fig.savefig(path, bbox_inches="tight")
        if show:
            plt.show()
        return fig
    if kind != "panels":
        raise ValueError("kind must be 'bar' or 'panels'.")
    columns = min(3, len(names))
    rows = ceil(len(names) / columns)
    fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=figsize)
    for ax, key in zip(axes.flat, names):
        value = values[key]
        ax.set_title(labels.get(key, key.replace("_", " ").title()))
        if math.isfinite(value):
            ax.bar([0], [value], width=.45)
            ax.set_ylim(min(0, value * 1.15), max(1e-6, value * 1.15))
            ax.text(.5, .93, f"{value:.4f}", transform=ax.transAxes, ha="center", va="top")
        else:
            ax.text(.5, .5, "Undefined", transform=ax.transAxes, ha="center")
        ax.set_xticks([])
        ax.grid(axis="y", alpha=.2)
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, bbox_inches="tight")
    if show:
        plt.show()
    return fig

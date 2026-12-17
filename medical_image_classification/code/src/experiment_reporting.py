"""Display and export aligned Classification validation results."""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.special import log_softmax

from config import N_CLASSES
from data_loader import class_names
from evaluation import LOGIT_COLS, class_metrics, metrics
from python_modules.core.history import save_history_plot
from python_modules.core.plot_style import save_figure
from python_modules.metrics.classification import classification_metrics
from python_modules.core.test_metric_reporting import read_metric_profile
from training_options import DEFAULT_METRICS
from config import CLASSICAL_ORDER


METRIC_LABELS = {
    "macro_precision": "Precision", "macro_recall": "Recall", "macro_f1": "F1",
    "macro_specificity": "Specificity", "macro_auroc": "AUROC",
    "macro_average_precision_present": "Average Precision", "mcc": "MCC",
}


def plot_training_history(history, *, columns=2, figsize=(10, 13), title=None, path, **plot_options):
    """Plot every recorded Train and Validation metric with a shared Epoch label."""
    return save_history_plot(history, path, title, columns=columns, figsize=figsize, **plot_options,
                             metric_labels=METRIC_LABELS, shared_labels=True)


def selected_classification_scores(predictions, metric_names, title):
    """Label the requested metrics for display without changing stored keys."""
    selected = classification_metrics(N_CLASSES, metric_names)
    labels = predictions.label.to_numpy()
    logits = predictions[LOGIT_COLS].to_numpy()
    return {"model": title, **{key: fn(labels, logits) for key, fn in selected.items()}}


def held_out_classification_scores(predictions, name, checkpoint_dir, train_labels):
    """Recompute development-selected metrics using the corresponding fitted model."""
    neural = name != "class_prior" and name not in CLASSICAL_ORDER
    legacy = ("loss", *DEFAULT_METRICS) if neural else DEFAULT_METRICS
    profile = (read_metric_profile(checkpoint_dir / f"{name}.metrics.json",
                                   identity=predictions.fit_id.iloc[0], legacy_metrics=legacy)
               if name != "class_prior" else {"metrics": legacy, "settings": {}})
    names = profile["metrics"]
    scores = selected_classification_scores(predictions, [key for key in names if key != "loss"], name)
    if "loss" in names and not profile["settings"].get("custom_loss"):
        y = predictions.label.to_numpy(dtype=int)
        losses = -log_softmax(predictions[LOGIT_COLS].to_numpy(), axis=1)[np.arange(len(y)), y]
        count = np.bincount(train_labels.astype(int), minlength=N_CLASSES)
        weights = 1 / count[y] if name == "cnn_weighted" else None
        scores["loss"] = float(np.average(losses, weights=weights))
    return scores, names


def export_validation_comparison(results, model_labels, *, output_dir, stage,
                                 show_bar_chart=True, show_plots=True,
                                 epoch_step=1, epoch_rotation=0):
    """Write the complete cohort of results expected by the evaluation notebook."""
    if not isinstance(epoch_step, int) or epoch_step < 1:
        raise ValueError("epoch_step must be a positive integer.")
    names = list(model_labels)
    missing = [model_labels[name] for name in names if name not in results]
    if missing:
        print("Awaiting:", ", ".join(missing))
        return False

    histories, predictions, metric_lists = zip(*(results[name] for name in names))
    history = pd.concat(histories, ignore_index=True)
    scores = pd.DataFrame([
        {"model": name, **metrics(table.label, table[LOGIT_COLS])}
        for name, table in zip(names, predictions)
    ])
    classes = pd.concat([
        class_metrics(table.label, table[LOGIT_COLS], class_names()).assign(model=name)
        for name, table in zip(names, predictions)
    ], ignore_index=True)
    selected = pd.DataFrame([
        selected_classification_scores(table, keys, name)
        for name, table, keys in zip(names, predictions, metric_lists)
    ])
    prefix = f"{stage:02d}"
    history.to_csv(output_dir / f"{prefix}_training_history.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        output_dir / f"{prefix}_validation_predictions.csv", index=False)
    scores.to_csv(output_dir / f"{prefix}_validation_metrics.csv", index=False)
    classes.to_csv(output_dir / f"{prefix}_validation_per_class.csv", index=False)
    selected.to_csv(output_dir / f"{prefix}_selected_validation_metrics.csv", index=False)

    for column, label, filename in (
        ("macro_f1", "Validation F1", "validation_curves"),
        ("train_loss", "Training objective", "training_loss"),
    ):
        if column in history:
            fig, ax = plt.subplots()
            for name, group in history.groupby("model"):
                ax.plot(group.epoch, group[column], marker="o", label=model_labels[name])
            epochs = sorted(history.epoch.unique())
            ticks = [e for e in epochs if e % epoch_step == 0]
            ax.set(xlabel="Epoch", ylabel=label, xticks=sorted({epochs[0], *ticks, epochs[-1]}))
            ax.tick_params(axis="x", labelrotation=epoch_rotation)
            ax.legend()
            fig.tight_layout()
            save_figure(fig, output_dir / f"{prefix}_{filename}.png")
            if show_plots:
                plt.show()
            plt.close(fig)

    if show_bar_chart:
        fig, ax = plt.subplots(figsize=(9, 4))
        plot_scores = scores.set_index("model")[["macro_f1", "balanced_accuracy"]]
        plot_scores.rename(
            index=model_labels, columns={"macro_f1": "F1", "balanced_accuracy": "Balanced Accuracy"}
        ).plot.barh(ax=ax)
        ax.invert_yaxis()
        ax.set(xlabel="Validation score", ylabel="Model", xlim=(0, 1))
        fig.tight_layout()
        save_figure(fig, output_dir / f"{prefix}_validation_comparison.png")
        if show_plots:
            plt.show()
        plt.close(fig)
    return True

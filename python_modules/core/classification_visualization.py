"""Reusable visual display for aligned multiclass image predictions."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import softmax


def plot_classification_predictions(images, labels, logits, class_names, *,
                                    num_samples=8, seed=17, title=None, columns=4,
                                    figsize_per_image=(3.2, 3.2), figsize=None, balance_examples=True,
                                    threshold=None, scores_are_probabilities=False):
    """Show actual source images, true/predicted classes and confidence.

    Inputs are aligned raw images (not normalized model tensors). Sample correct
    and incorrect cases where both exist. Set balance_examples=False to keep
    the supplied order for side-by-side comparisons across checkpoints.
    Pass existing probabilities with scores_are_probabilities=True.
    """
    images, labels, logits = map(np.asarray, (images, labels, logits))
    if not len(labels) or len(images) != len(labels) or logits.shape != (len(labels), len(class_names)) or num_samples < 1:
        raise ValueError("Invalid aligned prediction samples.")
    if scores_are_probabilities:
        prob = logits
        if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)) or not np.allclose(prob.sum(1), 1):
            raise ValueError("Expected a finite probability distribution per image.")
    else:
        prob = softmax(logits, axis=1)
    pred = prob.argmax(1)
    if threshold is not None:
        if len(class_names) != 2 or not 0 <= threshold <= 1:
            raise ValueError("A probability threshold requires two classes and a value in [0, 1].")
        pred = (prob[:, 1] >= threshold).astype(int)
    if columns < 1 or min(figsize_per_image if figsize is None else figsize) <= 0:
        raise ValueError("Use positive plot dimensions and column count.")
    n = min(num_samples, len(labels))
    chosen = np.arange(n)
    if balance_examples:
        rng = np.random.default_rng(seed)
        correct = np.flatnonzero(pred == labels)
        wrong = np.flatnonzero(pred != labels)
        first = rng.permutation(correct)[:(n + 1) // 2]
        second = rng.permutation(wrong)[:n - len(first)]
        chosen = np.r_[first, second]
        if len(chosen) < n:
            remaining = np.setdiff1d(np.arange(len(labels)), chosen)
            chosen = np.r_[chosen, rng.permutation(remaining)[:n - len(chosen)]]
    cols = min(columns, n)
    rows = (n + cols - 1) // cols
    width, height = figsize_per_image
    if figsize is None:
        figsize = (width * cols, height * rows)
    fig, axes = plt.subplots(rows, cols, squeeze=False,
                             figsize=figsize)
    for ax, i in zip(axes.flat, chosen):
        ax.imshow(images[i].squeeze(), cmap="gray" if images[i].squeeze().ndim == 2 else None)
        ax.set_title(f"True: {class_names[int(labels[i])]}\nPred: {class_names[int(pred[i])]}\nConfidence: {prob[i, pred[i]]:.1%}",
                     color="tab:green" if pred[i] == labels[i] else "tab:red", fontsize=9)
        ax.axis("off")
    for ax in list(axes.flat)[n:]: ax.axis("off")
    if title: fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_classification_curves(labels, logits, class_names, *, title=None):
    """Display one-vs-rest ROC and precision-recall; omit undefined classes."""
    from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score
    labels, logits = np.asarray(labels), np.asarray(logits)
    if logits.shape != (len(labels), len(class_names)):
        raise ValueError("Class schema differs from logits.")
    probability = softmax(logits, axis=1)
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(12, 5))
    for k, name in enumerate(class_names):
        target = labels == k
        if not target.any() or target.all():
            continue
        fpr, tpr, _ = roc_curve(target, probability[:,k])
        precision, recall, _ = precision_recall_curve(target, probability[:,k])
        roc.plot(fpr,tpr,label=f"{name} ({auc(fpr,tpr):.2f})")
        pr.plot(recall,precision,label=f"{name} ({average_precision_score(target,probability[:,k]):.2f})")
    roc.plot([0,1],[0,1],"--",color="gray",label="Chance")
    roc.set(xlabel="False positive rate",ylabel="True positive rate",title="ROC (one-vs-rest)")
    pr.set(xlabel="Recall",ylabel="Precision",title="Precision–recall (one-vs-rest)")
    roc.legend(fontsize=7)
    if pr.lines: pr.legend(fontsize=7)
    if title: fig.suptitle(title)
    fig.tight_layout()
    return fig

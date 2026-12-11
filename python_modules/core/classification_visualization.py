"""Reusable visual display for aligned multiclass image predictions."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import softmax


def plot_classification_predictions(images, labels, logits, class_names, *,
                                    num_samples=8, seed=17, title=None):
    """Show actual source images, true/predicted classes and confidence.

    Inputs are aligned raw images (not normalized model tensors). Sample correct
    and incorrect cases where both exist; no test set is accessed here.
    """
    images, labels, logits = map(np.asarray, (images, labels, logits))
    if not len(labels) or len(images) != len(labels) or logits.shape != (len(labels), len(class_names)) or num_samples < 1:
        raise ValueError("Invalid aligned prediction samples.")
    prob = softmax(logits, axis=1)
    pred = prob.argmax(1)
    rng = np.random.default_rng(seed)
    correct, wrong = np.flatnonzero(pred == labels), np.flatnonzero(pred != labels)
    n = min(num_samples, len(labels))
    a = rng.permutation(correct)[:(n+1)//2]
    b = rng.permutation(wrong)[:n-len(a)]
    chosen = np.r_[a,b]
    if len(chosen) < n:
        chosen = np.r_[chosen, rng.permutation(np.setdiff1d(np.arange(len(labels)),chosen))[:n-len(chosen)]]
    cols = min(4, n)
    fig, axes = plt.subplots((n+cols-1)//cols, cols, squeeze=False, figsize=(3.2*cols, 3.2*((n+cols-1)//cols)))
    for ax, i in zip(axes.flat, chosen):
        ax.imshow(images[i].squeeze(), cmap="gray" if images[i].squeeze().ndim == 2 else None)
        ax.set_title(f"True: {class_names[int(labels[i])]}\nPred: {class_names[int(pred[i])]}\nConfidence: {prob[i, pred[i]]:.1%}",
                     color="tab:green" if pred[i] == labels[i] else "tab:red", fontsize=9)
        ax.axis("off")
    for ax in list(axes.flat)[n:]: ax.axis("off")
    if title: fig.suptitle(title)
    fig.tight_layout()
    return fig

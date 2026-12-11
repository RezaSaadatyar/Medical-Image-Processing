"""Independent multiclass metric functions operating on epoch logits."""
import numpy as np
from scipy.special import softmax
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, confusion_matrix,
                             roc_auc_score, average_precision_score, matthews_corrcoef)


def classification_metrics(num_classes: int, names=None):
    """Return selected scalar metric callables; macro averages include configured classes."""
    if num_classes < 2:
        raise ValueError("At least two classes required.")
    labels = np.arange(num_classes)
    def predicted(z): return np.asarray(z).argmax(axis=1)
    def specificity(y, z):
        cm = confusion_matrix(y, predicted(z), labels=labels)
        negatives = cm.sum() - cm.sum(1)
        tn = negatives - cm.sum(0) + np.diag(cm)
        return np.mean(tn[negatives > 0] / negatives[negatives > 0]) if (negatives > 0).any() else np.nan
    def auc(y, z):
        if len(np.unique(y)) != num_classes: return np.nan
        p = softmax(z, axis=1)
        return (roc_auc_score(y, p[:, 1]) if num_classes == 2 else
                roc_auc_score(y, p, labels=labels, multi_class="ovr", average="macro"))
    def ap(y, z):
        p = softmax(z, axis=1)
        return np.mean([average_precision_score(np.asarray(y) == k, p[:, k]) for k in np.unique(y)])
    registry = {
        "accuracy": lambda y,z: accuracy_score(y, predicted(z)),
        "balanced_accuracy": lambda y,z: balanced_accuracy_score(y, predicted(z)),
        "macro_precision": lambda y,z: precision_score(y, predicted(z), labels=labels, average="macro", zero_division=0),
        "macro_recall": lambda y,z: recall_score(y, predicted(z), labels=labels, average="macro", zero_division=0),
        "macro_f1": lambda y,z: f1_score(y, predicted(z), labels=labels, average="macro", zero_division=0),
        "macro_specificity": specificity,
        "macro_auroc": auc,
        "macro_average_precision_present": ap,
        "mcc": lambda y,z: matthews_corrcoef(y, predicted(z)),
    }
    return {name: registry[name] for name in (registry if names is None else names)}

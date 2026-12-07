# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Patch-level prediction metrics, calibration and per-class reporting."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix,
    precision_recall_fscore_support, roc_auc_score, average_precision_score,
)
from config import N_CLASSES

LOGIT_COLS = [f"logit_{i}" for i in range(N_CLASSES)]
LABELS = np.arange(N_CLASSES)

# ==================== 01. Prediction Tables and Alignment ====================
def prediction_table(name, split, ids, labels, logits, fit_id=None):
    ids, labels, logits = map(np.asarray, (ids, labels, logits))
    if logits.shape != (len(ids), N_CLASSES) or not np.isfinite(logits).all():
        raise ValueError("Invalid prediction dimensions or non-finite logits.")
    if len(labels) != len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError("Prediction identifiers or labels are invalid.")
    table = pd.DataFrame(logits, columns=LOGIT_COLS)
    table.insert(0, "label", labels)
    table.insert(0, "sample_id", ids)
    table.insert(0, "split", split)
    table.insert(0, "model", name)
    if fit_id is not None:
        table.insert(1, "fit_id", fit_id)
    return table.sort_values("sample_id").reset_index(drop=True)

def reconcile(table, labels, split):
    table = table.sort_values("sample_id").reset_index(drop=True)
    if (not table.split.eq(split).all()
            or not np.array_equal(table.sample_id, np.arange(len(labels)))
            or not np.array_equal(table.label, labels)):
        raise ValueError(f"Predictions do not match the complete {split} cohort.")
    if not np.isfinite(table[LOGIT_COLS].to_numpy()).all():
        raise ValueError("Non-finite predictions.")
    return table

# ================ 02. Probability and Classification Metrics =================
def require_matching_fit(table, fit_id, name):
    """Check that saved predictions belong to the fitted model being restored."""
    if (not isinstance(fit_id, str) or not fit_id
            or table.empty or "fit_id" not in table
            or not table["fit_id"].notna().all()
            or not table["fit_id"].eq(fit_id).all()):
        raise ValueError(f"{name}: checkpoint and predictions differ; "
                         "rerun the producing notebook.")


def metrics(labels, logits, temperature=1.0):
    y = np.asarray(labels, dtype=int)
    z = np.asarray(logits, dtype=float)
    if (y.ndim != 1 or not len(y) or z.shape != (len(y), N_CLASSES)
            or not np.isin(y, LABELS).all() or not np.isfinite(z).all()
            or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("Invalid labels, logits or temperature.")
    prob = softmax(z / temperature, axis=1)
    pred = prob.argmax(1)
    onehot = np.eye(N_CLASSES)[y]
    conf = prob.max(1)
    correct = pred == y
    ece = 0.0
    for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        mask = (conf >= lo) & ((conf < hi) if hi < 1 else (conf <= hi))
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    present = np.unique(y)
    auc = (roc_auc_score(y, prob, labels=LABELS, multi_class="ovr",
                         average="macro") if len(present) == N_CLASSES else np.nan)
    ap = [average_precision_score(onehot[:, i], prob[:, i])
          for i in present]
    return {"n_patches": len(y), "accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, labels=LABELS, average="macro",
                                 zero_division=0),
            "macro_auroc": auc, "macro_average_precision_present": np.mean(ap),
            "nll": float(np.mean(logsumexp(z / temperature, axis=1)
                                 - z[np.arange(len(y)), y] / temperature)),
            "brier_multiclass": float(np.square(prob - onehot).sum(1).mean()),
            "ece_10_bins": float(ece)}

def fit_temperature(labels, logits):
    y = np.asarray(labels, dtype=int)
    z = np.asarray(logits, dtype=float)
    def objective(log_t):
        scaled = z / np.exp(log_t)
        return np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(y)), y])
    result = minimize_scalar(objective, bounds=(-3, 3), method="bounded")
    if not result.success:
        raise RuntimeError("Validation temperature fitting failed.")
    return float(np.exp(result.x))

def class_metrics(labels, logits, names):
    pred = np.asarray(logits).argmax(1)
    p, r, f, n = precision_recall_fscore_support(
        labels, pred, labels=LABELS, zero_division=0)
    predicted = np.bincount(pred, minlength=N_CLASSES)
    p[predicted == 0] = np.nan
    r[n == 0] = np.nan
    f[(predicted + n) == 0] = np.nan
    cm = confusion_matrix(labels, pred, labels=LABELS)
    tn = cm.sum() - cm.sum(0) - cm.sum(1) + np.diag(cm)
    negatives = cm.sum() - cm.sum(1)
    specificity = np.divide(tn, negatives, out=np.full(N_CLASSES, np.nan),
                            where=negatives > 0)
    prob = softmax(np.asarray(logits, dtype=float), axis=1)
    y = np.asarray(labels, dtype=int)
    auc = [roc_auc_score(y == k, prob[:, k]) if 0 < n[k] < len(y)
           else np.nan for k in LABELS]
    ap = [average_precision_score(y == k, prob[:, k]) if n[k] > 0
          else np.nan for k in LABELS]
    return pd.DataFrame({"label": LABELS, "class": names, "precision": p,
                         "specificity": specificity,
                         "recall": r, "f1": f, "support": n,
                         "predicted_support": predicted, "auroc_ovr": auc,
                         "average_precision_ovr": ap})

def confusion(labels, logits):
    return confusion_matrix(labels, np.asarray(logits).argmax(1), labels=LABELS)


# ================= 03. Selective Prediction and Reliability ==================
def risk_coverage(labels, logits, temperature=1.0):
    """Descriptive empirical risk when retaining the most confident patches."""
    y = np.asarray(labels, dtype=int)
    p = softmax(np.asarray(logits, dtype=float) / temperature, axis=1)
    confidence = p.max(1)
    incorrect = p.argmax(1) != y
    order = np.argsort(-confidence, kind="stable")
    # Group identical confidence values: never split a tied threshold group.
    ends = np.flatnonzero(np.r_[confidence[order][1:] != confidence[order][:-1], True])
    retained = ends + 1
    return pd.DataFrame({"confidence_threshold": confidence[order][ends],
                         "coverage": retained / len(y),
                         "risk": np.cumsum(incorrect[order])[ends] / retained})

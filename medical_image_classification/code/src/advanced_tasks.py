# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent MedMNIST proxy tasks, not pooled with the PathMNIST benchmark."""

import numpy as np
import pandas as pd
import medmnist
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
    mean_absolute_error, roc_auc_score, average_precision_score, confusion_matrix)
from config import SEED
from data_loader import grouped_partition_rows, assemble_partition


# ============== 01. Task-Specific Data and Binary Probabilities ==============
def raw_source(flag, split, root):
    info = medmnist.INFO[flag]
    root.mkdir(parents=True, exist_ok=True)
    return getattr(medmnist, info["python_class"])(
        split=split, root=str(root), size=28, download=True)


def source_arrays(data, indices=None):
    images = data.images if indices is None else data.images[indices]
    labels = data.labels if indices is None else data.labels[indices]
    x = images.reshape(len(images), -1).astype(np.float32) / 255
    y = np.asarray(labels, dtype=int)
    if len(x) != len(y) or not len(y):
        raise ValueError("Invalid proxy task alignment.")
    return x, y


def development(flag, root):
    sources = {s: raw_source(flag, s, root) for s in ("train", "val", "test")}
    rows = grouped_partition_rows({s: data.images for s, data in sources.items()})
    train = assemble_partition(sources, rows[rows.split.eq("train")], "train")
    val = assemble_partition(sources, rows[rows.split.eq("val")], "val")
    counts = {f"{s}_source_patches": len(data.images) for s, data in sources.items()}
    counts.update({f"{s}_assigned_patches": int(rows.split.eq(s).sum())
                   for s in sources})
    counts["reassigned_patches"] = int(rows.split.ne(rows.source_split).sum())
    xt, yt = source_arrays(train)
    xv, yv = source_arrays(val)
    test_rows = rows[rows.split.eq("test")].sort_values("sample_id")
    return xt, yt, xv, yv, sources, test_rows, counts


def fit_binary(x, y):
    classes = np.unique(y)
    if not np.isin(classes, [0, 1]).all():
        raise ValueError("Binary target must be zero or one.")
    if len(classes) == 1:
        return float(classes[0])
    model = make_pipeline(StandardScaler(), SGDClassifier(
        loss="log_loss", max_iter=100, random_state=SEED))
    return model.fit(x, y)


def positive(model, x):
    return np.full(len(x), model) if isinstance(model, float) else model.predict_proba(x)[:, 1]


def select_threshold(y, p):
    if len(np.unique(y)) < 2:
        return 0.5
    grid = np.linspace(0.05, 0.95, 19)
    return float(max(grid, key=lambda t: (f1_score(y, p >= t, zero_division=0),
                                         -abs(t - 0.5))))


# =================== 02. Binary and Multilabel Evaluation ====================
def binary_or_multilabel(flag, root):
    xt, yt, xv, yv, sources, test_rows, counts = development(flag, root)
    if yt.ndim != 2 or yv.shape[1] != yt.shape[1]:
        raise ValueError("Expected explicit binary target columns.")
    models = [fit_binary(xt, yt[:, j]) for j in range(yt.shape[1])]
    thresholds = [select_threshold(yv[:, j], positive(model, xv))
                  for j, model in enumerate(models)]
    # Test targets and predictor inputs are used after threshold selection.
    xe, ye = source_arrays(assemble_partition(sources, test_rows, "test"))
    if ye.shape[1] != yt.shape[1]:
        raise ValueError("Test label schema differs.")
    rows, pred = [], []
    names = medmnist.INFO[flag]["label"]
    for j, (model, threshold) in enumerate(zip(models, thresholds)):
        p = positive(model, xe)
        y = ye[:, j]
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Invalid binary Test targets.")
        h = (p >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, h, labels=[0, 1]).ravel()
        both = len(np.unique(y)) == 2
        name = names.get(str(j), str(j)) if yt.shape[1] > 1 else names.get("1", "positive")
        rows.append(dict(task=flag, label=j, label_name=name, threshold=threshold,
            **counts,
            train_positive=int(yt[:, j].sum()), test_positive=int(y.sum()),
            test_negative=int(len(y)-y.sum()), f1=f1_score(y, h, zero_division=0),
            sensitivity=tp/(tp+fn) if tp+fn else np.nan,
            specificity=tn/(tn+fp) if tn+fp else np.nan,
            auroc=roc_auc_score(y, p) if both else np.nan,
            average_precision=average_precision_score(y, p) if y.sum() else np.nan))
        pred.append(pd.DataFrame(dict(task=flag, sample_id=np.arange(len(y)),
            label=j, target=y, probability=p, prediction=h)))
    predictions = pd.concat(pred, ignore_index=True).merge(
        test_rows[["sample_id", "source_split", "source_sample_id"]],
        on="sample_id", how="left", validate="many_to_one")
    return pd.DataFrame(rows), predictions


# ================= 03. Ordinal Cumulative Probability Models =================
def ordinal_retina(root):
    xt, yt, xv, yv, sources, test_rows, counts = development("retinamnist", root)
    yt, yv = yt.ravel(), yv.ravel()
    if not (np.isin(yt, np.arange(5)).all() and np.isin(yv, np.arange(5)).all()):
        raise ValueError("Expected grades 0 to 4.")
    models = [fit_binary(xt, (yt > k).astype(int)) for k in range(4)]

    def probabilities(x):
        cumulative = np.minimum.accumulate(
            np.column_stack([positive(model, x) for model in models]), axis=1)
        return np.column_stack([1-cumulative[:, 0],
            cumulative[:, :-1]-cumulative[:, 1:], cumulative[:, -1]])

    def decision(p, rule):
        return p.argmax(1) if rule == "argmax" else (p.cumsum(1) < 0.5).sum(1)

    pv = probabilities(xv)
    rule = min(("argmax", "median"),
               key=lambda r: mean_absolute_error(yv, decision(pv, r)))
    nominal = make_pipeline(StandardScaler(), SGDClassifier(
        loss="log_loss", max_iter=100, random_state=SEED))
    nominal.fit(xt, yt)
    xe, ye = source_arrays(assemble_partition(sources, test_rows, "test"))
    y = ye.ravel()
    p_nominal = np.zeros((len(xe), 5))
    p_nominal[:, nominal.classes_.astype(int)] = nominal.predict_proba(xe)

    def sharpness(x):
        images = x.reshape(len(x), 28, 28, -1).mean(axis=-1)
        lap = (-4 * images[:, 1:-1, 1:-1] + images[:, :-2, 1:-1]
               + images[:, 2:, 1:-1] + images[:, 1:-1, :-2]
               + images[:, 1:-1, 2:])
        return lap.var(axis=(1, 2))

    threshold = float(np.quantile(sharpness(xt), 0.10))
    retained = sharpness(xe) > threshold
    scores, predictions = [], []
    for method, p, rule_name in (("nominal", p_nominal, "argmax"),
                                 ("ordinal", probabilities(xe), rule)):
        h = decision(p, rule_name)
        if not np.isin(y, np.arange(5)).all() or not np.allclose(p.sum(1), 1):
            raise ValueError("Grade target/probability schema invalid.")
        scores.append(dict(task="retinamnist", method=method, decision=rule_name,
            n=len(y), **counts, mae=mean_absolute_error(y, h),
            accuracy=accuracy_score(y, h),
            macro_f1=f1_score(y, h, labels=np.arange(5), average="macro", zero_division=0),
            quadratic_kappa=cohen_kappa_score(y, h, labels=np.arange(5), weights="quadratic"),
            within_one=np.mean(np.abs(y-h)<=1),
            sharpness_threshold=threshold, retained_fraction=retained.mean(),
            retained_mae=mean_absolute_error(y[retained], h[retained]) if retained.any() else np.nan,
            low_sharpness_mae=mean_absolute_error(y[~retained], h[~retained]) if (~retained).any() else np.nan))
        pred = pd.DataFrame(p, columns=[f"probability_{k}" for k in range(5)])
        pred.insert(0, "prediction", h)
        pred.insert(0, "target", y)
        pred.insert(0, "sample_id", np.arange(len(y)))
        pred.insert(0, "method", method)
        pred["above_training_sharpness_threshold"] = retained
        pred = pred.merge(test_rows[["sample_id", "source_split", "source_sample_id"]],
                          on="sample_id", how="left", validate="one_to_one")
        predictions.append(pred)
    score, pred = pd.DataFrame(scores), pd.concat(predictions, ignore_index=True)
    return score, pred

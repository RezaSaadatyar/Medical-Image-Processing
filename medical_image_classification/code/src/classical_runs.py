"""Fit or restore one classical PathMNIST candidate and score Validation."""

from importlib.metadata import version
from time import perf_counter

import joblib
import numpy as np

from classical_models import classical_logits, fit_classical, restore_classical
from config import CLASSICAL_SETTINGS, N_CLASSES, SEED, SPLIT_POLICY
from evaluation import prediction_table, reconcile
from extended_models import fit_extended, fitted_device, restore_extended
from python_modules.core.classical_resume import fit_or_restore_estimator
from python_modules.core.test_metric_reporting import write_metric_profile
from python_modules.metrics.classification import classification_metrics


def fit_classical_candidate(name, training_data, validation_data, *,
                            checkpoint_dir, metrics, resume=False,
                            estimator_options=None, benchmark=True):
    """Return aligned predictions, runtime and selected Validation metrics.

    estimator_options maps native estimator parameter names to values.
    Non-default options belong to a separate exploratory checkpoint directory.
    Batch estimators support completed-fit reuse, not epoch continuation.
    """
    estimator_options = dict(estimator_options or {})
    if benchmark and estimator_options:
        raise ValueError("Use exploratory mode for non-default estimator options.")
    train_features, train_labels = training_data
    val_features, val_labels = validation_data
    print(f"Fitting or restoring {name} ...", flush=True)
    started = perf_counter()
    checkpoint = checkpoint_dir / f"{name}.joblib"
    signature = joblib.hash((name, train_features, train_labels, CLASSICAL_SETTINGS,
                             SPLIT_POLICY, SEED, version("scikit-learn"),
                             version("xgboost"), "classical-v1"))
    if estimator_options:
        signature = joblib.hash((signature, estimator_options))
    if name == "hog_colour_logistic":
        fit = lambda: fit_classical(train_features, train_labels, checkpoint, estimator_options=estimator_options)
        restore = restore_classical
    else:
        fit = lambda: fit_extended(name, train_features, train_labels, checkpoint, estimator_options=estimator_options)
        restore = lambda path: restore_extended(name, path)
    model = fit_or_restore_estimator(checkpoint=checkpoint, signature=signature,
                                     fit=fit, restore=restore, resume=resume)
    fit_seconds = perf_counter() - started
    backend = fitted_device(model)
    started = perf_counter()
    logits = classical_logits(model, val_features)
    predict_seconds = perf_counter() - started
    predictions = reconcile(prediction_table(
        name, "val", np.arange(len(val_labels)), val_labels, logits, fit_id=model.fit_id),
        val_labels, "val")
    runtime = {
        "model": name, "device": backend, "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "fit_and_predict_seconds": fit_seconds + predict_seconds,
    }
    selected = classification_metrics(N_CLASSES, metrics)
    scores = {key: fn(val_labels, logits) for key, fn in selected.items()}
    write_metric_profile(checkpoint_dir / f"{name}.metrics.json", selected, identity=model.fit_id)
    return predictions, runtime, {**runtime, **scores}

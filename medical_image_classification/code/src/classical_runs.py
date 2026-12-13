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


# =================== 02. Current Candidate Results and Comparison ===================
def run_classical_candidate(name, training_data, validation_data, *, output_dir,
                            checkpoint_dir, manifest_path, metrics, estimator_options,
                            resume=False):
    """Fit a classical candidate independently and persist its current Validation results.

    Parameters use native estimator names; unchanged defaults retain the canonical
    recipe. A changed setting is automatically isolated in exploratory_nb01.
    Resume reuses a completed estimator, never an incomplete optimisation loop.
    Returns the aligned prediction table, selected scalar scores and output directory.
    """
    from pathlib import Path
    from hashlib import sha256
    import pandas as pd
    from extended_models import build_classical

    output_dir, checkpoint_dir = Path(output_dir), Path(checkpoint_dir)
    defaults = build_classical("extended_logistic" if name == "hog_colour_logistic" else name).get_params()
    overrides = {k: v for k, v in estimator_options.items()
                 if k not in defaults or defaults[k] != v}
    location = "exploratory_nb01" if overrides else "."
    run_output, run_checkpoints = output_dir / location, checkpoint_dir / location
    run_output.mkdir(parents=True, exist_ok=True)
    run_checkpoints.mkdir(parents=True, exist_ok=True)
    prediction_path = run_output / f"01_{name}_validation_predictions.csv"
    prediction_path.unlink(missing_ok=True)
    (checkpoint_dir / f"{name}.current").write_text(location, encoding="utf-8")
    if overrides:
        print("Non-default settings: saving to exploratory_nb01.")
    table, runtime, scores = fit_classical_candidate(
        name, training_data, validation_data, checkpoint_dir=run_checkpoints,
        metrics=metrics, resume=resume, estimator_options=overrides, benchmark=not overrides,
    )
    runtime.update(fit_id=table.fit_id.iloc[0],
                   dataset=sha256(Path(manifest_path).read_bytes()).hexdigest())
    pd.DataFrame([runtime]).to_csv(run_output / f"01_{name}_runtime.csv", index=False)
    table.to_csv(prediction_path, index=False)
    return table, scores, run_output


def compare_classical_runs(output_dir, checkpoint_dir, manifest_path, val_labels, *, show=True):
    """Read current fitted candidates and the Training-derived class prior.

    A complete default-compatible set updates the existing NB05 input files;
    an exploratory comparison cannot replace those files. Check fit identities
    and cohort alignment before combining any candidate.
    """
    from pathlib import Path
    from hashlib import sha256
    import pandas as pd
    import matplotlib.pyplot as plt
    from config import CLASSICAL_ORDER
    from data_loader import class_names
    from evaluation import LOGIT_COLS, metrics, class_metrics, require_matching_fit
    from python_modules.core.plot_style import save_figure

    output_dir, checkpoint_dir = Path(output_dir), Path(checkpoint_dir)
    prior_path = output_dir / "01_class_prior.csv"
    if not prior_path.is_file():
        print("Awaiting current class-prior results.")
        return False
    prior = pd.read_csv(prior_path).sort_values("label")
    if not np.array_equal(prior.label, np.arange(N_CLASSES)):
        raise ValueError("Class prior label order differs.")
    manifest = pd.read_csv(manifest_path)
    training_labels = manifest.loc[manifest.split.eq("train"), "label"].to_numpy(dtype=int)
    expected = np.bincount(training_labels, minlength=N_CLASSES).astype(float) + 1
    expected /= expected.sum()
    if not np.allclose(prior.probability, expected):
        raise ValueError("Class prior differs from the current Training cohort.")
    tables = [prediction_table("class_prior", "val", np.arange(len(val_labels)),
                               val_labels, np.tile(np.log(prior.probability), (len(val_labels), 1)))]
    runtimes, canonical = [], True
    cohort = sha256(Path(manifest_path).read_bytes()).hexdigest()
    for name in CLASSICAL_ORDER[1:]:
        current = checkpoint_dir / f"{name}.current"
        if not current.is_file():
            print(f"Awaiting current {name} results.")
            return False
        location = current.read_text(encoding="utf-8").strip()
        if location not in (".", "exploratory_nb01"):
            raise ValueError("Invalid candidate output location.")
        canonical = canonical and location == "."
        prediction_path = output_dir / location / f"01_{name}_validation_predictions.csv"
        runtime_path = output_dir / location / f"01_{name}_runtime.csv"
        checkpoint = checkpoint_dir / location / f"{name}.joblib"
        if not all(path.is_file() for path in (prediction_path, runtime_path, checkpoint)):
            print(f"Awaiting current {name} results.")
            return False
        model = restore_classical(checkpoint) if name == "hog_colour_logistic" else restore_extended(name, checkpoint)
        table = reconcile(pd.read_csv(prediction_path), val_labels, "val")
        require_matching_fit(table, model.fit_id, name)
        runtime = pd.read_csv(runtime_path)
        require_matching_fit(runtime, model.fit_id, name)
        if not runtime.dataset.eq(cohort).all():
            raise ValueError(f"{name}: development cohort differs.")
        tables.append(table)
        runtimes.append(runtime.drop(columns=["fit_id", "dataset"]))
        del model
    destination = output_dir if canonical else output_dir / "exploratory_nb01"
    destination.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame([{"model": table.model.iloc[0], **metrics(table.label, table[LOGIT_COLS])}
                           for table in tables])
    pd.concat(tables, ignore_index=True).to_csv(destination / "01_validation_predictions.csv", index=False)
    scores.to_csv(destination / "01_validation_metrics.csv", index=False)
    pd.concat(runtimes, ignore_index=True).to_csv(destination / "01_classical_runtime.csv", index=False)
    pd.concat([class_metrics(table.label, table[LOGIT_COLS], class_names()).assign(model=table.model.iloc[0])
               for table in tables], ignore_index=True).to_csv(destination / "01_validation_per_class.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    scores.set_index("model")[["macro_f1", "balanced_accuracy"]].rename(
        columns={"macro_f1": "Macro F1", "balanced_accuracy": "Balanced accuracy"}).plot.barh(ax=ax)
    ax.invert_yaxis()
    ax.set(xlabel="Validation score", ylabel="Model", xlim=(0, 1))
    ax.legend(loc="best")
    fig.tight_layout()
    save_figure(fig, destination / "01_validation_comparison.png")
    if show:
        from IPython.display import display
        display(scores)
        plt.show()
    plt.close(fig)
    if not canonical:
        print("Exploratory comparison: canonical combined files are unchanged.")
    return canonical

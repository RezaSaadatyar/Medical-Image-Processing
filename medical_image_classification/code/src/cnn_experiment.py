# ==================== Presented by: Reza Saadatyar (2026) ====================
"""PathMNIST CNN experiment persistence, separate from the shared Trainer."""

from pathlib import Path
from hashlib import sha256

import numpy as np
import pandas as pd
import torch
from torch import nn

from config import N_CLASSES, SEED, SETTINGS, WEIGHT_DECAY, recipe
from evaluation import prediction_table, reconcile, require_matching_fit
from experiment_reporting import export_validation_comparison
from python_modules.models.cnn import CNN
from python_modules.core.callbacks import ModelCheckpoint, CSVLogger, PredictionVisualizer
from python_modules.core.checkpoint import atomic_torch_save, experiment_signature
from python_modules.core.test_metric_reporting import write_metric_profile, read_metric_profile
from python_modules.metrics.classification import classification_metrics


# ======================== 01. Prepare and Identify a Run ======================
MODEL_LABELS = {"small_cnn": "CNN", "small_cnn_weighted": "Weighted CNN"}
MODEL_IDS = {label: name for name, label in MODEL_LABELS.items()}


def class_weights(labels):
    """Return inverse-frequency weights calculated from Training labels only.

    For K classes, N examples and n_k examples in class k, w_k=N/(K*n_k).
    The returned float32 tensor has shape (K,), in the configured class order.
    """
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=N_CLASSES)
    if len(counts) != N_CLASSES or (counts == 0).any():
        raise ValueError("Class weights require every configured Training class.")
    return torch.as_tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32)


def _loss_configuration(loss, custom_identity):
    if type(loss) is nn.CrossEntropyLoss:
        return dict(name="cross_entropy", reduction=loss.reduction,
                    ignore_index=loss.ignore_index, label_smoothing=loss.label_smoothing,
                    weight=None if loss.weight is None else loss.weight.detach().cpu().tolist())
    if custom_identity:
        return dict(name=type(loss).__qualname__, identity=custom_identity)
    return dict(name=type(loss).__qualname__, identity=None)


def _optimizer_configuration(optimizer, model):
    names = {id(p): name for name, p in model.named_parameters()}
    return dict(name=type(optimizer).__qualname__,
                defaults={k: str(v) for k, v in optimizer.defaults.items()},
                groups=[{"parameters": [names[id(p)] for p in group["params"]],
                         "options": {k: str(v) for k, v in group.items() if k != "params"}}
                        for group in optimizer.param_groups])


class CNNRun:
    """Bind a configured Trainer to the study's current, local experiment files.

    The public model label is translated to the existing downstream candidate
    ID. Default scientific settings use the canonical stage paths; non-default
    settings automatically use exploratory_nb02. No manual benchmark switch.
    A new fit replaces only that candidate's current record. Test data are
    never loaded here. The manifest fingerprint is used only for compatibility
    of the local training state and the saved development record.
    """

    def __init__(self, trainer, *, model_name, train_loader, val_loader, epochs,
                 image_size, seed, manifest_path, output_dir, checkpoint_dir,
                 save_resume=True):
        self.trainer = trainer
        self.name = MODEL_IDS[model_name]
        self.title = model_name
        self.manifest_path = Path(manifest_path)
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        current_record = self.checkpoint_dir / f"{self.name}.current"
        self.val_labels = np.asarray(val_loader.dataset.labels)
        model, optimizer, loss = trainer.model, trainer.optimizer, trainer.loss
        if isinstance(loss, nn.Module):
            loss.to(trainer.device)
        self.settings = dict(epochs=epochs, batch=train_loader.batch_size,
                             lr=optimizer.param_groups[0]["lr"], size=image_size)
        self.architecture = model.cnn_configuration
        self.loss_config = _loss_configuration(loss, trainer.loss_identity)
        standard = type(loss) is nn.CrossEntropyLoss and loss.reduction == "mean"
        if standard:
            # PyTorch weighted CE divides by the sum of target weights, not
            # the batch count. Match that denominator across the whole epoch.
            def denominator(y):
                valid = y != loss.ignore_index
                return (valid.sum().item() if loss.weight is None
                        else loss.weight[y[valid]].sum().item())
            trainer.loss_normalizer = denominator
        if save_resume and not standard and not trainer.loss_identity:
            raise ValueError("Custom resumable losses need a stable loss_identity and suitable loss_normalizer.")
        selected = [c for c in trainer.callbacks if isinstance(c, ModelCheckpoint)]
        if len(selected) > 1:
            raise ValueError("Use one checkpoint selector for each CNN experiment.")
        self.selector = selected[0] if selected else None
        if self.selector is not None and not self.selector.restore_best:
            raise ValueError("Restore the selected weights before final Validation evaluation.")
        self.optimizer_config = _optimizer_configuration(optimizer, model)
        with torch.random.fork_rng(devices=[]):
            reference = CNN(3, N_CLASSES)
        expected_weight = (class_weights(train_loader.dataset.labels).tolist()
                           if self.name == "small_cnn_weighted" else None)
        reference_optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS[self.name]["lr"],
                                                weight_decay=WEIGHT_DECAY)
        canonical_callbacks = (self.selector is not None
            and self.selector.monitor == "val_macro_f1" and self.selector.mode == "max"
            and all(type(c) in (ModelCheckpoint, CSVLogger, PredictionVisualizer)
                    for c in trainer.callbacks))
        self.canonical = (
            self.settings == SETTINGS[self.name] and seed == SEED
            and repr(model) == repr(reference) and self.architecture["initialization"] == "default"
            and self.loss_config == dict(name="cross_entropy", reduction="mean",
                                         ignore_index=-100, label_smoothing=0.0, weight=expected_weight)
            and self.optimizer_config == _optimizer_configuration(reference_optimizer, model)
            and canonical_callbacks and "macro_f1" in trainer.metrics
            and set(trainer.metrics).issubset(classification_metrics(N_CLASSES))
            and not trainer.amp and trainer.gradient_clip is None
        )
        if not self.canonical:
            self.output_dir /= "exploratory_nb02"
            self.checkpoint_dir /= "exploratory_nb02"
            print("Non-default settings: saving to exploratory_nb02.")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint = self.checkpoint_dir / f"{self.name}.pt"
        self.history_path = self.output_dir / f"02_{self.name}_training_history.csv"
        self.prediction_path = self.output_dir / f"02_{self.name}_validation_predictions.csv"
        self.configuration = dict(
            model=self.name, settings=self.settings, architecture=self.architecture,
            seed=seed, dataset=sha256(self.manifest_path.read_bytes()).hexdigest(),
            preprocessing=dict(normalization="ImageNet", train_horizontal_flip=True,
                               validation_augmentation=False, image_size=image_size),
            loss=self.loss_config, optimizer=self.optimizer_config,
            metrics=list(trainer.metrics), callbacks=[(type(c).__qualname__, c.configuration())
                                                       for c in trainer.callbacks],
        )
        if save_resume:
            trainer.resume_checkpoint = self.checkpoint.with_name(self.checkpoint.stem + ".latest.pt")
            # The total epoch target can increase for a compatible continuation.
            configuration = {**self.configuration,
                             "settings": {k: v for k, v in self.settings.items() if k != "epochs"}}
            trainer.experiment_id = experiment_signature(configuration)
        for callback in trainer.callbacks:
            if isinstance(callback, CSVLogger):
                if not callback.path.is_absolute():
                    callback.path = self.output_dir / callback.path
        # Invalidate only this candidate's previous completion record. An
        # interrupted fit must not masquerade as the newly requested result.
        self.prediction_path.unlink(missing_ok=True)
        # The local record selects this run, even if its output is exploratory.
        # Do not fall back to a previous canonical fit after an interrupted run.
        current_record.write_text("." if self.canonical else "exploratory_nb02",
                                  encoding="utf-8")

    def save(self, history, predictions, validation_results):
        """Persist selected weights, aligned predictions and all recorded epochs.

        predictions is the tuple (logits, targets, IDs) returned by Trainer.
        Returns the aligned prediction table; never publishes raw images.
        """
        trainer = self.trainer
        epoch = (self.selector.best_epoch if self.selector is not None
                 else int(history.epoch.iloc[-1]))
        history.attrs["selected_epoch"] = epoch
        fit_id = sha256(f"{trainer.run_id}:{epoch}".encode()).hexdigest()
        logits, labels, ids = predictions
        table = reconcile(prediction_table(self.name, "val", ids, labels, logits,
                                          fit_id=fit_id), self.val_labels, "val")
        cfg = recipe(self.name)
        if not self.canonical:
            cfg = {**cfg, "exploratory_configuration": self.configuration}
        atomic_torch_save({
            "state_dict": {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()},
            "recipe": cfg, "best_epoch": epoch, "fit_id": fit_id, "cnn_fit_id": None,
            "model_configuration": self.architecture, "effective_configuration": self.configuration,
        }, self.checkpoint)
        write_metric_profile(self.checkpoint.with_suffix(".metrics.json"),
                             ("loss", *trainer.metrics), identity=fit_id,
                             settings={"custom_loss": not self.canonical and
                                       self.loss_config["name"] != "cross_entropy"})
        exported_history = history.copy()
        exported_history.insert(0, "model", self.name)
        for key in trainer.metrics:
            exported_history[key] = exported_history[f"val_{key}"]
        exported_history["fit_id"] = fit_id
        exported_history.to_csv(self.history_path, index=False)
        pd.DataFrame([{"model": self.name, "fit_id": fit_id, **validation_results}]).to_csv(
            self.output_dir / f"02_{self.name}_validation_scores.csv", index=False)
        table.to_csv(self.prediction_path, index=False)
        print("Selected weights:", self.checkpoint)
        return table


# ====================== 02. Compare Current Saved Results =====================
def compare_cnn_runs(output_dir, checkpoint_dir, manifest_path, val_labels, *, show=True):
    """Compare the two current runs, using their local storage records.

    Default-compatible pairs update the canonical stage files. If either run
    is exploratory, save the comparison separately and return False so the
    canonical ZIP is not exported. Never substitute historical combined CSVs.
    """
    output_dir, checkpoint_dir = Path(output_dir), Path(checkpoint_dir)
    results, all_canonical = {}, True
    for name, title in MODEL_LABELS.items():
        current = checkpoint_dir / f"{name}.current"
        if not current.is_file():
            print(f"Awaiting current {title} results.")
            return False
        location = current.read_text(encoding="utf-8").strip()
        if location not in (".", "exploratory_nb02"):
            raise ValueError(f"{title}: invalid current run location.")
        canonical = location == "."
        all_canonical = all_canonical and canonical
        prediction_path = output_dir / location / f"02_{name}_validation_predictions.csv"
        history_path = output_dir / location / f"02_{name}_training_history.csv"
        checkpoint = checkpoint_dir / location / f"{name}.pt"
        if not all(path.is_file() for path in (prediction_path, history_path, checkpoint)):
            print(f"Awaiting current {title} results.")
            return False
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (saved["recipe"].get("model") != name
                or (canonical and saved["recipe"] != recipe(name))
                or (not canonical and "exploratory_configuration" not in saved["recipe"])):
            raise ValueError(f"{title}: checkpoint does not match the current run.")
        if saved.get("effective_configuration", {}).get("dataset") != sha256(Path(manifest_path).read_bytes()).hexdigest():
            raise ValueError(f"{title}: development cohort differs from the saved run.")
        table = reconcile(pd.read_csv(prediction_path), val_labels, "val")
        require_matching_fit(table, saved["fit_id"], name)
        history = pd.read_csv(history_path)
        require_matching_fit(history, saved["fit_id"], name)
        profile = read_metric_profile(checkpoint.with_suffix(".metrics.json"),
                                      identity=saved["fit_id"])
        names = [key for key in profile["metrics"] if key != "loss"]
        # Fixed comparison metrics are calculated by the study registry.
        registered = classification_metrics(N_CLASSES)
        results[name] = history, table, [key for key in names if key in registered]
    destination = output_dir if all_canonical else output_dir / "exploratory_nb02"
    destination.mkdir(parents=True, exist_ok=True)
    if not all_canonical:
        print("Exploratory comparison: scientific settings may differ; canonical outputs are unchanged.")
    complete = export_validation_comparison(results, MODEL_LABELS, output_dir=destination,
                                            stage=2, show_plots=show)
    return complete and all_canonical

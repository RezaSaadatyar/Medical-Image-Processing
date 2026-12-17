# ==================== Presented by: Reza Saadatyar (2026) ====================
"""PathMNIST neural classifier persistence, separate from the shared Trainer."""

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
LEGACY_CNN_PREFIXES = ("02_small_cnn",)
MODEL_LABELS = {"cnn": "CNN", "cnn_weighted": "Weighted CNN"}
STAGE_LABELS = {
    2: MODEL_LABELS,
    3: {"resnet18": "ResNet-18 fine-tuned", "resnet18_frozen": "ResNet-18 frozen",
        "densenet121": "DenseNet-121", "efficientnet_b0": "EfficientNet-B0"},
    4: {"vit_b16": "ViT-B/16 frozen encoder", "dinov2_small": "DINOv2-Small frozen encoder",
        "vit_b16_lowlabels": "ViT-B/16 with reduced labels", "vit_cnn_moments": "ViT + CNN + Hu/GLCM",
        "vit_cnn": "ViT + CNN"},
}
MODEL_IDS = {label: name for labels in STAGE_LABELS.values() for name, label in labels.items()}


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


class ClassificationRun:
    """Bind a configured Trainer to current local classifier experiment files.

    The public model label is translated to the existing downstream candidate
    ID. Notebooks 02 and 03 use the project folders for every configuration.
    Notebook 04 isolates custom runs in stage-specific folders.
    A new fit replaces only that candidate's current record. Test data are
    never loaded here. The manifest fingerprint is used only for compatibility
    of the local training state and the saved development record.
    """

    def __init__(self, trainer, *, model_name, train_loader, val_loader, epochs,
                 image_size, seed, manifest_path, output_dir, checkpoint_dir,
                 save_resume=True, stage=2, architecture=None, val_labels=None,
                 feature_signature=None, cnn_fit_id=None):
        self.trainer = trainer
        self.name = MODEL_IDS[model_name]
        self.title = model_name
        self.stage = stage
        if self.name not in STAGE_LABELS[stage]:
            raise ValueError("Candidate and stage differ.")
        self.cnn_fit_id = cnn_fit_id
        if self.name in ("vit_cnn", "vit_cnn_moments") and not cnn_fit_id:
            raise ValueError("Hybrid features require a fitted CNN identity.")
        self.manifest_path = Path(manifest_path)
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        current_record = self.checkpoint_dir / f"{self.name}.current"
        self.val_labels = np.asarray(val_loader.dataset.labels if val_labels is None else val_labels)
        model, optimizer, loss = trainer.model, trainer.optimizer, trainer.loss
        if isinstance(loss, nn.Module):
            loss.to(trainer.device)
        self.settings = dict(epochs=epochs, batch=train_loader.batch_size,
                             lr=optimizer.param_groups[0]["lr"], size=image_size)
        self.architecture = model.cnn_configuration if stage == 2 else dict(architecture or {})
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
            raise ValueError("Use one checkpoint selector per classifier experiment.")
        self.selector = selected[0] if selected else None
        if self.selector is not None and not self.selector.restore_best:
            raise ValueError("Restore the selected weights before final Validation evaluation.")
        self.optimizer_config = _optimizer_configuration(optimizer, model)
        if stage == 2:
            with torch.random.fork_rng(devices=[]):
                reference = CNN(3, N_CLASSES)
            default_architecture = (repr(model) == repr(reference)
                                    and self.architecture["initialization"] == "default")
        elif stage == 3:
            default_architecture = self.architecture == {
                "pretrained": True, "freeze_backbone": self.name == "resnet18_frozen",
                "dropout": None}
        else:
            expected_width = {"vit_b16": 768, "dinov2_small": 384,
                              "vit_b16_lowlabels": 768, "vit_cnn_moments": 909,
                              "vit_cnn": 896}[self.name]
            default_architecture = self.architecture == {"dropout": 0.0, "width": expected_width}
            if not feature_signature:
                raise ValueError("Frozen head requires its feature provenance.")
        expected_weight = (class_weights(train_loader.dataset.labels).tolist()
                           if self.name == "cnn_weighted" else None)
        reference_optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS[self.name]["lr"],
                                                weight_decay=WEIGHT_DECAY)
        canonical_callbacks = (self.selector is not None
            and self.selector.monitor == "val_macro_f1" and self.selector.mode == "max"
            and all(type(c) in (ModelCheckpoint, CSVLogger, PredictionVisualizer)
                    for c in trainer.callbacks))
        self.canonical = (
            self.settings == SETTINGS[self.name] and seed == SEED
            and default_architecture
            and self.loss_config == dict(name="cross_entropy", reduction="mean",
                                         ignore_index=-100, label_smoothing=0.0, weight=expected_weight)
            and self.optimizer_config == _optimizer_configuration(reference_optimizer, model)
            and canonical_callbacks and "macro_f1" in trainer.metrics
            and set(trainer.metrics).issubset(classification_metrics(N_CLASSES))
            and not trainer.amp and trainer.gradient_clip is None
        )
        if stage not in (2, 3) and not self.canonical:
            location = f"exploratory_nb{stage:02d}"
            self.output_dir /= location
            self.checkpoint_dir /= location
            print(f"Non-default settings: saving to {location}.")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint = self.checkpoint_dir / f"{self.name}.pt"
        self.history_path = self.output_dir / f"{self.stage:02d}_{self.name}_training_history.csv"
        self.prediction_path = self.output_dir / f"{self.stage:02d}_{self.name}_validation_predictions.csv"
        self.configuration = dict(
            model=self.name, settings=self.settings, architecture=self.architecture,
            seed=seed, dataset=sha256(self.manifest_path.read_bytes()).hexdigest(),
            preprocessing=dict(normalization="ImageNet", train_horizontal_flip=stage != 4,
                               validation_augmentation=False, image_size=image_size),
            loss=self.loss_config, optimizer=self.optimizer_config,
            metrics=list(trainer.metrics), callbacks=[(type(c).__qualname__, c.configuration())
                                                       for c in trainer.callbacks],
        )
        if stage != 2:
            self.configuration.update(feature_signature=feature_signature, cnn_fit_id=cnn_fit_id)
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
        current_record.write_text("." if stage in (2, 3) or self.canonical else f"exploratory_nb{stage:02d}",
                                  encoding="utf-8")

    def save(self, history, predictions, validation_results, *, resources=None):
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
            "recipe": cfg, "best_epoch": epoch, "fit_id": fit_id, "cnn_fit_id": self.cnn_fit_id,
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
            self.output_dir / f"{self.stage:02d}_{self.name}_validation_scores.csv", index=False)
        if resources is not None:
            pd.DataFrame([{**resources, "fit_id": fit_id}]).to_csv(
                self.output_dir / f"{self.stage:02d}_{self.name}_resources.csv", index=False)
        table.to_csv(self.prediction_path, index=False)
        if self.stage not in (2, 3):
            print("Selected weights:", self.checkpoint)
        return table


# ====================== 02. Compare Current Saved Results =====================
def compare_classifier_runs(output_dir, checkpoint_dir, manifest_path, val_labels, *, show=True, stage=2, return_destination=False,
                            epoch_step=1, epoch_rotation=0):
    """Compare the two current runs, using their local storage records.

    Notebooks 02 and 03 write current results directly to the output directory.
    Notebook 04 keeps separate comparisons for non-default configurations.
    """
    output_dir, checkpoint_dir = Path(output_dir), Path(checkpoint_dir)
    results, all_canonical = {}, True
    labels = STAGE_LABELS[stage]
    resources = []
    for name, title in labels.items():
        current = checkpoint_dir / f"{name}.current"
        if not current.is_file():
            print(f"Awaiting current {title} results.")
            return False
        location = current.read_text(encoding="utf-8").strip()
        if stage in (2, 3) and location != ".":
            print(f"Rerun {title} to save its results in the project folders.")
            return False
        if location not in (".", f"exploratory_nb{stage:02d}"):
            raise ValueError(f"{title}: invalid current run location.")
        canonical = location == "."
        all_canonical = all_canonical and canonical
        prediction_path = output_dir / location / f"{stage:02d}_{name}_validation_predictions.csv"
        history_path = output_dir / location / f"{stage:02d}_{name}_training_history.csv"
        checkpoint = checkpoint_dir / location / f"{name}.pt"
        if not all(path.is_file() for path in (prediction_path, history_path, checkpoint)):
            print(f"Awaiting current {title} results.")
            return False
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if stage in (2, 3) and "exploratory_configuration" in saved["recipe"]:
            expected = dict(recipe(name), exploratory_configuration=saved["effective_configuration"])
            if saved["recipe"] != expected:
                raise ValueError(f"{title}: configuration differs from the fitted run.")
        elif (saved["recipe"].get("model") != name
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
        if stage == 4:
            if name in ("vit_cnn", "vit_cnn_moments"):
                from training import checkpoint_identity
                cnn_id, _ = checkpoint_identity("cnn", checkpoint_dir / "cnn.pt")
                if saved.get("cnn_fit_id") != cnn_id:
                    raise ValueError(f"{title}: CNN dependency changed; refit this head.")
            resource = pd.read_csv(output_dir / location / f"04_{name}_resources.csv")
            require_matching_fit(resource, saved["fit_id"], name)
            resources.append(resource)
    destination = output_dir if all_canonical else output_dir / f"exploratory_nb{stage:02d}"
    destination.mkdir(parents=True, exist_ok=True)
    if not all_canonical:
        print("Exploratory comparison: scientific settings may differ; canonical outputs are unchanged.")
    complete = export_validation_comparison(results, labels, output_dir=destination,
                                            stage=stage, show_plots=show,
                                            epoch_step=epoch_step, epoch_rotation=epoch_rotation)
    if resources:
        report = pd.concat(resources, ignore_index=True)
        report.to_csv(destination / "04_resource_comparison.csv", index=False)
        if show:
            from IPython.display import display
            display(report)
    if return_destination:
        return destination if complete else None
    return complete and all_canonical


# The accepted NB02 entry point remains available; later stages use the same adapter.
CNNRun = ClassificationRun
compare_cnn_runs = compare_classifier_runs

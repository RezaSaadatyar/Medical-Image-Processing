# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Train, select and restore classifiers without using Test for selection."""

import random
from uuid import uuid4
from dataclasses import asdict, replace
from hashlib import sha256
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import SEED, WEIGHT_DECAY, N_CLASSES, recipe, SETTINGS
from training_options import TrainingOptions
from python_modules.core.trainer import Trainer
from python_modules.core.callbacks import (ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    CSVLogger, PredictionVisualizer)
from python_modules.core.checkpoint import atomic_torch_save, experiment_signature
from python_modules.core.test_metric_reporting import write_metric_profile
from python_modules.metrics.classification import classification_metrics
from evaluation import LOGIT_COLS, metrics, prediction_table, reconcile

# ===================== 01. Reproducibility and Inference =====================
def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    zs, ys, ids = [], [], []
    for x, y, idx in loader:
        z = model(x.to(device, non_blocking=True))
        zs.append(z.float().cpu().numpy())
        ys.append(y.numpy())
        ids.append(idx.numpy())
    if not zs:
        raise ValueError("Empty evaluation loader.")
    return np.concatenate(ids), np.concatenate(ys), np.concatenate(zs)

@torch.inference_mode()
def extract_features(encoder, loader, device):
    encoder.to(device).eval()
    feats, labels, ids = [], [], []
    for x, y, idx in loader:
        feats.append(encoder(x.to(device, non_blocking=True)).float().cpu())
        labels.append(y)
        ids.append(idx)
    return TensorDataset(torch.cat(feats), torch.cat(labels), torch.cat(ids))

def feature_loader(dataset, batch, shuffle=False, seed=SEED):
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed))

# ==================== 02. Validation-Selected Checkpoints ====================
def make_callbacks(options, name, output_dir, preview=None, *, preview_first_epoch_only=False,
                   preview_last_epoch=None):
    """Build fresh callbacks and return the checkpoint selector for this fit."""
    callbacks = []
    best = ModelCheckpoint(options.monitor, options.monitor_mode) if options.best_checkpoint else None
    if best is not None:
        callbacks.append(best)
    if options.early_stopping:
        callbacks.append(EarlyStopping(options.early_monitor or options.monitor,
                         options.early_mode or options.monitor_mode,
                         patience=options.patience, min_delta=options.early_min_delta))
    if options.lr_scheduler:
        callbacks.append(ReduceLROnPlateau(options.lr_monitor, mode=options.lr_mode,
                         factor=options.lr_factor, patience=options.lr_patience,
                         **({"min_lr": options.min_lr} if options.min_lr else {})))
    if options.csv_logger and output_dir is not None:
        callbacks.append(CSVLogger(output_dir / f"{name}_epoch_log.csv"))
    if options.preview and preview is not None:
        callbacks.append(PredictionVisualizer(
            preview, options.preview_every, first_epoch_only=preview_first_epoch_only,
            last_epoch=preview_last_epoch, include_intermediate=options.preview_intermediate))
    return callbacks, best


def fit_model(name, model, train_loader, val_loader, device, checkpoint,
              *, cnn_fit_id=None, options=None, run_settings=None,
              architecture=None, dataset_signature=None, output_dir=None,
              preview=None, loss=None, optimizer=None, preview_first_epoch_only=False,
              preview_endpoints=False, loss_id=None):
    """Adapt the shared Trainer to the fixed PathMNIST contract.

    Custom objectives/optimizers and scientific changes must be exploratory.
    Resume requires an existing compatible latest file for the selected candidate.
    Use a stable loss_id for a custom loss when saving resumable state.
    """
    options = options or TrainingOptions(save_resume=False, preview=False)
    options.validate()
    if name in ("vit_cnn_moments", "vit_cnn") and not cnn_fit_id:
        raise ValueError("The hybrid head requires the fitted CNN identity.")
    cfg = recipe(name)
    run_settings = dict(SETTINGS[name] if run_settings is None else run_settings)
    if options.benchmark and (run_settings != SETTINGS[name] or architecture is not None
                              or loss is not None or optimizer is not None):
        raise ValueError("Custom scientific settings require an exploratory run.")
    if loss is not None and options.save_resume and (
            not isinstance(loss_id, str) or not loss_id.strip()):
        raise ValueError("Set a stable loss_id for the custom objective before saving resumable state.")
    model.to(device)
    weights = None
    if name == "cnn_weighted" and loss is None:
        counts = np.bincount(train_loader.dataset.labels, minlength=N_CLASSES)
        if (counts == 0).any():
            raise ValueError("Class weighting requires all training classes.")
        weights = torch.as_tensor(counts.sum() / (len(counts)*counts),
                                  dtype=torch.float32, device=device)
    criterion = loss if loss is not None else nn.CrossEntropyLoss(weight=weights)
    if isinstance(criterion, nn.Module):
        criterion = criterion.to(device)
    optimiser = optimizer if optimizer is not None else torch.optim.AdamW(
        model.parameters(), lr=run_settings["lr"], weight_decay=WEIGHT_DECAY)
    selected_metrics = classification_metrics(N_CLASSES, options.metrics)
    callbacks, best = make_callbacks(
        options, name, output_dir, preview, preview_first_epoch_only=preview_first_epoch_only,
        preview_last_epoch=run_settings["epochs"] if preview_endpoints else None)

    def frozen_mode(net):
        net.eval()
        net.fc.train()

    latest = checkpoint.with_name(checkpoint.stem + ".latest.pt") if options.save_resume else None
    from python_modules.core.training_config import checkpoint_locations
    latest, source = checkpoint_locations(latest, asdict(options))
    if latest is not None and not dataset_signature:
        raise ValueError("Provide a dataset/split signature for resume.")
    # Epoch budget may be extended in exploratory mode. Other settings remain fixed.
    configuration = {
        "recipe": {k: v for k,v in cfg.items() if k != "epochs"},
        "run_settings": {k: v for k,v in run_settings.items() if k != "epochs"},
        "architecture": architecture, "dataset": dataset_signature,
        "cnn_fit_id": cnn_fit_id, "benchmark": options.benchmark,
        "loss": loss_id if loss is not None and loss_id is not None else repr(criterion),
        "optimizer_defaults": {k: str(v) for k,v in optimiser.defaults.items()},
        "weights": None if weights is None else weights.detach().cpu().tolist(),
        "train_count": len(train_loader.dataset), "val_count": len(val_loader.dataset),
        "batch": train_loader.batch_size,
    }
    if optimizer is not None:
        parameter_names = {id(param): name for name, param in model.named_parameters()}
        if any(id(param) not in parameter_names
               for group in optimiser.param_groups for param in group["params"]):
            raise ValueError("The classifier optimizer must use parameters from the classifier model.")
        configuration["optimizer_groups"] = [
            {"parameters": [parameter_names[id(param)] for param in group["params"]],
             "options": {key: str(value) for key, value in group.items() if key != "params"}}
            for group in optimiser.param_groups
        ]
    signature = experiment_signature(configuration)
    resume = options.resume_training
    trainer = Trainer(model=model, loss=criterion, optimizer=optimiser,
        metrics=selected_metrics, callbacks=callbacks, device=device,
        loss_normalizer=None if weights is None else lambda y: weights[y].sum().item(),
        train_mode=frozen_mode if name == "resnet18_frozen" else None,
        gradient_clip=options.gradient_clip, mixed_precision=options.mixed_precision,
        resume_checkpoint=latest, resume_training=resume, resume_from=source,
        checkpoint_every=options.checkpoint_every, checkpoint_keep=options.checkpoint_keep,
        experiment_id=signature, loss_identity=loss_id if loss is not None else None,
        verbose=options.verbose, display_every=options.display_every,
        display_first_epoch=options.display_first_epoch, display_last_epoch=options.display_last_epoch,
        progress_bar=options.progress_bar, batch_display_every=options.batch_display_every)
    if options.verbose:
        print(f"Fitting {name} (resume={resume})")
    history = trainer.fit(train_loader, val_loader, epochs=run_settings["epochs"])
    history.insert(0, "model", name)
    for metric in selected_metrics:
        history[metric] = history[f"val_{metric}"]
    if not options.benchmark:
        cfg = {**cfg, "exploratory_configuration": {
            "run_settings": run_settings, "architecture": architecture, "options": asdict(options),
            "signature": signature, "effective_configuration": configuration}}
    best_epoch = best.best_epoch if best is not None else int(history.epoch.iloc[-1])
    history.attrs["selected_epoch"] = best_epoch
    fit_id = sha256(f"{trainer.run_id}:{best_epoch}".encode()).hexdigest()
    atomic_torch_save({"state_dict": {k: v.detach().cpu().clone() for k,v in model.state_dict().items()},
        "recipe": cfg, "best_epoch": best_epoch, "fit_id": fit_id,
        "cnn_fit_id": cnn_fit_id,
        "model_configuration": getattr(model, "cnn_configuration", None)}, checkpoint)
    write_metric_profile(checkpoint.with_suffix(".metrics.json"), ("loss", *selected_metrics),
                         identity=fit_id, settings={"custom_loss": loss is not None})
    ids, y, z = predict(model, val_loader, device)
    return history, prediction_table(name, "val", ids, y, z, fit_id=fit_id)


def fit_classifier(name, model, training_data, validation_data, *, device, output_dir,
                   checkpoint_dir, dataset_signature, options, settings=None,
                   architecture=None, loss="cross_entropy", optimizer="adamw",
                   feature_data=None, cnn_fit_id=None, preview_columns=4,
                   preview_figsize=(12, 6), title=None, loss_id=None):
    """Fit one image model or feature head and return its history and Validation results."""
    from data_loader import class_names, make_loader
    from python_modules.core.classification_reporting import classification_preview, fixed_sample_indices

    if isinstance(loss, str):
        default_loss = "weighted_cross_entropy" if name == "cnn_weighted" else "cross_entropy"
        if loss != default_loss:
            raise ValueError(f"{name} uses {default_loss}; supply a callable for a custom loss.")
        loss = None
    if isinstance(optimizer, str):
        if optimizer != "adamw":
            raise ValueError("Use 'adamw' or supply an optimizer factory.")
        optimizer = None
    elif callable(optimizer):
        optimizer = optimizer(model.parameters())

    settings = SETTINGS[name] if settings is None else settings
    train_source, train_labels = training_data
    val_source, val_labels = validation_data
    batch = settings["batch"]
    if feature_data is None:
        train_loader = make_loader(
            train_source, train_labels, settings["size"], batch, shuffle=True, augment=True)
        val_loader = make_loader(val_source, val_labels, settings["size"], batch)
    else:
        train_features, val_features = feature_data
        train_loader = feature_loader(train_features, batch, shuffle=True)
        val_loader = feature_loader(val_features, batch)

    preview = None
    if options.preview:
        sample_ids = fixed_sample_indices(len(val_labels), options.preview_samples, options.preview_seed)
        preview = classification_preview(
            val_loader.dataset, val_source.imgs, val_labels, class_names(), device=device,
            num_samples=options.preview_samples, seed=options.preview_seed,
            title=title or name, output_dir=options.preview_dir, tag=name,
            sample_indices=sample_ids, plot_options={
                "balance_examples": False, "columns": preview_columns, "figsize": preview_figsize,
            })
    history, predictions = fit_model(
        name, model, train_loader, val_loader, device, checkpoint_dir / f"{name}.pt",
        options=options, run_settings=settings, architecture=architecture,
        dataset_signature=dataset_signature, output_dir=output_dir, cnn_fit_id=cnn_fit_id,
        loss=loss, optimizer=optimizer, preview=preview, preview_endpoints=True, loss_id=loss_id)
    return history, reconcile(predictions, val_labels, "val")


def run_image_experiment(name, model_factory, training_data, validation_data, *,
                         device, output_dir, checkpoint_dir, dataset_signature, options,
                         settings=None, model_options=None, loss_factory=None,
                         optimizer_factory=None, title=None, report_prefix=None,
                         history_plot=None, prediction_plot=None, resume_from=None, loss_id=None):
    """Run one image classifier and report its first epoch and selected checkpoint."""
    from data_loader import class_names, make_loader
    from python_modules.core.classification_reporting import (
        classification_preview, fixed_sample_indices, report_classification_fit,
    )

    title = name if title is None else title
    settings = SETTINGS[name] if settings is None else settings
    if resume_from is not None:
        options = replace(options, resume_training=True, resume_from=resume_from)
    train_source, train_labels = training_data
    val_source, val_labels = validation_data
    seed_everything()
    train_loader = make_loader(
        train_source, train_labels, settings["size"], settings["batch"],
        shuffle=True, augment=True)
    val_loader = make_loader(val_source, val_labels, settings["size"], settings["batch"])
    model = model_factory(**(model_options or {})).to(device)

    labels = class_names()
    plot_options = {**(prediction_plot or {}), "balance_examples": False}
    sample_indices = preview = None
    if options.preview:
        sample_indices = fixed_sample_indices(
            len(val_labels), options.preview_samples, options.preview_seed)
        preview = classification_preview(
            val_loader.dataset, val_source.imgs, val_labels, labels, device=device,
            num_samples=options.preview_samples, seed=options.preview_seed,
            title=title, output_dir=options.preview_dir, tag=name,
            sample_indices=sample_indices, plot_options=plot_options)

    history, predictions = fit_model(
        name, model, train_loader, val_loader, device, checkpoint_dir / f"{name}.pt",
        options=options, run_settings=settings, architecture=model_options or None,
        dataset_signature=dataset_signature, output_dir=output_dir, preview=preview,
        loss=loss_factory() if loss_factory else None,
        optimizer=optimizer_factory(model.parameters()) if optimizer_factory else None,
        preview_first_epoch_only=True, loss_id=loss_id)
    predictions = reconcile(predictions, val_labels, "val")
    epoch = history.attrs["selected_epoch"]
    report_classification_fit(
        history, predictions, val_source.imgs, val_labels, labels,
        logit_columns=LOGIT_COLS, title=title, output_dir=output_dir,
        prefix=report_prefix, history_options=history_plot, prediction_options=plot_options,
        sample_indices=sample_indices, prediction_title=f"{title} | Selected model · Epoch {epoch}",
        show_examples=options.preview)
    return history, predictions


def _read_checkpoint(name, checkpoint, *, dataset_signature=None):
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing trained weights: {checkpoint}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    from fit_metadata import validate_fit
    validate_fit(saved, recipe(name), dataset_signature)
    if not isinstance(saved.get("fit_id"), str) or not saved["fit_id"]:
        raise ValueError(f"{name}: checkpoint lacks fit identity; rerun its producer.")
    return saved


def read_hybrid_checkpoint(checkpoint, dataset_signature):
    """Load the frozen CNN dependency without changing benchmark restoration."""
    from hybrid_checkpoint import validate_hybrid_checkpoint

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    validate_hybrid_checkpoint(saved, recipe("cnn"), dataset_signature, N_CLASSES)
    return saved


def checkpoint_identity(name, checkpoint, *, dataset_signature=None):
    """Return the fitted model identity and any CNN dependency."""
    saved = _read_checkpoint(name, checkpoint, dataset_signature=dataset_signature)
    return saved["fit_id"], saved.get("cnn_fit_id")


def restore_model(name, model, checkpoint, device, *, expected_fit_id=None,
                  expected_cnn_fit_id=None):
    saved = _read_checkpoint(name, checkpoint)
    if expected_fit_id is not None and saved["fit_id"] != expected_fit_id:
        raise ValueError(f"{name}: checkpoint differs from Validation predictions.")
    if (expected_cnn_fit_id is not None
            and saved.get("cnn_fit_id") != expected_cnn_fit_id):
        raise ValueError(f"{name}: CNN dependency changed; rerun Notebook 04.")
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()




def restore_cnn_experiment(name, checkpoint, device="cpu", *, expected_fit_id=None):
    """Rebuild a trusted compact CNN from saved architecture and fitted weights.

    Return (model, metadata). Use the matching image preprocessing and
    recorded run settings. This is inference restoration, not epoch resume
    or a change to the canonical held-out benchmark.
    """
    from python_modules.models.cnn import CNN
    if name not in ("cnn", "cnn_weighted"):
        raise ValueError("This loader restores Notebook 02 CNN candidates only.")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = saved.get("recipe", {})
    fit_id = saved.get("fit_id")
    if cfg.get("model") != name or not isinstance(fit_id, str) or not fit_id:
        raise ValueError("Invalid CNN checkpoint identity.")
    if expected_fit_id is not None and fit_id != expected_fit_id:
        raise ValueError("CNN checkpoint and expected fit differ.")
    model_cfg = saved.get("model_configuration")
    if model_cfg is None:
        model_cfg = dict(input_channels=3, num_classes=N_CLASSES,
                         **(cfg.get("exploratory_configuration", {}).get("architecture") or {}))
    model = CNN(**model_cfg)
    model.load_state_dict(saved["state_dict"], strict=True)
    metadata = {key: value for key, value in saved.items() if key != "state_dict"}
    return model.to(device).eval(), metadata


def frozen_transfer_train_mode(model):
    """Keep the frozen transfer backbone and its running statistics in evaluation mode.

    The newly attached classification head remains in training mode.
    """
    model.eval()
    head = model.fc if hasattr(model, "fc") else model.classifier
    head.train()

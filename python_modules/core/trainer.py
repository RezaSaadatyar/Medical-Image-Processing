"""Reusable tensor-batch training, with opt-in epoch-level metric functions."""
from collections.abc import Callable, Mapping, Sequence
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from uuid import uuid4
from pathlib import Path
from .checkpoint import (archive_previous_latest, save_epoch_checkpoint, capture_rng, restore_rng,
                         experiment_signature, read_training_state)


class Trainer:
    """Train with an explicit model, optimizer, scalar loss and metric callbacks.

    Metric functions receive complete epoch labels and logits as NumPy arrays.
    Training logits are collected during updates, not a second inference pass.
    Custom loss_normalizer defines the denominator for weighted mean losses.
    Batch adapter returns (inputs, targets); domain-specific case inference
    should use its own evaluator rather than flattening volume-level metrics.
    """
    def __init__(self, *, model, loss, optimizer, metrics: Mapping[str, Callable],
                 callbacks: Sequence = (), device="cpu", loss_normalizer=None,
                 batch_adapter=None, train_mode=None, gradient_clip=None,
                 mixed_precision=False, verbose=True, evaluation_loss=None,
                 resume_checkpoint=None, resume_training=False, checkpoint_every=1,
                 experiment_id=None, checkpoint_keep=1, resume_from=None, loss_identity=None,
                 display_every=1, display_first_epoch=True, display_last_epoch=True,
                 progress_bar=False, batch_display_every=0):
        self.model, self.loss, self.optimizer = model.to(device), loss, optimizer
        self.evaluation_loss = evaluation_loss if evaluation_loss is not None else loss
        self.loss_identity = loss_identity
        self.device = torch.device(device)
        self.metrics, self.callbacks = dict(metrics), list(callbacks)
        if any(k in ("loss", "epoch", "lr", "elapsed_seconds") or not k for k in self.metrics):
            raise ValueError("Metric names must not collide with reserved log columns.")
        self.loss_normalizer = loss_normalizer or (lambda y: len(y))
        self.batch_adapter = batch_adapter or (lambda batch: (batch[0], batch[1]))
        self.train_mode = train_mode
        if gradient_clip is not None and gradient_clip <= 0:
            raise ValueError("gradient_clip must be positive.")
        self.gradient_clip = gradient_clip
        self._reporting_options(verbose, display_every, display_first_epoch,
                                display_last_epoch, progress_bar, batch_display_every)
        self.report_epoch = bool(self.verbose)
        self.amp = bool(mixed_precision and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.history, self.stop_training, self.global_step = [], False, 0
        self.resume_checkpoint = Path(resume_checkpoint) if resume_checkpoint is not None else None
        self.resume_training = bool(resume_training)
        self.resume_from = Path(resume_from) if resume_from is not None else None
        if self.resume_from is not None and not self.resume_training:
            raise ValueError("Enable resume_training to load resume_from.")
        self.checkpoint_every = checkpoint_every
        self.checkpoint_keep = checkpoint_keep
        if checkpoint_every < 1 or checkpoint_keep < 1 or (self.resume_training and self.resume_checkpoint is None):
            raise ValueError("Invalid resume configuration.")
        if self.resume_checkpoint is not None and not experiment_id:
            raise ValueError("A stable experiment_id is required for training checkpoints.")
        self.experiment_id = experiment_id

    def _reporting_options(self, verbose, display_every, display_first_epoch,
                           display_last_epoch, progress_bar, batch_display_every):
        """Set reporting controls independently of numerical history."""
        if verbose not in (0, 1, 2) or not isinstance(display_every, int) or display_every < 1:
            raise ValueError("verbose must be 0, 1 or 2; display_every must be positive.")
        if not isinstance(batch_display_every, int) or batch_display_every < 0:
            raise ValueError("batch_display_every must be a nonnegative integer.")
        self.verbose, self.display_every = verbose, display_every
        self.display_first_epoch, self.display_last_epoch = display_first_epoch, display_last_epoch
        self.progress_bar, self.batch_display_every = progress_bar, batch_display_every

    def _report_row(self, row, epochs):
        print(f"Epoch {row['epoch']}/{epochs} | {row['elapsed_seconds']:.1f}s | LR {row['lr']:.3g}")
        for prefix, label in (("train_", "Train"), ("val_", "Valid")):
            values = {k.removeprefix(prefix): v for k, v in row.items() if k.startswith(prefix)}
            if values:
                print(f"  {label}: " + " | ".join(f"{k}={v:.4f}" for k, v in values.items()))

    def _signature(self):
        loss = self.loss_identity if self.loss_identity is not None else repr(self.loss)
        evaluation_loss = loss if self.evaluation_loss is self.loss else repr(self.evaluation_loss)
        return experiment_signature({
            "experiment": self.experiment_id, "model": repr(self.model),
            "state_shapes": [(k, list(v.shape), str(v.dtype)) for k,v in self.model.state_dict().items()],
            "optimizer": type(self.optimizer).__qualname__,
            "loss": loss, "evaluation_loss": evaluation_loss,
            "metrics": list(self.metrics), "amp": self.amp,
            "clip": self.gradient_clip, "device": str(self.device),
            "callbacks": [(type(c).__qualname__, c.configuration()) for c in self.callbacks],
        })

    def _save_latest(self, epoch, loaders, signature):
        payload = {
            "version": 1, "signature": signature, "epoch": epoch,
            "run_id": self.run_id, "global_step": self.global_step, "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(),
            "history": self.history, "stopped": self.stop_training,
            "callbacks": [c.state_dict() for c in self.callbacks],
            "rng": capture_rng(loaders),
        }
        save_epoch_checkpoint(payload, self.resume_checkpoint, keep=self.checkpoint_keep)

    def _epoch(self, loader, training: bool):
        if training:
            self.model.train()
            if self.train_mode is not None:
                self.train_mode(self.model)
        else:
            self.model.eval()
        total, seen, labels, logits = 0.0, 0.0, [], []
        with torch.set_grad_enabled(training):
            batches = loader
            if self.verbose and self.progress_bar and getattr(self, "_inside_fit", False):
                from tqdm.auto import tqdm
                batches = tqdm(loader, desc="Train" if training else "Validation", leave=False)
            for index, batch in enumerate(batches, start=1):
                x, y = self.batch_adapter(batch)
                x, y = x.to(self.device), y.to(self.device)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type, enabled=self.amp):
                    z = self.model(x)
                    objective = (self.loss if training else self.evaluation_loss)(z, y)
                if objective.ndim != 0 or not torch.isfinite(objective):
                    raise ValueError("Loss must be a finite scalar.")
                if training:
                    self.scaler.scale(objective).backward()
                    if self.gradient_clip is not None:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.global_step += 1
                denominator = float(self.loss_normalizer(y))
                if not np.isfinite(denominator) or denominator <= 0:
                    raise ValueError("Loss denominator must be finite and positive.")
                total += objective.item() * denominator
                seen += denominator
                if (self.verbose and self.batch_display_every and getattr(self, "_inside_fit", False)
                        and index % self.batch_display_every == 0):
                    print(f"  {'Train' if training else 'Valid'} batch {index}: loss={objective.item():.4f}")
                if self.metrics:
                    labels.append(y.detach().cpu().numpy())
                    logits.append(z.detach().float().cpu().numpy())
        if not seen:
            raise ValueError("Empty data loader.")
        result = {"loss": total / seen}
        if self.metrics:
            ys, zs = np.concatenate(labels), np.concatenate(logits)
            result.update({name: float(fn(ys, zs)) for name, fn in self.metrics.items()})
        return result

    def fit(self, train_loader, val_loader=None, *, epochs: int, verbose=None,
            display_every=None, display_first_epoch=None, display_last_epoch=None,
            progress_bar=None, batch_display_every=None,
            resume_training=None, checkpoint_every=None, resume_from=None):
        """Return all epoch metrics; reporting controls do not change training.

        epochs is the total target epoch on resume. verbose=0 suppresses
        Trainer logging; 1 reports selected epochs; 2 adds a final summary.
        display_every controls printed metrics, not metric calculation.
        progress_bar enables tqdm; batch_display_every logs batch loss only.
        """
        self._reporting_options(
            self.verbose if verbose is None else verbose,
            self.display_every if display_every is None else display_every,
            self.display_first_epoch if display_first_epoch is None else display_first_epoch,
            self.display_last_epoch if display_last_epoch is None else display_last_epoch,
            self.progress_bar if progress_bar is None else progress_bar,
            self.batch_display_every if batch_display_every is None else batch_display_every,
        )
        if epochs < 1:
            raise ValueError("epochs must be positive.")
        if resume_training is not None:
            self.resume_training = bool(resume_training)
        if checkpoint_every is not None:
            self.checkpoint_every = checkpoint_every
        if resume_from is not None:
            self.resume_from = Path(resume_from)
        if self.resume_from is not None and not self.resume_training:
            raise ValueError("Enable resume_training to load resume_from.")
        if self.checkpoint_every < 1 or (self.resume_training and self.resume_checkpoint is None):
            raise ValueError("Invalid resume configuration.")
        self.target_epochs = epochs
        self.history, self.stop_training, self.global_step = [], False, 0
        self.log_keys = {"epoch", "lr", "elapsed_seconds"}
        for prefix in ("train_", "val_") if val_loader is not None else ("train_",):
            self.log_keys.update(prefix + name for name in ("loss", *self.metrics))
        for callback in self.callbacks:
            callback.on_fit_begin(self)
        loaders = (train_loader, val_loader)
        signature = self._signature() if self.resume_checkpoint is not None else None
        self.run_id = uuid4().hex
        start = 1
        if self.resume_training:
            saved = read_training_state(
                self.resume_from or self.resume_checkpoint, signature,
                required_keys=("model", "optimizer", "scaler", "callbacks", "history",
                               "stopped", "run_id", "global_step", "rng"),
            )
            if saved["epoch"] > epochs:
                raise ValueError("Requested total epochs precede the latest completed epoch.")
            if len(saved["callbacks"]) != len(self.callbacks):
                raise ValueError("Resume callback configuration changed.")
            self.model.load_state_dict(saved["model"])
            self.optimizer.load_state_dict(saved["optimizer"])
            self.scaler.load_state_dict(saved["scaler"])
            for callback, state in zip(self.callbacks, saved["callbacks"]):
                callback.load_state_dict(state)
            self.history, self.stop_training = saved["history"], saved["stopped"]
            self.run_id = saved["run_id"]
            self.global_step = saved["global_step"]
            restore_rng(saved["rng"], loaders)
            start = saved["epoch"] + 1
            if self.verbose: print(f"Resuming after epoch {start - 1}; total target {epochs}")
        if not self.resume_training and self.resume_checkpoint is not None and self.resume_checkpoint.is_file():
            # A fresh run must never accidentally resume a prior candidate
            # if interrupted before its first complete epoch.
            archive_previous_latest(self.resume_checkpoint)
        for callback in self.callbacks:
            callback.on_fit_ready(self)
        self.first_epoch = start
        for epoch in range(start, epochs + 1):
            if self.stop_training:
                break
            started = perf_counter()
            self._inside_fit = True
            try:
                train = self._epoch(train_loader, True)
                val = self._epoch(val_loader, False) if val_loader is not None else {}
            finally:
                self._inside_fit = False
            row = {"epoch": epoch, "lr": float(self.optimizer.param_groups[0]["lr"]),
                   "elapsed_seconds": perf_counter() - started}
            row.update({"train_" + k: v for k, v in train.items()})
            row.update({"val_" + k: v for k, v in val.items()})
            self.history.append(row)
            self.report_epoch = bool(self.verbose) and (
                epoch % self.display_every == 0
                or (self.display_first_epoch and epoch == start)
                or (self.display_last_epoch and epoch == epochs))
            if self.report_epoch:
                self._report_row(row, epochs)
            for callback in self.callbacks:
                callback.on_epoch_end(self, row)
            for callback in self.callbacks:
                complete = getattr(callback, "on_epoch_complete", None)
                if complete is not None:
                    complete(self, row)
            if self.verbose and self.display_last_epoch and self.stop_training and not self.report_epoch:
                self._report_row(row, epochs)
            if self.resume_checkpoint is not None and (epoch % self.checkpoint_every == 0
                    or epoch == epochs or self.stop_training):
                self._save_latest(epoch, loaders, signature)
            if self.stop_training:
                break
        for callback in self.callbacks:
            callback.on_fit_end(self)
        if self.verbose == 2 and self.history:
            print(f"Completed through epoch {self.history[-1]['epoch']}; "
                  f"{len(self.history)} recorded epochs.")
        history = pd.DataFrame(self.history)
        selected = [c.best_epoch for c in self.callbacks
                    if getattr(c, "restore_best", False) and getattr(c, "best_epoch", None) is not None]
        if len(selected) == 1:
            history.attrs["selected_epoch"] = selected[0]
        return history

    def evaluate(self, loader):
        """Evaluate the requested split; caller owns held-out protocol."""
        return self._epoch(loader, False)


    @torch.inference_mode()
    def predict(self, loader, *, return_indices=False):
        """Predict raw logits, optionally with aligned targets and sample IDs.

        With return_indices=True, batches must provide (inputs, targets, IDs)
        and the return value is (logits, targets, IDs), in loader order.
        The default returns only logits, preserving existing callers.
        """
        modes = [(module, module.training) for module in self.model.modules()]
        try:
            self.model.eval()
            outputs, targets, indices = [], [], []
            for batch in loader:
                inputs, labels = self.batch_adapter(batch)
                outputs.append(self.model(inputs.to(self.device)).detach().float().cpu().numpy())
                if return_indices:
                    targets.append(labels.detach().cpu().numpy())
                    indices.append(torch.as_tensor(batch[2]).cpu().numpy())
            if not outputs:
                raise ValueError("Empty prediction loader.")
            logits = np.concatenate(outputs)
            if return_indices:
                return logits, np.concatenate(targets), np.concatenate(indices)
            return logits
        finally:
            for module, training in modes:
                module.training = training

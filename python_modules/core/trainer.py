"""Reusable tensor-batch training, with opt-in epoch-level metric functions."""
from collections.abc import Callable, Mapping, Sequence
from time import perf_counter
import numpy as np
import pandas as pd
import torch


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
                 mixed_precision=False, verbose=True, evaluation_loss=None):
        self.model, self.loss, self.optimizer = model.to(device), loss, optimizer
        self.evaluation_loss = evaluation_loss if evaluation_loss is not None else loss
        self.device = torch.device(device)
        self.metrics, self.callbacks = dict(metrics), list(callbacks)
        if any(k in ("loss", "epoch", "lr", "elapsed_seconds") or not k for k in self.metrics):
            raise ValueError("Metric names must not collide with reserved log columns.")
        self.loss_normalizer = loss_normalizer or (lambda y: len(y))
        self.batch_adapter = batch_adapter or (lambda batch: (batch[0], batch[1]))
        self.train_mode = train_mode
        if gradient_clip is not None and gradient_clip <= 0:
            raise ValueError("gradient_clip must be positive.")
        self.gradient_clip, self.verbose = gradient_clip, verbose
        self.amp = bool(mixed_precision and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.history, self.stop_training = [], False

    def _epoch(self, loader, training: bool):
        if training:
            self.model.train()
            if self.train_mode is not None:
                self.train_mode(self.model)
        else:
            self.model.eval()
        total, seen, labels, logits = 0.0, 0.0, [], []
        with torch.set_grad_enabled(training):
            for batch in loader:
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
                denominator = float(self.loss_normalizer(y))
                if not np.isfinite(denominator) or denominator <= 0:
                    raise ValueError("Loss denominator must be finite and positive.")
                total += objective.item() * denominator
                seen += denominator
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

    def fit(self, train_loader, val_loader=None, *, epochs: int):
        """Return a DataFrame with dynamic train_ and val_ columns."""
        if epochs < 1:
            raise ValueError("epochs must be positive.")
        self.history, self.stop_training = [], False
        self.log_keys = {"epoch", "lr", "elapsed_seconds"}
        for prefix in ("train_", "val_") if val_loader is not None else ("train_",):
            self.log_keys.update(prefix + name for name in ("loss", *self.metrics))
        for callback in self.callbacks:
            callback.on_fit_begin(self)
        for epoch in range(1, epochs + 1):
            started = perf_counter()
            train = self._epoch(train_loader, True)
            val = self._epoch(val_loader, False) if val_loader is not None else {}
            row = {"epoch": epoch, "lr": float(self.optimizer.param_groups[0]["lr"]),
                   "elapsed_seconds": perf_counter() - started}
            row.update({"train_" + k: v for k, v in train.items()})
            row.update({"val_" + k: v for k, v in val.items()})
            self.history.append(row)
            if self.verbose:
                print(f"Epoch {epoch}/{epochs} | {row['elapsed_seconds']:.1f}s | LR {row['lr']:.3g}")
                print("  Train: " + " | ".join(f"{k}={v:.4f}" for k, v in train.items()))
                if val:
                    print("  Valid: " + " | ".join(f"{k}={v:.4f}" for k, v in val.items()))
            for callback in self.callbacks:
                callback.on_epoch_end(self, row)
            if self.stop_training:
                break
        for callback in self.callbacks:
            callback.on_fit_end(self)
        return pd.DataFrame(self.history)

    def evaluate(self, loader):
        """Evaluate the requested split; caller owns held-out protocol."""
        return self._epoch(loader, False)

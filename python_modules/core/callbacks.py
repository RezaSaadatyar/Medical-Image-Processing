"""Composable epoch callbacks; no implicit early stopping or scheduling."""
from pathlib import Path
import math
import pandas as pd


class Callback:
    """Override lifecycle hooks as needed; callbacks receive the trainer."""
    def on_fit_begin(self, trainer): pass
    def on_fit_ready(self, trainer): pass
    def on_epoch_end(self, trainer, logs): pass
    def on_fit_end(self, trainer): pass
    def configuration(self): return {}
    def state_dict(self): return {}
    def load_state_dict(self, state):
        if state: raise ValueError('Unexpected callback state.')


class _Monitor(Callback):
    def __init__(self, monitor: str, mode: str = "max", min_delta: float = 0.0):
        if mode not in ("min", "max") or min_delta < 0:
            raise ValueError("Invalid monitoring mode or min_delta.")
        self.monitor, self.mode, self.min_delta = monitor, mode, min_delta

    def on_fit_begin(self, trainer):
        if self.monitor not in trainer.log_keys:
            raise ValueError(f"Unknown monitor: {self.monitor}")
        self.best = None

    def configuration(self):
        return dict(monitor=self.monitor, mode=self.mode, min_delta=self.min_delta)

    def state_dict(self): return {'best': self.best}
    def load_state_dict(self, state): self.best = state['best']

    def improved(self, logs):
        value = float(logs[self.monitor])
        if not math.isfinite(value):
            return False
        better = self.best is None or (value > self.best + self.min_delta if self.mode == "max"
                                      else value < self.best - self.min_delta)
        if better:
            self.best = value
        return better


class ModelCheckpoint(_Monitor):
    """Keep the first best epoch in memory; optionally write a standalone state dict."""
    def __init__(self, monitor="val_macro_f1", mode="max", *, path=None, restore_best=True):
        super().__init__(monitor, mode)
        self.path, self.restore_best = path, restore_best

    def on_fit_begin(self, trainer):
        super().on_fit_begin(trainer)
        self.state, self.best_epoch = None, None

    def on_epoch_end(self, trainer, logs):
        if self.improved(logs):
            self.state = {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}
            self.best_epoch = logs["epoch"]
            if self.path is not None:
                import torch
                path = Path(self.path)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(path.suffix + ".tmp")
                torch.save(self.state, tmp)
                tmp.replace(path)
            if trainer.verbose and getattr(trainer, "report_epoch", True):
                print(f"  Best checkpoint: {self.monitor}={self.best:.5f} (epoch {self.best_epoch})")

    def configuration(self):
        return {**super().configuration(), "restore_best": self.restore_best}

    def state_dict(self):
        return {**super().state_dict(), "state": self.state, "best_epoch": self.best_epoch}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.state, self.best_epoch = state["state"], state["best_epoch"]

    def on_fit_end(self, trainer):
        if self.state is None:
            raise RuntimeError("No finite checkpoint score.")
        if self.restore_best:
            trainer.model.load_state_dict(self.state)


class EarlyStopping(_Monitor):
    """Stop after patience consecutive epochs without monitored improvement."""
    def __init__(self, monitor="val_loss", mode="min", patience=10, min_delta=0.0):
        super().__init__(monitor, mode, min_delta)
        if patience < 1:
            raise ValueError("patience must be at least 1.")
        self.patience = patience

    def on_fit_begin(self, trainer):
        super().on_fit_begin(trainer)
        self.wait = 0

    def configuration(self):
        return {**super().configuration(), "patience": self.patience}

    def state_dict(self):
        return {**super().state_dict(), "wait": self.wait}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.wait = state["wait"]

    def on_epoch_end(self, trainer, logs):
        self.wait = 0 if self.improved(logs) else self.wait + 1
        if self.wait >= self.patience:
            trainer.stop_training = True
            if trainer.verbose:
                print(f"  Early stopping: {self.monitor} plateaued.")


class ReduceLROnPlateau(Callback):
    """Optional scheduler wrapping PyTorch's plateau scheduler."""
    def __init__(self, monitor="val_loss", **kwargs):
        self.monitor, self.kwargs = monitor, kwargs

    def on_fit_begin(self, trainer):
        import torch
        if self.monitor not in trainer.log_keys:
            raise ValueError(f"Unknown monitor: {self.monitor}")
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(trainer.optimizer, **self.kwargs)

    def configuration(self):
        return {"monitor": self.monitor, **self.kwargs}

    def state_dict(self): return self.scheduler.state_dict()
    def load_state_dict(self, state): self.scheduler.load_state_dict(state)

    def on_epoch_end(self, trainer, logs):
        self.scheduler.step(logs[self.monitor])


class CSVLogger(Callback):
    """Write complete history, with dynamic metric columns, after each epoch."""
    def __init__(self, path):
        self.path = Path(path)

    def on_fit_ready(self, trainer):
        if trainer.history: self.on_epoch_end(trainer, trainer.history[-1])

    def on_epoch_end(self, trainer, logs):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(trainer.history).to_csv(self.path, index=False)


class PredictionVisualizer(Callback):
    """Show fixed development samples during training."""
    def __init__(self, preview, every_n_epochs=1, *, first_epoch_only=False, last_epoch=None,
                 after_epoch_callbacks=False, include_intermediate=False, epochs=None):
        if every_n_epochs < 1:
            raise ValueError("every_n_epochs must be positive.")
        self.preview, self.interval = preview, every_n_epochs
        self.first_epoch_only = first_epoch_only
        self.last_epoch = last_epoch
        self.after_epoch_callbacks = after_epoch_callbacks
        self.include_intermediate = include_intermediate
        if epochs is not None:
            if isinstance(epochs, str):
                if epochs not in ("first_last", "first", "last", "all"):
                    raise ValueError("Unknown preview epoch selection.")
            elif isinstance(epochs, int) and not isinstance(epochs, bool):
                if epochs < 1:
                    raise ValueError("Preview interval must be positive.")
            elif isinstance(epochs, (list, tuple)):
                if not epochs or any(type(i) is not int or i < 1 for i in epochs):
                    raise ValueError("Preview epochs must be positive integers.")
            else:
                raise ValueError("Invalid preview epoch selection.")
        self.epochs = epochs
        if epochs is not None:
            self.after_epoch_callbacks = True

    # The display mode does not change the state needed to resume training.
    def configuration(self): return {"interval": self.interval}

    def _show(self, model, epoch):
        modes = [(module, module.training) for module in model.modules()]
        try:
            model.eval()
            self.preview(model, epoch)
        finally:
            for module, training in modes:
                module.training = training

    def on_epoch_end(self, trainer, logs):
        if not self.after_epoch_callbacks:
            self._show_epoch(trainer, logs)

    def on_epoch_complete(self, trainer, logs):
        if self.after_epoch_callbacks:
            self._show_epoch(trainer, logs)

    def _show_epoch(self, trainer, logs):
        epoch = logs["epoch"]
        if self.epochs is not None:
            first = epoch == trainer.first_epoch
            last = epoch == trainer.target_epochs or trainer.stop_training
            mode = self.epochs
            if isinstance(mode, str):
                show = (mode == "all" or mode == "first_last" and (first or last)
                        or mode == "first" and first or mode == "last" and last)
            elif isinstance(mode, int):
                show = epoch % mode == 0
            else:
                show = epoch in mode
            if show:
                self._show(trainer.model, epoch)
            return
        if self.last_epoch is not None:
            show = (epoch == 1 or epoch == self.last_epoch or trainer.stop_training
                    or (self.include_intermediate and epoch % self.interval == 0))
        else:
            show = epoch == 1 or (not self.first_epoch_only and epoch % self.interval == 0)
        if show:
            self._show(trainer.model, epoch)

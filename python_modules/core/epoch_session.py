"""Reusable callback and epoch-boundary persistence for custom task loops."""
from contextlib import contextmanager
from time import perf_counter
from uuid import uuid4
from .callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
from .checkpoint import (archive_previous_latest, capture_rng, restore_rng,
                         experiment_signature, read_training_state, save_epoch_checkpoint)

from .training_config import checkpoint_locations, selection_options


class EpochSession:
    def __init__(self, model, optimizer, rng, path, configuration, *, monitor,
                 log_keys, resume=False, callbacks=(), early_stopping=None,
                 reduce_lr=None, save_every=1, keep=1, scaler=None, extra=None,
                 verbose=True, mode="max", loaders=(), csv_logger=True,
                 restore_best=True, experiment_name=None, resume_from=None, settings=None):
        if save_every < 1 or keep < 1:
            raise ValueError("save_every and keep must be positive.")
        self.model, self.optimizer, self.rng = model, optimizer, rng
        self.path, configured_source = checkpoint_locations(
            path, {**(settings or {}), "resume_training": resume}
        )
        if resume_from is None:
            resume_from = configured_source
        if resume and self.path is None:
            raise ValueError("Resume requires a local checkpoint path.")
        self.scaler, self.extra = scaler, extra or {}
        self.verbose, self.stop_training = verbose, False
        self.loaders = tuple(loaders)
        self.log_keys = set(log_keys) | {"epoch", "lr", "elapsed_seconds"}
        self.history = []
        self.experiment_name = experiment_name
        self.run_id = uuid4().hex
        self.global_step = 0
        self.steps_since_resume = 0
        monitor, mode = selection_options(settings or {}, monitor, mode, self.log_keys)
        callbacks = list(callbacks)
        selectors = [c for c in callbacks if isinstance(c, ModelCheckpoint)]
        if len(selectors) > 1:
            raise ValueError("Use one checkpoint selector per experiment.")
        if selectors:
            self.best = selectors[0]
            if (self.best.monitor, self.best.mode, self.best.restore_best) != (monitor, mode, restore_best):
                raise ValueError("Checkpoint callback differs from the task selection protocol.")
            self.callbacks = [self.best, *[c for c in callbacks if c is not self.best]]
        else:
            self.best = ModelCheckpoint(monitor, mode=mode, restore_best=restore_best)
            self.callbacks = [self.best, *callbacks]
        self.display_every = int((settings or {}).get("display_every", 1))
        if self.display_every < 1:
            raise ValueError("display_every must be positive.")
        self.report_epoch = True
        if early_stopping is not None:
            self.callbacks.append(EarlyStopping(**dict({"monitor":monitor,"mode":mode}, **early_stopping)))
        if reduce_lr is not None:
            self.callbacks.append(ReduceLROnPlateau(**dict({"monitor":monitor,"mode":mode}, **reduce_lr)))
        if self.path and csv_logger and not any(isinstance(c, CSVLogger) for c in self.callbacks):
            self.callbacks.append(CSVLogger(self.path.with_suffix(".csv")))
        self.signature = experiment_signature({"experiment":configuration,
            "callbacks":[(type(c).__module__,type(c).__qualname__,c.configuration()) for c in self.callbacks]})
        self.save_every, self.keep = save_every, keep
        for c in self.callbacks: c.on_fit_begin(self)
        if resume_from is not None and not resume:
            raise ValueError("Enable resume to load a separate checkpoint source.")
        if resume:
            saved = read_training_state(
                resume_from if resume_from is not None else self.path, self.signature,
                required_keys=("model", "optimizer", "scaler", "callbacks", "extra",
                               "stop_training", "history", "rng", "sampling_rng"),
            )
            if (self.scaler is None) != (saved["scaler"] is None):
                raise ValueError("Checkpoint precision scaler layout differs.")
            self.global_step = saved.get("global_step")
            self.steps_since_resume = saved.get("steps_since_resume", 0)
            if len(saved["callbacks"]) != len(self.callbacks) or set(saved["extra"]) != set(self.extra):
                raise ValueError("Checkpoint callback or auxiliary state layout differs.")
            self.run_id = saved.get("run_id", self.run_id)
            self.model.load_state_dict(saved["model"])
            self.optimizer.load_state_dict(saved["optimizer"])
            if scaler is not None: scaler.load_state_dict(saved["scaler"])
            for name, obj in self.extra.items(): obj.load_state_dict(saved["extra"][name])
            for c,state in zip(self.callbacks,saved["callbacks"]): c.load_state_dict(state)
            self.history = saved["history"]
            self.stop_training = saved["stop_training"]
            self.rng.bit_generator.state = saved["sampling_rng"]
            restore_rng(saved["rng"], self.loaders)
        elif self.path:
            archive_previous_latest(self.path)
        for callback in self.callbacks:
            with self._preserve_rng():
                callback.on_fit_ready(self)

    @contextmanager
    def _preserve_rng(self):
        random_state = capture_rng(self.loaders)
        sampling = self.rng.bit_generator.state
        try:
            yield
        finally:
            restore_rng(random_state, self.loaders)
            self.rng.bit_generator.state = sampling

    def epochs(self, total):
        if total < 1 or total < len(self.history):
            raise ValueError("Total epochs must be positive and at least the saved epoch.")
        import torch
        self.first_epoch = len(self.history) + 1
        self.target_epochs = total

        def count_step(optimizer, args, kwargs):
            self.steps_since_resume += 1
            if self.global_step is not None:
                self.global_step += 1

        optimizers = [self.optimizer, *(obj for obj in self.extra.values()
                                        if isinstance(obj, torch.optim.Optimizer))]
        handles = [opt.register_step_post_hook(count_step) for opt in dict.fromkeys(optimizers)]
        try:
            for epoch in range(len(self.history) + 1, total + 1):
                if self.stop_training:
                    break
                self._epoch_start = perf_counter()
                self._epoch_lr = float(self.optimizer.param_groups[0]["lr"])
                yield epoch
        finally:
            for handle in handles:
                handle.remove()

    def record(self, logs, total):
        logs = dict(logs)
        if logs["epoch"] != len(self.history) + 1:
            raise ValueError("Epoch logs must be contiguous.")
        logs.setdefault("lr", self._epoch_lr)
        logs.setdefault("elapsed_seconds", perf_counter() - self._epoch_start)
        if self.global_step is None:
            logs.setdefault("optimizer_steps_since_legacy_checkpoint", self.steps_since_resume)
        else:
            logs.setdefault("optimizer_steps", self.global_step)
        self.history.append(logs)
        self.report_epoch = (logs["epoch"] == self.first_epoch or logs["epoch"] == total
                             or logs["epoch"] % self.display_every == 0)
        if self.verbose and self.report_epoch:
            label = self.experiment_name or logs.get("model") or type(self.model).__name__
            values = " | ".join(
                f"{key}: {value:.5g}" for key, value in logs.items()
                if key != "epoch" and isinstance(value, (int, float))
            )
            print(f"{label} | Epoch {logs['epoch']}/{total} | {values}", flush=True)
        for callback in self.callbacks:
            with self._preserve_rng():
                callback.on_epoch_end(self, logs)
        # Reporting hooks can inspect the final stop decision before weights are restored.
        for callback in self.callbacks:
            complete = getattr(callback, "on_epoch_complete", None)
            if complete is not None:
                with self._preserve_rng():
                    complete(self, logs)
        if self.path and (logs["epoch"] % self.save_every == 0 or logs["epoch"] == total or self.stop_training):
            payload = dict(version=1,signature=self.signature,run_id=self.run_id,epoch=logs["epoch"],history=self.history,
                global_step=self.global_step,steps_since_resume=self.steps_since_resume,
                model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),
                scaler=self.scaler.state_dict() if self.scaler is not None else None,
                extra={k:v.state_dict() for k,v in self.extra.items()},
                callbacks=[c.state_dict() for c in self.callbacks],stop_training=self.stop_training,
                rng=capture_rng(self.loaders),sampling_rng=self.rng.bit_generator.state)
            save_epoch_checkpoint(payload, self.path, keep=self.keep)

    def finish(self):
        for c in self.callbacks: c.on_fit_end(self)
        return self.best.best_epoch

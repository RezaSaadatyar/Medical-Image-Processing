"""Reusable callback and epoch-boundary persistence for custom task loops."""
from pathlib import Path
from core.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
from core.checkpoint import atomic_torch_save, capture_rng, restore_rng, experiment_signature, read_training_state

class EpochSession:
    def __init__(self, model, optimizer, rng, path, configuration, *, monitor,
                 log_keys, resume=False, callbacks=(), early_stopping=None,
                 reduce_lr=None, save_every=1, keep=1, scaler=None, extra=None,
                 verbose=True, mode="max", loaders=()):
        if save_every < 1 or keep < 1:
            raise ValueError("save_every and keep must be positive.")
        self.model, self.optimizer, self.rng = model, optimizer, rng
        self.path = Path(path) if path is not None else None
        if resume and self.path is None:
            raise ValueError("Resume requires a local checkpoint path.")
        self.scaler, self.extra = scaler, extra or {}
        self.verbose, self.stop_training = verbose, False
        self.loaders = tuple(loaders)
        self.log_keys, self.history = set(log_keys), []
        self.best = ModelCheckpoint(monitor, mode=mode)
        self.callbacks = [self.best, *callbacks]
        if early_stopping is not None:
            self.callbacks.append(EarlyStopping(**dict({"monitor":monitor,"mode":mode}, **early_stopping)))
        if reduce_lr is not None:
            self.callbacks.append(ReduceLROnPlateau(**dict({"monitor":monitor,"mode":mode}, **reduce_lr)))
        if self.path:
            self.callbacks.append(CSVLogger(self.path.with_suffix(".csv")))
        self.signature = experiment_signature({"experiment":configuration,
            "callbacks":[(type(c).__module__,type(c).__qualname__,c.configuration()) for c in self.callbacks]})
        self.save_every, self.keep = save_every, keep
        for c in self.callbacks: c.on_fit_begin(self)
        if resume:
            saved = read_training_state(self.path, self.signature)
            self.model.load_state_dict(saved["model"])
            self.optimizer.load_state_dict(saved["optimizer"])
            if scaler is not None: scaler.load_state_dict(saved["scaler"])
            for name, obj in self.extra.items(): obj.load_state_dict(saved["extra"][name])
            for c,state in zip(self.callbacks,saved["callbacks"]): c.load_state_dict(state)
            self.history = saved["history"]
            self.stop_training = saved["stop_training"]
            self.rng.bit_generator.state = saved["sampling_rng"]
            restore_rng(saved["rng"], self.loaders)
        # Preview callbacks must not influence training random streams.
        random_state, sampling = capture_rng(self.loaders), self.rng.bit_generator.state
        for c in self.callbacks: c.on_fit_ready(self)
        restore_rng(random_state, self.loaders); self.rng.bit_generator.state = sampling

    def epochs(self, total):
        if total < len(self.history): raise ValueError("Total epochs precede checkpoint.")
        if not self.stop_training:
            yield from range(len(self.history)+1,total+1)

    def record(self, logs, total):
        self.history.append(logs)
        if self.verbose:
            print(f"Epoch {logs['epoch']}/{total} | " + " | ".join(
                f"{k}: {v:.5g}" for k,v in logs.items() if k != "epoch" and isinstance(v,(int,float))), flush=True)
        for c in self.callbacks:
            state, sampling = capture_rng(self.loaders), self.rng.bit_generator.state
            c.on_epoch_end(self,logs)
            restore_rng(state, self.loaders); self.rng.bit_generator.state = sampling
        if self.path and (logs["epoch"] % self.save_every == 0 or logs["epoch"] == total or self.stop_training):
            payload = dict(version=1,signature=self.signature,epoch=logs["epoch"],history=self.history,
                model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),
                scaler=self.scaler.state_dict() if self.scaler is not None else None,
                extra={k:v.state_dict() for k,v in self.extra.items()},
                callbacks=[c.state_dict() for c in self.callbacks],stop_training=self.stop_training,
                rng=capture_rng(self.loaders),sampling_rng=self.rng.bit_generator.state)
            atomic_torch_save(payload,self.path)
            if self.keep > 1:
                atomic_torch_save(payload,self.path.with_name(f"{self.path.stem}.epoch_{logs['epoch']:06d}.pt"))
                for old in sorted(self.path.parent.glob(f"{self.path.stem}.epoch_*.pt"))[:-self.keep+1]:
                    old.unlink()

    def finish(self):
        for c in self.callbacks: c.on_fit_end(self)
        return self.best.best_epoch

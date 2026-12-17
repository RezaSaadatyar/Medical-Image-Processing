"""Externally selectable settings for the shared classification training adapter."""
from dataclasses import dataclass
from pathlib import Path

DEFAULT_METRICS = ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
                   "macro_f1", "macro_specificity", "macro_auroc",
                   "macro_average_precision_present", "mcc")


@dataclass(frozen=True)
class TrainingOptions:
    metrics: tuple[str, ...] = DEFAULT_METRICS
    best_checkpoint: bool = True
    monitor: str = "val_macro_f1"
    monitor_mode: str = "max"
    early_stopping: bool = False
    patience: int = 3
    lr_scheduler: bool = False
    lr_factor: float = .5
    lr_patience: int = 2
    csv_logger: bool = True
    preview: bool = True
    preview_every: int = 4
    preview_samples: int = 8
    preview_seed: int = 17
    preview_dir: str | None = None
    mixed_precision: bool = False
    gradient_clip: float | None = None
    save_resume: bool = True
    resume_training: bool = False
    checkpoint_dir: str | None = None
    resume_from: str | None = None
    checkpoint_every: int = 1
    checkpoint_keep: int = 1
    benchmark: bool = True
    verbose: int = 1
    display_every: int = 1
    display_first_epoch: bool = True
    display_last_epoch: bool = True
    progress_bar: bool = False
    batch_display_every: int = 0
    preview_intermediate: bool = False
    early_monitor: str | None = None
    early_mode: str | None = None
    early_min_delta: float = 0.0
    lr_monitor: str = "val_loss"
    lr_mode: str = "min"
    min_lr: float = 0.0

    @classmethod
    def from_callbacks(cls, callbacks, **settings):
        """Select named callbacks while keeping their implementation in training.py."""
        fields = {
            "best_checkpoint": "best_checkpoint",
            "early_stopping": "early_stopping",
            "lr_scheduler": "lr_scheduler",
            "csv_logger": "csv_logger",
            "prediction_preview": "preview",
        }
        selected = set(callbacks)
        if unknown := selected - fields.keys():
            raise ValueError(f"Unknown callbacks: {', '.join(sorted(unknown))}")
        return cls(**{field: name in selected for name, field in fields.items()}, **settings)

    def validate(self):
        if self.verbose not in (0, 1, 2) or self.display_every < 1 or self.batch_display_every < 0:
            raise ValueError("Invalid reporting settings.")
        if self.resume_from is not None and not self.resume_training:
            raise ValueError("Enable resume_training to load resume_from.")
        if self.checkpoint_dir is not None and not self.save_resume:
            raise ValueError("Enable save_resume to use checkpoint_dir.")
        if self.resume_training and not self.save_resume:
            raise ValueError("Enable save_resume to resume training.")
        if self.preview_samples < 1 or self.preview_every < 1 or self.checkpoint_every < 1 or self.checkpoint_keep < 1:
            raise ValueError("Preview and checkpoint frequencies must be positive.")
        if self.benchmark and (not self.best_checkpoint or self.early_stopping or
                self.lr_scheduler or self.mixed_precision or self.gradient_clip is not None or
                self.monitor != "val_macro_f1" or self.monitor_mode != "max" or
                "macro_f1" not in self.metrics):
            raise ValueError("Changed training/selection protocol requires benchmark=False.")

    def directories(self, output_dir, checkpoint_dir, stage):
        self.validate()
        output_dir, checkpoint_dir = Path(output_dir), Path(checkpoint_dir)
        if stage not in (2, 3, 4) and not self.benchmark:
            output_dir = output_dir / f"exploratory_nb{stage:02d}"
            checkpoint_dir = checkpoint_dir / f"exploratory_nb{stage:02d}"
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        return output_dir, checkpoint_dir

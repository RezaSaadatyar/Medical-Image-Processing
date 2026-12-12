"""Shared settings for task-specific training adapters."""


def experiment_options(defaults, overrides, name, **task_defaults):
    """Apply method defaults and then the user's per-experiment overrides."""
    return {**defaults, **task_defaults, **overrides.get(name, {})}


def make_optimizer(parameters, *, name, lr, kwargs=None, weight_decay=None):
    """Construct a supported optimizer with explicit project defaults."""
    from torch import optim

    choices = {"adam": optim.Adam, "adamw": optim.AdamW, "sgd": optim.SGD}
    key = name.lower()
    if key not in choices:
        raise ValueError(f"Unknown optimizer {name!r}. Choose from {', '.join(choices)}.")
    options = dict(kwargs or {})
    if weight_decay is not None:
        options.setdefault("weight_decay", weight_decay)
    return choices[key](parameters, lr=lr, **options)


def training_arguments(name, *, defaults, overrides, checkpoint_dir, output_dir,
                       checkpoint_suffix="_latest.pt", output_key="output_dir",
                       **task_defaults):
    """Bind notebook settings, checkpoint, and output location for one experiment."""
    return {
        "options": experiment_options(defaults, overrides, name, **task_defaults),
        "checkpoint": checkpoint_dir / f"{name}{checkpoint_suffix}",
        output_key: output_dir,
        "tag": name,
    }


def preview_indices(size, *, count=1, seed=None):
    """Pick fixed development examples without consuming training RNG."""
    if not 0 <= count <= size:
        raise ValueError("preview_count must be between zero and the validation size.")
    if seed is None:
        return list(range(count))
    from random import Random
    return Random(seed).sample(range(size), count)


def selection_options(config, default_monitor, default_mode, log_keys):
    """Resolve and validate the checkpoint selection metric for a task."""
    monitor = config.get("monitor", default_monitor)
    mode = config.get("monitor_mode", config.get("mode", default_mode))
    if not isinstance(monitor, str) or not monitor.startswith("val_") or monitor not in log_keys:
        choices = ", ".join(sorted(key for key in log_keys if key.startswith("val_")))
        raise ValueError(f"Validation monitor {monitor!r} is unavailable. Choose from: {choices}.")
    if mode not in {"min", "max"}:
        raise ValueError("monitor_mode must be 'min' or 'max'.")
    return monitor, mode


def checkpoint_locations(default_latest, config):
    """Resolve the write location and an optional trusted continuation source."""
    from pathlib import Path

    latest = Path(default_latest) if default_latest is not None else None
    directory = config.get("checkpoint_dir")
    if directory is not None:
        if latest is None:
            raise ValueError("A default checkpoint name is required with checkpoint_dir.")
        latest = Path(directory) / latest.name
    source = config.get("resume_from")
    if source is not None and not config.get("resume_training", False):
        raise ValueError("Enable resume_training to load resume_from.")
    return latest, Path(source) if source is not None else None


def preview_examples(size, config, output_dir, *, default_count=1):
    """Resolve fixed development indices and the optional figure directory."""
    from pathlib import Path

    every = config.get("preview_every", 1)
    count = config.get("preview_count", min(default_count, size))
    if every < 0:
        raise ValueError("preview_every must be nonnegative.")
    if not every or not count:
        return [], None
    indices = preview_indices(size, count=count, seed=config.get("preview_seed"))
    directory = config.get("preview_dir", output_dir)
    if directory is not None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
    return indices, directory


def training_identity_options(config, *, exclude=()):
    """Keep scientific settings separate from filesystem and reporting settings."""
    operational = {
        "epochs", "callbacks", "resume_training", "resume_from", "checkpoint_dir",
        "checkpoint_every", "checkpoint_keep", "verbose", "preview_dir",
    }
    return {key: value for key, value in config.items()
            if key not in operational and key not in exclude}


def preview_path(directory, stem, epoch, *, index=None):
    """Use collision-free paths when showing more than one example."""
    suffix = "" if index is None else f"_{index:03d}"
    return directory / f"{stem}_preview_{epoch:03d}{suffix}.png" if directory is not None else None


def retain_epoch_previews(directory, stem, epochs, *, indices=(None,), output_dir=None):
    """Keep current previews in their chosen directory and clear stale stage copies."""
    from pathlib import Path

    prefix = f"{stem}_preview_"
    keep = {preview_path(Path("."), stem, epoch, index=index).name
            for epoch in epochs for index in indices}
    current = Path(directory).resolve() if directory is not None else None
    export = Path(output_dir).resolve() if output_dir is not None else None
    for folder in {current, export} - {None}:
        for path in folder.glob(f"{prefix}*.png"):
            pieces = path.stem.removeprefix(prefix).split("_")
            if ((folder != current or path.name not in keep) and len(pieces) in (1, 2)
                    and all(piece.isdecimal() for piece in pieces)):
                path.unlink(missing_ok=True)

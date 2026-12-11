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

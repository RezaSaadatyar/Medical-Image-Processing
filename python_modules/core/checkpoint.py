"""Trusted local, atomic, epoch-boundary training state persistence."""
from pathlib import Path
from uuid import uuid4
import hashlib
import json
import random
import numpy as np
import torch


def experiment_signature(configuration) -> str:
    """Stable fingerprint for JSON-compatible scientific configuration."""
    return hashlib.sha256(json.dumps(configuration, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def atomic_torch_save(payload, destination):
    """Replace a checkpoint only after a complete write."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _generators(loader):
    if loader is None:
        return {}
    if getattr(loader, "persistent_workers", False):
        raise ValueError("Epoch resume requires non-persistent DataLoader workers.")
    candidates = {"loader": getattr(loader, "generator", None),
                  "sampler": getattr(getattr(loader, "sampler", None), "generator", None),
                  "batch_sampler": getattr(getattr(getattr(loader, "batch_sampler", None),
                                    "sampler", None), "generator", None)}
    return {k: v for k, v in candidates.items() if isinstance(v, torch.Generator)}


def capture_rng(loaders):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loaders": [{k: g.get_state() for k, g in _generators(loader).items()}
                        for loader in loaders]}


def restore_rng(state, loaders):
    if len(state["loaders"]) != len(loaders):
        raise ValueError("Resume loader count changed.")
    for saved, loader in zip(state["loaders"], loaders):
        generators = _generators(loader)
        if set(saved) != set(generators):
            raise ValueError("Resume loader generators changed.")
        for key, value in saved.items():
            generators[key].set_state(value)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resume CUDA device count changed; start a new run.")
        torch.cuda.set_rng_state_all(state["cuda"])


def read_training_state(path, signature):
    """Only restore explicitly trusted, local checkpoints (pickle payload)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No latest training checkpoint: {path}. Disable resume for a fresh run.")
    try:
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["version"] != 1 or saved["signature"] != signature:
            raise ValueError("Checkpoint version or experiment configuration differs.")
        if saved["epoch"] < 1 or len(saved["history"]) != saved["epoch"]:
            raise ValueError("Incomplete training history.")
        if [row["epoch"] for row in saved["history"]] != list(range(1, saved["epoch"] + 1)):
            raise ValueError("Checkpoint history is not contiguous.")
        return saved
    except Exception as exc:
        raise ValueError(f"Cannot resume trusted checkpoint {path}: {exc}") from exc



def archive_previous_latest(path):
    """Keep the prior completed state when starting a new training run."""
    path = Path(path)
    if path.is_file():
        previous = path.with_name(path.name + ".previous")
        if previous.exists():
            previous = path.with_name(f"{path.name}.{uuid4().hex}.previous")
        path.replace(previous)


def array_identity(array):
    """Identify numeric or string arrays by shape, dtype, and ordered content."""
    value = np.ascontiguousarray(array)
    if value.dtype.hasobject:
        raise ValueError("Checkpoint identity requires typed arrays.")
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256": hashlib.sha256(memoryview(value).cast("B") if value.size else b"").hexdigest(),
    }

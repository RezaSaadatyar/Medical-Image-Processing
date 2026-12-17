# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Keep local training state beside output/ and preserve Colab storage paths."""

from pathlib import Path
import sys


_MODEL_SUFFIXES = {".pt", ".pth", ".joblib", ".ckpt", ".safetensors"}


def _flat_name(name):
    if not name or Path(name).name != name or "\\" in name or name in {".", ".."}:
        raise ValueError(f"Expected a single path component: {name!r}")
    return name


def prepare_checkpoint_dir(project, colab_dir, *, group=None):
    """Create the project checkpoint folder or reuse the study's Colab location."""
    if "google.colab" in sys.modules:
        folder = Path(colab_dir)
    else:
        folder = Path(project) / "checkpoints"
        if folder.is_symlink():
            raise ValueError("The project checkpoint directory must not be a symbolic link.")
        if group is not None:
            folder = folder / _flat_name(group)
            if folder.is_symlink():
                raise ValueError("The checkpoint group must not be a symbolic link.")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def stage_file(output_dir, name):
    """Route fitted models locally while keeping the Colab stage ZIP contract."""
    folder = Path(output_dir)
    name = _flat_name(str(name))
    if folder.name == "output" and Path(name).suffix.lower() in _MODEL_SUFFIXES:
        folder = prepare_checkpoint_dir(folder.parent, folder)
    return folder / name

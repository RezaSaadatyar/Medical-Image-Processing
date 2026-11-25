# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Register study imports and configure a safe Colab checkout."""

import sys
from pathlib import Path

# ======================== 01. Study Environment Setup ========================
def setup_colab(study: str, *, root=None, sync_mode="update") -> Path:
    """Return the checkout root; never reset, clean or overwrite local edits."""
    if Path(study).name != study or study in {"", ".", ".."}:
        raise ValueError("Use a direct study folder name.")
    root = Path(root or Path.cwd()).resolve()
    while not (root / "python_modules" / "core" / "__init__.py").is_file():
        if root.parent == root:
            raise FileNotFoundError("Open the repository root first.")
        root = root.parent
    if sync_mode not in {"update", "off"}:
        raise ValueError("sync_mode must be update or off.")
    if sync_mode == "update":
        from .repository_sync import sync_repository
        sync_repository(root)
    source = root / study / "code" / "src"
    if not source.is_dir():
        raise FileNotFoundError(f"Missing study source: {source}")
    for directory in (root / "python_modules", source):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    return root

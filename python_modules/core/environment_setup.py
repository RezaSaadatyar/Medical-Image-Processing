# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Set up repository imports for local and Google Colab environments."""

import sys
from pathlib import Path


# =========================== 01. Environment Setup ===========================
def setup_environment(
    study=None, *, root=None, sync_mode=None, module_refresh="auto",
    data_mode="reuse", expected_data_sha256=None,
):
    """Configure repository imports and environment settings.

    Git sync defaults to 'update' in Colab and 'off' locally.

    Args:
        study (str | None): Optional repository-relative subproject directory.
        root: Optional checkout path; otherwise search from the current folder.
        sync_mode: 'update', 'check' (fetch only), or 'off' (no hook/network).
        module_refresh: 'auto' for compatible project modules, or 'off'.
        data_mode: 'reuse' or 'verify' (with explicitly supplied hashes).
        expected_data_sha256: Trusted file hashes for 'verify'.

    In IPython, updates happen before the next cell, never during a running
    cell. Local edits are preserved; conflicting Git updates are deferred
    without stopping notebook execution. Existing models and unmanaged tables
    are not recomputed. The active
    commit and revision history are on shell._hmi_notebook_sync. Incompatible
    class and setup-controller changes require a fresh session.

    Returns:
        pathlib.Path: Absolute repository root path.
    """
    if sync_mode is None:
        sync_mode = "update" if "google.colab" in sys.modules else "off"
    if sync_mode not in {"update", "check", "off"}:
        raise ValueError("sync_mode must be 'update', 'check' or 'off'.")
    if module_refresh not in {"auto", "off"}:
        raise ValueError("module_refresh must be 'auto' or 'off'.")
    if data_mode not in {"reuse", "verify"}:
        raise ValueError("data_mode must be 'reuse' or 'verify'.")
    if study is not None and (
        not isinstance(study, str) or not study or study in {".", ".."}
        or Path(study).is_absolute() or any(part in {".", ".."} for part in study.split("/"))
        or "\\" in study
    ):
        raise ValueError("study must be a safe repository-relative folder.")
    root = Path(root or Path.cwd()).resolve()
    while not (
        (root / "requirements.txt").is_file()
        and (root / "python_modules" / "core" / "__init__.py").is_file()
    ):
        if root.parent == root:
            raise FileNotFoundError(
                "Repository not found. Clone it and change into its directory."
            )
        root = root.parent

    directories = [root / "python_modules"]
    if study is not None:
        source = root / study / "code" / "src"
        if not source.is_dir():
            raise FileNotFoundError(
                f"Study source directory not found: {source}"
            )
        directories.append(source)

    for directory in directories:
        path = str(directory)
        if path not in sys.path:
            sys.path.insert(0, path)

    from .repository_sync import _configure_notebook_sync, _verify_local_data
    _configure_notebook_sync(root, study, sync_mode=sync_mode,
                             module_refresh=module_refresh)
    if data_mode == "verify":
        _verify_local_data(root, expected_data_sha256)
    return root


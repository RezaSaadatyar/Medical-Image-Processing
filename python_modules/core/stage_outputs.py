# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Restore an explicitly named current-stage ZIP saved by a prior notebook.

Designed for independent notebook sessions: no historical-file search, recompute,
training, source download, or implicit replacement of existing result files.
"""
from __future__ import annotations

from pathlib import Path
from shutil import copyfileobj
from zipfile import ZipFile

from . import output_export
from .checkpoint_paths import stage_file


def ensure_stage_inputs(
    output_dir: str | Path, upstream_stage: int,
    required: tuple[str, ...], *, upload_dir: str | Path | None = None,
) -> list[Path]:
    """Reuse current files or restore one explicitly named prior-stage ZIP.

    In Colab, prefer the upstream ZIP over published examples. Local runs
    use ordinary project files and may import a manually supplied ZIP.
    ZIP members must be ordinary files with safe stage-prefixed flat paths.
    """
    folder = Path(output_dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    stage = f"{upstream_stage:02d}"
    for name in required:
        if Path(name).name != name or not name.startswith(stage + "_"):
            raise ValueError(f"Expected a flat stage-{stage} filename: {name}")
    required_paths = [stage_file(folder, name) for name in required]
    if all(p.is_file() for p in required_paths):
        return required_paths
    present = [p.name for p in folder.glob(f"{stage}_*") if p.is_file()]
    if present:
        raise RuntimeError(
            f"Incomplete stage {stage} output set: {present}. Do not mix "
            "partial results with an uploaded archive; inspect the files first."
        )
    run = output_export.colab_run(folder)
    if upload_dir is None:
        upload_dir = output_export.COLAB_DIR if run else output_export.REPO_ROOT.parent
    archive = Path(upload_dir) / output_export.stage_archive_name(
        run.project if run else folder.parent, upstream_stage
    )
    if not archive.is_file() and run is not None:
        # Copy, rather than link, published inputs so scientific cells can
        # safely modify their own working copies without changing the checkout.
        published = run.project / "output"
        sources = [p for p in published.glob(f"{stage}_*")
                   if p.is_file() and not p.is_symlink()]
        if not published.is_symlink() and set(required).issubset(p.name for p in sources):
            created = []
            try:
                for path in sources:
                    dest = folder / path.name
                    with path.open("rb") as source, dest.open("xb") as destination:
                        created.append(dest)
                        copyfileobj(source, destination)
            except BaseException:
                for path in created:
                    path.unlink(missing_ok=True)
                raise
            run.inputs.update(created)
            return required_paths
    if not archive.is_file():
        missing = [p.name for p in required_paths if not p.exists()]
        raise FileNotFoundError(
            f"Missing stage {stage} current outputs: {missing}. "
            f"Run Notebook {stage} or supply a matching archive at {archive}."
        )
    with ZipFile(archive) as zip_file:
        names = zip_file.namelist()
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate members in {archive}")
        for entry in zip_file.infolist():
            name = entry.filename
            if (
                entry.is_dir() or not name.startswith(stage + "_")
                or Path(name).name != name or "\\" in name
                or (entry.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError(f"Unsafe or unexpected stage ZIP member: {name}")
        if not set(required).issubset(names):
            raise ValueError(f"{archive} does not include all required stage files")
        # Validate destinations before writing; never replace an existing result.
        for entry in zip_file.infolist():
            dest = stage_file(folder, entry.filename)
            if dest.exists():
                raise FileExistsError(f"Refusing to overwrite current output: {dest}")
        created: list[Path] = []
        try:
            for entry in zip_file.infolist():
                dest = stage_file(folder, entry.filename)
                with dest.open("xb") as destination:
                    created.append(dest)
                    with zip_file.open(entry) as source:
                        # Stream large Notebook CSV files rather than holding them in RAM.
                        copyfileobj(source, destination, length=1024 * 1024)
        except BaseException:
            for path in created:
                path.unlink(missing_ok=True)
            raise
    if run is not None:
        run.inputs.update(created)
    return required_paths


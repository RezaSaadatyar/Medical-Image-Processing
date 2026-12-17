# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Keep flat outputs locally and publish a verified per-stage ZIP in Colab."""

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
from zipfile import ZIP_DEFLATED, ZipFile


REPO_ROOT = Path(__file__).resolve().parents[2]
COLAB_DIR = Path("/content")


@dataclass
class _ColabRun:
    project: Path
    inputs: set[Path] = field(default_factory=set)


# Only folders allocated by this kernel are eligible for cleanup.
_runs: dict[Path, _ColabRun] = {}


def colab_run(folder):
    """Look up the project and input copies for an active temporary folder."""
    return _runs.get(folder)


def _project_path(project):
    root = REPO_ROOT.resolve()
    project = (root / project).resolve()
    if project.parent != root and project != root / "medical_image_segmentation" / "pytorch":
        raise ValueError("Expected a project directory inside this repository.")
    return project


def prepare_output_dir(project):
    """Select the destination before any notebook cell writes a result."""
    project = _project_path(project)
    if "google.colab" in sys.modules:
        folder = Path(mkdtemp(prefix="mip-")).resolve()
        _runs[folder] = _ColabRun(project)
        return folder

    folder = project / "output"
    if folder.is_symlink():
        raise ValueError("The project output directory must not be a symbolic link.")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def stage_archive_name(project, stage):
    """Use the same archive name for export and subsequent input restoration."""
    name = project.name
    if name == "pytorch" and project.parent.name == "medical_image_segmentation":
        name = f"{project.parent.name}_{name}"
    return f"{name}_Notebook_{stage:02d}_Outputs.zip"


def _write_archive(selected, destination):
    """Keep the previous ZIP and all source files if writing or validation fails."""
    with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as stream:
        pending = Path(stream.name)
    try:
        with ZipFile(pending, "w", compression=ZIP_DEFLATED) as archive:
            for path in selected:
                archive.write(path, arcname=path.name)
        with ZipFile(pending) as archive:
            if archive.testzip() is not None:
                raise OSError("Output archive failed its integrity check.")
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)


def export_outputs(folder, stage, *, exploratory=False, exclude_prefixes=()):
    """Report local stage files or export only that stage from a Colab workspace."""
    if not re.fullmatch(r"[0-9]{1,2}", str(stage)) or not 1 <= int(stage) <= 99:
        raise ValueError("stage must be a notebook number from 01 to 99.")
    stage = int(stage)
    folder = (REPO_ROOT / folder).resolve()
    run = colab_run(folder)
    if run is None:
        if "google.colab" in sys.modules:
            raise ValueError("Run prepare_output_dir before exporting in Colab.")
        if folder.name != "output" or not folder.is_dir():
            raise ValueError("Expected an existing project output directory.")
        _project_path(folder.parent)

    if exploratory:
        folder = folder / f"exploratory_nb{stage:02d}"
        if folder.is_symlink():
            raise ValueError("Exploratory output must be a regular directory.")

    selected = sorted(
        path for path in folder.glob(f"{stage:02d}_*")
        if path.is_file() and not path.is_symlink() and not path.name.startswith(exclude_prefixes)
    )
    if not selected:
        raise FileNotFoundError(f"No files beginning with {stage:02d}_ in {folder}")

    if any("\\" in path.name for path in selected):
        raise ValueError("Stage output filenames must not contain backslashes.")

    if run is None:
        action = "saved"
        location = f"Output directory: {folder}"
    else:
        destination = COLAB_DIR / stage_archive_name(run.project, stage)
        if exploratory:
            destination = destination.with_name(destination.stem + "_Exploratory.zip")
        _write_archive(selected, destination)
        action = "packaged"
        location = f"Output archive: {destination}"

    print("-" * 72)
    print(f"Notebook {stage:02d}")
    print(f"Files {action}: {len(selected)}")
    for path in selected:
        print(f"  + {path.name}")
    print(location)

    if run is None or exploratory:
        return

    # Never remove another stage's original files, nested assets or the checkout.
    for path in run.inputs.union(selected):
        path.unlink(missing_ok=True)
    del _runs[folder]
    if not any(folder.iterdir()):
        folder.rmdir()

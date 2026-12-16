# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Export stage-specific notebook outputs locally or in Google Colab."""

import re
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


REPO_ROOT = Path(__file__).resolve().parents[2]


# =============================== Output Export ===============================
# ======================= 01. Notebook Output Packaging =======================
def export_outputs(folder, stage):
    """Export notebook outputs to a ZIP archive.

    Args:
        folder (str | Path): Project-level output/ directory within the
            repository, supplied as a relative or absolute path.
        stage (str | int): Notebook number, e.g. "01" or 20.

    Returns:
        None. Print the archive path after export.

    Note:
        This selects flat files starting with "<stage>_", matching the ZIP
        restore contract. Nested assets and caches are not included. Any flat
        files from previous runs sharing that prefix are included; the function
        does not verify that they were created during the current run.
    """
    if (
        isinstance(stage, bool)
        or re.fullmatch(r"[0-9]{1,2}", str(stage)) is None
        or not 1 <= int(stage) <= 99
    ):
        raise ValueError("stage must be a notebook number from 01 to 99.")

    stage_id = f"{int(stage):02d}"
    root = REPO_ROOT.resolve()
    requested = Path(folder)
    output_dir = (
        requested if requested.is_absolute() else root / requested
    ).resolve()

    if (
        output_dir.name != "output"
        or not output_dir.is_relative_to(root) or output_dir.parent == root
        or (output_dir.parent.parent != root and output_dir.parent != root / "medical_image_segmentation" / "pytorch")
        or not output_dir.is_dir()
    ):
        raise ValueError(
            "folder must be an existing <project>/output directory "
            "inside this repository."
        )

    selected = sorted(
        path for path in output_dir.glob(f"{stage_id}_*")
        if path.is_file()
        and not path.is_symlink()
        and not any(
            part.startswith(".")
            for part in path.relative_to(output_dir).parts
        )
    )
    if not selected:
        raise FileNotFoundError(
            f"No flat files beginning with {stage_id}_ in {output_dir}"
        )

    if any("\\" in path.name for path in selected):
        raise ValueError("Stage output filenames must not contain backslashes.")

    # Keep the ZIP outside the repository, never in Git.
    export_dir = Path("/content") if "google.colab" in sys.modules else root.parent
    project = "_".join(output_dir.parent.relative_to(root).parts)
    archive_path = export_dir / f"{project}_Notebook_{stage_id}_Outputs.zip"
    with ZipFile(
        archive_path, mode="w", compression=ZIP_DEFLATED, allowZip64=True
    ) as archive:
        for path in selected:
            archive.write(path, arcname=path.relative_to(output_dir).as_posix())

    print("-" * 72)
    print(f"Notebook {stage_id}")
    print(f"Files packaged: {len(selected)}")
    for path in selected:
        print("  +", path.relative_to(output_dir).as_posix())
    print(f"Output archive: {archive_path}")


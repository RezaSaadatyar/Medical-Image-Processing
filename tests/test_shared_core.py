# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Regression tests for shared stage archives and safe synchronisation."""

from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from python_modules.core import output_export, repository_sync, stage_outputs
from python_modules.core.environment_setup import setup_environment
from python_modules.core.checkpoint_paths import prepare_checkpoint_dir, stage_file


@pytest.mark.parametrize("colab, requested, expected", [
    (False, None, "off"),
    (True, None, "update"),
    (False, "check", "check"),
    (True, "off", "off"),
])
def test_environment_sync_mode(tmp_path, monkeypatch, colab, requested, expected):
    """Respect explicit settings and choose a safe default for each runtime."""
    study = "medical_image_segmentation/pytorch"
    core = tmp_path / "python_modules" / "core"
    core.mkdir(parents=True)
    (core / "__init__.py").touch()
    (tmp_path / "requirements.txt").touch()
    source = tmp_path / study / "code" / "src"
    source.mkdir(parents=True)
    monkeypatch.chdir(source)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    if colab:
        monkeypatch.setitem(sys.modules, "google.colab", object())
    else:
        monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    configure = Mock()
    monkeypatch.setattr(repository_sync, "_configure_notebook_sync", configure)

    assert setup_environment(study, sync_mode=requested) == tmp_path
    assert str(source) in sys.path
    configure.assert_called_once_with(tmp_path, study, sync_mode=expected, module_refresh="auto")


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    root = tmp_path / "repository"
    content = tmp_path / "content"
    root.mkdir()
    content.mkdir()
    monkeypatch.setattr(output_export, "REPO_ROOT", root)
    monkeypatch.setattr(output_export, "COLAB_DIR", content)
    monkeypatch.setattr(output_export, "_runs", {})
    monkeypatch.setattr(output_export, "mkdtemp", lambda **kw: mkdtemp(dir=tmp_path, **kw))
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    return root, content


@pytest.mark.parametrize("colab", [False, True])
def test_export_lists_stage_files_in_order(runtime, monkeypatch, capsys, colab):
    root, content = runtime
    if colab:
        monkeypatch.setitem(sys.modules, "google.colab", object())
    folder = output_export.prepare_output_dir(root / "study")
    for name in ("06_scores.csv", "05_previous.csv", "06_example.png"):
        (folder / name).touch()
    (folder / "06_nested").mkdir()

    output_export.export_outputs(folder, 6)
    archive = content / "study_Notebook_06_Outputs.zip"
    assert capsys.readouterr().out.splitlines() == [
        "-" * 72,
        "Notebook 06",
        "Files packaged: 2" if colab else "Files saved: 2",
        "  + 06_example.png",
        "  + 06_scores.csv",
        f"Output archive: {archive}" if colab else f"Output directory: {folder}",
    ]


@pytest.mark.parametrize("study", ["study", "medical_image_segmentation/pytorch"])
def test_local_outputs_are_plain_files(runtime, study, capsys):
    root, content = runtime
    folder = output_export.prepare_output_dir(root / study)
    assert folder == root / study / "output"
    (folder / "01_data.csv").write_text("local")
    output_export.export_outputs(folder, 1)
    assert f"Output directory: {folder}" in capsys.readouterr().out
    assert not list(root.parent.rglob("*.zip"))
    assert stage_outputs.ensure_stage_inputs(folder, 1, ("01_data.csv",))[0].read_text() == "local"


@pytest.mark.parametrize("study", ["study", "medical_image_segmentation/pytorch"])
def test_colab_stage_zip_round_trip(runtime, monkeypatch, study):
    root, content = runtime
    monkeypatch.setitem(sys.modules, "google.colab", object())
    project = root / study
    folder = output_export.prepare_output_dir(project)
    (folder / "01_data.csv").write_text("first")
    output_export.export_outputs(folder, 1)
    archive = content / f"{study.replace('/', '_')}_Notebook_01_Outputs.zip"
    with ZipFile(archive) as zipped:
        assert zipped.namelist() == ["01_data.csv"]
        assert zipped.read("01_data.csv") == b"first"
    assert not folder.exists()
    assert not (project / "output").exists()

    folder = output_export.prepare_output_dir(project)
    restored, = stage_outputs.ensure_stage_inputs(folder, 1, ("01_data.csv",))
    assert restored.read_text() == "first"
    (folder / "02_result.csv").write_text("second")
    output_export.export_outputs(folder, 2)
    with ZipFile(content / f"{study.replace('/', '_')}_Notebook_02_Outputs.zip") as zipped:
        assert zipped.namelist() == ["02_result.csv"]
    assert archive.exists() and not folder.exists()
    assert not (project / "output").exists()


def test_colab_preserves_checkout_and_unrelated_files(runtime, monkeypatch):
    root, content = runtime
    monkeypatch.setitem(sys.modules, "google.colab", object())
    project = root / "study"
    published = project / "output"
    published.mkdir(parents=True)
    (published / "01_table.csv").write_text("original")
    (published / "02_old.csv").write_text("previous")
    folder = output_export.prepare_output_dir(project)
    restored, = stage_outputs.ensure_stage_inputs(folder, 1, ("01_table.csv",))
    restored.write_text("working copy")
    (folder / "02_new.csv").write_text("new")
    (folder / "03_other.csv").touch()
    output_export.export_outputs(folder, 2)
    assert (published / "01_table.csv").read_text() == "original"
    assert (published / "02_old.csv").read_text() == "previous"
    assert (folder / "03_other.csv").exists()
    with ZipFile(content / "study_Notebook_02_Outputs.zip") as zipped:
        assert zipped.namelist() == ["02_new.csv"]


def test_failed_colab_export_keeps_files_and_previous_archive(runtime, monkeypatch):
    root, content = runtime
    monkeypatch.setitem(sys.modules, "google.colab", object())
    folder = output_export.prepare_output_dir(root / "study")
    (folder / "01_data.csv").write_text("retry")
    previous = content / "study_Notebook_01_Outputs.zip"
    previous.write_bytes(b"previous")
    monkeypatch.setattr(ZipFile, "testzip", lambda self: "01_data.csv")
    with pytest.raises(OSError, match="integrity"):
        output_export.export_outputs(folder, 1)
    assert previous.read_bytes() == b"previous"
    assert (folder / "01_data.csv").read_text() == "retry"
    assert list(content.iterdir()) == [previous]


@pytest.mark.skipif(Path("a\\b").name != "a\\b", reason="POSIX filename case")
def test_stage_zip_rejects_backslash_filename(tmp_path, monkeypatch):
    """Do not produce an archive that the restore helper must reject."""
    root = tmp_path / "repository"
    folder = root / "study" / "output"
    folder.mkdir(parents=True)
    monkeypatch.setattr(output_export, "REPO_ROOT", root)
    (folder / "01_bad\\name.csv").write_text("data", encoding="utf-8")
    with pytest.raises(ValueError, match="backslashes"):
        output_export.export_outputs(folder, 1)


def _git(path, *args):
    return subprocess.check_output(
        ["git", "-C", str(path), *args], text=True,
        stderr=subprocess.STDOUT,
    ).strip()


def test_quiet_sync_reports_deferred_conflict(tmp_path, capsys):
    """Keep local work and report a deferred update even in quiet mode."""
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-b", "main")
    _git(origin, "config", "user.name", "Synthetic test")
    _git(origin, "config", "user.email", "test@example.invalid")
    (origin / "source.txt").write_text("original", encoding="utf-8")
    _git(origin, "add", "source.txt")
    _git(origin, "commit", "-m", "Initial fixture")
    checkout = repository_sync.sync_repository(
        str(origin), parent=tmp_path / "clones",
    )
    baseline = _git(checkout, "rev-parse", "HEAD")
    (checkout / "source.txt").write_text("local", encoding="utf-8")
    (origin / "source.txt").write_text("upstream", encoding="utf-8")
    _git(origin, "commit", "-am", "Conflicting fixture")
    capsys.readouterr()

    repository_sync.sync_repository(
        str(origin), parent=checkout.parent, checkout_path=checkout,
        local_changes="preserve", quiet=True,
    )
    assert "Conflicting Git update deferred" in capsys.readouterr().out
    assert _git(checkout, "rev-parse", "HEAD") == baseline
    assert (checkout / "source.txt").read_text(encoding="utf-8") == "local"


@pytest.mark.parametrize("group", [None, "msd_lung"])
def test_checkpoint_location_by_runtime(runtime, monkeypatch, group):
    root, content = runtime
    project = root / "study"
    cache = content / "cache" / "legacy"
    local = prepare_checkpoint_dir(project, cache, group=group)
    assert local == project / "checkpoints" / (group or "")
    assert local.is_dir() and not cache.exists()
    monkeypatch.setitem(sys.modules, "google.colab", object())
    assert prepare_checkpoint_dir(root / "other", cache, group=group) == cache
    assert cache.is_dir() and not (root / "other").exists()


@pytest.mark.parametrize("name", ["../file.pt", "/file.pt", r"..\file.pt", ".."])
def test_reject_nested_checkpoint_names(tmp_path, name):
    with pytest.raises(ValueError):
        stage_file(tmp_path / "output", name)
    with pytest.raises(ValueError):
        prepare_checkpoint_dir(tmp_path, tmp_path / "cache", group=name)


def test_model_stage_handoff_between_runtimes(runtime, monkeypatch):
    root, content = runtime
    project = root / "study"
    required = ("04_scores.csv", "04_encoder.pt", "04_logistic.joblib")
    monkeypatch.setitem(sys.modules, "google.colab", object())
    folder = output_export.prepare_output_dir(project)
    for name in required:
        stage_file(folder, name).write_text(name)
    output_export.export_outputs(folder, 4)
    with ZipFile(content / output_export.stage_archive_name(project, 4)) as archive:
        assert set(archive.namelist()) == set(required)
    assert not project.exists()

    monkeypatch.delitem(sys.modules, "google.colab")
    folder = output_export.prepare_output_dir(project)
    paths = stage_outputs.ensure_stage_inputs(folder, 4, required, upload_dir=content)
    assert [path.read_text() for path in paths] == list(required)
    assert [path.parent.name for path in paths] == ["output", "checkpoints", "checkpoints"]
    assert stage_outputs.ensure_stage_inputs(folder, 4, required) == paths
    assert list(folder.iterdir()) == [paths[0]]


def test_import_preserves_existing_weights(runtime):
    root, content = runtime
    folder = output_export.prepare_output_dir(root / "study")
    weights = stage_file(folder, "01_net.pt")
    weights.write_bytes(b"existing")
    with ZipFile(content / output_export.stage_archive_name(folder.parent, 1), "w") as archive:
        archive.writestr("01_report.csv", "new")
        archive.writestr("01_net.pt", b"new")
    with pytest.raises(FileExistsError):
        stage_outputs.ensure_stage_inputs(folder, 1, ("01_report.csv",), upload_dir=content)
    assert weights.read_bytes() == b"existing"
    assert not (folder / "01_report.csv").exists()


@pytest.mark.parametrize("colab", [False, True])
def test_exploratory_export_is_separate(runtime, monkeypatch, capsys, colab):
    root, content = runtime
    if colab:
        monkeypatch.setitem(sys.modules, "google.colab", object())
    folder = output_export.prepare_output_dir(root / "study")
    (folder / "02_reference.csv").write_text("reference")
    custom = folder / "exploratory_nb02"
    custom.mkdir()
    (custom / "02_software.csv").write_text("current")
    (custom / "02_legacy.csv").write_text("old")
    output_export.export_outputs(folder, 2, exploratory=True, exclude_prefixes=("02_legacy",))
    report = capsys.readouterr().out
    assert "  + 02_software.csv" in report and "02_reference.csv" not in report
    assert (folder / "02_reference.csv").read_text() == "reference"
    if colab:
        with ZipFile(content / "study_Notebook_02_Outputs_Exploratory.zip") as archive:
            assert archive.namelist() == ["02_software.csv"]
    else:
        assert str(custom) in report and not list(content.iterdir())

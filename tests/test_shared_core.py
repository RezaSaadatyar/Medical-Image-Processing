# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Regression tests for shared stage archives and safe synchronisation."""

from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from python_modules.core import output_export, repository_sync, stage_outputs
from python_modules.core.environment_setup import setup_environment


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


@pytest.mark.parametrize("study", ["study", "medical_image_segmentation/pytorch"])
@pytest.mark.parametrize("colab", [False, True])
def test_stage_zip_round_trip(tmp_path, monkeypatch, capsys, study, colab):
    """Export and restore flat stage files using the runtime's default path."""
    root = tmp_path / "repository"
    folder = root / study / "output"
    folder.mkdir(parents=True)
    content = tmp_path / "content"
    content.mkdir()
    if colab:
        monkeypatch.setitem(sys.modules, "google.colab", object())
    else:
        monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    monkeypatch.setattr(output_export, "REPO_ROOT", root)

    def runtime_path(value):
        return content if str(value) == "/content" else Path(value)

    monkeypatch.setattr(output_export, "Path", runtime_path)
    monkeypatch.setattr(stage_outputs, "Path", runtime_path)
    (folder / "01_data.csv").write_text("x,1\n", encoding="utf-8")
    (folder / "02_other.csv").write_text("other", encoding="utf-8")
    nested = folder / "nested"
    nested.mkdir()
    (nested / "01_cache.csv").write_text("cache", encoding="utf-8")

    output_export.export_outputs(folder, 1)
    archive = (content if colab else tmp_path) / f"{study.replace('/', '_')}_Notebook_01_Outputs.zip"
    assert f"Output archive: {archive}" in capsys.readouterr().out
    with ZipFile(archive) as zipped:
        assert zipped.namelist() == ["01_data.csv"]

    (folder / "01_data.csv").unlink()
    restored = stage_outputs.ensure_stage_inputs(
        folder, 1, ("01_data.csv",),
    )
    assert restored[0].read_text(encoding="utf-8") == "x,1\n"
    assert (nested / "01_cache.csv").read_text(encoding="utf-8") == "cache"
    assert (folder / "02_other.csv").read_text(encoding="utf-8") == "other"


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

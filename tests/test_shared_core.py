# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Regression tests for shared stage archives and safe synchronisation."""

from pathlib import Path
import subprocess
from zipfile import ZipFile

import pytest

from python_modules.core import output_download, stage_outputs, repository_sync


def test_stage_zip_round_trip(tmp_path, monkeypatch):
    """Export flat stage files without including nested or unrelated assets."""
    root = tmp_path / "repository"
    folder = root / "study" / "output"
    folder.mkdir(parents=True)
    monkeypatch.setattr(output_download, "REPO_ROOT", root)
    monkeypatch.setattr(
        output_download, "Path",
        lambda value: tmp_path if str(value) == "/content" else Path(value),
    )
    (folder / "01_data.csv").write_text("x,1\n", encoding="utf-8")
    (folder / "02_other.csv").write_text("other", encoding="utf-8")
    nested = folder / "nested"
    nested.mkdir()
    (nested / "01_cache.csv").write_text("cache", encoding="utf-8")

    output_download.download_outputs_from_colab(folder, 1)
    archive = tmp_path / "study_Notebook_01_Outputs.zip"
    with ZipFile(archive) as zipped:
        assert zipped.namelist() == ["01_data.csv"]

    (folder / "01_data.csv").unlink()
    restored = stage_outputs.ensure_stage_inputs(
        folder, 1, ("01_data.csv",), upload_dir=tmp_path,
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
    monkeypatch.setattr(output_download, "REPO_ROOT", root)
    (folder / "01_bad\\name.csv").write_text("data", encoding="utf-8")
    with pytest.raises(ValueError, match="backslashes"):
        output_download.download_outputs_from_colab(folder, 1)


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

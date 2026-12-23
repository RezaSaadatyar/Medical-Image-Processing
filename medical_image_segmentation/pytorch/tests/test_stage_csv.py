"""Check CSV metadata and checkpoint handoffs without training models."""

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pytest

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY.parents[1] / "python_modules"))
sys.path.insert(0, str(STUDY / "code" / "src"))
from seg_csv import read_metadata, write_metadata
from seg_data import checkpoint_directory, restore_stage_weights


def test_nested_fit_and_overwrite(tmp_path):
    path = tmp_path / "02_model_config.csv"
    record = dict(tag="unet", epochs=12, selected_epoch=7, lr=0.001, enabled=True,
                  cases=["001", "a,b", "line\nbreak"], options={"a/b~": [None, {}, []]})
    write_metadata(path, [record])
    assert read_metadata(path) == [record]
    record["epochs"] = 50
    write_metadata(path, [record])
    assert read_metadata(path) == [record]
    with pytest.raises(TypeError):
        write_metadata(path, object())
    assert read_metadata(path) == [record]


def test_stage_one_methods(tmp_path):
    from seg_classical import CLASSICAL_METHODS, collect_classical_candidates, run_classical_candidate

    grid = [3, 16, 16]
    protocol = dict(profile="synthetic", source="phantom", shape=grid)
    image = np.zeros(grid)
    image[:, 4:12, 4:12] = 1
    cases = [("001", image, image > 0, np.eye(4))]
    masks = tmp_path / "cache"
    for method in (*CLASSICAL_METHODS, "active_contour"):
        settings = {"contour_iterations": 100} if method == "active_contour" else {}
        run_classical_candidate(tmp_path, protocol, cases, method, masks, tmp_path, settings)
    table, _ = collect_classical_candidates(protocol, cases, masks, tmp_path)
    config = read_metadata(tmp_path / "01_configuration.csv")
    assert config["protocol"] == protocol
    assert len(config["methods"]) == len(table) == 6
    assert config["methods"]["active_contour"]["settings"]["contour_iterations"] == 100
    assert {"dice", "iou", "precision", "recall", "hd95", "assd"} <= set(table)
    assert not list(tmp_path.glob("*.json"))


def test_import_and_paths(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    folder = checkpoint_directory(tmp_path, "msd")
    assert folder == tmp_path / "medical_image_segmentation/pytorch/checkpoints"
    assert checkpoint_directory(tmp_path, "msd_lung") == folder / "msd_lung"
    source, target = tmp_path / "source.pt", folder / "02_fcn.pt"
    target.write_bytes(b"old")
    record = {"checkpoint_sha256": sha256(b"new").hexdigest()}
    source.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        restore_stage_weights(source, target, record)
    assert target.read_bytes() == b"old"
    source.write_bytes(b"new")
    restore_stage_weights(source, target, record)
    assert target.read_bytes() == b"new"
    monkeypatch.setitem(sys.modules, "google.colab", object())
    assert checkpoint_directory(tmp_path, "msd") == tmp_path / "data/processed/mip03/msd/refactored_checkpoints"


def test_synthetic_cache_refreshes_on_seed_change(tmp_path):
    from seg_data import ensure_case

    cfg = dict(profile="synthetic", source="phantom", shape=[8, 16, 16], seed=17)
    before = ensure_case(tmp_path, cfg, "case_1")[0]
    cfg["seed"] = 18
    after = ensure_case(tmp_path, cfg, "case_1")[0]
    assert not np.array_equal(before, after)
    assert np.array_equal(after, ensure_case(tmp_path, cfg, "case_1")[0])

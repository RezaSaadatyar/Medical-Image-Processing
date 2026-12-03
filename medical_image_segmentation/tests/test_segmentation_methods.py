"""Focused synthetic checks; no real data downloads or training required."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "code" / "src"))
from seg_data import phantom, spacing_zyx, prepare_manifest, validate_manifest
from seg_metrics import binary_metrics, instance_metrics, probability_metrics
from seg_models import make_model, final_logits
from seg_losses import loss_value
from seg_training import specification, sample_batch, stack_slices
from seg_instances import synthetic_field, radial_targets, scribble_mask, boxes_from_instances
from seg_reliability import temperature_fit, component_size_detection

torch.set_num_threads(1)


def test_overlap_empty_and_physical_distance():
    a = np.zeros((8, 8), dtype=np.uint8)
    a[2:5, 2:5] = 1
    b = np.roll(a, 1, axis=1)
    out = binary_metrics(a, b, (2, 3))
    assert out["dice"] == pytest.approx(2 / 3)
    assert out["iou"] == pytest.approx(.5)
    assert out["hd95"] == pytest.approx(3)
    assert binary_metrics(a, a)["assd"] == 0
    empty = binary_metrics(a * 0, a * 0)
    assert np.isnan(empty["dice"]) and empty["empty_reference"]
    assert np.isnan(binary_metrics(a, a * 0)["hd95"])
    with pytest.raises(ValueError):
        binary_metrics(a, a, (0, 1))


def test_instance_assignment_and_calibration():
    a = np.array([[1, 1, 0], [0, 2, 2]])
    b = np.array([[8, 8, 0], [0, 9, 9]])
    m = instance_metrics(a, b)
    assert m["object_tp"] == 2 and m["panoptic_quality"] == 1
    assert instance_metrics(a, np.zeros_like(a))["object_fn"] == 2
    assert np.isnan(instance_metrics(a * 0, b * 0)["object_f1"])
    result, bins = probability_metrics([0, 1], [.1, .9])
    assert result["brier"] == pytest.approx(.01)
    assert sum(row[1] for row in bins) == 2


def test_split_and_geometry(tmp_path):
    manifest, cfg = prepare_manifest(tmp_path, "synthetic")
    assert len(manifest) == 30 and manifest.case_id.is_unique
    assert set(manifest.split) == {"train", "validation", "test"}
    validate_manifest(manifest, cfg)
    x, y, a = phantom("phantom_000", cfg["shape"])
    assert x.shape == y.shape == tuple(cfg["shape"])
    assert np.allclose(spacing_zyx(a), [2.5, 1.2, 1.2])
    assert np.array_equal(x, phantom("phantom_000", cfg["shape"])[0])
    assert np.array_equal(stack_slices(x, 0, "25d")[0], x[0])
    spec = specification("unet", mode="25d")
    xx, yy = sample_batch([("phantom_000", x, y, a)], spec, np.random.default_rng(2026))
    assert tuple(xx.shape) == (2, 3, 64, 64)
    assert tuple(yy.shape) == (2, 1, 64, 64)
    with pytest.raises(ValueError):
        validate_manifest(manifest.iloc[[0, 0]], cfg)


@pytest.mark.parametrize("name", ["fcn", "unet", "unet_no_skip", "resunet",
                                 "attention_unet", "resunetpp", "resunetpp_no_aspp",
                                 "unetpp", "unetpp_no_ds"])
def test_2d_architectures(name):
    model = make_model({"model": name, "mode": "2d", "width": 4})
    x = torch.rand(1, 1, 32, 32)
    output = model(x)
    assert final_logits(output).shape == x.shape
    loss = loss_value(output, torch.zeros_like(x))
    loss.backward()
    assert torch.isfinite(loss)


@pytest.mark.parametrize("name", ["unet", "hybrid3d"])
def test_custom_volume_models(name):
    spec = {"model": name, "mode": "3d", "width": 4, "patch": [16, 16, 16]}
    with torch.no_grad():
        assert final_logits(make_model(spec)(torch.rand(1, 1, 16, 16, 16))).shape == (1, 1, 16, 16, 16)


def test_losses_and_sparse_labels():
    z = torch.randn(1, 1, 16, 16, requires_grad=True)
    y = torch.zeros_like(z)
    y[:, :, 4:10, 4:10] = 1
    assert torch.allclose(loss_value(z, y, "bce"), loss_value(z, y, "ce"))
    for kind in ("bce_dice", "dice", "tversky", "focal", "boundary"):
        loss = loss_value(z, y, kind)
        grad = torch.autograd.grad(loss, z, retain_graph=True)[0]
        assert torch.isfinite(loss) and torch.isfinite(grad).all()
    assert torch.isfinite(loss_value(z, y, "bce", valid=y.bool()))


def test_instance_teaching_and_component_proxy():
    image, labels = synthetic_field(1)
    assert image.shape == labels.shape
    obj, rays = radial_targets(labels)
    assert obj.shape == labels.shape and rays.shape == (16, *labels.shape)
    foreground, observed = scribble_mask(labels)
    assert foreground.shape == observed.shape == labels.shape
    assert np.asarray(observed).any()
    assert len(boxes_from_instances(labels)) == len(np.unique(labels[labels > 0]))
    truth = np.zeros((8, 8, 8), dtype=bool)
    truth[2:4, 2:4, 2:4] = True
    rows = component_size_detection(truth, truth, (2, 1, 1))
    assert len(rows) == 1 and rows[0]["detected"]
    assert rows[0]["reference_volume_mm3"] == 16
    assert temperature_fit([np.array([-2., 2.])], [np.array([0, 1])]) > 0


def test_classical_without_oracle():
    pytest.importorskip("maxflow")
    from seg_classical import classical_masks
    x = np.zeros((32, 32), dtype=float)
    x[8:24, 8:24] = .9
    masks, instances = classical_masks(x)
    assert len(masks) == 6 and instances.shape == x.shape
    assert all(m.shape == x.shape and np.isin(m, [0, 1]).all() for m in masks.values())


def test_monai_reconstruction():
    pytest.importorskip("monai")
    from monai.inferers import sliding_window_inference
    v = torch.rand(1, 1, 16, 24, 24)
    out = sliding_window_inference(v, (16, 16, 16), 1, lambda x: x, overlap=.25, mode="gaussian")
    assert torch.allclose(out, v, atol=1e-5)


@pytest.mark.parametrize("name", ["unetr", "swin_unetr"])
def test_optional_monai_architectures(name):
    pytest.importorskip("monai")
    pytest.importorskip("einops")
    spec = {"model": name, "mode": "3d", "patch": [32, 32, 32]}
    model = make_model(spec).eval()
    with torch.no_grad():
        y = model(torch.zeros(1, 1, 32, 32, 32))
    assert y.shape == (1, 1, 32, 32, 32)

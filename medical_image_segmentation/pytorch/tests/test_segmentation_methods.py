"""Focused synthetic checks; no real data downloads or training required."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import pandas as pd

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY.parents[1] / "python_modules"))
sys.path.insert(0, str(STUDY / "code" / "src"))
from seg_data import phantom, spacing_zyx, prepare_manifest, validate_manifest
from seg_metrics import binary_metrics, instance_metrics, probability_metrics
from seg_models import make_model, final_logits
from seg_losses import loss_value
import seg_training
from core.checkpoint import checkpoint_digest
from seg_training import specification, sample_batch, stack_slices
from seg_instances import synthetic_field, radial_targets, scribble_mask, boxes_from_instances
from seg_reliability import temperature_fit, component_size_detection

torch.set_num_threads(1)


def test_semantic_checkpoint_matches_record(tmp_path, monkeypatch):
    path = tmp_path / "candidate.pt"
    model = torch.nn.Linear(2, 2)
    torch.save(model.state_dict(), path)
    with path.open("rb") as stream:
        digest = checkpoint_digest(stream)
    monkeypatch.setattr(seg_training, "checkpoint_path", lambda *args: path)
    monkeypatch.setattr(seg_training, "make_model", lambda record: torch.nn.Linear(2, 2))
    manifest = pd.DataFrame({"case_id": ["case-1"], "split": ["validation"]})
    protocol = {"source": "synthetic", "shape": [4, 4, 4]}
    record = {
        "source": protocol["source"], "grid": protocol["shape"], "stage": 2, "tag": "candidate",
        "case_assignments": manifest.to_dict("records"), "checkpoint_sha256": digest,
    }
    restored = seg_training.load_candidate(tmp_path, manifest, protocol, record, "cpu")
    assert torch.equal(restored.weight, model.weight)
    with torch.no_grad():
        model.weight.add_(1)
    torch.save(model.state_dict(), path)
    with pytest.raises(ValueError, match="Checkpoint differs from the recorded fit"):
        seg_training.load_candidate(tmp_path, manifest, protocol, record, "cpu")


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
    reference = v.clone()
    out = sliding_window_inference(v, (16, 16, 16), 1, lambda x: x.clone(), overlap=.25, mode="gaussian")
    assert torch.equal(v, reference)
    assert torch.allclose(out, reference, rtol=0, atol=1e-5)


@pytest.mark.parametrize("name", ["unetr", "swin_unetr"])
def test_optional_monai_architectures(name):
    pytest.importorskip("monai")
    pytest.importorskip("einops")
    spec = {"model": name, "mode": "3d", "patch": [32, 32, 32]}
    model = make_model(spec).eval()
    with torch.no_grad():
        y = model(torch.zeros(1, 1, 32, 32, 32))
    assert y.shape == (1, 1, 32, 32, 32)


def test_exact_image_groups_and_native_reprojection():
    from seg_data import grouped_case_split, reproject_mask
    ids = ["a", "b", "c", "d", "e", "f"]
    groups = dict(zip(ids, ["same", "same", "c", "d", "e", "f"]))
    roles = grouped_case_split(ids, groups, 2026)
    assert roles["a"] == roles["b"]
    assert set(roles.values()) == {"train", "validation", "test"}
    assert roles == grouped_case_split(ids, groups, 2026)
    mask = np.zeros((9, 7, 5), dtype=np.uint8)
    mask[3:7, 2:5, 1:3] = 1
    affine = np.diag([1., 2., 3., 1.])
    np.testing.assert_array_equal(reproject_mask(mask, affine, (5, 7, 9), affine), mask)
    flipped = affine.copy()
    flipped[0, 0] = -1
    flipped[0, 3] = 4
    np.testing.assert_array_equal(reproject_mask(mask, affine, (5, 7, 9), flipped), mask[..., ::-1])
    coarse_affine = np.diag([2., 4., 6., 1.])
    coarse = mask[::2, ::2, ::2]
    restored = reproject_mask(coarse, coarse_affine, (5, 7, 9), affine)
    assert restored.shape == mask.shape and np.isin(restored, [0, 1]).all()
    shear = affine.copy()
    shear[0, 1] = .5
    with pytest.raises(ValueError):
        reproject_mask(mask, affine, (5, 7, 9), shear)


def test_grouped_manifest_and_paired_bootstrap():
    import pandas as pd
    from seg_reliability import paired_intervals
    groups = pd.DataFrame({"case_id": ["a", "b", "c", "d"],
                           "split": ["train", "test", "validation", "train"],
                           "source": "x", "target": "y", "exact_group": ["g", "g", "c", "d"]})
    with pytest.raises(ValueError, match="crossing"):
        validate_manifest(groups, {"source": "x", "target": "y"})
    rows = []
    for case, group, change in (("a", "g", .2), ("b", "g", .2), ("c", "h", 0.)):
        for name, value in (("base", .5), ("new", .5+change)):
            rows.append({"case_id": case, "exact_group": group, "model": name,
                         "condition": "clean", "dice": value})
    result = paired_intervals(pd.DataFrame(rows), "base", draws=100).iloc[0]
    assert result.pairs == 3 and result.independent_groups == 2
    assert result.mean_dice_difference == pytest.approx(.1)


def test_native_surface_crop_preserves_physical_distances():
    from scipy import ndimage as ndi
    a = np.zeros((15, 17, 19), dtype=bool)
    a[0:4, 3:8, 5:10] = True
    b = np.zeros_like(a)
    b[1:5, 4:9, 7:12] = True
    spacing = (3., 2., 1.)
    sa = a & ~ndi.binary_erosion(a, border_value=0)
    sb = b & ~ndi.binary_erosion(b, border_value=0)
    d1 = ndi.distance_transform_edt(~sb, sampling=spacing)[sa]
    d2 = ndi.distance_transform_edt(~sa, sampling=spacing)[sb]
    result = binary_metrics(a, b, spacing)
    assert result["hd95"] == pytest.approx(max(np.percentile(d1, 95), np.percentile(d2, 95)))
    assert result["assd"] == pytest.approx((d1.mean()+d2.mean())/2)
    assert result["absolute_volume_error_mm3"] == 0


def test_native_nifti_reference_and_physical_volume(tmp_path):
    nib = pytest.importorskip("nibabel")
    from seg_data import read_msd, native_mask_metrics
    raw = tmp_path/"data"/"raw"/"msd"/"Task09_Spleen"
    (raw/"imagesTr").mkdir(parents=True)
    (raw/"labelsTr").mkdir(parents=True)
    mask_xyz = np.zeros((5, 7, 9), np.uint8)
    mask_xyz[1:3, 2:5, 3:7] = 1
    affine = np.diag([1., 2., 3., 1.])
    image = nib.Nifti1Image(mask_xyz.astype(np.float32)*100, affine)
    label = nib.Nifti1Image(mask_xyz, affine)
    for obj, folder in ((image, "imagesTr"), (label, "labelsTr")):
        obj.header.set_xyzt_units("mm")
        nib.save(obj, raw/folder/"case.nii.gz")
    _, prepared, working_affine = read_msd(raw, "case", (9, 7, 5))
    np.testing.assert_array_equal(prepared, mask_xyz.transpose(2, 1, 0))
    scores = native_mask_metrics(tmp_path, {"profile": "msd"}, "case", prepared, working_affine)
    assert scores["native_dice"] == 1
    assert scores["native_hd95_mm"] == 0
    assert scores["native_reference_ml"] == pytest.approx(mask_xyz.sum() * .006)
    assert scores["native_absolute_volume_error_ml"] == 0
    empty = native_mask_metrics(tmp_path, {"profile": "msd"}, "case", np.zeros_like(prepared), working_affine)
    assert empty["native_dice"] == 0 and empty["native_empty_prediction"]
    assert np.isnan(empty["native_hd95_mm"])
    assert empty["native_relative_volume_error"] == -1


def test_signed_volume_and_empty_surface_denominators():
    reference = np.zeros((3, 3, 3), dtype=np.uint8)
    reference[1, 1, 1] = 1
    prediction = reference.copy()
    prediction[1, 1, 2] = 1
    m = binary_metrics(reference, prediction, (2, 3, 4))
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 0, 25)
    assert m["signed_volume_error_mm3"] == 24
    assert m["reference_volume_mm3"] == 24
    assert m["prediction_volume_mm3"] == 48
    assert m["relative_size_error"] == 1
    assert m["surface_defined"]
    empty = binary_metrics(reference, prediction * 0, (2, 3, 4))
    assert empty["signed_volume_error_mm3"] == -24
    assert not empty["surface_defined"] and np.isnan(empty["hd95"])


def test_native_radial_crop_and_instance_ids():
    from seg_instances import radial_crop
    labels = np.zeros((300, 311), dtype=np.int32)
    labels[100:110, 120:130] = 7
    x, y, valid = radial_crop(labels.astype(np.float32), labels,
                             np.random.default_rng(2026))
    assert x.shape == y.shape == valid.shape
    assert x.shape == (256, 256)
    assert set(np.unique(y)).issubset({0, 7})
    assert not (valid & (y == 0)).any()


def test_lesion_matching_false_positives_and_size():
    from seg_reliability import lesion_component_metrics
    a=np.zeros((8,8,8),dtype=np.uint8)
    a[1:3,1:3,1:3]=1
    a[6,6,6]=1
    b=np.zeros_like(a)
    b[1:3,1:3,1:3]=1
    b[5,1,1]=1
    m,objects=lesion_component_metrics(a,b,(2,1,1))
    assert (m["lesion_tp"],m["lesion_fp"],m["lesion_fn"])==(1,1,1)
    assert m["lesion_sensitivity"]==.5
    assert sorted(o["reference_volume_mm3"] for o in objects)==[2,16]


def test_physical_annotation_perturbation_and_sparse_ce():
    from seg_metrics import perturb_reference_mm
    a=np.zeros((9,9,9),dtype=np.uint8)
    a[3:6,3:6,3:6]=1
    eroded,dilated=perturb_reference_mm(a,(3,1,1),1.0)
    assert (eroded<=a).all() and (dilated>=a).all()
    assert not dilated[2,4,4] and dilated[4,2,4]
    z=torch.randn(1,1,4,4)
    y=torch.zeros_like(z);valid=torch.zeros_like(y,dtype=torch.bool);valid[:,:,1:3,1:3]=True
    assert torch.allclose(loss_value(z,y,"ce",valid),loss_value(z,y,"bce",valid))


def test_partial_box_crop_and_sparse_projection():
    from seg_instances import crop_boxes, box_loss
    complete,partial=crop_boxes([(1,4,2,5),(2,8,3,7)],(slice(0,6),slice(0,6)))
    assert complete==[(1,4,2,5)] and partial==[(2,6,3,6)]
    z=torch.zeros((1,1,6,6),requires_grad=True)
    loss=box_loss(z,complete,partial)
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_native_object_sizes_and_matching():
    from seg_instances import instance_size_rows
    a=np.array([[7,7,0],[0,8,8]])
    b=np.array([[10,10,0],[0,0,0]])
    rows=instance_size_rows(a,b)
    assert [r["reference_area_px2"] for r in rows]==[2,2]
    assert [r["detected"] for r in rows]==[True,False]


@pytest.mark.parametrize("name", ["unet", "unetr", "swin_unetr", "hybrid3d"])
def test_volumetric_fp32_training_step(name):
    if name in {"unetr", "swin_unetr"}:
        pytest.importorskip("monai")
        pytest.importorskip("einops")
    spec = specification(name, mode="3d", width=8 if name=="unet" else 12,
                         precision="fp32", max_grad_norm=1.0)
    torch.manual_seed(2026)
    model = make_model(spec).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"])
    x = torch.rand(1, 1, *spec["patch"])
    y = torch.zeros_like(x)
    y[:, :, 10:20, 20:40, 20:40] = 1
    logits = model(x)
    assert torch.isfinite(final_logits(logits)).all()
    loss = loss_value(logits, y, spec["loss"])
    assert torch.isfinite(loss)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    assert torch.isfinite(norm)
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


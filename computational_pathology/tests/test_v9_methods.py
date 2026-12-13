"""Independent numerical and model-interface checks; no data downloads or training."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "src"))
from pathology_instances import instance_metrics, morphology, radial_targets, reference_shape_matches, load_annotated_instances
from pathology_spatial import spatial_edges, diversity, moran_i, spatial_null
from pathology_spectral import unmix, fit_affine, apply_affine, align_spectrum, match_centres, tilt_forward, tilt_reconstruct
from pathology_v9_models import InstanceNet, MaskedMIL, TinyPatchEncoder, ImageBag, TissueGraphNet, instance_loss, synthetic_bags
from pathology_v9_eval import (STAGE04_INPUTS, SYNTHETIC_ROSTER, ece, patch_features,
    reconcile_synthetic_validation, verify_stage04_provenance, write_stage04_provenance)


def test_stage04_provenance_detects_mixed_weights(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python_modules"))
    for name in STAGE04_INPUTS:
        (tmp_path / name).write_text(name)
    with pytest.warns(UserWarning, match="no fit provenance"):
        verify_stage04_provenance(tmp_path)
    write_stage04_provenance(tmp_path)
    verify_stage04_provenance(tmp_path)
    (tmp_path / "04_synthetic_models.pt").write_bytes(b"another fit")
    with pytest.raises(ValueError, match="provenance mismatch"):
        verify_stage04_provenance(tmp_path)


def test_reconcile_validation_requires_every_method_to_cover_every_unit():
    data = {
        "valid": np.array([[True, True], [True, False]]),
        "instance_labels": np.array([[0, 1], [0, 0]]), "target": np.array([1, 0]),
        "split": np.array(["val", "val"]), "donor_id": np.array(["a", "b"]),
    }
    rows = []
    for task, models in SYNTHETIC_ROSTER.items():
        units = [("a-patch-0", "a", 0), ("a-patch-1", "a", 1), ("b-patch-0", "b", 0)] if task == "patch" else [
            ("a", "a", 1), ("b", "b", 0),
        ]
        rows.extend(dict(task=task, model=model, unit_id=unit, donor_id=donor, label=label, score=.5)
                    for model in models for unit, donor, label in units)
    predictions = pd.DataFrame(rows)
    reconcile_synthetic_validation(predictions, data)
    # Every donor still appears, but one method has a missing patch.
    with pytest.raises(ValueError, match="Incomplete or duplicate"):
        reconcile_synthetic_validation(predictions.iloc[1:], data)


def test_perfect_instances_and_morphometry():
    mask = np.zeros((16, 16), dtype=np.int32)
    mask[2:5, 3:7] = 1
    mask[9:13, 9:12] = 2
    score = instance_metrics(mask, mask)
    assert score["pq"] == score["aji_plus"] == score["detection_f1"] == 1
    assert score["tp"] == 2
    result = morphology(mask, mask > 0, (.5, .8))
    np.testing.assert_allclose(result.area_um2, [4.8, 4.8])
    assert (result.perimeter_um > 0).all()
    assert reference_shape_matches(mask, mask, (.5, .8)).centroid_error_um.eq(0).all()


def test_instance_empty_and_split():
    mask = np.zeros((8, 8), int)
    mask[1:7, 1:7] = 1
    pred = mask.copy()
    pred[4:7] *= 2
    assert instance_metrics(mask, pred)["splits"] == 1
    assert instance_metrics(mask, np.zeros_like(mask))["fn"] == 1
    assert np.isnan(instance_metrics(np.zeros_like(mask), np.zeros_like(mask))["pq"])
    assert radial_targets(mask, 8, 4).shape == (8, 8, 8)


@pytest.mark.parametrize("position", [False, True])
@pytest.mark.parametrize("mode", ["mean", "max", "attention"])
def test_masked_pooling_invariance(position, mode):
    torch.manual_seed(17)
    model = MaskedMIL(mode=mode, position=position).eval()
    z = torch.randn(2, 4, 32)
    mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    xy = torch.rand(2, 4, 2)
    changed = z.clone()
    changed[~mask] = torch.nan
    changed_xy = xy.clone()
    changed_xy[~mask] = torch.nan
    with torch.no_grad():
        a, weights, _ = model(z, mask, xy)
        b, _, _ = model(changed, mask, changed_xy)
    torch.testing.assert_close(a, b)
    if weights is not None:
        assert torch.all(weights[~mask] == 0)
        torch.testing.assert_close(weights.sum(1), torch.ones(2))


def test_neural_interfaces():
    with torch.no_grad():
        x = torch.rand(2, 1, 16, 16)
        outputs = InstanceNet()(x)
        assert outputs[2].shape == (2, 16, 16, 16)
        assert torch.isfinite(instance_loss(outputs, torch.ones(2,16,16), torch.ones(2,16,16), torch.ones(2,16,16,16)))
        for kind in ("cnn", "vit"):
            assert TinyPatchEncoder(kind)(torch.rand(2,3,32,32)).shape == (2,32)
        model = ImageBag(TinyPatchEncoder()).eval()
        score, weights, emb = model(torch.rand(2,4,3,32,32), torch.tensor([[True,True,False,False],[True,True,True,False]]), torch.zeros(2,4,2))
        assert score.shape == (2,) and emb.shape == (2,32)
        assert torch.isfinite(score).all()
        edges = torch.tensor([[0,1],[1,0]])
        for attention in (False,True):
            assert torch.isfinite(TissueGraphNet(attention=attention)(torch.rand(3,4), edges))


def test_graph_boundaries_and_null():
    df = pd.DataFrame(dict(donor_id=["a","a","b","b"],slide_id=["s"]*4,region_id=["r"]*4,x_um=[0.,1.,0.,1.],y_um=[0.]*4,phenotype=[0,1,0,1]))
    e = spatial_edges(df, radius=2.)
    assert set(map(tuple,e.T)) == {(0,1),(1,0),(2,3),(3,2)}
    assert moran_i(df.phenotype, e) == -1
    assert np.isclose(diversity(df.phenotype), np.log(2))
    result, samples = spatial_null(df,e,repetitions=9)
    assert result["p_upper"] == 1 and np.all(samples == 0)


def test_spectral_recovery_and_support():
    W = np.array([[1.,0.],[0.,1.],[1.,1.]])
    a = np.array([[[.25,.75]]])
    np.testing.assert_allclose(unmix(a@W.T,W),a,atol=1e-12)
    np.testing.assert_allclose(align_spectrum([0.,2.,4.],[0.,1.,2.],[.5,1.5]),[1.,3.])
    with pytest.raises(ValueError):
        align_spectrum([0.,2.,4.],[0.,1.,2.],[-.1,1.])
    with pytest.raises(ValueError):
        align_spectrum([0.,2.,4.],[0.,1.,2.],[.5,np.nan])


def test_affine_and_physical_matching():
    x = np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
    y = x@np.array([[2.,.1],[.2,3.]])+[5.,7.]
    np.testing.assert_allclose(apply_affine(x,fit_affine(x,y)),y,atol=1e-12)
    r = [[0,0,0],[4,0,0]]
    p = [[0,0,1],[4,0,0],[8,0,0]]
    m = match_centres(r,p,[2,1,1],1.1)
    assert (m["tp"],m["fp"],m["fn"]) == (2,1,0)
    assert m["mean_error"] == .5
    assert match_centres(r,[],[2,1,1],1.1)["fn"] == 2


def test_small_projection_geometry():
    v = np.zeros((2,8,8)); v[:,3:5,3:5] = 1
    angles = np.arange(0,180,30)
    projection = tilt_forward(v,angles)
    restored = tilt_reconstruct(projection,angles,8)
    assert restored.shape == v.shape and np.isfinite(restored).all()


def test_synthetic_bag_contract_and_calibration():
    data = synthetic_bags(donors=10,maximum=5)
    np.testing.assert_array_equal((data["instance_labels"]*data["valid"]).max(1),data["target"])
    assert len(np.unique(data["donor_id"])) == 10
    assert np.isclose(ece([0,1],[0,1]),0)
    assert patch_features(data["images"][0,:2]).shape[0] == 2



def test_refactored_configuration_and_frozen_encoder():
    encoder = TinyPatchEncoder("cnn", dim=24, width=12, depth=3, normalization="batch", dropout=.1)
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    model = ImageBag(encoder, width=12, attention_width=6, dropout=.1).train()
    assert not encoder.training and model.mil.training
    with torch.no_grad():
        logits, _, features = model(torch.rand(2, 3, 3, 32, 32), torch.ones(2, 3, dtype=torch.bool), torch.zeros(2, 3, 2))
    assert logits.shape == (2,) and features.shape == (2, 12)


def test_ordered_metrics_and_completed_resume(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python_modules"))
    from pathology_fit import completed_fit, select_metrics, BINARY_METRICS
    from pathology_metrics import metrics
    names = select_metrics(["f1", "precision"], BINARY_METRICS, ("ap",))
    assert names == ("ap", "f1", "precision")
    assert tuple(metrics([0, 1], [.1, .9], names=names)) == ("n", "positives", *names)
    path = tmp_path / "classical.joblib"
    assert completed_fit(path, {"x": 1}, [1, 2], lambda: 7) == 7
    assert completed_fit(path, {"x": 1}, [1, 2], lambda: 8, resume=True) == 7
    with pytest.raises(ValueError):
        completed_fit(path, {"x": 2}, [1, 2], lambda: 8, resume=True)


def test_annotated_instance_split_linkage_and_pitch(tmp_path):
    path = tmp_path / "annotated.npz"
    data = dict(
        images=np.zeros((2, 8, 8), dtype=float),
        labels=np.zeros((2, 8, 8), dtype=np.int32),
        donor_id=np.array(["train-donor", "test-donor"]),
        specimen_id=np.array(["train-specimen", "test-specimen"]),
        split=np.array(["train", "test"]),
        mpp=np.array([[.5, .7], [np.nan, np.nan]]),
    )
    np.savez_compressed(path, **data)
    np.testing.assert_array_equal(load_annotated_instances(path)["split"], data["split"])
    np.savez_compressed(path, **dict(data, specimen_id=np.array(["shared", "shared"])))
    with pytest.raises(ValueError, match="linkage"):
        load_annotated_instances(path)
    np.savez_compressed(path, **dict(data, mpp=np.array([[.5, .7], [np.inf, .7]])))
    with pytest.raises(ValueError, match="MPP"):
        load_annotated_instances(path)


def test_fractional_reference_cannot_be_cast_to_binary_labels():
    from pathology_metrics import metrics, threshold_on_validation

    for evaluate in (metrics, threshold_on_validation):
        with pytest.raises(ValueError, match="binary labels"):
            evaluate([0.0, 0.2, 1.0], [.1, .2, .9])

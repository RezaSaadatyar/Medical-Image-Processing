"""Small offline numerical and gradient tests; no checkpoint downloads."""
import hashlib
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python_modules"))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from probe_protocol import nested_draws, retrieval
from representation_models import (patchify,unpatchify,TinyMAE,masked_loss,nt_xent,
                                   Distiller,LoRALinear,collapse)
from prompt_masks import sample,prompt_maps,resize_point,inverse_point,scores,PromptNet,loss
from vision_study import read_bank, save_bank, verify_bank_checkpoint


def test_feature_bank_matches_its_local_checkpoint(tmp_path):
    weights = tmp_path / "encoder.pt"
    weights.write_bytes(b"fit A")
    features = np.ones((2, 3), dtype=np.float32)
    labels, ids = np.array([0, 1]), np.array(["a", "b"])
    bank = tmp_path / "bank.npz"
    save_bank(bank, features, labels, ids,
              {"checkpoint_sha256": hashlib.sha256(b"fit A").hexdigest()})
    restored, provenance = read_bank(bank, ids, labels)
    np.testing.assert_array_equal(restored, features)
    verify_bank_checkpoint(weights, provenance)
    weights.write_bytes(b"fit B")
    with pytest.raises(ValueError, match="different fits"):
        verify_bank_checkpoint(weights, provenance)


def test_nested_draws():
    y=np.repeat([0,1,2],[3,5,8])
    d=nested_draws(y,[1,4,8],42)
    assert set(d[1])<=set(d[4])<=set(d[8])
    assert len(set(d[8]))==len(y)


def test_patch_roundtrip_and_mask_loss():
    x=torch.rand(2,3,28,28)
    torch.testing.assert_close(unpatchify(patchify(x),28,28),x)
    model=TinyMAE()
    pred,target,mask=model.reconstruct(x)
    assert mask.sum(1).tolist()==[37,37]
    l=masked_loss(pred,target,mask)
    l.backward()
    assert torch.isfinite(l)
    assert torch.isfinite(model.embed.weight.grad).all()
    assert model(x).shape==(2,48)


def test_nt_xent_and_teacher():
    a=torch.eye(4)
    assert nt_xent(a,a)<nt_xent(a,a.roll(1,0))
    d=Distiller()
    x=torch.rand(2,3,28,28)
    d.loss(x,x+.01).backward()
    assert all(p.grad is None for p in d.teacher.parameters())
    before=next(d.teacher.parameters()).clone()
    with torch.no_grad(): next(d.student.parameters()).add_(1)
    d.ema(.5)
    torch.testing.assert_close(next(d.teacher.parameters()),before+.5)
    assert collapse(np.ones((4,3)))["effective_rank"]==0


def test_lora():
    base=torch.nn.Linear(8,5)
    layer=LoRALinear(base)
    x=torch.randn(4,8)
    torch.testing.assert_close(layer(x),base(x))
    layer(x).sum().backward()
    assert base.weight.grad is None and layer.B.grad is not None
    other=LoRALinear(torch.nn.Linear(8,5))
    other.load_state_dict(layer.state_dict())
    torch.testing.assert_close(layer(x),other(x))


def test_prompt_geometry_and_mask():
    xy=np.array([2.,8.])
    np.testing.assert_allclose(inverse_point(resize_point(xy,(20,30),(40,60)),(20,30),(40,60)),xy)
    for dim in (2,3):
        im,mask,other=sample(12,dim)
        p=prompt_maps(mask,other,"both")
        assert p.shape==(3,)+mask.shape
        model=PromptNet(dim)
        logits=model(torch.tensor(im)[None,None],torch.tensor(p)[None])
        l=loss(logits,torch.tensor(mask).float()[None,None]); l.backward()
        assert torch.isfinite(l)
        assert scores(mask,mask)["dice"]==1
    assert scores(np.zeros((4,4)),np.zeros((4,4)))["iou"]==1


def test_retrieval_excludes_self():
    X=np.eye(3); y=np.array([0,0,1]); ids=np.array(["a","b","c"])
    result=retrieval(X,y,ids,X[:1],y[:1],ids[:1],1)
    assert result["eligible_queries"]==1



def test_configurable_models_and_eval_teacher_state():
    from vision_study import TinyCNN
    from representation_models import Classifier
    cnn=TinyCNN(widths=(8,16,24),dim=20,normalization="batch",dropout=.1)
    assert Classifier(cnn,3)(torch.rand(2,3,28,28)).shape==(2,3)
    m=TinyMAE(dim=32,patch_size=7,depth=3,heads=4,decoder_depth=2)
    pred,ref,mask=m.reconstruct(torch.rand(2,3,28,28),.5)
    assert pred.shape==ref.shape==(2,16,147) and mask.sum()==16
    d=Distiller(student_options={"projection_dim":12}).eval()
    before=d.centre.clone()
    d.loss(torch.rand(2,3,28,28),torch.rand(2,3,28,28))
    torch.testing.assert_close(before,d.centre)
    assert not d.teacher.training


def test_resume_continuity(tmp_path):
    # Intended for author execution only.
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"python_modules"))
    from foundation_training import train_loop
    from vision_study import seed,TinyCNN
    from representation_models import Classifier
    x=np.random.default_rng(5).integers(0,256,(8,28,28),dtype=np.uint8)
    y=np.tile([0,1],4)
    v=np.random.default_rng(6).integers(0,256,(4,28,28),dtype=np.uint8)
    vy=np.array([0,1,0,1])
    def fit(path,epochs,resume):
        seed(7);model=Classifier(TinyCNN(widths=(4,8),dim=8),2)
        h,_=train_loop(model,x,y,"cpu",validation=(v,vy),epochs=epochs,batch=4,checkpoint=path,
            options={"resume_training":resume,"metrics":["accuracy"],"verbose":False,"preview_every":0})
        return h,model
    full,m=fit(tmp_path/"full.pt",2,False)
    fit(tmp_path/"interrupted.pt",1,False)
    continued,n=fit(tmp_path/"interrupted.pt",2,True)
    assert [r["epoch"] for r in continued]==[1,2]
    np.testing.assert_allclose([r["val_loss"] for r in full],[r["val_loss"] for r in continued])
    for a,b in zip(m.parameters(),n.parameters()):torch.testing.assert_close(a,b)


def test_manifest_rejects_out_of_range_source_index(tmp_path):
    from vision_study import load_split, make_manifest

    manifest, metadata = make_manifest("synthetic", tmp_path, cap=2)
    first = manifest.index[manifest.split.eq("train")][0]
    manifest.loc[first, "row"] = -1
    with pytest.raises(ValueError, match="outside"):
        load_split(manifest, metadata, "train", tmp_path)


def test_minimum_pair_batch_preserves_training_tail():
    from foundation_training import train_loop
    from vision_study import seed

    seed(3)
    model = torch.nn.Linear(1, 2)
    observations = []
    inputs = np.arange(5, dtype=np.float32)[:, None]
    labels = np.array([0, 1, 0, 1, 0])

    def prepare(x, y):
        return torch.from_numpy(x), torch.from_numpy(y)

    def objective(task, fitted, x, y, options):
        logits = fitted(x)
        if fitted.training:
            observations.extend(x.flatten().tolist())
        return torch.nn.functional.cross_entropy(logits, y), (y, logits.argmax(1))

    train_loop(
        model, inputs, labels, "cpu", epochs=1, batch=2, min_batch=2,
        validation=(inputs, labels), prepare=prepare, objective_fn=objective,
        identity="singleton-tail-test-v1",
        options={"preview_count": 0, "verbose": False, "metrics": ["accuracy"]},
    )
    np.testing.assert_array_equal(sorted(observations), inputs.ravel())


def test_retrieval_rejects_misaligned_query_records():
    with pytest.raises(ValueError, match="aligned"):
        retrieval(np.eye(2), [0, 1], ["a", "b"], np.eye(2), [0], ["x", "y"])

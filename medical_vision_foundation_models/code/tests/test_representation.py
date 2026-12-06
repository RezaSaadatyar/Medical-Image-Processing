"""Small offline numerical and gradient tests; no checkpoint downloads."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from probe_protocol import nested_draws, retrieval
from representation_models import (patchify,unpatchify,TinyMAE,masked_loss,nt_xent,
                                   Distiller,LoRALinear,collapse)
from prompt_masks import sample,prompt_maps,resize_point,inverse_point,scores,PromptNet,loss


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

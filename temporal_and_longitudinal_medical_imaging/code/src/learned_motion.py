# ==================== Presented by: Reza Saadatyar (2026) =====================
"""Small supervised flow baseline for independently generated image pairs."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from motion import known_pair, block_flow, farneback, field_metrics, jacobian

class DenseFlowCNN(nn.Module):
    """Two-frame input; forward x/y displacement in pixels."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(2,24,5,padding=2),nn.ReLU(),
                               nn.Conv2d(24,32,5,padding=2),nn.ReLU(),
                               nn.Conv2d(32,32,5,padding=2),nn.ReLU(),
                               nn.Conv2d(32,2,3,padding=1))
    def forward(self,x):
        return self.net(x)

def pairs(seeds):
    return [(kind,seed,*known_pair(kind,seed=seed))
            for seed in seeds for kind in ("translation","rotation","shear","contrast")]

def fit_and_compare(device,checkpoint,epochs=5):
    """Independent generator seeds; known transformations remain a limited domain."""
    torch.manual_seed(62)
    rng=np.random.default_rng(62)
    train=pairs(range(100,112)); val=pairs(range(200,204)); test=pairs(range(300,304))
    model=DenseFlowCNN().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    def tensors(row):
        _,_,a,b,ref,valid=row
        x=torch.tensor(np.stack([a,b])[None],dtype=torch.float32,device=device)
        r=torch.tensor(ref.transpose(2,0,1)[None],dtype=torch.float32,device=device)
        v=torch.tensor(valid[None],device=device)
        return x,r,v
    def loss(row):
        x,r,v=tensors(row)
        return ((model(x)-r).square().sum(1)+1e-6).sqrt()[v].mean()
    best=float("inf"); hist=[]
    for epoch in range(1,epochs+1):
        model.train()
        losses=[]
        for i in rng.permutation(len(train)):
            opt.zero_grad(set_to_none=True)
            l=loss(train[i]); l.backward(); opt.step()
            losses.append(float(l.detach()))
        model.eval()
        with torch.inference_mode():
            score=float(np.mean([float(loss(r)) for r in val]))
        hist.append({"epoch":epoch,"train_epe":np.mean(losses),"val_epe":score})
        if score<best:
            best=score
            torch.save(model.state_dict(),checkpoint)
    model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
    model.eval(); records=[]
    with torch.inference_mode():
        for row in test:
            kind,seed,a,b,ref,valid=row
            x,_,_=tensors(row)
            learned=model(x)[0].cpu().numpy().transpose(1,2,0)
            block=block_flow(a,b)
            common=valid&np.isfinite(block).all(-1)
            for method,flow in (("identity",np.zeros_like(ref)),("block_ssd",block),
                                ("farneback",farneback(a,b)),("cnn",learned)):
                det=jacobian(flow)
                keep=common&np.isfinite(det)
                records.append({"seed":seed,"experiment":kind,"method":method,
                    **field_metrics(flow,ref,common),
                    "nonpositive_jacobian_fraction":float((det[keep]<=0).mean()) if keep.any() else np.nan})
    return pd.DataFrame(hist),pd.DataFrame(records)

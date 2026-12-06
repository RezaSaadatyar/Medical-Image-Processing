# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Small PyTorch instance, patch, masked MIL and sparse graph baselines."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# =============== 01. Instance Separation and Radial Prediction ===============

class InstanceNet(nn.Module):
    """Compact encoder-decoder with foreground, distance and radial channels."""
    def __init__(self, rays=16):
        super().__init__()
        self.enc=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),
                               nn.Conv2d(16,16,3,padding=1),nn.ReLU())
        self.low=nn.Sequential(nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU())
        self.head=nn.Conv2d(48,2+rays,1)

    def forward(self,x):
        high=self.enc(x)
        low=F.interpolate(self.low(high),size=high.shape[-2:],mode="bilinear",
                          align_corners=False)
        y=self.head(torch.cat([high,low],dim=1))
        return y[:,0],F.softplus(y[:,1]),F.softplus(y[:,2:])


def instance_loss(outputs, foreground, distance, radial):
    logits,d,r=outputs
    mask=foreground.bool()
    loss=F.binary_cross_entropy_with_logits(logits,foreground.float())
    if mask.any():
        loss=loss+F.smooth_l1_loss(d[mask],distance[mask])
        radial_mask=mask[:,None].expand_as(r)
        loss=loss+.1*F.smooth_l1_loss(r[radial_mask],radial[radial_mask])
    return loss


# ================ 02. Patch Encoders and Variable-length Bags ================

class TinyPatchEncoder(nn.Module):
    def __init__(self, kind="cnn", dim=32):
        super().__init__()
        self.kind=kind
        if kind=="cnn":
            self.model=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),
                                     nn.MaxPool2d(2),nn.Conv2d(16,dim,3,padding=1),
                                     nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        elif kind=="vit":
            self.patch=nn.Conv2d(3,dim,8,stride=8)
            self.position=nn.Parameter(torch.zeros(1,16,dim))
            layer=nn.TransformerEncoderLayer(dim,4,dim*2,batch_first=True,dropout=0.)
            self.model=nn.TransformerEncoder(layer,2)
        else:
            raise ValueError(kind)

    def forward(self,x):
        if self.kind=="cnn":
            return self.model(x)
        z=self.patch(x).flatten(2).transpose(1,2)
        if z.shape[1]!=self.position.shape[1]:
            raise ValueError("Teaching ViT expects 32 by 32 patches.")
        return self.model(z+self.position).mean(1)


class MaskedMIL(nn.Module):
    def __init__(self,dim=32,mode="attention",position=False):
        super().__init__()
        if mode not in ("mean","max","attention"):
            raise ValueError(mode)
        self.mode,self.position=mode,position
        self.project=nn.Linear(dim+2 if position else dim,32)
        self.attention=nn.Sequential(nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1))
        self.head=nn.Linear(32,1)

    def forward(self,z,mask,xy=None):
        if mask.shape!=z.shape[:2] or not mask.any(1).all():
            raise ValueError("Every bag needs a valid instance and aligned mask.")
        if self.position:
            if xy is None or xy.shape!=(*z.shape[:2],2):
                raise ValueError("Position-aware bag requires normalised x/y.")
            z=torch.cat([z,xy],dim=-1)
        z=torch.tanh(self.project(z))
        if self.mode=="max":
            pooled=z.masked_fill(~mask[...,None],-torch.inf).max(1).values
            weights=None
        else:
            scores=self.attention(z).squeeze(-1) if self.mode=="attention" else torch.zeros_like(mask,dtype=z.dtype)
            weights=torch.softmax(scores.masked_fill(~mask,-torch.inf),dim=1)
            pooled=(z*weights[...,None]).sum(1)
        return self.head(pooled).squeeze(-1),weights,pooled


class ImageBag(nn.Module):
    def __init__(self,encoder,mode="attention",position=False):
        super().__init__()
        self.encoder=encoder
        self.mil=MaskedMIL(mode=mode,position=position)

    def forward(self,images,mask,xy):
        # Encode valid instances only; padding cannot affect feature computation.
        z=images.new_zeros((*mask.shape,32))
        z[mask]=self.encoder(images[mask])
        return self.mil(z,mask,xy)


# ================ 03. Sparse Graph Convolution and Attention =================

class SparseGraphLayer(nn.Module):
    def __init__(self,dim,out,attention=False):
        super().__init__()
        self.linear=nn.Linear(dim,out,bias=False)
        self.attention=attention
        self.score=nn.Linear(2*out,1,bias=False) if attention else None

    def forward(self,x,edges):
        n=len(x)
        indices=torch.arange(n,device=x.device)
        src,dst=torch.cat([edges,torch.stack([indices,indices])],dim=1)
        z=self.linear(x)
        if self.attention:
            score=F.leaky_relu(self.score(torch.cat([z[src],z[dst]],1)).squeeze(1),.2)
            maximum=score.new_full((n,),-torch.inf).scatter_reduce_(0,dst,score,reduce="amax",include_self=True)
            exp=torch.exp(score-maximum[dst])
            total=exp.new_zeros(n).index_add_(0,dst,exp)
            weights=exp/total[dst]
        else:
            degree=z.new_zeros(n).index_add_(0,dst,z.new_ones(len(dst))).clamp_min(1)
            weights=(degree[src]*degree[dst]).rsqrt()
        return z.new_zeros((n,z.shape[1])).index_add_(0,dst,z[src]*weights[:,None])


class TissueGraphNet(nn.Module):
    def __init__(self,dim=4,attention=False):
        super().__init__()
        self.first=SparseGraphLayer(dim,16,attention)
        self.second=SparseGraphLayer(16,16,attention)
        self.head=nn.Linear(16,1)

    def forward(self,x,edges):
        z=F.relu(self.first(x,edges))
        z=F.relu(self.second(z,edges))
        return self.head(z.mean(0)).squeeze()


# ============== 04. Synthetic Bag Data and Validation Training ===============

def synthetic_bags(seed=17, donors=40, maximum=8):
    """Independent generated donor bags; true simulated instance and bag labels."""
    rng=np.random.default_rng(seed)
    images=np.zeros((donors,maximum,3,32,32),np.float32)
    valid=np.zeros((donors,maximum),bool)
    positions=np.zeros((donors,maximum,2),np.float32)
    labels=np.zeros((donors,maximum),np.int64)
    target=np.arange(donors)%2
    yy,xx=np.indices((32,32))
    for i in range(donors):
        k=int(rng.integers(4,maximum+1))
        valid[i,:k]=True
        positions[i,:k]=rng.uniform(0,1,(k,2))
        if target[i]:
            labels[i,int(rng.integers(k))]=1
        for j in range(k):
            y,x=rng.integers(8,24,2)
            r=5+3*labels[i,j]
            nucleus=(yy-y)**2+(xx-x)**2<r*r
            rgb=np.broadcast_to(np.array([.86,.64,.75])[:,None,None],(3,32,32)).copy()
            rgb[:,nucleus]=np.array([.38,.25,.55])[:,None]
            images[i,j]=np.clip(rgb+rng.normal(0,.06,rgb.shape),0,1)
    split=np.array(["train" if i<donors*3//5 else "val" if i<donors*4//5 else "test"
                    for i in range(donors)])
    return dict(images=images,valid=valid,xy=positions,instance_labels=labels,
                target=target,split=split,donor_id=np.array([f"synthetic-bag-{i}" for i in range(donors)]))


def train_binary(model,train_batches,val_batches,forward,device,epochs=5):
    """Validation AP selection; no Test batches. Return best state and history."""
    from sklearn.metrics import average_precision_score

    model.to(device)
    optimiser=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-3)
    best=-np.inf
    state=None
    history=[]
    for epoch in range(1,epochs+1):
        model.train()
        total,n=0.,0
        for inputs,y in train_batches:
            inputs=[x.to(device) for x in inputs]
            y=y.float().to(device)
            optimiser.zero_grad(set_to_none=True)
            loss=F.binary_cross_entropy_with_logits(forward(model,inputs),y)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss.")
            loss.backward()
            optimiser.step()
            total+=float(loss.detach())*y.numel()
            n+=y.numel()
        ys,ps=[],[]
        model.eval()
        with torch.inference_mode():
            for inputs,y in val_batches:
                ps.extend(torch.sigmoid(forward(model,[x.to(device) for x in inputs])).cpu().reshape(-1).tolist())
                ys.extend(y.reshape(-1).tolist())
        if len(set(ys))!=2:
            raise ValueError("Validation needs both classes.")
        ap=average_precision_score(ys,ps)
        history.append(dict(epoch=epoch,loss=total/n,validation_ap=ap))
        if ap>best:
            best=ap
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    return history

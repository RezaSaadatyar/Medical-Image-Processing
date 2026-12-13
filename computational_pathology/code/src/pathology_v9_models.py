# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Small PyTorch instance, patch, masked MIL and sparse graph baselines."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# =============== 01. Instance Separation and Radial Prediction ===============

def conv_block(cin,cout,normalization="none",dropout=0.,stride=1):
    if min(cin,cout)<1 or not 0<=dropout<1 or normalization not in ("none","batch","group"):
        raise ValueError("Invalid convolutional configuration")
    layers=[nn.Conv2d(cin,cout,3,padding=1,stride=stride)]
    if normalization=="batch":layers.append(nn.BatchNorm2d(cout))
    if normalization=="group":layers.append(nn.GroupNorm(1,cout))
    layers.append(nn.ReLU())
    if dropout:layers.append(nn.Dropout2d(dropout))
    return layers


class InstanceNet(nn.Module):
    """Compact encoder-decoder with foreground, distance and radial channels."""
    def __init__(self,rays=16,width=16,depth=2,low_width=32,normalization="none",dropout=0.):
        super().__init__()
        if min(rays,width,depth,low_width)<1:raise ValueError("Invalid architecture")
        layers=[];cin=1
        for _ in range(depth):
            layers+=conv_block(cin,width,normalization,dropout);cin=width
        self.enc=nn.Sequential(*layers)
        self.low=nn.Sequential(nn.MaxPool2d(2),*conv_block(width,low_width,normalization,dropout))
        self.head=nn.Conv2d(width+low_width,2+rays,1)

    def forward(self,x):
        high=self.enc(x)
        low=F.interpolate(self.low(high),size=high.shape[-2:],mode="bilinear",
                          align_corners=False)
        y=self.head(torch.cat([high,low],dim=1))
        return y[:,0],F.softplus(y[:,1]),F.softplus(y[:,2:])


def instance_loss(outputs,foreground,distance,radial,*,foreground_weight=1.,distance_weight=1.,radial_weight=.1):
    if min(foreground_weight,distance_weight,radial_weight)<0 or not foreground_weight+distance_weight+radial_weight:raise ValueError("Invalid objective weights")
    logits,d,r=outputs
    mask=foreground.bool()
    loss=foreground_weight*F.binary_cross_entropy_with_logits(logits,foreground.float())
    if mask.any():
        loss=loss+distance_weight*F.smooth_l1_loss(d[mask],distance[mask])
        radial_mask=mask[:,None].expand_as(r)
        loss=loss+radial_weight*F.smooth_l1_loss(r[radial_mask],radial[radial_mask])
    return loss


# ================ 02. Patch Encoders and Variable-length Bags ================

class TinyPatchEncoder(nn.Module):
    def __init__(self,kind="cnn",dim=32,width=16,depth=2,normalization="none",dropout=0.,heads=4,patch_size=8):
        super().__init__();self.kind=kind;self.dim=dim
        if min(dim,width,depth)<1 or not 0<=dropout<1:raise ValueError("Invalid encoder configuration")
        if kind=="cnn":
            layers=[];cin=3
            for i in range(depth):
                out=dim if i==depth-1 else width
                layers+=conv_block(cin,out,normalization,dropout)
                if i==0 and depth>1:layers.append(nn.MaxPool2d(2))
                cin=out
            self.model=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten())
        elif kind=="vit":
            if normalization!="none" or heads<1 or dim%heads or patch_size<1 or 32%patch_size:raise ValueError("ViT requires divisible heads and 32px patch grid; LayerNorm is intrinsic")
            self.patch=nn.Conv2d(3,dim,patch_size,stride=patch_size)
            self.position=nn.Parameter(torch.zeros(1,(32//patch_size)**2,dim))
            layer=nn.TransformerEncoderLayer(dim,heads,dim*2,batch_first=True,dropout=dropout)
            self.model=nn.TransformerEncoder(layer,depth)
        else:raise ValueError(kind)

    def forward(self,x):
        if self.kind=="cnn":
            return self.model(x)
        if x.ndim != 4 or x.shape[1:] != (3, 32, 32):
            raise ValueError("Teaching ViT expects batched RGB 32 by 32 patches.")
        z=self.patch(x).flatten(2).transpose(1,2)
        return self.model(z+self.position).mean(1)


class MaskedMIL(nn.Module):
    def __init__(self,dim=32,mode="attention",position=False,width=32,attention_width=16,dropout=0.):
        super().__init__()
        if mode not in ("mean","max","attention"):
            raise ValueError(mode)
        self.mode,self.position=mode,position
        if min(dim,width,attention_width)<1 or not 0<=dropout<1:raise ValueError("Invalid MIL architecture")
        self.project=nn.Linear(dim+2 if position else dim,width)
        self.attention=nn.Sequential(nn.Linear(width,attention_width),nn.Tanh(),nn.Linear(attention_width,1))
        self.dropout=nn.Dropout(dropout);self.head=nn.Linear(width,1)

    def forward(self,z,mask,xy=None):
        if z.ndim != 3 or mask.dtype != torch.bool or mask.shape != z.shape[:2] or not mask.any(1).all():
            raise ValueError("Every bag needs a valid instance and aligned mask.")
        if self.position:
            if xy is None or xy.shape!=(*z.shape[:2],2):
                raise ValueError("Position-aware bag requires normalised x/y.")
            z=torch.cat([z,xy],dim=-1)
        # Clear padded tokens before the projection, including non-finite sentinels.
        z = z.masked_fill(~mask[..., None], 0.0)
        z=self.dropout(torch.tanh(self.project(z)))
        if self.mode=="max":
            pooled=z.masked_fill(~mask[...,None],-torch.inf).max(1).values
            weights=None
        else:
            scores=self.attention(z).squeeze(-1) if self.mode=="attention" else torch.zeros_like(mask,dtype=z.dtype)
            weights=torch.softmax(scores.masked_fill(~mask,-torch.inf),dim=1)
            pooled=(z*weights[...,None]).sum(1)
        return self.head(pooled).squeeze(-1),weights,pooled


class ImageBag(nn.Module):
    def __init__(self,encoder,mode="attention",position=False,**kwargs):
        super().__init__()
        self.encoder=encoder
        self.dim=getattr(encoder,"dim",32)
        self.mil=MaskedMIL(dim=self.dim,mode=mode,position=position,**kwargs)

    def train(self,mode=True):
        super().train(mode)
        if not any(p.requires_grad for p in self.encoder.parameters()):self.encoder.eval()
        return self

    def forward(self,images,mask,xy):
        # Encode valid instances only; padding cannot affect feature computation.
        z=images.new_zeros((*mask.shape,self.dim))
        z[mask]=self.encoder(images[mask]).to(z.dtype)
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
    def __init__(self,dim=4,attention=False,width=16,depth=2,dropout=0.,normalization="none"):
        super().__init__()
        if min(dim,width,depth)<1 or not 0<=dropout<1 or normalization not in ("none","layer"):raise ValueError("Invalid graph configuration")
        self.layers=nn.ModuleList([SparseGraphLayer(dim if i==0 else width,width,attention) for i in range(depth)])
        self.norms=nn.ModuleList([nn.LayerNorm(width) if normalization=="layer" else nn.Identity() for _ in range(depth)])
        self.drop=nn.Dropout(dropout);self.head=nn.Linear(width,1)
    def forward(self,x,edges):
        z=x
        for layer,norm in zip(self.layers,self.norms):z=self.drop(F.relu(norm(layer(z,edges))))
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


def train_binary(*args,**kwargs):
    """Compatibility entry point for shared pathology training."""
    from pathology_fit import train_binary as fit
    return fit(*args,**kwargs)

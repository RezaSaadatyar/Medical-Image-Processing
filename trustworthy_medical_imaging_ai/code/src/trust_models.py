"""Small PyTorch reference models, controlled training and attribution tools."""
from __future__ import annotations
from itertools import combinations
from math import factorial

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# ======================= 01. Image Models and Training ========================
class TinyCNN(nn.Module):
    """N,1,28,28 images to N,2 logits; retain spatial features for Grad-CAM."""
    def __init__(self, dropout=.2):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1,8,3,padding=1), nn.BatchNorm2d(8),
                                  nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(8,12,3,padding=1), nn.ReLU())
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((4,4)), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(192,2))

    def forward(self,x):
        return self.head(self.conv(x))


def tensor_images(x,device='cpu'):
    x=torch.as_tensor(x,dtype=torch.float32,device=device)
    if x.ndim!=3 or x.shape[1:]!=(28,28):
        raise ValueError('Expected N,28,28 images')
    return x[:,None]


def group_dro_weights(weights,losses,eta=.1):
    """Exponentiated group-loss update, normalised over supported groups."""
    return torch.softmax(weights.clamp_min(1e-12).log()+eta*losses.detach(),0)


def irm_penalty(logits,y):
    """IRMv1 scalar classifier-scale gradient penalty, per environment."""
    scale=torch.ones((),device=logits.device,requires_grad=True)
    grad,=torch.autograd.grad(F.cross_entropy(logits*scale,y),scale,create_graph=True)
    return grad.square()


def train_model(x,y,device='cpu',seed=731,epochs=5,environment=None,method='erm',
                batch_size=64):
    """Fixed educational budget; no selection on evaluation data.

    ERM uses pooled observations. DRO/IRM use balanced environment minibatches;
    all comparisons report this difference. Environment batches are independently
    shuffled without replacement within each epoch up to the smallest group.
    """
    if method not in ('erm','dro','irm') or epochs<1 or batch_size<2:
        raise ValueError('Invalid training protocol')
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=TinyCNN().to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.002)
    xx=tensor_images(x,device); yy=torch.as_tensor(y,dtype=torch.long,device=device)
    hist=[]
    if method!='erm':
        if environment is None or len(environment)!=len(y):
            raise ValueError('Aligned training environment labels required')
        groups=[np.flatnonzero(np.asarray(environment)==g) for g in np.unique(environment)]
        if len(groups)<2 or min(map(len,groups))<2:
            raise ValueError('At least two supported environments required')
        weights=torch.full((len(groups),),1/len(groups),device=device)
    for epoch in range(epochs):
        model.train(); values=[]
        if method=='erm':
            batches=[[idx] for idx in np.array_split(rng.permutation(len(y)),max(1,int(np.ceil(len(y)/batch_size))))]
        else:
            size=min(map(len,groups)); each=max(1,batch_size//len(groups))
            parts=[np.array_split(rng.permutation(g)[:size],max(1,int(np.ceil(size/each)))) for g in groups]
            batches=list(zip(*parts))
        for pieces in batches:
            opt.zero_grad()
            # Joint forward pass keeps normalisation consistent across environments.
            indices=np.concatenate(pieces)
            logits=model(xx[indices]); targets=yy[indices]
            z=torch.split(logits,[len(i) for i in pieces]); t=torch.split(targets,[len(i) for i in pieces])
            losses=torch.stack([F.cross_entropy(a,b) for a,b in zip(z,t)])
            if method=='dro':
                weights=group_dro_weights(weights,losses)
                loss=(weights*losses).sum()
            elif method=='irm':
                loss=losses.mean()+torch.stack([irm_penalty(a,b) for a,b in zip(z,t)]).mean()
            else:
                loss=losses.mean()
            loss.backward(); opt.step(); values.append(loss.item())
        hist.append(dict(epoch=epoch+1,objective=float(np.mean(values)),steps=len(values)))
    return model.eval(),hist


def probability_draws(model,x,device='cpu',draws=1,mc_dropout=False,batch_size=64):
    """Only dropout active for MC sampling; all normalisation remains frozen."""
    if draws<1:
        raise ValueError('At least one draw required')
    states=[(m,m.training) for m in model.modules()]
    model.eval()
    if mc_dropout:
        for m in model.modules():
            if isinstance(m,(nn.Dropout,nn.Dropout2d,nn.Dropout3d)):
                m.train()
    try:
        with torch.no_grad():
            out=[np.concatenate([model(batch).softmax(1).cpu().numpy()
                                 for batch in tensor_images(x,device).split(batch_size)])
                 for _ in range(draws)]
    finally:
        for m,state in states:
            m.training=state
    return np.stack(out)


# ======================== 02. Attribution and Controls ========================
def saliency(model,x,target):
    u=x.detach().clone().requires_grad_(True)
    g,=torch.autograd.grad(model(u)[:,target].sum(),u)
    return g.detach()


def integrated_gradients(model,x,baseline,target,steps=64):
    """Trapezoidal line integral from baseline; return completeness residual."""
    if x.shape!=baseline.shape or steps<2:
        raise ValueError('Same geometry and at least two steps required')
    gradients=[]
    for a in torch.linspace(0,1,steps+1,device=x.device):
        u=(baseline+a*(x-baseline)).detach().requires_grad_(True)
        g,=torch.autograd.grad(model(u)[:,target].sum(),u)
        gradients.append(g.detach())
    g=torch.stack(gradients)
    ig=(x-baseline)*((g[0]+g[-1])/2+g[1:-1].sum(0))/steps
    with torch.no_grad():
        diff=model(x)[:,target]-model(baseline)[:,target]
    return ig.detach(),(diff-ig.flatten(1).sum(1)).detach()


def grad_cam(model,layer,x,target):
    activation=[]
    hook=layer.register_forward_hook(lambda module,inp,out: activation.append(out))
    try:
        score=model(x.detach().requires_grad_(True))[:,target].sum()
        if len(activation)!=1 or activation[0].ndim!=4:
            raise ValueError('Expected one convolutional activation tensor')
        a=activation[0]; g,=torch.autograd.grad(score,a)
        cam=(g.mean((2,3),keepdim=True)*a).sum(1,keepdim=True).relu()
        cam=F.interpolate(cam,size=x.shape[-2:],mode='bilinear',align_corners=False)
        return cam.detach()
    finally:
        hook.remove()


def exact_shapley(score,x,baseline,regions):
    """Interventional baseline replacement Shapley for disjoint regions.

    Regions need not cover all pixels: unassigned pixels stay at baseline.
    This is not observational conditional SHAP for correlated image features.
    """
    regions=[np.asarray(r,bool) for r in regions]; n=len(regions)
    if not 1<=n<=8 or np.any(np.sum(regions,axis=0)>1):
        raise ValueError('Use 1–8 disjoint regions')
    cache={}
    for k in range(n+1):
        for subset in combinations(range(n),k):
            u=np.array(baseline,copy=True)
            for i in subset:
                u[regions[i]]=x[regions[i]]
            cache[frozenset(subset)]=float(score(u))
    result=np.zeros(n)
    for i in range(n):
        for subset,v in cache.items():
            if i not in subset:
                weight=factorial(len(subset))*factorial(n-len(subset)-1)/factorial(n)
                result[i]+=weight*(cache[subset|{i}]-v)
    return result,cache[frozenset(range(n))]-cache[frozenset()]


def occlusion_map(score,x,replacement=0.,tile=4):
    """Fixed target score, nonoverlapping tiles, signed score differences."""
    if x.ndim!=2 or tile<1:
        raise ValueError('Expected 2D image and positive tile size')
    base=float(score(x)); result=np.empty_like(x,dtype=float)
    for r in range(0,x.shape[0],tile):
        for c in range(0,x.shape[1],tile):
            u=x.copy(); u[r:r+tile,c:c+tile]=replacement
            result[r:r+tile,c:c+tile]=base-float(score(u))
    return result


def deletion_insertion(score,x,baseline,attribution,fractions):
    idx=np.argsort(-np.abs(attribution).ravel(),kind='stable'); rows=[]
    for fraction in fractions:
        k=int(np.ceil(fraction*x.size)); delete=x.copy(); insert=baseline.copy()
        delete.ravel()[idx[:k]]=baseline.ravel()[idx[:k]]
        insert.ravel()[idx[:k]]=x.ravel()[idx[:k]]
        rows.append(dict(fraction=fraction,deletion=float(score(delete)),insertion=float(score(insert))))
    return rows


# ========================== 03. Bounded Stress Tests ==========================
def pgd(model,x,y,epsilon,steps=5,step_size=None):
    """White-box L-infinity projected ascent, no random start, [0,1] domain."""
    if epsilon<0 or steps<1 or (step_size is not None and step_size<=0):
        raise ValueError('Invalid perturbation budget')
    step_size=epsilon/max(1,steps//2) if step_size is None else step_size
    clean=x.detach(); u=clean.clone()
    for _ in range(steps):
        u=u.detach().requires_grad_(True)
        grad,=torch.autograd.grad(F.cross_entropy(model(u),y),u)
        with torch.no_grad():
            u=u+step_size*grad.sign()
            u=torch.maximum(torch.minimum(u,clean+epsilon),clean-epsilon).clamp(0,1)
    return u.detach()


class FixedLogistic(nn.Module):
    """Exact differentiable equivalent of the Stage 01 pooled logistic model."""
    def __init__(self, data):
        super().__init__()
        for key in ('mean','scale','weight','intercept'):
            self.register_buffer(key,torch.as_tensor(data[key],dtype=torch.float32))

    def forward(self,x):
        features=F.avg_pool2d(x,2).flatten(1)
        margin=((features-self.mean)/self.scale)@self.weight+self.intercept
        return torch.stack([torch.zeros_like(margin),margin],dim=1)

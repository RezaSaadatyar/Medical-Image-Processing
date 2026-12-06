# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Educational MAE, contrastive/distillation objectives and low-rank adaptation."""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from vision_study import TinyCNN


def patchify(x,p=4):
    b,c,h,w=x.shape
    if h%p or w%p:
        raise ValueError("Image extent must be divisible by patch size.")
    return x.reshape(b,c,h//p,p,w//p,p).permute(0,2,4,3,5,1).reshape(b,-1,p*p*c)


def unpatchify(z,h,w,p=4,c=3):
    return z.reshape(len(z),h//p,w//p,p,p,c).permute(0,5,1,3,2,4).reshape(len(z),c,h,w)


class Block(nn.Module):
    def __init__(self,d=48,heads=4):
        super().__init__()
        self.heads=heads
        self.norm=nn.LayerNorm(d)
        self.query=nn.Linear(d,d)
        self.key=nn.Linear(d,d)
        self.value=nn.Linear(d,d)
        self.out=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
    def forward(self,x):
        b,n,d=x.shape
        z=self.norm(x)
        q,k,v=[f(z).reshape(b,n,self.heads,d//self.heads).transpose(1,2)
               for f in (self.query,self.key,self.value)]
        a=(q@k.transpose(-2,-1)/(d//self.heads)**0.5).softmax(-1)
        x=x+self.out((a@v).transpose(1,2).reshape(b,n,d))
        return x+self.ff(x)


class TinyMAE(nn.Module):
    """28 x 28 RGB, 49 tokens, 48-wide visible encoder; not official MAE."""
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(48,48)
        self.pos=nn.Parameter(torch.randn(1,49,48)*.02)
        self.blocks=nn.Sequential(Block(),Block())
        self.norm=nn.LayerNorm(48)
        self.mask_token=nn.Parameter(torch.zeros(1,1,48))
        self.dec_pos=nn.Parameter(torch.randn(1,49,48)*.02)
        self.decoder=nn.Sequential(Block(),nn.Linear(48,48))
    def tokens(self,x):
        return self.norm(self.blocks(self.embed(patchify(x))+self.pos))
    def forward(self,x):
        return self.tokens(x).mean(1)
    def reconstruct(self,x,ratio=.75):
        patches=patchify(x)
        b,n,d=patches.shape
        nvisible=int(n*(1-ratio))
        if not 0<nvisible<n:
            raise ValueError("Mask must leave visible and hidden patches.")
        order=torch.rand(b,n,device=x.device).argsort(1)
        restore=order.argsort(1)
        z=self.embed(patches)+self.pos
        visible=z.gather(1,order[:,:nvisible,None].expand(-1,-1,d))
        enc=self.norm(self.blocks(visible))
        merged=torch.cat((enc,self.mask_token.expand(b,n-nvisible,d)),1)
        merged=merged.gather(1,restore[:,:,None].expand(-1,-1,d))
        mask=(restore>=nvisible)
        pred=self.decoder(merged+self.dec_pos)
        return pred,patches,mask


def masked_loss(pred,target,mask):
    return (pred-target).square().mean(-1)[mask].mean()


def nt_xent(a,b,temperature=.2):
    if len(a)!=len(b) or len(a)<2 or temperature<=0:
        raise ValueError("Matched views, at least two pairs and positive temperature required.")
    z=F.normalize(torch.cat((a,b)),dim=1)
    n=len(a)
    logits=z@z.T/temperature
    logits=logits.masked_fill(torch.eye(2*n,device=z.device,dtype=torch.bool),-torch.inf)
    target=(torch.arange(2*n,device=z.device)+n)%(2*n)
    return F.cross_entropy(logits,target)


class SSLModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=TinyCNN()
        self.projector=nn.Sequential(nn.Linear(48,64),nn.GELU(),nn.Linear(64,32))
    def forward(self,x):
        return self.projector(self.encoder(x))


class Distiller(nn.Module):
    def __init__(self):
        super().__init__()
        self.student=SSLModel()
        self.teacher=copy.deepcopy(self.student).requires_grad_(False)
        self.register_buffer("centre",torch.zeros(1,32))
    @torch.no_grad()
    def ema(self,m=.99):
        for t,s in zip(self.teacher.parameters(),self.student.parameters()):
            t.mul_(m).add_(s,alpha=1-m)
    def loss(self,x1,x2):
        s1,s2=self.student(x1),self.student(x2)
        with torch.no_grad():
            t1,t2=self.teacher(x1),self.teacher(x2)
            p1,p2=[((t-self.centre)/.04).softmax(-1) for t in (t1,t2)]
            self.centre.mul_(.9).add_(torch.cat((t1,t2)).mean(0,keepdim=True),alpha=.1)
        return -.5*((p1*F.log_softmax(s2/.1,-1)).sum(-1).mean()+
                    (p2*F.log_softmax(s1/.1,-1)).sum(-1).mean())


def collapse(X):
    X=np.asarray(X,dtype=float)
    s=np.linalg.svd(X-X.mean(0),compute_uv=False)**2
    p=s/s.sum() if s.sum()>0 else s
    p=p[p>0]
    return {"mean_variance":float(X.var(0).mean()),
            "effective_rank":float(np.exp(-(p*np.log(p)).sum())) if len(p) else 0.}


class LoRALinear(nn.Module):
    def __init__(self,base,r=4,alpha=8.):
        super().__init__()
        self.base=base.requires_grad_(False)
        self.A=nn.Parameter(torch.empty(r,base.in_features))
        self.B=nn.Parameter(torch.zeros(base.out_features,r))
        nn.init.kaiming_uniform_(self.A,a=5**.5)
        self.scale=alpha/r
    def forward(self,x):
        return self.base(x)+self.scale*F.linear(F.linear(x,self.A),self.B)


def adapt_encoder(encoder,mode):
    encoder.requires_grad_(False)
    if mode=="lora":
        for block in encoder.blocks:
            block.query=LoRALinear(block.query)
            block.value=LoRALinear(block.value)
    elif mode=="last_block":
        encoder.blocks[-1].requires_grad_(True)
    elif mode=="full":
        encoder.embed.requires_grad_(True)
        encoder.pos.requires_grad_(True)
        encoder.blocks.requires_grad_(True)
        encoder.norm.requires_grad_(True)
    elif mode!="frozen":
        raise ValueError(mode)
    return encoder


class Classifier(nn.Module):
    def __init__(self,encoder,n):
        super().__init__()
        self.encoder=encoder
        self.head=nn.Linear(48,n)
    def forward(self,x):
        return self.head(self.encoder(x))

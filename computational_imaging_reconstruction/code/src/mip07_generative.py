# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Compact conditional VAE, GAN, DDPM and rectified-flow teaching models."""
from pathlib import Path
import numpy as np
from mip07_training import fit_task,optimizer_for,metric_names,preview_image,conv_layers
import torch
from torch import nn
import torch.nn.functional as F


# ================================== 01. Vae ==================================
def mlp(cin,cout,widths,activation=nn.ReLU,dropout=0.,normalization="none"):
    layers=[]
    for w in widths:
        layers.append(nn.Linear(cin,w))
        if normalization=="layer":layers.append(nn.LayerNorm(w))
        elif normalization=="batch":layers.append(nn.BatchNorm1d(w))
        elif normalization!="none":raise ValueError("Unsupported MLP normalization")
        layers.append(activation())
        if dropout:layers.append(nn.Dropout(dropout))
        cin=w
    return nn.Sequential(*layers,nn.Linear(cin,cout))

class VAE(nn.Module):
    def __init__(self,n=32,latent=12,conditions=2,widths=(128,),dropout=0.,normalization="none",kl_weight=.1):
        super().__init__(); self.n=n; self.latent=latent;self.kl_weight=kl_weight
        self.encoder=mlp(n*n+conditions,2*latent,widths,dropout=dropout,normalization=normalization)
        self.decoder=nn.Sequential(*mlp(latent+conditions,n*n,widths,dropout=dropout,normalization=normalization),nn.Sigmoid())
    def extra_repr(self):
        return f"n={self.n}, latent={self.latent}, kl_weight={self.kl_weight}"

    def decode(self,z,c): return self.decoder(torch.cat([z,c],1)).reshape(-1,1,self.n,self.n)
    def forward(self,x,c):
        mu,logvar=self.encoder(torch.cat([x.flatten(1),c],1)).chunk(2,1)
        logvar=logvar.clamp(-12,8); z=mu+torch.exp(.5*logvar)*torch.randn_like(mu)
        return self.decode(z,c),mu,logvar
    def loss(self,x,c):
        p,mu,lv=self(x,c); return F.mse_loss(p,x,reduction='sum')/len(x)+self.kl_weight*(-.5*(1+lv-mu.square()-lv.exp()).sum(1)).mean()


# ================================== 02. Gan ==================================
class GAN(nn.Module):
    def __init__(self,n=32,latent=12,conditions=2,widths=(128,),dropout=0.,normalization="none"):
        super().__init__(); self.n=n; self.latent=latent
        self.generator=nn.Sequential(*mlp(latent+conditions,n*n,widths,lambda:nn.LeakyReLU(.2),dropout,normalization),nn.Sigmoid())
        self.discriminator=mlp(n*n+conditions,1,widths,lambda:nn.LeakyReLU(.2),dropout,normalization)
    def generate(self,z,c): return self.generator(torch.cat([z,c],1)).reshape(-1,1,self.n,self.n)
    def logits(self,x,c): return self.discriminator(torch.cat([x.flatten(1),c],1))


# ================================ 03. Timenet ================================
class TimeNet(nn.Module):
    """Concatenate time and class conditioning as spatial channels."""
    def __init__(self,conditions=2,width=24,channels=None,normalization="none",dropout=0.):
        super().__init__(); self.net=conv_layers(2+conditions,1,channels or [width,width],normalization=normalization,dropout=dropout,activation=nn.SiLU)
    def forward(self,x,t,c):
        ctx=torch.cat([t.reshape(-1,1),c],1)[:,:,None,None].expand(-1,-1,*x.shape[-2:])
        return self.net(torch.cat([x,ctx],1))


# ================================= 04. Ddpm ==================================
class DDPM(nn.Module):
    def __init__(self,steps=32,conditions=2,**kwargs):
        super().__init__(); self.net=TimeNet(conditions,**kwargs); self.steps=steps
        if steps<2:raise ValueError("DDPM requires at least two steps")
        beta=torch.linspace(.0001,.15,steps); alpha=1-beta
        self.register_buffer('beta',beta); self.register_buffer('alpha',alpha); self.register_buffer('abar',torch.cumprod(alpha,0))
    def extra_repr(self):
        return f"steps={self.steps}"

    def loss(self,x,c):
        t=torch.randint(self.steps,(len(x),),device=x.device); e=torch.randn_like(x); a=self.abar[t,None,None,None]
        return F.mse_loss(self.net(a.sqrt()*x+(1-a).sqrt()*e,t/(self.steps-1),c),e)
    @torch.no_grad()
    def sample(self,c,n=32):
        x=torch.randn(len(c),1,n,n,device=c.device)
        for i in reversed(range(self.steps)):
            e=self.net(x,torch.full((len(c),),i/(self.steps-1),device=c.device),c)
            mean=(x-self.beta[i]/torch.sqrt(1-self.abar[i])*e)/torch.sqrt(self.alpha[i])
            var=self.beta[i]*(1-self.abar[i-1])/(1-self.abar[i]) if i else 0
            x=mean+(torch.sqrt(var)*torch.randn_like(x) if i else 0)
        return x


# ============================= 05. Rectifiedflow =============================
class RectifiedFlow(nn.Module):
    def __init__(self,conditions=2,**kwargs): super().__init__(); self.net=TimeNet(conditions,**kwargs)
    def loss(self,x,c):
        z=torch.randn_like(x); t=torch.rand(len(x),device=x.device); a=t[:,None,None,None]
        return F.mse_loss(self.net((1-a)*z+a*x,t,c),x-z)
    @torch.no_grad()
    def sample(self,c,n=32,steps=32):
        x=torch.randn(len(c),1,n,n,device=c.device)
        for i in range(steps): x=x+self.net(x,torch.full((len(c),),i/steps,device=c.device),c)/steps
        return x


# ============================= 06. Fit Generator =============================
def sample_generated(model,c,n):
    if isinstance(model,VAE):return model.decode(torch.randn(len(c),model.latent,device=c.device),c)
    if isinstance(model,GAN):return model.generate(torch.randn(len(c),model.latent,device=c.device),c)
    return model.sample(c,n)

GEN_METRICS=("pixel_diversity","nearest_training_rmse","mean_intensity","outside_unit_range")

def fit_generator(model,x,c,validation,epochs=5,batch=8,device="cpu",*,options=None,checkpoint=None,output_dir=None,tag="06_generator",seed=2026):
    cfg=dict(options or {});model.to(device);x,c=x.to(device),c.to(device);vx,vc=[t.to(device) for t in validation]
    cfg.setdefault("batch", batch)
    opt=optimizer_for(model.parameters(),cfg);names=metric_names(cfg,GEN_METRICS,"pixel_diversity")
    def train_epoch(update,epoch,rng):
        return np.mean([update(lambda:model.loss(x[ids],c[ids])) for ids in torch.randperm(len(x),device=device).split(cfg["batch"])])
    def evaluate(split):
        a,b=(x,c) if split=="train" else (vx,vc)
        loss=float(model.loss(a,b));samples=sample_generated(model,b,a.shape[-1])
        return loss,generation_statistics(samples,x)
    from core.training_config import preview_examples, preview_path
    preview_selection, figure_dir = preview_examples(len(vc), cfg, output_dir, default_count=3)
    def preview(m,epoch):
        if not preview_selection:
            return
        with torch.no_grad():samples=sample_generated(m,vc[preview_selection],vx.shape[-1])
        preview_image([im[0].cpu().numpy() for im in samples],[f"Conditional draw {i+1}" for i in range(len(samples))],preview_path(figure_dir, tag, epoch),
            epoch=epoch, figsize=cfg.get("preview_figsize"))
    return fit_task(model,opt,cfg,train_epoch=train_epoch,evaluate=evaluate,identity=[x,c,vx,vc],names=names,epochs=epochs,seed=seed,device=device,checkpoint=checkpoint,preview=preview)

def fit_gan(model,x,c,epochs=5,batch=8,device="cpu",*,validation=None,options=None,checkpoint=None,output_dir=None,tag="06_gan",seed=2026):
    if validation is None:raise ValueError("Independent Validation data required for GAN monitoring.")
    cfg=dict(options or {});model.to(device);x,c=x.to(device),c.to(device);vx,vc=[t.to(device) for t in validation]
    cfg.setdefault("batch", batch)
    go=optimizer_for(model.generator.parameters(),cfg)
    do=optimizer_for(model.discriminator.parameters(),dict(cfg,**cfg.get("discriminator_optimizer",{})))
    allowed=GEN_METRICS+("generator_loss","discriminator_loss")
    names=metric_names(cfg,allowed,"generator_loss")
    if "discriminator_loss" not in names:names.append("discriminator_loss")
    def objectives(real,cond):
        z=torch.randn(len(real),model.latent,device=device);fake=model.generate(z,cond)
        d=F.softplus(-model.logits(real,cond)).mean()+F.softplus(model.logits(fake,cond)).mean()
        g=F.softplus(-model.logits(fake,cond)).mean()
        return d,g,fake
    def train_epoch(update,epoch,rng):
        losses=[]
        for ids in torch.randperm(len(x),device=device).split(cfg["batch"]):
            real,cond=x[ids],c[ids];z=torch.randn(len(ids),model.latent,device=device)
            do.zero_grad(set_to_none=True)
            d=F.softplus(-model.logits(real,cond)).mean()+F.softplus(model.logits(model.generate(z,cond).detach(),cond)).mean()
            if not torch.isfinite(d):raise ValueError("Non-finite discriminator loss")
            d.backward()
            if cfg.get("max_grad_norm") is not None:nn.utils.clip_grad_norm_(model.discriminator.parameters(),cfg["max_grad_norm"])
            do.step()
            go.zero_grad(set_to_none=True);g=F.softplus(-model.logits(model.generate(z,cond),cond)).mean()
            if not torch.isfinite(g):raise ValueError("Non-finite generator loss")
            g.backward()
            if cfg.get("max_grad_norm") is not None:nn.utils.clip_grad_norm_(model.generator.parameters(),cfg["max_grad_norm"])
            go.step();losses.append(float(d.detach()+g.detach()))
        return np.mean(losses)
    def evaluate(split):
        a,b=(x,c) if split=="train" else (vx,vc)
        d,g,samples=objectives(a,b)
        return float(d+g),dict(generation_statistics(samples,x),generator_loss=float(g),discriminator_loss=float(d))
    from core.training_config import preview_examples, preview_path
    preview_selection, figure_dir = preview_examples(len(vc), cfg, output_dir, default_count=3)
    def preview(m,epoch):
        if not preview_selection:
            return
        with torch.no_grad():samples=sample_generated(m,vc[preview_selection],vx.shape[-1])
        preview_image([im[0].cpu().numpy() for im in samples],[f"GAN draw {i+1}" for i in range(len(samples))],preview_path(figure_dir, tag, epoch),
            epoch=epoch, figsize=cfg.get("preview_figsize"))
    history=fit_task(model,go,cfg,train_epoch=train_epoch,evaluate=evaluate,identity=[x,c,vx,vc],names=names,epochs=epochs,seed=seed,device=device,checkpoint=checkpoint,preview=preview,fixed_budget=True,extra={"discriminator_optimizer":do},amp_safe=False)
    return [dict(r,discriminator_loss=r["train_discriminator_loss"],generator_loss=r["train_generator_loss"]) for r in history]

# ========================= 08. Generation Statistics =========================
@torch.no_grad()
def generation_statistics(samples,training):
    """Pixel-space diagnostic, not FID, clinical fidelity or privacy guarantee."""
    x=samples.flatten(1); y=training.flatten(1).to(x.device)
    return dict(pixel_diversity=float(x.std(0,unbiased=False).mean()),nearest_training_rmse=float(torch.cdist(x,y).min(1).values.mean()/x.shape[1]**.5),mean_intensity=float(x.mean()),outside_unit_range=float(((x<0)|(x>1)).float().mean()))


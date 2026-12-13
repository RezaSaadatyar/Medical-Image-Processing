# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Compact conditional VAE, GAN, DDPM and rectified-flow teaching models."""
from pathlib import Path
import numpy as np
from mip07_training import fit_task,optimizer_for,metric_names,preview_image
import torch
from models.generative_imaging import (mlp, VAE, GAN, TimeNet, DDPM, RectifiedFlow)
from torch import nn
import torch.nn.functional as F













# ============================= 06. Fit Generator =============================
def sample_generated(model,c,n):
    if isinstance(model,VAE):return model.decode(torch.randn(len(c),model.latent,device=c.device),c)
    if isinstance(model,GAN):return model.generate(torch.randn(len(c),model.latent,device=c.device),c)
    return model.sample(c,n)

GEN_METRICS=("pixel_diversity","nearest_training_rmse","mean_intensity","outside_unit_range")

def fit_generator(model,x,c,validation,epochs=5,batch=8,device="cpu",*,options=None,checkpoint=None,output_dir=None,tag="06_generator",seed=2026, optimizer=None):
    cfg=dict(options or {});model.to(device);x,c=x.to(device),c.to(device);vx,vc=[t.to(device) for t in validation]
    cfg.setdefault("batch", batch)
    opt=optimizer if optimizer is not None else optimizer_for(model.parameters(),cfg);names=metric_names(cfg,GEN_METRICS,"pixel_diversity")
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

def fit_gan(model,x,c,epochs=5,batch=8,device="cpu",*,validation=None,options=None,checkpoint=None,output_dir=None,tag="06_gan",seed=2026, generator_optimizer=None, discriminator_optimizer=None):
    if validation is None:raise ValueError("Independent Validation data required for GAN monitoring.")
    cfg=dict(options or {});model.to(device);x,c=x.to(device),c.to(device);vx,vc=[t.to(device) for t in validation]
    cfg.setdefault("batch", batch)
    go=generator_optimizer if generator_optimizer is not None else optimizer_for(model.generator.parameters(),cfg)
    do=discriminator_optimizer if discriminator_optimizer is not None else optimizer_for(model.discriminator.parameters(),dict(cfg,**cfg.get("discriminator_optimizer",{})))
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

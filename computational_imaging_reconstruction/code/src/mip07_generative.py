# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Compact conditional VAE, GAN, DDPM and rectified-flow teaching models."""
import torch
from torch import nn
import torch.nn.functional as F


# ================================== 01. Vae ==================================
class VAE(nn.Module):
    def __init__(self,n=32,latent=12,conditions=2):
        super().__init__(); self.n=n; self.latent=latent
        self.encoder=nn.Sequential(nn.Linear(n*n+conditions,128),nn.ReLU(),nn.Linear(128,2*latent))
        self.decoder=nn.Sequential(nn.Linear(latent+conditions,128),nn.ReLU(),nn.Linear(128,n*n),nn.Sigmoid())
    def decode(self,z,c): return self.decoder(torch.cat([z,c],1)).reshape(-1,1,self.n,self.n)
    def forward(self,x,c):
        mu,logvar=self.encoder(torch.cat([x.flatten(1),c],1)).chunk(2,1)
        logvar=logvar.clamp(-12,8); z=mu+torch.exp(.5*logvar)*torch.randn_like(mu)
        return self.decode(z,c),mu,logvar
    def loss(self,x,c):
        p,mu,lv=self(x,c); return F.mse_loss(p,x,reduction='sum')/len(x)+.1*(-.5*(1+lv-mu.square()-lv.exp()).sum(1)).mean()


# ================================== 02. Gan ==================================
class GAN(nn.Module):
    def __init__(self,n=32,latent=12,conditions=2):
        super().__init__(); self.n=n; self.latent=latent
        self.generator=nn.Sequential(nn.Linear(latent+conditions,128),nn.LeakyReLU(.2),nn.Linear(128,n*n),nn.Sigmoid())
        self.discriminator=nn.Sequential(nn.Linear(n*n+conditions,128),nn.LeakyReLU(.2),nn.Linear(128,1))
    def generate(self,z,c): return self.generator(torch.cat([z,c],1)).reshape(-1,1,self.n,self.n)
    def logits(self,x,c): return self.discriminator(torch.cat([x.flatten(1),c],1))


# ================================ 03. Timenet ================================
class TimeNet(nn.Module):
    """Concatenate time and class conditioning as spatial channels."""
    def __init__(self,conditions=2,width=24):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(2+conditions,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,width,3,padding=1),nn.SiLU(),nn.Conv2d(width,1,3,padding=1))
    def forward(self,x,t,c):
        ctx=torch.cat([t.reshape(-1,1),c],1)[:,:,None,None].expand(-1,-1,*x.shape[-2:])
        return self.net(torch.cat([x,ctx],1))


# ================================= 04. Ddpm ==================================
class DDPM(nn.Module):
    def __init__(self,steps=32,conditions=2):
        super().__init__(); self.net=TimeNet(conditions); self.steps=steps
        beta=torch.linspace(.0001,.15,steps); alpha=1-beta
        self.register_buffer('beta',beta); self.register_buffer('alpha',alpha); self.register_buffer('abar',torch.cumprod(alpha,0))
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
    def __init__(self,conditions=2): super().__init__(); self.net=TimeNet(conditions)
    def loss(self,x,c):
        z=torch.randn_like(x); t=torch.rand(len(x),device=x.device); a=t[:,None,None,None]
        return F.mse_loss(self.net((1-a)*z+a*x,t,c),x-z)
    @torch.no_grad()
    def sample(self,c,n=32,steps=32):
        x=torch.randn(len(c),1,n,n,device=c.device)
        for i in range(steps): x=x+self.net(x,torch.full((len(c),),i/steps,device=c.device),c)/steps
        return x


# ============================= 06. Fit Generator =============================
def fit_generator(model,x,c,validation,epochs=5,batch=8,device='cpu'):
    import copy
    model.to(device); x,c=x.to(device),c.to(device); vx,vc=[t.to(device) for t in validation]
    opt=torch.optim.Adam(model.parameters(),lr=.001); log=[]; best=float('inf'); state=None
    for epoch in range(epochs):
        model.train(); losses=[]
        for ids in torch.randperm(len(x),device=device).split(batch):
            opt.zero_grad(); l=model.loss(x[ids],c[ids]); l.backward(); opt.step(); losses.append(float(l.detach()))
        model.eval()
        # Fixed validation randomness; restore training RNG on exit.
        with torch.random.fork_rng(devices=[torch.device(device).index or 0] if str(device).startswith('cuda') else []),torch.no_grad():
            torch.manual_seed(142); score=float(model.loss(vx,vc))
        log.append(dict(epoch=epoch+1,train_loss=sum(losses)/len(losses),validation_loss=score))
        if score<best: best=score; state=copy.deepcopy(model.state_dict())
    if state is None: raise RuntimeError('No finite validation score')
    model.load_state_dict(state); return log


# ================================ 07. Fit Gan ================================
def fit_gan(model,x,c,epochs=5,batch=8,device='cpu'):
    model.to(device); x,c=x.to(device),c.to(device)
    go=torch.optim.Adam(model.generator.parameters(),lr=.001); do=torch.optim.Adam(model.discriminator.parameters(),lr=.001); log=[]
    for epoch in range(epochs):
        ds=[]; gs=[]
        for ids in torch.randperm(len(x),device=device).split(batch):
            real,cond=x[ids],c[ids]; z=torch.randn(len(ids),model.latent,device=device)
            do.zero_grad(); r=model.logits(real,cond); f=model.logits(model.generate(z,cond).detach(),cond)
            d=F.softplus(-r).mean()+F.softplus(f).mean(); d.backward(); do.step()
            go.zero_grad(); g=F.softplus(-model.logits(model.generate(z,cond),cond)).mean(); g.backward(); go.step()
            ds.append(float(d.detach())); gs.append(float(g.detach()))
        log.append(dict(epoch=epoch+1,discriminator_loss=sum(ds)/len(ds),generator_loss=sum(gs)/len(gs)))
    return log


# ========================= 08. Generation Statistics =========================
@torch.no_grad()
def generation_statistics(samples,training):
    """Pixel-space diagnostic, not FID, clinical fidelity or privacy guarantee."""
    x=samples.flatten(1); y=training.flatten(1).to(x.device)
    return dict(pixel_diversity=float(x.std(0,unbiased=False).mean()),nearest_training_rmse=float(torch.cdist(x,y).min(1).values.mean()/x.shape[1]**.5),mean_intensity=float(x.mean()),outside_unit_range=float(((x<0)|(x>1)).float().mean()))

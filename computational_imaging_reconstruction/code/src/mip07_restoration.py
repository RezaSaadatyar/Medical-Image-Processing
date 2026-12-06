# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Controlled image-domain degradations and lightweight PyTorch restoration."""
import numpy as np
from scipy.ndimage import gaussian_filter, zoom, median_filter
from skimage.restoration import denoise_bilateral, denoise_nl_means, denoise_tv_chambolle
import torch
from torch import nn


# ================================ 01. Degrade ================================
def degrade(x,rng,scale=2,sigma=1.,noise=.025,kind='gaussian'):
    if scale<1 or x.shape[0]%scale or x.shape[1]%scale: raise ValueError('Incompatible grid/scale')
    z=gaussian_filter(x,sigma,mode='wrap')[::scale,::scale]
    if kind=='gaussian': z=z+rng.normal(0,noise,z.shape)
    elif kind=='poisson': z=rng.poisson(np.maximum(z,0)/noise**2)*noise**2
    elif kind=='rician': z=np.hypot(z+rng.normal(0,noise,z.shape),rng.normal(0,noise,z.shape))
    else: raise ValueError('Unknown noise model')
    return z.astype(np.float32)


# ============================== 02. Interpolate ==============================
def interpolate(z,shape):
    return zoom(z,(shape[0]/z.shape[0],shape[1]/z.shape[1]),order=3)


# ============================ 03. Wiener Periodic ============================
def wiener_periodic(y,sigma=1.,lam=.01):
    impulse=np.zeros_like(y); impulse[0,0]=1
    h=np.fft.fft2(gaussian_filter(impulse,sigma,mode='wrap'))
    return np.fft.ifft2(np.conj(h)*np.fft.fft2(y)/(abs(h)**2+lam)).real


# =============================== 04. Classical ===============================
def classical(z,shape):
    up=interpolate(z,shape)
    return {'bicubic':up,'gaussian':gaussian_filter(up,1), 'median':median_filter(up,3),
            'bilateral':denoise_bilateral(up,sigma_color=.06,sigma_spatial=2,channel_axis=None),
            'nlm':denoise_nl_means(up,h=.06,fast_mode=True,channel_axis=None),
            'tv':denoise_tv_chambolle(up,weight=.04),'wiener_proxy':wiener_periodic(up)}


# ============================ 05. Restorationnet =============================
class RestorationNet(nn.Module):
    """Small residual encoder–decoder with a spatial skip, input N,1,H,W."""
    def __init__(self,width=16):
        super().__init__(); self.enc=nn.Sequential(nn.Conv2d(1,width,3,padding=1),nn.ReLU(),nn.Conv2d(width,width,3,padding=1),nn.ReLU())
        self.mid=nn.Sequential(nn.AvgPool2d(2),nn.Conv2d(width,2*width,3,padding=1),nn.ReLU(),nn.ConvTranspose2d(2*width,width,2,stride=2),nn.ReLU())
        self.out=nn.Conv2d(2*width,1,3,padding=1)
    def forward(self,x):
        h=self.enc(x); return x+self.out(torch.cat([h,self.mid(h)],dim=1))


# ============================= 06. Fit Regressor =============================
def fit_regressor(model,train,val,epochs=5,batch=8,seed=2026,device='cpu'):
    """Validation-selected state; no test tensors in training."""
    import copy
    x,y=train; vx,vy=val; model.to(device)
    optimiser=torch.optim.Adam(model.parameters(),lr=1e-3); best=np.inf; state=None; logs=[]
    gen=torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        model.train(); losses=[]
        for ids in torch.randperm(len(x),generator=gen).split(batch):
            optimiser.zero_grad(); loss=nn.functional.mse_loss(model(x[ids].to(device)),y[ids].to(device)); loss.backward(); optimiser.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad(): score=float(nn.functional.mse_loss(model(vx.to(device)),vy.to(device)))
        logs.append(dict(epoch=epoch+1,train_mse=np.mean(losses),validation_mse=score))
        if score<best: best=score; state=copy.deepcopy(model.state_dict())
    if state is None: raise RuntimeError('No finite validation checkpoint')
    model.load_state_dict(state); return logs

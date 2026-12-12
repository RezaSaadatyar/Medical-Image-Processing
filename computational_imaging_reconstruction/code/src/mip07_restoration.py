# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Controlled image-domain degradations and lightweight PyTorch restoration."""
import numpy as np
from scipy.ndimage import gaussian_filter, zoom, median_filter
from skimage.restoration import denoise_bilateral, denoise_nl_means, denoise_tv_chambolle
import torch
from torch import nn
from pathlib import Path
from mip07_operators import wavelet_prox
from mip07_training import fit_task, optimizer_for, metric_names, image_metrics, average, preview_image, norm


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
def classical(z, shape, *, method=None, gaussian_sigma=1., median_size=3,
              bilateral_color=.06, bilateral_spatial=2, nlm_h=.06, tv_weight=.04,
              wiener_sigma=1., wiener_lambda=.01, haar_threshold=.045):
    """Run one restoration method, or return the original baseline dictionary."""
    up = interpolate(z, shape)
    methods = {
        'bicubic': lambda: up,
        'gaussian': lambda: gaussian_filter(up, gaussian_sigma),
        'median': lambda: median_filter(up, median_size),
        'bilateral': lambda: denoise_bilateral(up, sigma_color=bilateral_color,
                                              sigma_spatial=bilateral_spatial, channel_axis=None),
        'nlm': lambda: denoise_nl_means(up, h=nlm_h, fast_mode=True, channel_axis=None),
        'tv': lambda: denoise_tv_chambolle(up, weight=tv_weight),
        'wiener_proxy': lambda: wiener_periodic(up, wiener_sigma, wiener_lambda),
    }
    if method is None:
        return {name: restore() for name, restore in methods.items()}
    if method == 'Haar_denoise':
        return wavelet_prox(z if z.shape == shape else up, haar_threshold, detail_only=True)
    return methods[method]()


# ============================ 05. Restorationnet =============================
class RestorationNet(nn.Module):
    """Small residual encoder–decoder with a spatial skip, input N,1,H,W."""
    def __init__(self,width=16,depth=2,normalization="none",dropout=0.):
        super().__init__()
        layers=[];cin=1
        for _ in range(depth):
            layers.append(nn.Conv2d(cin,width,3,padding=1))
            if normalization!="none":layers.append(norm(width,2,normalization))
            layers.append(nn.ReLU())
            if dropout:layers.append(nn.Dropout2d(dropout))
            cin=width
        if depth<1:raise ValueError("depth must be positive.")
        self.enc=nn.Sequential(*layers)
        self.mid=nn.Sequential(nn.AvgPool2d(2),nn.Conv2d(width,2*width,3,padding=1),nn.ReLU(),nn.ConvTranspose2d(2*width,width,2,stride=2),nn.ReLU())
        self.out=nn.Conv2d(2*width,1,3,padding=1)
    def forward(self,x):
        h=self.enc(x); return x+self.out(torch.cat([h,self.mid(h)],dim=1))


# ============================= 06. Fit Regressor =============================
def fit_regressor(model,train,val,epochs=5,batch=8,seed=2026,device="cpu",*,options=None,checkpoint=None,output_dir=None,tag="restoration"):
    cfg=dict(options or {});model.to(device)
    cfg.setdefault("batch", batch)
    opt=optimizer_for(model.parameters(),cfg)
    names=metric_names(cfg,("rmse","nmse","psnr","ssim","gradient_rmse"),"rmse")
    criterion={"mse":nn.MSELoss(),"mae":nn.L1Loss(),"smooth_l1":nn.SmoothL1Loss(beta=cfg.get("beta",1.))}[cfg.get("loss","mse")]
    def train_epoch(update,epoch,rng):
        x,y=train;gen=torch.Generator().manual_seed(seed+epoch-1)
        return np.mean([update(lambda:criterion(model(x[ids].to(device)),y[ids].to(device))) for ids in torch.randperm(len(x),generator=gen).split(cfg["batch"])])
    def evaluate(split):
        x,y=train if split=="train" else val
        pred=model(x.to(device));loss=float(criterion(pred,y.to(device)))
        return loss,average([image_metrics(r[0],p[0]) for r,p in zip(y.cpu().numpy(),pred.cpu().numpy())])
    from core.training_config import preview_examples, preview_path
    preview_selection, figure_dir = preview_examples(len(val[0]), cfg, output_dir)
    def preview(m, epoch):
        for index in preview_selection:
            figure_path = preview_path(figure_dir, tag, epoch, index=index if len(preview_selection)>1 else None)
            x,y=val;m.eval()
            with torch.no_grad():p=m(x[index:index+1].to(device))[0,0].cpu().numpy()
            preview_image([x[index,0].numpy(),y[index,0].numpy(),p],["Input","Reference","Prediction"],figure_path,
                epoch=epoch, figsize=cfg.get("preview_figsize"))
    hist=fit_task(model,opt,cfg,train_epoch=train_epoch,evaluate=evaluate,identity=[train,val],names=names,epochs=epochs,seed=seed,device=device,checkpoint=checkpoint,preview=preview)
    return [dict(r,train_mse=r["train_loss"],validation_mse=r["val_loss"]) for r in hist] if cfg.get("loss","mse")=="mse" else hist

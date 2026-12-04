# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Compact PyTorch operator models and independent field evaluation."""
from __future__ import annotations

from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from scipy.integrate import trapezoid
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mip09_common import field_errors


# ============================= 01. Input Contract ============================
def validate_family(family):
    p=np.asarray(family['parameters']); x=np.asarray(family['x']); a=np.asarray(family['inputs']); y=np.asarray(family['targets']); s=np.asarray(family['split']); ids=np.asarray(family['case_id']); exact=np.asarray(family['analytic'])
    if p.ndim!=2 or p.shape[1]!=5 or x.ndim!=1 or len(x)<4 or not np.allclose(np.diff(x),x[1]-x[0]) or x[1]<=x[0] or not np.allclose(x[[0,-1]],[0,1]):
        raise ValueError('Incompatible manufactured family grid or parameter schema.')
    if a.shape!=(len(p),len(x),5) or y.shape!=(len(p),len(x)) or exact.shape!=y.shape or len(s)!=len(p) or len(ids)!=len(p) or len(set(ids.tolist()))!=len(ids):
        raise ValueError('Inconsistent case/field alignment.')
    if not all(np.isfinite(v).all() for v in [a,y,p,x,exact]) or np.any(p[:,0]<=0) or len(np.unique(p,axis=0))!=len(p):
        raise ValueError('Non-finite, nonphysical or duplicate independent cases.')
    if set(s.tolist())!={'train','validation','test','ood'}: raise ValueError('Four distinct split roles required.')
    if not np.allclose(a[:,:,1],p[:,0,None]) or not np.allclose(a[:,:,2],p[:,3,None]) or not np.allclose(a[:,:,3],p[:,4,None]) or not np.allclose(a[:,:,4],x) or not np.allclose(y[:,0],p[:,3]) or not np.allclose(y[:,-1],p[:,4]):
        raise ValueError('Incorrect forcing metadata, coordinates or boundary values.')
    expected=p[:,0,None]*np.pi**2*(p[:,1,None]*np.sin(np.pi*x)+4*p[:,2,None]*np.sin(2*np.pi*x))
    independent=p[:,1,None]*np.sin(np.pi*x)+p[:,2,None]*np.sin(2*np.pi*x)+p[:,3,None]*(1-x)+p[:,4,None]*x
    if not np.allclose(a[:,:,0],expected) or not np.allclose(exact,independent): raise ValueError('Manufactured reference mismatch.')
    errors=np.sqrt(np.mean((y-exact)**2,axis=1))
    if np.max(errors)>.02: raise ValueError('Solver-reference error too large for this dimensionless teaching family.')
    return {role:np.flatnonzero(s==role) for role in ('train','validation','test','ood')}


# ============================= 02. Neural Models =============================
class PointMLP(nn.Module):
    """Local feature baseline, including the analytic forcing and coordinates."""
    def __init__(self,width=48):
        super().__init__(); self.net=nn.Sequential(nn.Linear(5,width),nn.GELU(),nn.Linear(width,width),nn.GELU(),nn.Linear(width,1))
    def forward(self,a): return self.net(a).squeeze(-1)


class ConvBaseline(nn.Module):
    def __init__(self,width=32):
        super().__init__(); self.net=nn.Sequential(nn.Conv1d(5,width,5,padding=2),nn.GELU(),nn.Conv1d(width,width,5,padding=2),nn.GELU(),nn.Conv1d(width,1,1))
    def forward(self,a): return self.net(a.transpose(1,2)).squeeze(1)


class SpectralConv(nn.Module):
    """Truncated rFFT multiplier on the final spatial dimension."""
    def __init__(self,width,modes):
        super().__init__(); self.modes=modes; self.weight=nn.Parameter(torch.randn(width,width,modes,dtype=torch.cfloat)/width)
    def forward(self,x):
        spec=torch.fft.rfft(x,dim=-1); m=min(self.modes,spec.shape[-1]); out=spec.new_zeros(x.shape[0],x.shape[1],spec.shape[-1]); out[:,:,:m]=torch.einsum('bim,iom->bom',spec[:,:,:m],self.weight[:,:,:m]); return torch.fft.irfft(out,n=x.shape[-1],dim=-1)


class FNO1d(nn.Module):
    """Educational FNO with pointwise skip paths and padded non-periodic grid."""
    def __init__(self,width=24,modes=12,depth=3):
        super().__init__(); self.lift=nn.Linear(5,width); self.spectral=nn.ModuleList([SpectralConv(width,modes) for _ in range(depth)]); self.local=nn.ModuleList([nn.Conv1d(width,width,1) for _ in range(depth)]); self.project=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,1))
    def forward(self,a):
        x=self.lift(a).transpose(1,2); n=x.shape[-1]; x=nn.functional.pad(x,(0,max(1,n//8)))
        for spec,local in zip(self.spectral,self.local): x=nn.functional.gelu(spec(x)+local(x))
        return self.project(x[:,:,:n].transpose(1,2)).squeeze(-1)


class DeepONet(nn.Module):
    """Branch samples forcing and constants; trunk evaluates query coordinate."""
    def __init__(self,sensors=33,width=48):
        super().__init__(); self.sensors=sensors; self.branch=nn.Sequential(nn.Linear(sensors+3,width),nn.Tanh(),nn.Linear(width,width)); self.trunk=nn.Sequential(nn.Linear(1,width),nn.Tanh(),nn.Linear(width,width)); self.bias=nn.Parameter(torch.zeros(()))
    def forward(self,a):
        forcing=nn.functional.interpolate(a[:,:,0].unsqueeze(1),size=self.sensors,mode='linear',align_corners=True).squeeze(1)
        b=self.branch(torch.cat([forcing,a[:,0,1:4]],dim=-1)); t=self.trunk(a[:,:,4:5]); return torch.einsum('bi,bni->bn',b,t)+self.bias


class ChainGraph(nn.Module):
    """A mesh graph surrogate on a line, using symmetric neighbour aggregation."""
    def __init__(self,width=32,depth=4):
        super().__init__(); self.lift=nn.Linear(5,width); self.update=nn.ModuleList([nn.Linear(2*width,width) for _ in range(depth)]); self.head=nn.Linear(width,1)
    def forward(self,a):
        h=self.lift(a)
        for layer in self.update:
            n=torch.zeros_like(h); n[:,1:]+=h[:,:-1]; n[:,:-1]+=h[:,1:]; count=torch.full((1,h.shape[1],1),2.,device=h.device,dtype=h.dtype); count[:,[0,-1]]=1
            h=h+nn.functional.gelu(layer(torch.cat([h,n/count],dim=-1)))
        return self.head(h).squeeze(-1)


class ParametricPINN(nn.Module):
    """Point network on coordinate and parameters; exact Dirichlet enforcement."""
    def __init__(self,width=48):
        super().__init__(); self.net=nn.Sequential(nn.Linear(6,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
    def forward(self,parameters,x):
        if x.ndim!=2 or parameters.shape!=(x.shape[0],5): raise ValueError('PINN case/coordinate mismatch.')
        p=parameters[:,None,:].expand(-1,x.shape[1],-1); z=x.unsqueeze(-1); correction=self.net(torch.cat([p,z],-1)).squeeze(-1)
        return parameters[:,3,None]*(1-x)+parameters[:,4,None]*x+x*(1-x)*correction


def pinn_residual(model,parameters,x):
    """Autograd physical residual in the dimensionless coordinate."""
    x=x.detach().clone().requires_grad_(True); u=model(parameters,x)
    du=torch.autograd.grad(u,x,torch.ones_like(u),create_graph=True)[0]; d2=torch.autograd.grad(du,x,torch.ones_like(du),create_graph=True)[0]
    k,a,b=parameters[:,:3].T
    source=k[:,None]*torch.pi**2*(a[:,None]*torch.sin(torch.pi*x)+4*b[:,None]*torch.sin(2*torch.pi*x))
    return u,-k[:,None]*d2-source


# ============================= 03. Model Fitting =============================
def fit_operator(model,inputs,targets,train,val,*,epochs=35,batch_size=16,seed=902,device='cpu',lr=1e-3):
    """Fit train only, choose minimum validation MSE; retain complete history."""
    if set(train)&set(val) or not len(train) or not len(val): raise ValueError('Independent train and validation cases required.')
    model=model.to(device); a=torch.as_tensor(inputs,dtype=torch.float32); y=torch.as_tensor(targets,dtype=torch.float32)
    # Input normalisation uses training cases only. Constant channels remain stable.
    mean=a[train].mean((0,1)); std=a[train].std((0,1),unbiased=False).clamp_min(1e-6); z=(a-mean)/std
    dl=DataLoader(TensorDataset(z[train],y[train]),batch_size=batch_size,shuffle=True,generator=torch.Generator().manual_seed(seed)); opt=torch.optim.Adam(model.parameters(),lr=lr)
    best=float('inf'); state=None; hist=[]; start=perf_counter()
    for epoch in range(1,epochs+1):
        model.train(); losses=[]; sizes=[]
        for xb,yb in dl:
            opt.zero_grad(); loss=nn.functional.mse_loss(model(xb.to(device)),yb.to(device)); loss.backward(); opt.step(); losses.append(loss.item()); sizes.append(len(xb))
        model.eval()
        with torch.no_grad(): valid=nn.functional.mse_loss(model(z[val].to(device)),y[val].to(device)).item()
        if not np.isfinite(valid): raise FloatingPointError('Non-finite validation loss.')
        hist.append({'epoch':epoch,'train_mse':float(np.average(losses,weights=sizes)),'validation_mse':valid})
        if valid<best: best=valid; state=deepcopy(model.state_dict()); selected=epoch
    model.load_state_dict(state)
    return model,mean,std,hist,selected,perf_counter()-start


def predict_operator(model,inputs,mean,std,device='cpu'):
    model.eval(); z=(torch.as_tensor(inputs,dtype=torch.float32)-mean)/std
    if str(device).startswith('cuda'): torch.cuda.synchronize()
    start=perf_counter()
    with torch.no_grad(): out=model(z.to(device)).cpu().numpy()
    return out,perf_counter()-start


def fit_pinn(model,parameters,x,targets,train,val,*,physics_weight=.1,epochs=60,seed=902,device='cpu'):
    """Fit paired data and optional collocation residual; no Test-informed tuning."""
    if set(train)&set(val) or not len(train) or not len(val) or physics_weight<0: raise ValueError('Invalid training split or residual weight.')
    model=model.to(device); p=torch.as_tensor(parameters,dtype=torch.float32,device=device); grid=torch.as_tensor(x,dtype=torch.float32,device=device); y=torch.as_tensor(targets,dtype=torch.float32,device=device)
    opt=torch.optim.Adam(model.parameters(),lr=2e-3); rng=np.random.default_rng(seed); best=float('inf'); state=None; hist=[]; start=perf_counter()
    for epoch in range(1,epochs+1):
        model.train(); losses=[]; physics=[]
        for idx in np.array_split(rng.permutation(train),max(1,int(np.ceil(len(train)/16)))):
            batch=p[idx]; g=grid.expand(len(idx),-1); opt.zero_grad(); pred=model(batch,g); data=nn.functional.mse_loss(pred,y[idx]); loss=data
            residual_value=0.
            if physics_weight:
                colloc=torch.as_tensor(rng.uniform(.001,.999,(len(idx),24)),dtype=torch.float32,device=device)
                _,res=pinn_residual(model,batch,colloc); term=(res/20).square().mean(); loss=data+physics_weight*term; residual_value=term.item()
            loss.backward(); opt.step(); losses.append(data.item()); physics.append(residual_value)
        model.eval()
        with torch.no_grad(): valid=nn.functional.mse_loss(model(p[val],grid.expand(len(val),-1)),y[val]).item()
        if not np.isfinite(valid): raise FloatingPointError('Non-finite PINN validation loss.')
        hist.append({'epoch':epoch,'train_mse':float(np.mean(losses)),'scaled_physics_mse':float(np.mean(physics)),'validation_mse':valid})
        if valid<best: best=valid; state=deepcopy(model.state_dict()); selected=epoch
    model.load_state_dict(state); return model,hist,selected,perf_counter()-start


def predict_pinn(model,parameters,x,device='cpu'):
    model.eval(); p=torch.as_tensor(parameters,dtype=torch.float32,device=device); g=torch.as_tensor(x,dtype=torch.float32,device=device).expand(len(p),-1); start=perf_counter()
    with torch.no_grad(): out=model(p,g).cpu().numpy()
    return out,perf_counter()-start


# ============================ 04. Physics Metrics ============================
def evaluate_field(prediction,reference,analytic,inputs,case_id,split,model_name):
    pred,y,truth,a=np.asarray(prediction,float),np.asarray(reference,float),np.asarray(analytic,float),np.asarray(inputs,float)
    if pred.shape!=y.shape or truth.shape!=y.shape or a.shape!=(*y.shape,5): raise ValueError('Incompatible field evaluation inputs.')
    rows=[]
    for u,v,w,z,c,r in zip(pred,y,truth,a,case_id,split):
        h=z[1,4]-z[0,4]; res=-z[1:-1,1]*(u[2:]-2*u[1:-1]+u[:-2])/h**2-z[1:-1,0]
        rows.append({'model':model_name,'case_id':str(c),'split':str(r),**field_errors(u,v),
                     'analytic_rmse':field_errors(u,w)['rmse'],'residual_rmse':float(np.sqrt(np.mean(res**2))),
                     'bc_max_error':float(max(abs(u[0]-z[0,2]),abs(u[-1]-z[-1,3]))),
                     'integral_error':float(abs(trapezoid(u-v,z[:,4])))})
    return rows


def gp_baseline(parameters,targets,train,evaluation):
    """Multioutput GP with shared fixed RBF kernel, independent output noise model."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    from sklearn.preprocessing import StandardScaler
    x=np.asarray(parameters,float); y=np.asarray(targets,float)
    if set(train)&set(evaluation): raise ValueError('GP evaluation overlaps fitting cases.')
    scale=StandardScaler().fit(x[train]); gp=GaussianProcessRegressor(kernel=RBF(1.5)+WhiteKernel(1e-4),optimizer=None,normalize_y=True)
    start=perf_counter(); gp.fit(scale.transform(x[train]),y[train]); fit_time=perf_counter()-start; start=perf_counter(); pred,std=gp.predict(scale.transform(x[evaluation]),return_std=True)
    return pred,std,fit_time,perf_counter()-start

# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Compact PyTorch operator models and independent field evaluation."""
from __future__ import annotations

from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from scipy.integrate import trapezoid
from torch import nn
from models.scientific import (PointMLP, ConvBaseline, SpectralConv, FNO1d, DeepONet,
                               ChainGraph, ParametricPINN, activation_for, dense_layers)
from torch.utils.data import DataLoader, TensorDataset

from mip09_common import field_errors
from core.training_config import preview_examples, preview_path, retain_epoch_previews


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
    h = x[1] - x[0]
    discrete_forcing = -p[:, 0, None] * (y[:, 2:] - 2 * y[:, 1:-1] + y[:, :-2]) / h**2
    dtype_tolerance = np.finfo(y.dtype).eps * 8 / h**2 if y.dtype.kind == 'f' else 0
    reference_scale = max(1.0, float(np.abs(expected).max()))
    if np.abs(discrete_forcing - a[:, 1:-1, 0]).max() > max(1e-9, dtype_tolerance) * reference_scale:
        raise ValueError('Numerical reference fails the discrete forcing equation.')
    errors=np.sqrt(np.mean((y-exact)**2,axis=1))
    if np.max(errors)>.02: raise ValueError('Solver-reference error too large for this dimensionless teaching family.')
    return {role:np.flatnonzero(s==role) for role in ('train','validation','test','ood')}


def validate_case_splits(train, held, n_cases):
    """Reject repeated, overlapping and out-of-range independent case indices."""
    def indices(values, split):
        values = np.asarray(values)
        if (values.ndim != 1 or values.size == 0 or values.dtype.kind not in "iu"
                or np.any(values < 0) or np.any(values >= n_cases)):
            raise ValueError(f"{split} needs nonempty, in-range integer case indices.")
        if len(np.unique(values)) != len(values):
            raise ValueError(f"{split} contains repeated case indices.")
        return values.astype(np.intp, copy=False)

    train, held = indices(train, "Training"), indices(held, "Held-out evaluation")
    if np.intersect1d(train, held).size:
        raise ValueError("Training and held-out evaluation case indices overlap.")
    return train, held


def pinn_residual(model,parameters,x):
    """Autograd physical residual in the dimensionless coordinate."""
    x=x.detach().clone().requires_grad_(True); u=model(parameters,x)
    du=torch.autograd.grad(u,x,torch.ones_like(u),create_graph=True)[0]; d2=torch.autograd.grad(du,x,torch.ones_like(du),create_graph=True)[0]
    k,a,b=parameters[:,:3].T
    source=k[:,None]*torch.pi**2*(a[:,None]*torch.sin(torch.pi*x)+4*b[:,None]*torch.sin(2*torch.pi*x))
    return u,-k[:,None]*d2-source


# ============================= 03. Model Fitting =============================
def fit_operator(model,inputs,targets,train,val,*,epochs=35,batch_size=16,seed=902,device="cpu",lr=1e-3,
                 options=None,checkpoint=None,output_dir=None,tag="operator",optimizer=None,criterion=None):
    from mip09_training import fit_epochs,optimizer_for,loss_for,field_metrics,preview_field
    inputs, targets = np.asarray(inputs), np.asarray(targets)
    train, val = validate_case_splits(train, val, len(targets))
    cfg=dict(options or {})
    cfg.setdefault("batch_size", batch_size)
    cfg.setdefault("lr", lr)
    model=model.to(device);a=torch.as_tensor(inputs,dtype=torch.float32);y=torch.as_tensor(targets,dtype=torch.float32)
    mean=a[train].mean((0,1));std=a[train].std((0,1),unbiased=False).clamp_min(1e-6);z=(a-mean)/std
    dl=DataLoader(TensorDataset(z[train],y[train]),batch_size=cfg["batch_size"],shuffle=True,generator=torch.Generator().manual_seed(seed))
    opt = optimizer if optimizer is not None else optimizer_for(model, cfg, lr)
    criterion = criterion if criterion is not None else loss_for(cfg)
    def train_epoch(update,rng):
        losses=[];sizes=[]
        for xb,yb in dl:
            losses.append(update(lambda:criterion(model(xb.to(device)),yb.to(device))));sizes.append(len(xb))
        return {"train_loss":float(np.average(losses,weights=sizes))}
    def evaluate(split,names):
        idx=train if split=="train" else val
        pred=model(z[idx].to(device));target=y[idx].to(device)
        return dict(loss=float(criterion(pred,target)),mse=float(nn.functional.mse_loss(pred,target)),
                    **{k:v for k,v in field_metrics(pred.cpu().numpy(),targets[idx],inputs[idx],names).items() if k!="mse"})
    preview_selection, figure_dir = preview_examples(len(val), cfg, output_dir)
    if output_dir is None and figure_dir is None:
        preview_selection = []
    def preview(m, epoch):
        for index in preview_selection:
            figure_path = preview_path(figure_dir, f"05_{tag}", epoch, index=index if len(preview_selection)>1 else None)
            i=val[index]
            with torch.no_grad():pred=m(z[i:i+1].to(device))[0].cpu().numpy()
            preview_field(inputs[i,:,4],inputs[i,:,0],targets[i],pred,figure_path,epoch,
                          figsize=cfg.get("preview_figsize", (10, 3.5)))
    h,selected,seconds=fit_epochs(model,opt,cfg,train_epoch=train_epoch,evaluate=evaluate,identity=[inputs[train],targets[train],inputs[val],targets[val],train,val,mean,std],
        epochs=epochs,seed=seed,device=device,checkpoint=checkpoint,preview=preview if preview_selection else None,
        loss_identity=repr(criterion),amp_safe=not isinstance(model,FNO1d),loaders=(dl,))
    retain_epoch_previews(figure_dir, f"05_{tag}",
                          {1, h[-1]["epoch"]} if preview_selection else set(),
                          indices=preview_selection if len(preview_selection) > 1 else (None,),
                          output_dir=output_dir)
    return model,mean,std,h,selected,seconds


def predict_operator(model,inputs,mean,std,device='cpu'):
    model.eval(); z=(torch.as_tensor(inputs,dtype=torch.float32)-mean)/std
    if str(device).startswith('cuda'): torch.cuda.synchronize()
    start=perf_counter()
    with torch.no_grad(): out=model(z.to(device)).cpu().numpy()
    return out,perf_counter()-start


def fit_pinn(model,parameters,x,targets,train,val,*,physics_weight=.1,epochs=60,seed=902,device="cpu",
             options=None,checkpoint=None,output_dir=None,tag="pinn",optimizer=None,criterion=None):
    from mip09_training import fit_epochs,optimizer_for,loss_for,field_metrics,preview_field
    parameters, x, targets = np.asarray(parameters), np.asarray(x), np.asarray(targets)
    train, val = validate_case_splits(train, val, len(targets))
    cfg=dict(options or {});physics_weight=cfg.get("physics_weight",physics_weight)
    if not np.isfinite(physics_weight) or physics_weight < 0:
        raise ValueError("Expected a finite nonnegative residual weight.")
    model=model.to(device);p=torch.as_tensor(parameters,dtype=torch.float32,device=device);grid=torch.as_tensor(x,dtype=torch.float32,device=device);y=torch.as_tensor(targets,dtype=torch.float32,device=device)
    opt = optimizer if optimizer is not None else optimizer_for(model, cfg, .002)
    criterion = criterion if criterion is not None else loss_for(cfg)
    batch_size=cfg.get("batch_size",16);collocation=cfg.get("collocation_points",24);scale=cfg.get("residual_scale",20.)
    if min(batch_size,collocation,scale)<=0:raise ValueError("Invalid PINN batch or collocation configuration.")
    par=np.asarray(parameters);raw=np.stack([par[:,0,None]*np.pi**2*(par[:,1,None]*np.sin(np.pi*x)+4*par[:,2,None]*np.sin(2*np.pi*x)),
        *[np.broadcast_to(par[:,j,None],targets.shape) for j in (0,3,4)],np.broadcast_to(x,targets.shape)],axis=-1)
    def train_epoch(update,rng):
        data_values=[];physics_values=[];objectives=[];sizes=[]
        for idx in np.array_split(rng.permutation(train),max(1,int(np.ceil(len(train)/batch_size)))):
            batch=p[idx];g=grid.expand(len(idx),-1)
            def closure():
                pred=model(batch,g);data=criterion(pred,y[idx]);term=data.new_zeros(())
                if physics_weight:
                    colloc=torch.as_tensor(rng.uniform(.001,.999,(len(idx),collocation)),dtype=torch.float32,device=device)
                    _,res=pinn_residual(model,batch,colloc);term=(res/scale).square().mean()
                data_values.append(float(data.detach()));physics_values.append(float(term.detach()))
                return data+physics_weight*term
            objectives.append(update(closure));sizes.append(len(idx))
        return dict(train_loss=float(np.average(data_values,weights=sizes)),train_objective=float(np.average(objectives,weights=sizes)),
                    scaled_physics_mse=float(np.average(physics_values,weights=sizes)))
    def evaluate(split,names):
        idx=train if split=="train" else val;pred=model(p[idx],grid.expand(len(idx),-1));target=y[idx]
        result=dict(loss=float(criterion(pred,target)),mse=float(nn.functional.mse_loss(pred,target)),
                    **field_metrics(pred.cpu().numpy(),targets[idx],raw[idx],names))
        # Independent grid derivative residual, not the stochastic training collocation term.
        with torch.enable_grad():
            _,res=pinn_residual(model,p[idx],grid.expand(len(idx),-1))
        result["scaled_physics_mse"]=float((res.detach()/scale).square().mean())
        return result
    preview_selection, figure_dir = preview_examples(len(val), cfg, output_dir)
    if output_dir is None and figure_dir is None:
        preview_selection = []
    def preview(m, epoch):
        for index in preview_selection:
            figure_path = preview_path(figure_dir, f"05_{tag}", epoch, index=index if len(preview_selection)>1 else None)
            i=val[index]
            with torch.no_grad():pred=m(p[i:i+1],grid[None])[0].cpu().numpy()
            preview_field(x,raw[i,:,0],targets[i],pred,figure_path,epoch,
                          figsize=cfg.get("preview_figsize", (10, 3.5)))
    history, selected, seconds = fit_epochs(
        model,opt,cfg,train_epoch=train_epoch,evaluate=evaluate,
        identity=[parameters[train],targets[train],parameters[val],targets[val],x,train,val,physics_weight,collocation,scale],
        epochs=epochs,seed=seed,device=device,checkpoint=checkpoint,
        preview=preview if preview_selection else None,amp_safe=False,physics=True,
        loss_identity=repr(criterion),
    )
    retain_epoch_previews(figure_dir, f"05_{tag}",
                          {1, history[-1]["epoch"]} if preview_selection else set(),
                          indices=preview_selection if len(preview_selection) > 1 else (None,),
                          output_dir=output_dir)
    return model, history, selected, seconds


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


def gp_baseline(parameters,targets,train,evaluation,*,length_scale=1.5,noise=1e-4,checkpoint=None,resume=False):
    """Multioutput GP with shared fixed RBF kernel, independent output noise model."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    from sklearn.preprocessing import StandardScaler
    x=np.asarray(parameters,float); y=np.asarray(targets,float)
    train, evaluation = validate_case_splits(train, evaluation, len(y))
    def fit():
        scale=StandardScaler().fit(x[train]);gp=GaussianProcessRegressor(kernel=RBF(length_scale)+WhiteKernel(noise),optimizer=None,normalize_y=True)
        gp.fit(scale.transform(x[train]),y[train]);return scale,gp
    start=perf_counter()
    if checkpoint:
        from mip09_training import completed_fit
        scale,gp=completed_fit(checkpoint,{"length_scale":length_scale,"noise":noise},(x[train],y[train]),fit,resume=resume)
    else:scale,gp=fit()
    fit_time=perf_counter()-start;start=perf_counter();pred,std=gp.predict(scale.transform(x[evaluation]),return_std=True)
    return pred,std,fit_time,perf_counter()-start


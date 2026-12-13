# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Synthetic tumour dynamics, inverse calibration and model discrepancy."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.special import logsumexp
from scipy.interpolate import RegularGridInterpolator


# ========================== 01. Mechanistic Dynamics =========================
def logistic(times,initial,rate,capacity):
    t=np.asarray(times,float)
    if min(initial,capacity)<=0 or initial>capacity or rate<0 or not np.isfinite([initial,rate,capacity]).all() or not np.isfinite(t).all() or np.any(t<0): raise ValueError('Invalid logistic parameters.')
    return capacity/(1+(capacity/initial-1)*np.exp(-rate*t))


def reaction_diffusion(initial,diffusivity,rate,capacity,dx,times,*,max_dt=.05,discrepancy=0.):
    """Cell-centred 1D finite-volume reaction–diffusion, zero boundary flux.

    Diffusivity mm²/day, rate day⁻¹, dx mm, times day. Discrepancy is a
    separate perturbation of the forward reaction law, not observation noise.
    """
    u=np.asarray(initial,float).copy(); t=np.asarray(times,float)
    if u.ndim!=1 or len(u)<3 or min(diffusivity,rate,discrepancy)<0 or min(capacity,dx,max_dt)<=0 or not np.isfinite(np.r_[u,t,diffusivity,rate,capacity,dx,max_dt,discrepancy]).all() or np.any((u<0)|(u>capacity)) or t.ndim!=1 or not len(t) or t[0]<0 or np.any(np.diff(t)<=0): raise ValueError('Nonphysical or inconsistent reaction–diffusion input.')
    # Combined monotone step bound; the reaction rate may vary across the domain.
    dt_limit=min(max_dt,.9/(2*diffusivity/dx**2+rate+discrepancy+1e-12)); pattern=(1+np.sin(np.linspace(0,np.pi,len(u))))/2
    output=[]; current=0.
    for target in t:
        n=max(1,int(np.ceil((target-current)/dt_limit))); dt=(target-current)/n
        for _ in range(n):
            padded=np.pad(u,1,mode='edge'); lap=(padded[2:]-2*u+padded[:-2])/dx**2
            reaction=(rate+discrepancy*pattern)*u*(1-u/capacity)
            u=u+dt*(diffusivity*lap+reaction)
            if not np.isfinite(u).all() or np.any((u<-1e-10)|(u>capacity+1e-10)): raise FloatingPointError('Positivity/capacity or stability failure.')
        output.append(u.copy()); current=target
    return np.asarray(output)


def observation_operator(fields,indices):
    """Sparse spatial samples from each observed time; no full field is assumed."""
    f=np.asarray(fields,float); idx=np.asarray(indices,int)
    if f.ndim!=2 or idx.ndim!=1 or not len(idx) or np.any((idx<0)|(idx>=f.shape[1])) or len(set(idx))!=len(idx): raise ValueError('Invalid independent observation specification.')
    return f[:,idx].ravel()


# ========================== 02. Inverse Calibration ==========================
def direct_fit(forward,observed,sigma,bounds,starts,*,max_nfev=100,ftol=1e-8,xtol=1e-8,gtol=1e-8):
    """Bounded multi-start least squares; report Jacobian singular values."""
    y=np.asarray(observed,float); lo,hi=map(lambda x:np.asarray(x,float),bounds)
    if (y.ndim != 1 or not y.size or not np.isfinite(y).all()
            or not np.isfinite(sigma) or sigma <= 0
            or lo.ndim != 1 or hi.shape != lo.shape or not np.isfinite([lo, hi]).all()
            or np.any(lo >= hi)):
        raise ValueError('Invalid observation/noise/bounds.')

    def residual(theta):
        predicted = np.asarray(forward(theta), float)
        if predicted.shape != y.shape or not np.isfinite(predicted).all():
            raise ValueError('Expected a finite prediction aligned to the observed vector.')
        return (predicted - y) / sigma

    fits=[]
    for x in starts:
        x=np.asarray(x,float)
        if x.shape != lo.shape or not np.isfinite(x).all() or np.any(x<lo) or np.any(x>hi):
            raise ValueError('Initial parameters outside fitting domain.')
        fit=least_squares(residual,x,bounds=(lo,hi),x_scale='jac',max_nfev=max_nfev,ftol=ftol,xtol=xtol,gtol=gtol)
        fits.append(fit)
    successful=[f for f in fits if f.success and np.isfinite(f.cost)]
    if not successful: raise RuntimeError('No inverse fit converged.')
    best=min(successful,key=lambda f:f.cost); sv=np.linalg.svd(best.jac,compute_uv=False)
    return best.x,{'cost':float(best.cost),'jacobian_singular_values':sv,'jacobian_condition':float(sv[0]/sv[-1]) if sv[-1]>0 else np.inf,'starts':[{'success':bool(f.success),'cost':float(f.cost),'evaluations':int(f.nfev),'theta':f.x.tolist()} for f in fits]}


def forward_grid(forward,axes):
    """Deterministic interpolation surrogate generated independently of observations."""
    axes=tuple(np.asarray(a,float) for a in axes)
    if any(a.ndim!=1 or len(a)<2 or np.any(np.diff(a)<=0) for a in axes): raise ValueError('Invalid calibration grid.')
    params=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1); flat=params.reshape(-1,len(axes)); simulations=np.stack([forward(theta) for theta in flat]); values=simulations.reshape(*params.shape[:-1],*simulations.shape[1:]); model=RegularGridInterpolator(axes,values,bounds_error=True)
    return flat,simulations,lambda theta:model(np.asarray(theta,float)[None,:])[0]


def grid_posterior(parameters,simulations,observed,sigma,prior_mean=None,prior_sd=None):
    """Discrete uniform-grid posterior for independent Gaussian observations.

    Optional Gaussian prior density is evaluated on the fixed grid. Parameter
    grid must have equal spacing per dimension for equal quadrature weights.
    """
    p,z,y=np.asarray(parameters,float),np.asarray(simulations,float),np.asarray(observed,float)
    if (p.ndim != 2 or not p.size or y.ndim != 1 or not y.size or z.shape != (len(p), len(y))
            or not np.isfinite(sigma) or sigma <= 0 or not all(np.isfinite(v).all() for v in (p,z,y))):
        raise ValueError('Invalid posterior inputs.')
    axes = [np.unique(column) for column in p.T]
    if np.prod([len(axis) for axis in axes]) != len(p) or len(np.unique(p, axis=0)) != len(p):
        raise ValueError('Posterior grid must contain each Cartesian point exactly once.')
    for axis in axes:
        if len(axis)>2 and not np.allclose(np.diff(axis),np.diff(axis)[0]):
            raise ValueError('Uniform quadrature spacing required.')
    logw=-.5*np.sum(((z-y)/sigma)**2,axis=1)
    if prior_mean is not None:
        mean,sd=np.asarray(prior_mean,float),np.asarray(prior_sd,float)
        if mean.shape!=(p.shape[1],) or sd.shape!=mean.shape or not np.isfinite([mean,sd]).all() or np.any(sd<=0): raise ValueError('Valid Gaussian prior required.')
        logw-=.5*np.sum(((p-mean)/sd)**2,axis=1)
    w=np.exp(logw-logsumexp(logw)); return w


def posterior_predictive(parameters,simulations,weights,sigma,rng,draws=1000):
    """Distinguish latent credible interval from noisy predictive interval."""
    p,z,w=np.asarray(parameters,float),np.asarray(simulations,float),np.asarray(weights,float)
    if len(p)!=len(z) or w.shape!=(len(p),) or np.any(w<0) or not np.isclose(w.sum(),1) or sigma<=0: raise ValueError('Invalid posterior samples.')
    idx=rng.choice(len(p),draws,p=w); latent=z[idx]; noisy=latent+rng.normal(0,sigma,latent.shape)
    return {'parameter_mean':w@p,'parameter_interval':np.quantile(p[idx],[.025,.975],axis=0),
            'latent_interval':np.quantile(latent,[.025,.975],axis=0),'predictive_interval':np.quantile(noisy,[.025,.975],axis=0),'latent_mean':w@z}


def local_sensitivity(forward,theta,relative_step=1e-3):
    """Central parameter derivatives, columns retain physical parameter units."""
    t=np.asarray(theta,float); cols=[]
    if not np.isfinite(t).all() or relative_step<=0: raise ValueError('Invalid sensitivity point.')
    for j,val in enumerate(t):
        h=max(abs(val)*relative_step,1e-7); a=t.copy(); b=t.copy(); a[j]+=h; b[j]-=h
        cols.append((forward(a)-forward(b))/(2*h))
    return np.column_stack(cols)


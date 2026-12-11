# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Synthetic dynamic PET, frame integration and multi-tracer identifiability."""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from mip08_common import (finite, time_axis, frame_average,
                          exponential_convolution, bounded_fit)


# ========================== 01. Activity and Units ===========================
def suv_bw(activity_bq_ml, injected_bq, weight_kg, *, decay_aligned):
    """Body-weight SUV convention (g/ml), numerically unitless by density.

    Activity and injection must be decay referenced to the same time; residual
    dose subtraction and scanner calibration must be established upstream.
    """
    x = finite(activity_bq_ml)
    if not decay_aligned or not np.isfinite([injected_bq, weight_kg]).all() or min(injected_bq,weight_kg)<=0 or np.any(x<0):
        raise ValueError('Calibrated activity, net dose, mass and decay alignment required.')
    return x * (1000*weight_kg) / injected_bq


def suvr(activity,reference):
    if not np.isfinite(reference) or reference<=0:
        raise ValueError('Positive same-window reference activity required.')
    return finite(activity)/reference


def arterial_input(t,delay=0.):
    """Generated bolus plus slower washout; t in minutes, arbitrary kBq/ml."""
    x=np.maximum(np.asarray(t)-delay,0)
    return 22*x*np.exp(-2.8*x)+2.2*(1-np.exp(-3*x))*np.exp(-.12*x)


# ========================= 02. Compartment Modelling =========================
def one_tissue(t,cp,k1,k2,vb=0.):
    if not np.isfinite([k1,k2,vb]).all() or min(k1,k2)<0 or not 0<=vb<1: raise ValueError('Invalid kinetics.')
    if np.any(np.asarray(cp)<0): raise ValueError('Non-negative plasma activity required.')
    c=k1*exponential_convolution(t,cp,k2)
    return (1-vb)*c+vb*np.asarray(cp)


def two_tissue(t,cp,k1,k2,k3,k4,vb=0.):
    """Reversible two-tissue model, constant rates per min, midpoint input.

    Cp is used as blood-activity proxy in this synthetic model only. Matrix
    exponential integrates a piecewise-constant input without Euler instability.
    """
    t,cp=time_axis(t),finite(cp)
    if cp.shape!=t.shape or min(k1,k2,k3,k4)<0 or not 0<=vb<1 or np.any(cp<0):
        raise ValueError('Invalid input function or compartment rates.')
    a=np.array([[-k2-k3,k4,k1],[k3,-k4,0.],[0.,0.,0.]])
    state=np.zeros(2); ct=np.zeros((len(t),2)); cache={}
    for i,dt in enumerate(np.diff(t),1):
        key=round(float(dt),12)
        if key not in cache: cache[key]=expm(a*dt)
        state=(cache[key]@np.r_[state,(cp[i-1]+cp[i])/2])[:2]
        ct[i]=state
    return (1-vb)*ct.sum(axis=1)+vb*cp


def irreversible_ki(k1,k2,k3):
    if min(k1,k2,k3)<0 or k2+k3<=0: raise ValueError('Invalid rates.')
    return k1*k3/(k2+k3)


def fit_one(t,cp,edges,observed,weights=None,*,solver=None):
    return bounded_fit(lambda p:frame_average(t,one_tissue(t,cp,*p),edges),
                       observed,[.22,.24,.04],[.02,.025,0.],[.8,1.,.2],weights,**(solver or {}))


def fit_two(t,cp,edges,observed,weights=None,*,solver=None):
    return bounded_fit(lambda p:frame_average(t,two_tissue(t,cp,*p),edges),
                       observed,[.2,.25,.08,.03,.04],
                       [.02,.025,.005,0.,0.],[.8,1.,.4,.3,.2],weights,**(solver or {}))


def mix_tracers(t,cp_a,cp_b,edges,theta):
    """Same-energy tracer activities sum; known independent inputs assumed."""
    ka,kb,ra,rb=theta
    a=frame_average(t,one_tissue(t,cp_a,ka,ra),edges)
    b=frame_average(t,one_tissue(t,cp_b,kb,rb),edges)
    return a+b,a,b


def fit_tracers(t,cp_a,cp_b,edges,y,*,solver=None):
    return bounded_fit(lambda p:mix_tracers(t,cp_a,cp_b,edges,p)[0],y,
                       [.2,.3,.2,.4],[.02,.02,.025,.025],[.8,.8,1.,1.],**(solver or {}))


def poisson_nll(counts,expected):
    """Poisson negative log likelihood up to count-only constant."""
    c,e=finite(counts),finite(expected)
    if c.shape!=e.shape or np.any(c<0) or np.any(c!=np.floor(c)) or np.any(e<=0):
        raise ValueError('Integer counts and positive aligned expectations required.')
    return float(np.sum(e-c*np.log(e)))


# =========================== 03. Count-Domain Fit ============================
def fit_one_counts(t, cp, edges, counts, exposure, background, *, solver=None):
    """Fit a known count-domain forward model, separate from image-space fits."""
    from scipy.optimize import minimize
    counts, exposure, background = map(finite, (counts, exposure, background))
    if counts.shape != exposure.shape or counts.shape != background.shape or np.any(exposure<=0) or np.any(background<=0):
        raise ValueError('Positive frame-specific exposure and background required.')
    def expected(theta):
        return exposure * frame_average(t, one_tissue(t,cp,*theta), edges)+background
    fit = minimize(lambda p:poisson_nll(counts,expected(p)), [.2,.25,.04],
                   method='L-BFGS-B', bounds=[(.02,.8),(.025,1.),(0.,.2)],options=solver)
    return dict(theta=fit.x, nll=float(fit.fun), qc='converged' if fit.success else 'failed')


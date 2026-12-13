# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Independent ASL, DSC, DCE and stimulus-response measurement models."""
from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear
from mip08_common import finite, time_axis, exponential_convolution, bounded_fit


# ============================ 01. ASL Calibration ============================
def asl_factor(m0,pld_s,label_s=1.8,alpha=.85,t1b_s=1.65,partition=.9):
    """Single-PLD pCASL calibration, CBF in ml/100g/min, completed delivery."""
    m0,pld=finite(m0),finite(pld_s)
    if np.any(m0<=0) or np.any(pld<0) or min(label_s,t1b_s,partition)<=0 or not 0<alpha<=1:
        raise ValueError('Positive calibration and valid ASL timing required.')
    return (6000*partition*np.exp(pld/t1b_s)/
            (2*alpha*t1b_s*m0*(-np.expm1(-label_s/t1b_s))))


def asl_cbf(delta,m0,pld_s,att_s,**kwargs):
    att_s,pld_s=finite(att_s,'ATT'),finite(pld_s,'PLD')
    if np.any(att_s>pld_s) or np.any(att_s<0):
        raise ValueError('Incomplete label delivery invalidates this single-PLD model.')
    return finite(delta)*asl_factor(m0,pld_s,**kwargs)


# ========================== 02. DSC and DCE Models ===========================
def dsc_delta_r2(signal,s0,te_s):
    s=finite(signal)
    if np.any(s<=0) or np.any(np.asarray(s0)<=0) or te_s<=0:
        raise ValueError('Positive DSC signals and TE required.')
    return -np.log(s/s0)/te_s


def dsc_forward(t,aif,flow,mtt):
    """Integrate the sampled arterial curve against an exponential residue."""
    t, aif = time_axis(t), finite(aif)
    if (aif.shape != t.shape or np.any(aif < 0) or not np.isfinite([flow, mtt]).all()
            or min(flow, mtt) <= 0):
        raise ValueError('Aligned arterial input and positive flow and transit time required.')
    values = np.zeros_like(t)
    intervals = np.diff(t)
    for i in range(1, len(t)):
        product = aif[:i + 1] * np.exp(-(t[i] - t[:i + 1]) / mtt)
        values[i] = flow * np.dot(intervals[:i], (product[1:] + product[:-1]) / 2)
    return values


def dsc_deconvolution(t,aif,concentration,regularisation=.05):
    """Non-negative ridge deconvolution on an equally spaced time grid.

    Composite trapezoidal integration gives a zero integral at time zero.
    Outputs are relative flow and volume proxies.
    """
    t,aif,y=time_axis(t),finite(aif),finite(concentration)
    dt=np.diff(t)
    if not np.allclose(dt,dt[0]) or y.shape!=t.shape or aif.shape!=t.shape or regularisation<=0:
        raise ValueError('Aligned uniform time grid and positive regularisation required.')
    idx = np.arange(len(t))
    lag = idx[:, None] - idx[None, :]
    a = np.where(lag >= 0, aif[np.maximum(lag, 0)] * dt[0], 0.0)
    a[:, 0] *= 0.5
    a[idx, idx] *= 0.5
    a[0] = 0.0
    if np.linalg.norm(a)==0: raise ValueError('Nonzero input function required.')
    aug=np.vstack([a,np.sqrt(regularisation)*np.eye(len(t))])
    fit=lsq_linear(aug,np.r_[y,np.zeros(len(t))],bounds=(0,np.inf))
    h=fit.x
    volume = float(np.dot(np.diff(t), (h[1:] + h[:-1]) / 2))
    return dict(residue=h,flow_proxy=float(h.max()),volume_proxy=volume,
                rmse=float(np.sqrt(np.mean((a@h-y)**2))),qc='valid' if fit.success else 'failed')


def spgr_signal(r1,tr_s,flip_deg,m0):
    if min(tr_s,m0)<=0 or not 0<flip_deg<180 or np.any(np.asarray(r1)<=0):
        raise ValueError('Positive SPGR acquisition and R1 required.')
    a=np.deg2rad(flip_deg); e=np.exp(-tr_s*np.asarray(r1))
    return m0*np.sin(a)*(1-e)/(1-np.cos(a)*e)


def dce_concentration(signal,tr_s,flip_deg,m0,t10_s,relaxivity):
    """Ideal spoiled gradient-echo inversion; B1 and M0 assumed calibrated."""
    s=finite(signal)
    if min(tr_s,m0,t10_s,relaxivity)<=0 or not 0<flip_deg<180:
        raise ValueError('Positive DCE calibration required.')
    a=np.deg2rad(flip_deg); q=s/(m0*np.sin(a)); den=1-q*np.cos(a)
    if np.any(den<=0): raise ValueError('Invalid SPGR signal ratio.')
    e=(1-q)/den
    if np.any((e<=0)|(e>=1)): raise ValueError('Signal outside SPGR inversion range.')
    return (-np.log(e)/tr_s-1/t10_s)/relaxivity


def tofts(t_min,cp,ktrans,ve,vp=0.):
    if ktrans<0 or not 0<ve<=1 or not 0<=vp<1 or ve+vp>1:
        raise ValueError('Invalid transfer rate or volume fractions.')
    return ktrans*exponential_convolution(t_min,cp,ktrans/ve)+vp*np.asarray(cp)


def fit_tofts(t,cp,ct,extended=True,*,solver=None):
    # Independent bounds chosen so ve + vp never exceeds one.
    if extended:
        return bounded_fit(lambda p:tofts(t,cp,*p),ct,[.18,.3,.05],
                           [.005,.05,0.],[.8,.75,.2],**(solver or {}))
    return bounded_fit(lambda p:tofts(t,cp,*p),ct,[.18,.3],[.005,.05],[.8,.9],**(solver or {}))


# ============================== 03. CVR Timing ===============================
def delayed_stimulus(t,stimulus,lag):
    t,s=time_axis(t),finite(stimulus)
    if s.shape!=t.shape or lag<0: raise ValueError('Aligned stimulus and causal lag required.')
    return np.interp(t-lag,t,s,left=s[0],right=s[-1])


def cvr_fit(t,stimulus,signal,lags,confound=None):
    """Lagged least squares with drift; stimulus unit determines slope unit."""
    t,s,y=time_axis(t),finite(stimulus),finite(signal)
    lags=finite(lags)
    if s.shape!=t.shape or y.shape!=t.shape or np.ptp(s)==0 or np.any(lags<0):
        raise ValueError('Aligned nonconstant measured stimulus required.')
    drift=(t-t.mean())/np.ptp(t); results=[]
    if confound is not None and finite(confound).shape!=t.shape:
        raise ValueError('Confound timebase mismatch.')
    for lag in lags:
        design=np.column_stack([np.ones_like(t),drift,delayed_stimulus(t,s,lag)])
        if confound is not None: design=np.column_stack([design,confound])
        if np.linalg.matrix_rank(design)<design.shape[1]: continue
        p=np.linalg.lstsq(design,y,rcond=None)[0]
        rmse=np.sqrt(np.mean((design@p-y)**2))
        results.append(dict(lag_s=float(lag),slope=float(p[2]),rmse=float(rmse)))
    if not results: raise ValueError('No identifiable lagged design.')
    return min(results,key=lambda r:r['rmse']),results


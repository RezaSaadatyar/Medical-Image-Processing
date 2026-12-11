# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Idealised Bloch rotations, relaxation, MRF and constrained inverse models."""
from __future__ import annotations

import numpy as np
from mip08_common import bounded_fit, finite


# ============================ 01. Bloch Dynamics =============================
def relax(m, dt, t1, t2, off_hz=0., m0=1.):
    """Free precession and relaxation (seconds, Hz); rotation sign declared."""
    m = finite(m)
    if m.shape != (3,) or dt < 0 or min(t1, t2) <= 0:
        raise ValueError('Positive relaxation times and 3-vector required.')
    phi = 2*np.pi*off_hz*dt
    transverse = complex(m[0], m[1])*np.exp(-dt/t2+1j*phi)
    return np.array([transverse.real, transverse.imag,
                     m0+(m[2]-m0)*np.exp(-dt/t1)])


def rf_x(m, angle_rad):
    """Right-hand rotation around x; no RF hardware or safety modelling."""
    a = angle_rad
    return np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],
                     [0,np.sin(a),np.cos(a)]]) @ finite(m)


def fingerprint(theta, tr, te, flip_deg, b1=1., off_hz=0.):
    """Perfectly spoiled, on-resonance magnitude model with T2 decay teaching.

    A hypothetical spin-echo-like readout refocuses static off-resonance; this
    is not a full clinical MRF sequence. For complex unrefocused signal use
    relax() and a suitable T2* model instead. B1 scales nominal flip angles.
    """
    t1,t2 = finite(theta)
    tr,te,flip = map(finite,(tr,te,flip_deg))
    if min(t1,t2,b1)<=0 or tr.shape!=te.shape or te.shape!=flip.shape or np.any(te<0) or np.any(te>=tr):
        raise ValueError('Invalid sequence or tissue parameters.')
    if off_hz != 0:
        raise ValueError('Spoiled magnitude fingerprint does not model B0 phase.')
    mz=1.; out=[]
    for r,e,a in zip(tr,te,np.deg2rad(flip)*b1):
        out.append(abs(mz*np.sin(a))*np.exp(-e/t2))
        mz=1+(mz*np.cos(a)-1)*np.exp(-r/t1)
    return np.asarray(out)


def inversion_recovery(ti,t1,m0=1.):
    if t1<=0: raise ValueError('Positive T1 required.')
    return m0*(1-2*np.exp(-finite(ti)/t1))


def echo_decay(te,t2,m0=1.):
    if t2<=0: raise ValueError('Positive T2 required.')
    return m0*np.exp(-finite(te)/t2)


def fit_relaxation(ti, ir, te, echoes, *, solver=None):
    solver=dict(solver or {})
    return (bounded_fit(lambda p:inversion_recovery(ti,*p),ir,[1.,1.],[.2,.2],[3.,2.],**solver),
            bounded_fit(lambda p:echo_decay(te,*p),echoes,[.1,1.],[.02,.2],[.3,2.],**solver))


# ========================= 02. Fingerprint Inversion =========================
def sequence(seed=11, n=48):
    rng=np.random.default_rng(seed)
    tr=rng.uniform(.025,.10,n); te=rng.uniform(.004,.018,n)
    return tr,te,rng.uniform(8,72,n)


def unit_signals(signals):
    x=finite(signals)
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.any(norm<=1e-12): raise ValueError('Zero fingerprint.')
    return x/norm


def dictionary(protocol, n1=21,n2=19):
    params=np.array([(a,b) for a in np.linspace(.45,2.2,n1)
                     for b in np.linspace(.035,.20,n2)])
    return params,unit_signals([fingerprint(p,*protocol) for p in params])


def match_dictionary(observed, params, signals):
    similarities=unit_signals(observed) @ signals.T
    return params[np.argmax(similarities,axis=-1)]


def fit_fingerprint(observation, protocol, initial=(1.,.1), *, solver=None):
    return bounded_fit(lambda p:unit_signals(fingerprint(p,*protocol)),
                       unit_signals(observation),initial,[.4,.03],[2.3,.22],**(solver or {}))


def inverse_network(length, hidden=(64,32), activation="relu", normalization="none", dropout=0.):
    """Configurable bounded two-parameter inverse; output remains in [0,1]."""
    import torch.nn as nn
    if length<1 or any(w<1 for w in hidden) or not 0<=dropout<1:
        raise ValueError("Invalid inverse architecture.")
    if normalization not in ("none","batch","layer"):
        raise ValueError("Unknown normalization.")
    act={"relu":nn.ReLU,"gelu":nn.GELU,"silu":nn.SiLU,"tanh":nn.Tanh}[activation]
    layers=[]; cin=length
    for width in hidden:
        layers.append(nn.Linear(cin,width))
        if normalization=="batch":layers.append(nn.BatchNorm1d(width))
        if normalization=="layer":layers.append(nn.LayerNorm(width))
        layers.append(act())
        if dropout:layers.append(nn.Dropout(dropout))
        cin=width
    return nn.Sequential(*layers,nn.Linear(cin,2),nn.Sigmoid())


def simulated_samples(rng,n,protocol,noise=.003,b1=1.):
    theta=rng.uniform([.5,.04],[2.1,.19],size=(n,2))
    signals=np.asarray([fingerprint(p,*protocol,b1=b1) for p in theta])
    return theta,unit_signals(np.maximum(signals+rng.normal(0,noise,signals.shape),0))


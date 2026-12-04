# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Discrete forward/adjoint operators and small inverse-problem solvers."""
from dataclasses import dataclass
from typing import Callable
import numpy as np
from scipy.ndimage import gaussian_filter


# ============================ 01. Linearoperator =============================
@dataclass(frozen=True)
class LinearOperator:
    """Map arrays between explicitly declared domains; adjoint is not inverse."""
    input_shape: tuple
    output_shape: tuple
    forward: Callable
    adjoint: Callable
    domain: str
    range: str

    def A(self, x):
        if np.shape(x)!=self.input_shape: raise ValueError('Wrong domain shape')
        y=self.forward(x)
        if y.shape!=self.output_shape: raise ValueError('Wrong range shape')
        return y

    def AH(self,y):
        if np.shape(y)!=self.output_shape: raise ValueError('Wrong range shape')
        x=self.adjoint(y)
        if x.shape!=self.input_shape: raise ValueError('Wrong domain shape')
        return x


# ============================= 02. Adjoint Error =============================
def adjoint_error(op, seed=0, complex_domain=False):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=op.input_shape); y=rng.normal(size=op.output_shape)
    if complex_domain:
        x=x+1j*rng.normal(size=x.shape); y=y+1j*rng.normal(size=y.shape)
    a,b=np.vdot(op.A(x),y),np.vdot(x,op.AH(y))
    return float(abs(a-b)/max(abs(a),abs(b),1e-12))


# ============================= 03. Blur Operator =============================
def blur_operator(shape,sigma=1.2):
    # Periodic, symmetric Gaussian convolution is self-adjoint.
    f=lambda x: gaussian_filter(x,sigma,mode='wrap')
    return LinearOperator(shape,shape,f,f,'dimensionless image','blurred image')


# ============================ 04. Gradient Error =============================
def gradient_error(op,x,y,seed=0,eps=1e-5):
    d=np.random.default_rng(seed).normal(size=x.shape)
    d=d/np.linalg.norm(d)
    loss=lambda z: .5*np.linalg.norm((op.A(z)-y).ravel())**2
    analytic=np.vdot(op.AH(op.A(x)-y),d).real
    fd=(loss(x+eps*d)-loss(x-eps*d))/(2*eps)
    return float(abs(fd-analytic)/max(1,abs(fd),abs(analytic)))


# =========================== 05. Nonlinear Counts ============================
def nonlinear_counts(line_integrals, incident=1000.):
    return incident*np.exp(-line_integrals)


# ============================ 06. Count Gradient =============================
def count_gradient(op,x,counts,incident=1000.):
    """Gradient of transmission Poisson NLL, up to additive constants."""
    return op.AH(counts-nonlinear_counts(op.A(x),incident))


# ============================== 07. Poisson Nll ==============================
def poisson_nll(expected, counts):
    expected=np.asarray(expected); counts=np.asarray(counts)
    if (expected<=0).any() or (counts<0).any(): raise ValueError('Invalid counts')
    return float(np.sum(expected-counts*np.log(expected)))


# ================================= 08. Soft ==================================
def soft(x,t):
    return np.maximum(1-t/np.maximum(np.abs(x),1e-12),0)*x


# ============================ 09. Solve Quadratic ============================
def solve_quadratic(op,y,step=.5,lam=.01,iterations=40,prior='l2'):
    """ISTA/L2 gradient descent; choose step using operator norm."""
    x=np.zeros(op.input_shape,dtype=op.AH(y).dtype); log=[]
    for i in range(iterations):
        z=x-step*op.AH(op.A(x)-y)
        if prior=='l1': x=soft(z,step*lam); penalty=np.sum(np.abs(x))
        elif prior=='l2': x=z/(1+step*lam); penalty=.5*np.sum(np.abs(x)**2)
        else: raise ValueError('Unknown regulariser')
        res=np.linalg.norm((op.A(x)-y).ravel())
        log.append(dict(iteration=i+1,residual=float(res),objective=float(.5*res**2+lam*penalty)))
    return x,log


# ================================ 10. Tv Prox ================================
def tv_prox(x,weight):
    from skimage.restoration import denoise_tv_chambolle
    if np.iscomplexobj(x):
        return denoise_tv_chambolle(x.real,weight=weight)+1j*denoise_tv_chambolle(x.imag,weight=weight)
    return denoise_tv_chambolle(x,weight=weight)


# =============================== 11. Fista Tv ================================
def fista_tv(op,y,step=.8,lam=.01,iterations=30):
    """Approximate TV proximal FISTA; no unconditional convergence claim."""
    x=np.zeros(op.input_shape,dtype=op.AH(y).dtype); z=x.copy(); t=1.; log=[]
    for i in range(iterations):
        q=tv_prox(z-step*op.AH(op.A(z)-y),step*lam)
        next_t=(1+np.sqrt(1+4*t*t))/2
        z=q+(t-1)/next_t*(q-x); x=q; t=next_t
        log.append(dict(iteration=i+1,residual=float(np.linalg.norm(op.A(x)-y))))
    return x,log


# ================================= 12. Haar2 =================================
def haar2(x):
    """One-level orthonormal 2D Haar transform, even axes, real or complex."""
    if x.ndim!=2 or any(v%2 for v in x.shape): raise ValueError('Even 2D grid required')
    r=np.concatenate([(x[::2]+x[1::2])/np.sqrt(2),(x[::2]-x[1::2])/np.sqrt(2)],axis=0)
    return np.concatenate([(r[:,::2]+r[:,1::2])/np.sqrt(2),(r[:,::2]-r[:,1::2])/np.sqrt(2)],axis=1)


# ================================ 13. Ihaar2 =================================
def ihaar2(w):
    """Inverse of the orthonormal one-level Haar transform."""
    h,n=w.shape; a,b=np.split(w,2,axis=1); r=np.empty_like(w)
    r[:,::2]=(a+b)/np.sqrt(2); r[:,1::2]=(a-b)/np.sqrt(2)
    a,b=np.split(r,2,axis=0); out=np.empty_like(w)
    out[::2]=(a+b)/np.sqrt(2); out[1::2]=(a-b)/np.sqrt(2)
    return out


# ============================= 14. Wavelet Prox ==============================
def wavelet_prox(x,weight,detail_only=False):
    w=haar2(x); z=soft(w,weight)
    if detail_only: z[:x.shape[0]//2,:x.shape[1]//2]=w[:x.shape[0]//2,:x.shape[1]//2]
    return ihaar2(z)


# ============================== 15. Wavelet Cs ===============================
def wavelet_cs(op,y,step=.9,lam=.006,iterations=40):
    """ISTA for an orthonormal single-level Haar L1 prior."""
    x=op.AH(y); logs=[]
    for i in range(iterations):
        x=wavelet_prox(x-step*op.AH(op.A(x)-y),step*lam)
        res=np.linalg.norm(op.A(x)-y)
        logs.append(dict(iteration=i+1,residual=float(res),objective=float(.5*res**2+lam*np.abs(haar2(x)).sum())))
    return x,logs

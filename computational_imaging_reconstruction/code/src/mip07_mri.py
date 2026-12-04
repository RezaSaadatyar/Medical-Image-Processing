# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Centred unitary Cartesian multi-coil encoding (coil, ky, kx)."""
import numpy as np
from scipy.sparse.linalg import LinearOperator as ScipyOperator, cg
from mip07_operators import LinearOperator


# ================================= 01. Fft2 ==================================
def fft2(x):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x,axes=(-2,-1)),norm='ortho'),axes=(-2,-1))


# ================================= 02. Ifft2 =================================
def ifft2(k):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k,axes=(-2,-1)),norm='ortho'),axes=(-2,-1))


# =============================== 03. Coil Maps ===============================
def coil_maps(n,coils=4):
    """Known simulation maps, not maps estimated from fully sampled test data."""
    y,x=np.mgrid[-1:1:complex(0,n),-1:1:complex(0,n)]
    maps=[]
    for a in np.linspace(0,2*np.pi,coils,endpoint=False):
        amp=np.exp(-((x-np.cos(a))**2+(y-np.sin(a))**2)/2)
        maps.append(amp*np.exp(1j*(x*np.cos(a)+y*np.sin(a))))
    s=np.asarray(maps); return s/np.sqrt(np.sum(abs(s)**2,axis=0))


# ============================ 04. Cartesian Mask =============================
def cartesian_mask(n,acceleration=4,calibration=6,seed=0):
    if not 0<calibration<=n or acceleration<1: raise ValueError('Invalid mask settings')
    count=min(n,max(calibration,round(n/acceleration)))
    centre=np.arange((n-calibration)//2,(n-calibration)//2+calibration)
    candidates=np.setdiff1d(np.arange(n),centre)
    selected=np.r_[centre,np.random.default_rng(seed).choice(candidates,count-len(centre),replace=False)]
    mask=np.zeros((n,n),bool); mask[selected,:]=True
    return mask


# ============================= 05. Mri Operator ==============================
def mri_operator(s,mask):
    if s.ndim!=3 or mask.shape!=s.shape[1:]: raise ValueError('Coil/mask mismatch')
    return LinearOperator(mask.shape,s.shape,lambda x: mask*fft2(s*x),
                          lambda y: np.sum(s.conj()*ifft2(mask*y),axis=0),
                          'complex dimensionless image','complex unitary k-space')


# =============================== 06. Sense Cg ================================
def sense_cg(op,y,lam=.01,iterations=40):
    n=int(np.prod(op.input_shape)); b=op.AH(y).ravel()
    normal=ScipyOperator((n,n),matvec=lambda v:(op.AH(op.A(v.reshape(op.input_shape)))+lam*v.reshape(op.input_shape)).ravel(),dtype=b.dtype)
    log=[]
    def callback(v): log.append(float(np.linalg.norm(op.A(v.reshape(op.input_shape))-y)))
    x,info=cg(normal,b,maxiter=iterations,rtol=1e-6,callback=callback)
    return x.reshape(op.input_shape),info,log


# ========================== 07. Acquired Partition ===========================
def acquired_partition(mask,seed=0,fraction=.25):
    """Hold out whole acquired rows for self-supervised loss; no future rows."""
    rows=np.flatnonzero(mask.any(1)); rng=np.random.default_rng(seed)
    if len(rows)<2: raise ValueError('At least two acquired rows needed')
    chosen=rng.choice(rows,max(1,min(len(rows)-1,round(len(rows)*fraction))),replace=False)
    held=np.zeros_like(mask); held[chosen]=mask[chosen]
    return mask & ~held,held


# ============================ 08. Inspect Fastmri ============================
def inspect_fastmri(path):
    """Optional local authorised HDF5 inspection; does not acquire data."""
    import h5py
    with h5py.File(path,'r') as f:
        if 'kspace' not in f: raise ValueError('Expected fastMRI kspace dataset')
        return {key:{'shape':list(f[key].shape),'dtype':str(f[key].dtype)} for key in f.keys() if isinstance(f[key],h5py.Dataset)}

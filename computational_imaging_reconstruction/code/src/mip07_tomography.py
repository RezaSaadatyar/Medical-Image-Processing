# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Small matched projection operators; synthetic CT, spectral and PET tasks."""
import numpy as np
from scipy.sparse import coo_matrix
from skimage.transform import iradon
from mip07_operators import LinearOperator


# ========================== 01. Parallel Projector ===========================
def parallel_projector(n,angles,spacing=1.):
    """Pixel-driven linear detector interpolation; matched transpose.

    Small teaching grid with detector bins spaced like image pixels (mm).
    Not an exact ray tracer or scanner calibration.
    """
    y,x=np.mgrid[:n,:n]-(n-1)/2
    d=int(np.ceil(np.sqrt(2)*n))+2; a=len(angles)
    idx=np.arange(n*n); rows=[]; cols=[]; vals=[]
    for i,theta in enumerate(np.deg2rad(angles)):
        t=(x*np.cos(theta)+y*np.sin(theta)).ravel()+(d-1)/2
        lo=np.floor(t).astype(int); frac=t-lo
        for k,w in [(lo,1-frac),(lo+1,frac)]:
            ok=(k>=0)&(k<d); rows.extend((k[ok]*a+i).tolist()); cols.extend(idx[ok].tolist()); vals.extend((w[ok]*spacing).tolist())
    mat=coo_matrix((vals,(rows,cols)),shape=(d*a,n*n)).tocsr()
    return LinearOperator((n,n),(d,a),lambda z:(mat@z.ravel()).reshape(d,a),
                          lambda z:(mat.T@z.ravel()).reshape(n,n),
                          'image per mm','line integral'),mat


# ================================== 02. Fbp ==================================
def fbp(sinogram,angles,n,spacing=1.):
    # iradon is a separate analytic discretisation, not the exact adjoint.
    return iradon(sinogram/spacing,theta=angles,output_size=n,circle=False,filter_name='ramp')


# ================================= 03. Sirt ==================================
def sirt(op,y,iterations=40):
    row=np.maximum(op.A(np.ones(op.input_shape)),1e-12)
    col=np.maximum(op.AH(np.ones(op.output_shape)),1e-12)
    x=np.zeros(op.input_shape); log=[]
    for _ in range(iterations):
        x=np.maximum(x+op.AH((y-op.A(x))/row)/col,0)
        log.append(float(np.linalg.norm(op.A(x)-y)))
    return x,log


# ================================= 04. Mlem ==================================
def mlem(op,counts,iterations=40,background=.1):
    if np.any(counts<0) or background<0: raise ValueError('Counts/background must be nonnegative')
    sensitivity=op.AH(np.ones(op.output_shape)); x=np.ones(op.input_shape)*.1
    log=[]
    for _ in range(iterations):
        mu=np.maximum(op.A(x)+background,1e-10)
        x*=np.divide(op.AH(counts/mu),sensitivity,out=np.zeros_like(x),where=sensitivity>0)
        mu=np.maximum(op.A(x)+background,1e-10)
        log.append(float(np.sum(mu-counts*np.log(mu))))
    return x,log


# ========================== 05. Material Decompose ===========================
def material_decompose(projected_materials,basis,incident,rng):
    """Monochromatic-bin Beer–Lambert approximation with known basis."""
    line=np.einsum('eb,bij->eij',basis,projected_materials)
    expected=incident*np.exp(-line); counts=rng.poisson(expected)
    log=-np.log(np.maximum(counts,1)/incident)
    recovered=np.einsum('be,eij->bij',np.linalg.pinv(basis),log)
    return recovered,counts,expected


# ============================ 06. Phase Contrast =============================
def phase_contrast(phi,alpha=.1):
    """Linearised transport-of-intensity toy: I = 1 - alpha Laplacian(phi)."""
    from scipy.ndimage import laplace
    return 1-alpha*laplace(phi,mode='wrap')


# ============================ 07. Phase Recovery =============================
def phase_recovery(intensity,alpha=.1):
    ny,nx=intensity.shape
    eig=2*np.cos(2*np.pi*np.fft.fftfreq(ny))[:,None]+2*np.cos(2*np.pi*np.fft.fftfreq(nx))[None,:]-4
    f=np.fft.fft2(1-intensity); result=np.zeros_like(f)
    np.divide(f,alpha*eig,out=result,where=abs(eig)>1e-12)
    return np.fft.ifft2(result).real

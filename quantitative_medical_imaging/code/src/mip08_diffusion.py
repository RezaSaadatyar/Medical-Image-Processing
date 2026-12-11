# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Diffusion tensors, compartment signals and optional DIPY CSD tracking."""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls
from mip08_common import finite, bounded_fit


# =========================== 01. Diffusion Tensor ============================
def gradients(n=60,b=1000.):
    k=np.arange(n); z=1-2*(k+.5)/n; phi=k*np.pi*(3-np.sqrt(5))
    g=np.column_stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z))
    return np.r_[0.,0.,np.full(n,b)],np.vstack((np.zeros((2,3)),g))


def check_gradients(b,g):
    b,g=finite(b),finite(g)
    if b.ndim!=1 or g.shape!=(len(b),3) or np.any(b<0) or not np.any(b==0):
        raise ValueError('Gradient table with b0 required.')
    if not np.allclose(np.linalg.norm(g[b>0],axis=1),1,atol=1e-4):
        raise ValueError('Non-b0 gradient vectors must be unit length.')
    return b,g


def rotate_gradients(g,rotation):
    """Active physical rotation; caller defines moving-to-fixed convention."""
    r=finite(rotation)
    if r.shape!=(3,3) or not np.allclose(r.T@r,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(r),1):
        raise ValueError('Proper rotation required.')
    return finite(g)@r.T


def tensor_signal(b,g,d,s0=1.):
    b,g=check_gradients(b,g); d=finite(d)
    if d.shape!=(3,3) or not np.allclose(d,d.T) or np.linalg.eigvalsh(d).min()<0 or s0<=0:
        raise ValueError('Positive-semidefinite symmetric tensor and S0 required.')
    return s0*np.exp(-b*np.einsum('ni,ij,nj->n',g,d,g))


def tensor_fit(b,g,signal):
    b,g=check_gradients(b,g); s=finite(signal)
    if s.shape!=b.shape or np.any(s<=0): raise ValueError('Positive aligned signal required for log fit.')
    x,y,z=g[b>0].T
    design=b[b>0,None]*np.column_stack((x*x,y*y,z*z,2*x*y,2*x*z,2*y*z))
    if np.linalg.matrix_rank(design)<6: raise ValueError('Insufficient independent diffusion directions.')
    s0=s[b==0].mean(); p=np.linalg.lstsq(design,-np.log(s[b>0]/s0),rcond=None)[0]
    d=np.array([[p[0],p[3],p[4]],[p[3],p[1],p[5]],[p[4],p[5],p[2]]])
    eig,v=np.linalg.eigh(d)
    if eig.min()<0:
        return dict(tensor=d,fa=np.nan,md=np.nan,ad=np.nan,rd=np.nan,
                    principal=v[:,-1],qc='negative_eigenvalue',rmse=np.nan)
    denom=np.sum(eig*eig); md=eig.mean()
    fa=np.sqrt(1.5*np.sum((eig-md)**2)/denom) if denom>0 else np.nan
    return dict(tensor=d,fa=float(fa),md=float(md),ad=float(eig[-1]),
                rd=float(eig[:2].mean()),principal=v[:,-1],qc='valid' if denom>0 else 'zero_tensor',
                rmse=float(np.sqrt(np.mean((tensor_signal(b,g,d,s0)-s)**2))))


def mixture(b,d1,d2,fraction):
    if min(d1,d2)<=0 or not 0<=fraction<=1: raise ValueError('Invalid compartment parameters.')
    return fraction*np.exp(-np.asarray(b)*d1)+(1-fraction)*np.exp(-np.asarray(b)*d2)


def fit_mixture(b,s,*,solver=None):
    # Distinct non-overlapping diffusivity bounds prevent label exchange only.
    return bounded_fit(lambda p:mixture(b,*p),s,[.0005,.0018,.5],
                       [.0001,.0012,.05],[.001,.003,.95],**(solver or {}))


# =================== 02. Orientation and Structural Graphs ===================
def orientation_dictionary(b,g,axes,axial=.0017,radial=.0003):
    """Non-negative discrete orientation fit; explicitly not spherical CSD."""
    axes=finite(axes)
    if axes.ndim!=2 or axes.shape[1]!=3 or not np.allclose(np.linalg.norm(axes,axis=1),1):
        raise ValueError('Unit orientation candidates required.')
    return np.column_stack([tensor_signal(b,g,radial*np.eye(3)+(axial-radial)*np.outer(a,a)) for a in axes])


def discrete_fod(b,g,signal,axes):
    mat=orientation_dictionary(b,g,axes)
    weights,residual=nnls(mat,finite(signal))
    return weights,float(residual)


def csd_reconstruction(b,g,data,mask):
    """Optional genuine single-shell DIPY CSD, known synthetic response.

    Returns SH coefficient volume and the sampled central voxel FOD; avoids
    fitting twice for deterministic and probabilistic tracking.
    """
    from dipy.core.gradients import gradient_table
    from dipy.data import default_sphere
    from dipy.reconst.csdeconv import ConstrainedSphericalDeconvModel
    b,g=check_gradients(b,g)
    if len(np.unique(b[b>0]))!=1 or np.sum(b>0)<45:
        raise ValueError('Single-shell angular coverage required for order-6 CSD.')
    data,mask=finite(data),np.asarray(mask,bool)
    if data.shape!=(*mask.shape,len(b)) or mask.ndim!=3 or not mask.any():
        raise ValueError('Data/gradient/mask shape mismatch.')
    gt=gradient_table(b,bvecs=g,b0_threshold=0)
    model=ConstrainedSphericalDeconvModel(gt,(np.array([.0017,.0003,.0003]),1.),sh_order_max=6)
    fit=model.fit(data,mask=mask)
    centre=tuple(n//2 for n in mask.shape)
    if not mask[centre]: raise ValueError('Reference central voxel must be inside mask.')
    fod=fit.odf(default_sphere)[centre]
    return fit.shm_coeff,default_sphere.vertices,fod


def csd_tracking(sh_coeff,mask,affine,seeds,probabilistic=False,*,max_angle=35.,pmf_threshold=.1,step_size=.5,maxlen=80,random_seed=2026):
    """Track the same fitted SH field under deterministic/probabilistic rules."""
    from dipy.data import default_sphere
    from dipy.direction import DeterministicMaximumDirectionGetter, ProbabilisticDirectionGetter
    from dipy.tracking.local_tracking import LocalTracking
    from dipy.tracking.stopping_criterion import BinaryStoppingCriterion
    mask=np.asarray(mask,bool); sh_coeff=finite(sh_coeff)
    if sh_coeff.shape[:3]!=mask.shape: raise ValueError('SH field and mask differ.')
    cls=ProbabilisticDirectionGetter if probabilistic else DeterministicMaximumDirectionGetter
    getter=cls.from_shcoeff(sh_coeff,max_angle=max_angle,sphere=default_sphere,pmf_threshold=pmf_threshold)
    # Keep generated paths for explicit endpoint-assignment QC, including failures.
    return list(LocalTracking(getter,BinaryStoppingCriterion(mask),seeds,affine,
                              step_size=step_size,maxlen=maxlen,return_all=True,random_seed=random_seed))


def endpoint_graph(streamlines,labels,affine):
    """Undirected endpoint-count graph, nearest labelled voxel, physical length."""
    inv=np.linalg.inv(finite(affine)); labels=np.asarray(labels,int)
    if labels.ndim!=3 or np.any(labels<0): raise ValueError('Invalid parcellation.')
    n=int(labels.max()); graph=np.zeros((n,n),int); lengths=[]; dropped=0
    for s in streamlines:
        s=finite(s)
        if s.ndim!=2 or s.shape[1]!=3 or len(s)<2: dropped+=1; continue
        ijk=np.rint(s[[0,-1]]@inv[:3,:3].T+inv[:3,3]).astype(int)
        if np.any(ijk<0) or np.any(ijk>=np.array(labels.shape)): dropped+=1; continue
        a,c=labels[tuple(ijk[0])],labels[tuple(ijk[1])]
        if not a or not c or a==c: dropped+=1; continue
        graph[a-1,c-1]+=1; graph[c-1,a-1]+=1
        lengths.append(np.linalg.norm(np.diff(s,axis=0),axis=1).sum())
    return graph,np.asarray(lengths),dropped


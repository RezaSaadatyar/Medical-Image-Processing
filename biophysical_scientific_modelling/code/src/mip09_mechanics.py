# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Educational SI linear tetrahedral elasticity and nonlinear axial bar."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from mip09_geometry import tetra_quality


# ========================= 01. Constitutive Equations ========================
def elasticity_matrix(young, poisson):
    """Isotropic 3D Hooke law; engineering shear ordering xx,yy,zz,xy,yz,zx."""
    if not np.isfinite([young,poisson]).all() or young<=0 or not -1<poisson<.495:
        raise ValueError('Positive Young modulus and -1 < nu < .495 required; near-incompressibility excluded.')
    lam=young*poisson/((1+poisson)*(1-2*poisson)); mu=young/(2*(1+poisson))
    d=np.zeros((6,6)); d[:3,:3]=lam; d[:3,:3]+=2*mu*np.eye(3); d[3:,3:]=mu*np.eye(3)
    return d


def tetra_element(points, young, poisson):
    """Constant strain element, K_e=V B.T D B; positions in metres."""
    p=np.asarray(points,float)
    if p.shape!=(4,3): raise ValueError('Expected four 3D points.')
    vol=np.linalg.det(p[1:]-p[0])/6
    if vol<=0: raise ValueError('Nonpositive tetrahedral volume.')
    grad=np.linalg.inv(np.column_stack([np.ones(4),p]))[1:,:].T
    b=np.zeros((6,12))
    for i,(gx,gy,gz) in enumerate(grad):
        b[:,3*i:3*i+3]=[[gx,0,0],[0,gy,0],[0,0,gz],[gy,gx,0],[0,gz,gy],[gz,0,gx]]
    d=elasticity_matrix(young,poisson)
    return vol*b.T@d@b,b,d,vol


# ============================== 02. FEM Assembly =============================
def solve_elasticity(vertices,tets,young,poisson,forces,fixed_dofs,values=None):
    """Sparse assembly and exact elimination of prescribed displacements."""
    v,t=np.asarray(vertices,float),np.asarray(tets,int); tetra_quality(v,t)
    n=3*len(v); young=np.broadcast_to(np.asarray(young,float),(len(t),))
    f=np.asarray(forces,float).reshape(-1); fixed=np.asarray(fixed_dofs,int)
    if len(f)!=n or not np.isfinite(f).all() or not len(fixed) or len(set(fixed))!=len(fixed) or np.any((fixed<0)|(fixed>=n)):
        raise ValueError('Valid loads and unique constrained DOFs required.')
    free=np.setdiff1d(np.arange(n),fixed)
    if not len(free): raise ValueError('At least one free DOF required.')
    rows=[]; cols=[]; entries=[]; elements=[]
    for tet,e in zip(t,young):
        ke,b,d,vol=tetra_element(v[tet],e,poisson); dofs=(3*tet[:,None]+np.arange(3)).ravel()
        rows.extend(np.repeat(dofs,12)); cols.extend(np.tile(dofs,12)); entries.extend(ke.ravel())
        elements.append((dofs,b,d,vol))
    k=coo_matrix((entries,(rows,cols)),shape=(n,n)).tocsr()
    u=np.zeros(n); u[fixed]=0 if values is None else np.asarray(values,float)
    kff=k[free][:,free]; rhs=f[free]-k[free][:,fixed]@u[fixed]
    # A rigid-body rank check is cheap for the small teaching benchmark.
    if len(free)<=1500:
        from scipy.sparse.linalg import eigsh
        smallest=eigsh(kff,k=1,which='SA',return_eigenvectors=False)[0] if len(free)>2 else np.linalg.eigvalsh(kff.toarray())[0]
        if smallest<=max(kff.diagonal())*1e-11: raise ValueError('Insufficient constraints or ill-conditioned stiffness.')
    u[free]=spsolve(kff,rhs)
    if not np.isfinite(u).all(): raise FloatingPointError('Singular or non-finite mechanical solution.')
    residual = k @ u - f
    reactions = np.zeros_like(residual)
    reactions[fixed] = residual[fixed]
    strains=[]; stresses=[]
    for dofs,b,d,_ in elements:
        strain=b@u[dofs]; strains.append(strain); stresses.append(d@strain)
    stress=np.asarray(stresses); sx,sy,sz,txy,tyz,tzx=stress.T
    vm=np.sqrt(.5*((sx-sy)**2+(sy-sz)**2+(sz-sx)**2)+3*(txy**2+tyz**2+tzx**2))
    return {'displacement_m':u.reshape(-1,3),'strain':np.asarray(strains),'stress_pa':stress,
            'von_mises_pa':vm,'reactions_n':reactions.reshape(-1,3),
            'free_residual_n':float(np.linalg.norm(residual[free])),
            'balance_n':(f+reactions).reshape(-1,3).sum(0),
            'energy_j':float(.5*u@(k@u)),'work_j':float(u@(f+reactions))}


def axial_benchmark(vertices,tets,boundary,tags,young=2e8,poisson=.25,traction=1e5):
    """Uniform axial traction with symmetry constraints; exact affine patch field."""
    v=np.asarray(vertices,float); force=np.zeros_like(v)
    for face in boundary[np.asarray(tags)=='xmax']:
        a,b,c=v[face]; area=np.linalg.norm(np.cross(b-a,c-a))/2
        force[face,0]+=traction*area/3
    fixed=np.r_[3*np.flatnonzero(np.isclose(v[:,0],0)),3*np.flatnonzero(np.isclose(v[:,1],0))+1,3*np.flatnonzero(np.isclose(v[:,2],0))+2]
    result=solve_elasticity(v,tets,young,poisson,force,fixed)
    if np.ndim(young)==0:
        result['exact_displacement_m']=v*np.array([1,-poisson,-poisson])*traction/young
    result['applied_force_n']=force.sum(0)
    return result


def bar_1d(length,area,young,force,elements=12):
    """Linear 1D two-node axial FEM; displacement x F/(EA)."""
    if min(length,area,young)<=0 or elements<1: raise ValueError('Invalid axial parameters.')
    x=np.linspace(0,length,elements+1); h=length/elements; k=np.zeros((len(x),len(x)))
    for i in range(elements): k[i:i+2,i:i+2]+=young*area/h*np.array([[1,-1],[-1,1]])
    f=np.zeros(len(x)); f[-1]=force; u=np.r_[0,np.linalg.solve(k[1:,1:],f[1:])]
    return x,u,k@u-f


# ===================== 03. Synthetic Material Calibration ====================
def synthetic_modulus(hu,reference_hu=(0.,1000.),reference_density=(1000.,1800.),e0=2e8,power=2):
    """Illustrative calibration only: no scanner or clinical material validation."""
    hu=np.asarray(hu,float); a,b=reference_hu; r0,r1=reference_density
    if b<=a or min(r0,r1,e0,power)<=0 or not np.isfinite(hu).all() or np.any((hu<a)|(hu>b)):
        raise ValueError('Synthetic mapping must remain in its declared calibration range.')
    rho=r0+(hu-a)*(r1-r0)/(b-a)
    return rho,e0*(rho/r0)**power


def nonlinear_bar(force,area,length,young,beta,max_iter=40,tol=1e-10):
    """Educational monotone sigma=E eps + beta eps^3, solved by Newton."""
    if min(area,length,young)<=0 or beta<0 or not np.isfinite([force,area,length,young,beta]).all(): raise ValueError('Invalid bar parameters.')
    strain=force/(area*young); history=[]
    for i in range(max_iter):
        residual=area*(young*strain+beta*strain**3)-force
        tangent=area*(young+3*beta*strain**2)
        history.append({'iteration':i,'residual_n':float(residual),'tangent_n':float(tangent)})
        if abs(residual)<=tol*max(abs(force),1): return strain*length,history
        strain-=residual/tangent
    raise RuntimeError('Nonlinear axial solve did not converge.')


def graded_bar(length,area,e0,slope,force,elements):
    """E(x)=E0(1+slope*x/L), midpoint element quadrature; analytic displacement."""
    if min(length,area,e0)<=0 or slope<=-1 or elements<1: raise ValueError('Invalid graded bar.')
    x=np.linspace(0,length,elements+1); h=length/elements
    e=e0*(1+slope*(x[1:]+x[:-1])/(2*length)); stiffness=e*area/h
    # For serial 1D elements, equilibrium makes every axial force identical.
    u=np.r_[0,np.cumsum(force/stiffness)]
    exact=force*x/(area*e0) if abs(slope)<1e-12 else force*length/(area*e0*slope)*np.log1p(slope*x/length)
    return x,u,exact

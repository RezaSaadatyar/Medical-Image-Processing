# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Small independent ODE, finite-difference and manufactured PDE benchmarks."""
from __future__ import annotations

import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve, factorized

from mip09_common import field_errors


# ============================ 01. ODE Integration ============================
def integrate_ode(rhs, y0, times, method='rk4'):
    """Explicit Euler or classical fourth-order Runge–Kutta on a time grid."""
    t = np.asarray(times, float)
    y0 = np.atleast_1d(np.asarray(y0, float))
    if len(t) < 2 or np.any(np.diff(t) <= 0) or not np.isfinite(t).all() or not np.isfinite(y0).all():
        raise ValueError('Finite states and increasing time grid required.')
    if method not in {'euler', 'rk4'}:
        raise ValueError('Unknown integration scheme.')
    y = np.empty((len(t), len(y0)))
    y[0] = y0
    for i, h in enumerate(np.diff(t)):
        k1 = np.asarray(rhs(t[i], y[i]))
        if method == 'euler':
            y[i+1] = y[i] + h*k1
        else:
            k2 = np.asarray(rhs(t[i]+h/2, y[i]+h*k1/2))
            k3 = np.asarray(rhs(t[i]+h/2, y[i]+h*k2/2))
            k4 = np.asarray(rhs(t[i]+h, y[i]+h*k3))
            y[i+1] = y[i] + h*(k1+2*k2+2*k3+k4)/6
        if not np.isfinite(y[i+1]).all():
            raise FloatingPointError('Non-finite ODE state.')
    return y


# ======================= 02. Elliptic Boundary Problems ======================
def poisson_dirichlet(x, source, k=1., left=0., right=0.):
    """Solve -k u''=s with two Dirichlet values on a uniform 1D grid."""
    x, s = np.asarray(x, float), np.asarray(source, float)
    if x.ndim != 1 or len(x) < 4 or s.shape != x.shape or k <= 0 or not np.isfinite(s).all():
        raise ValueError('Positive k, finite source and a matching grid required.')
    h = x[1]-x[0]
    if h <= 0 or not np.allclose(np.diff(x), h):
        raise ValueError('Uniform ascending grid required.')
    n = len(x)-2
    a = k/h**2 * diags([-np.ones(n-1), 2*np.ones(n), -np.ones(n-1)], [-1,0,1], format='csc')
    b = s[1:-1].copy()
    b[0] += k*left/h**2
    b[-1] += k*right/h**2
    interior = spsolve(a,b)
    u = np.r_[left, interior, right]
    residual = np.linalg.norm(a@interior-b)/max(np.linalg.norm(b), np.finfo(float).eps)
    return u, float(residual)


def poisson_mixed(x, source, left=0., right_gradient=0., k=1.):
    """Dirichlet left and Neumann right; second-order ghost-node closure."""
    x, s = np.asarray(x,float), np.asarray(source,float)
    if len(x)<4 or s.shape!=x.shape or k<=0 or not np.isfinite(s).all():
        raise ValueError('Invalid mixed-boundary problem.')
    h=x[1]-x[0]
    if h<=0 or not np.allclose(np.diff(x),h):
        raise ValueError('Uniform ascending grid required.')
    n=len(x)-1
    a=diags([-np.ones(n-1),2*np.ones(n),-np.ones(n-1)],[-1,0,1],format='lil')
    a[-1,-2]=-2
    a=a.tocsc()*k/h**2
    b=s[1:].copy(); b[0]+=k*left/h**2; b[-1]+=2*k*right_gradient/h
    v=spsolve(a,b)
    return np.r_[left,v], float(np.linalg.norm(a@v-b)/max(np.linalg.norm(b),np.finfo(float).eps))


# =========================== 03. Parabolic Dynamics ==========================
def heat_1d(x, initial, diffusivity, duration, steps, method='explicit', source=None):
    """Integrate heat equation with fixed zero Dirichlet endpoints."""
    x, u=np.asarray(x,float),np.asarray(initial,float).copy()
    if x.ndim!=1 or len(x)<4 or u.shape!=x.shape or diffusivity<=0 or duration<=0 or steps<1 or not np.isfinite(u).all():
        raise ValueError('Invalid heat problem.')
    h=x[1]-x[0]; dt=duration/steps
    if h<=0 or not np.allclose(np.diff(x),h) or not np.allclose(u[[0,-1]],0):
        raise ValueError('Uniform ascending grid and zero boundary values required.')
    r=diffusivity*dt/h**2
    if method=='explicit' and r>0.5+1e-12:
        raise ValueError(f'Explicit diffusion stability violated: r={r:.4g} > 0.5.')
    if method not in {'explicit','implicit'}:
        raise ValueError('Unknown heat integrator.')
    n=len(x)-2
    lap=diags([np.ones(n-1),-2*np.ones(n),np.ones(n-1)],[-1,0,1],format='csc')/h**2
    solve=factorized(eye(n,format='csc')-dt*diffusivity*lap) if method=='implicit' else None
    for i in range(steps):
        t=(i+(method=='implicit'))*dt
        forcing=np.zeros(n) if source is None else np.asarray(source(x[1:-1],t),float)
        if forcing.shape not in {(),(n,)}: raise ValueError('Incorrect source shape.')
        v=u[1:-1]
        u[1:-1]=v+dt*(diffusivity*(lap@v)+forcing) if solve is None else solve(v+dt*forcing)
    return u, r


def advection_periodic(initial, velocity, dx, dt, steps):
    """First-order upwind method on a periodic cell-centred domain."""
    u=np.asarray(initial,float).copy(); c=velocity*dt/dx
    if dx<=0 or dt<=0 or steps<1 or abs(c)>1 or not np.isfinite(u).all():
        raise ValueError('Upwind CFL or input constraint violated.')
    for _ in range(steps):
        u-=max(c,0)*(u-np.roll(u,1))+min(c,0)*(np.roll(u,-1)-u)
    return u


# ======================= 04. Manufactured Solver Family ======================
def manufactured_case(parameters, points=65):
    """Dimensionless -k u''=s; parameter vector [k,a,b,left,right]."""
    k,a,b,left,right=np.asarray(parameters,float)
    if k<=0 or not np.isfinite([k,a,b,left,right]).all():
        raise ValueError('Invalid manufactured parameters.')
    x=np.linspace(0,1,points)
    exact=a*np.sin(np.pi*x)+b*np.sin(2*np.pi*x)+left*(1-x)+right*x
    source=k*np.pi**2*(a*np.sin(np.pi*x)+4*b*np.sin(2*np.pi*x))
    numerical,residual=poisson_dirichlet(x,source,k,left,right)
    return x,source,exact,numerical,residual


def solver_family(seed=902, points=65, n_train=96, n_validation=24, n_test=24, n_ood=24):
    """Generate independent parameter cases; OOD differs in k and boundaries.

    Input channels are forcing, conductivity, endpoint values and coordinates.
    A fresh generator and fixed nonoverlapping case IDs define split membership.
    """
    rng=np.random.default_rng(seed)
    params=[]; splits=[]
    for role,count in [('train',n_train),('validation',n_validation),('test',n_test),('ood',n_ood)]:
        low=[.7,-1.,-.4,-.25,-.25] if role!='ood' else [1.6,-1.4,-.7,.35,-.8]
        high=[1.4,1.,.4,.25,.25] if role!='ood' else [2.1,1.4,.7,.8,-.35]
        params.extend(rng.uniform(low,high,(count,5))); splits.extend([role]*count)
    inputs=[]; targets=[]; exacts=[]; metrics=[]
    for i,p in enumerate(params):
        x,s,exact,num,res=manufactured_case(p,points)
        inputs.append(np.stack([s,np.full_like(x,p[0]),np.full_like(x,p[3]),np.full_like(x,p[4]),x],axis=-1))
        targets.append(num); exacts.append(exact)
        metrics.append({'case_id':f'poisson_{i:04d}','split':splits[i],'residual':res,**field_errors(num,exact)})
    return {'case_id':np.array([m['case_id'] for m in metrics]),'split':np.array(splits),
            'parameters':np.asarray(params),'x':x,'inputs':np.asarray(inputs),'targets':np.asarray(targets),
            'analytic':np.asarray(exacts),'metrics':metrics}

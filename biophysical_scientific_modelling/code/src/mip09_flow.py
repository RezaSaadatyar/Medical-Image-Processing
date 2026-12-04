# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Reduced Newtonian flow solvers, known references and sparse observations."""
from __future__ import annotations

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.integrate import trapezoid

from mip09_numerics import heat_1d
from mip09_common import field_errors


# ======================= 01. Fully Developed Tube Flow =======================
def tube_reference(radius,length,drop,viscosity,r):
    if min(radius,length,viscosity)<=0: raise ValueError('Positive dimensions and viscosity required.')
    r=np.asarray(r,float)
    if np.any((r<0)|(r>radius)): raise ValueError('Radius sample outside tube.')
    g=drop/length
    return g*(radius**2-r**2)/(4*viscosity), np.pi*radius**4*g/(8*viscosity), g*radius/2


def tube_fv(radius=.003,length=.08,drop=40.,viscosity=.0035,density=1060.,cells=32):
    """Cell-centred radial FV solve -mu/r (r u_r)_r=drop/L.

    Axisymmetric fully developed reduction; symmetry at axis, no-slip at wall.
    The wall face uses a half-cell distance; axial pressure is prescribed.
    """
    if min(radius,length,viscosity,density)<=0 or cells<3 or not np.isfinite([radius,length,drop,viscosity,density]).all():
        raise ValueError('Invalid tube case.')
    faces=np.linspace(0,radius,cells+1); dr=radius/cells; r=(faces[:-1]+faces[1:])/2
    annulus=(faces[1:]**2-faces[:-1]**2)/2
    links=viscosity*faces[1:-1]/dr
    diag=np.r_[0,links]+np.r_[links,0]; diag[-1]+=2*viscosity*radius/dr
    a=diags([-links,diag,-links],[-1,0,1],format='csc'); b=drop/length*annulus
    u=spsolve(a,b); exact,qref,tref=tube_reference(radius,length,drop,viscosity,r)
    q=float(2*np.pi*np.dot(annulus,u)); wss=float(2*viscosity*u[-1]/dr)
    mean_u=q/(np.pi*radius**2)
    return {'r_m':r,'velocity_m_s':u,'exact_m_s':exact,'flow_m3_s':q,'flow_reference_m3_s':qref,
            'wall_shear_pa':wss,'wall_shear_reference_pa':tref,'pressure_drop_pa':drop,
            'pressure_gradient_pa_m':-drop/length,'reynolds':density*abs(mean_u)*2*radius/viscosity,
            'residual':float(np.linalg.norm(a@u-b)/max(np.linalg.norm(b),np.finfo(float).eps)),
            'inlet_outlet_imbalance_m3_s':0., # fully developed field has identical cross sections by construction
            **field_errors(u,exact)}


def channel_steady(half_width,gradient,viscosity,points=65):
    """Planar fully developed pressure-driven channel with no-slip boundaries."""
    from mip09_numerics import poisson_dirichlet
    if half_width<=0 or viscosity<=0: raise ValueError('Positive channel width and viscosity required.')
    y=np.linspace(-half_width,half_width,points)
    u,res=poisson_dirichlet(y,np.full_like(y,gradient),viscosity)
    exact=gradient*(half_width**2-y**2)/(2*viscosity)
    return y,u,exact,res


def unsteady_channel(half_width,viscosity,density,gradient,points,duration,steps):
    """Start-up plane channel with an exact sine transient about steady flow."""
    y,steady,exact_steady,_=channel_steady(half_width,gradient,viscosity,points)
    kinematic=viscosity/density; mode=np.sin(np.pi*(y+half_width)/(2*half_width)); amplitude=.1*max(np.abs(exact_steady))
    initial=exact_steady+amplitude*mode
    u,ratio=heat_1d(y,initial,kinematic,duration,steps,'implicit',source=lambda x,t:gradient/density)
    exact=exact_steady+amplitude*mode*np.exp(-kinematic*(np.pi/(2*half_width))**2*duration)
    return y,u,exact,ratio


# ======================= 02. Geometry and Observations =======================
def vessel_radius_profile(mask,spacing_m):
    """Straight-axis proxy: area-equivalent radii and slice centroids, not a general centreline."""
    m=np.asarray(mask,bool); s=np.asarray(spacing_m,float)
    if m.ndim!=3 or s.shape!=(3,) or np.any(s<=0) or not np.isfinite(s).all(): raise ValueError('Valid mask and xyz spacing required.')
    if not np.all(m.sum((1,2))>0): raise ValueError('Empty vessel section; this straight-axis proxy is not applicable.')
    centroids=np.array([np.argwhere(slice_).mean(0)*s[1:] for slice_ in m])
    return np.sqrt(m.sum((1,2))*s[1]*s[2]/np.pi),centroids


def doppler_projection(velocity,beams,observed):
    """Projection onto unit beam vectors; unobserved entries are NaN."""
    v,b=np.asarray(velocity,float),np.asarray(beams,float); mask=np.asarray(observed,bool)
    if v.shape!=b.shape or v.ndim<2 or v.shape[-1]!=3 or mask.shape!=v.shape[:-1] or not np.isfinite([v,b]).all() or not np.allclose(np.linalg.norm(b,axis=-1),1):
        raise ValueError('Matching vector field, unit beams and observation mask required.')
    return np.where(mask,np.sum(v*b,axis=-1),np.nan)

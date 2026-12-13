# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Calibrated retinal, vascular, spectral and mammography measurements."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import nnls, linear_sum_assignment
from skimage.morphology import skeletonize
from mip08_common import finite, time_axis


# ========================= 01. Spatial Measurements ==========================
def oct_thickness(upper,lower,axial_um):
    u,l=finite(upper),finite(lower)
    if u.shape!=l.shape or axial_um<=0 or np.any(l<u):
        raise ValueError('Ordered aligned OCT boundaries and positive axial scale required.')
    return (l-u)*axial_um


def vessel_features(mask,roi,spacing_mm):
    m,r=np.asarray(mask,bool),np.asarray(roi,bool); sp=finite(spacing_mm)
    if m.shape!=r.shape or m.ndim!=2 or not r.any() or sp.shape!=(2,) or np.any(sp<=0) or np.any(m&~r):
        raise ValueError('Valid vessel mask within calibrated field of view required.')
    if not m.any():
        return dict(area_fraction=0.,length_density_mm_inv=0.,mean_calibre_mm=np.nan,
                    branch_pixels=0,qc='empty_vessels')
    sk=skeletonize(m); length=0.; degree=np.zeros(m.shape,int)
    # Count each undirected 8-neighbour edge once. Graph metric is sensitive to
    # diagonal shortcuts at junctions; it is a specified digital length proxy.
    for dy,dx in ((0,1),(1,-1),(1,0),(1,1)):
        a=(slice(0,m.shape[0]-dy),slice(max(0,-dx),m.shape[1]-max(0,dx)))
        b=(slice(dy,m.shape[0]),slice(max(0,dx),m.shape[1]-max(0,-dx)))
        pair=sk[a]&sk[b]; length+=pair.sum()*np.linalg.norm(sp*[dy,dx])
        degree[a]+=pair; degree[b]+=pair
    radius=distance_transform_edt(m,sampling=sp)
    return dict(area_fraction=float(m.sum()/r.sum()),
                length_density_mm_inv=float(length/(r.sum()*np.prod(sp))),
                mean_calibre_mm=float(2*radius[sk].mean()),
                branch_pixels=int(np.sum(sk&(degree>2))),qc='valid')


def tortuosity(points_mm):
    p=finite(points_mm)
    if p.ndim!=2 or len(p)<2: raise ValueError('Two or more ordered points required.')
    chord=np.linalg.norm(p[-1]-p[0]); length=np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
    return float(length/chord) if chord>0 else np.nan


def mammographic_density(breast,dense):
    b,d=np.asarray(breast,bool),np.asarray(dense,bool)
    if b.ndim!=2 or b.shape!=d.shape or not b.any() or np.any(d&~b):
        raise ValueError('Dense tissue must be within a valid breast mask.')
    return float(100*d.sum()/b.sum())


# =========================== 02. Time and Tracking ===========================
def calibre_response(t,calibre,stimulus_on_s,stimulus_off_s):
    t,d=time_axis(t),finite(calibre)
    base=t<stimulus_on_s; stim=(t>=stimulus_on_s)&(t<=stimulus_off_s); post=t>stimulus_off_s
    if t.shape!=d.shape or np.any(d<=0) or base.sum()<2 or stim.sum()<2 or not post.any():
        raise ValueError('Positive calibre and baseline, stimulus, recovery required.')
    response=100*(d-d[base].mean())/d[base].mean()
    i=np.flatnonzero(stim)[np.argmax(response[stim])]
    xx,yy=t[stim],response[stim]
    return response,dict(peak_percent=float(response[i]),delay_s=float(t[i]-stimulus_on_s),
                         slope_percent_s=float(np.polyfit(xx,yy,1)[0]),
                         auc_percent_s=float(np.sum(np.diff(xx)*(yy[1:]+yy[:-1])/2)),
                         final_recovery_percent=float(response[post][-1]))


def track_pair(points_a_px,points_b_px,spacing_mm,dt_s,max_speed_mm_s):
    """Maximise feasible matches, then minimise their total physical distance."""
    first, second = np.asarray(points_a_px, float), np.asarray(points_b_px, float)
    spacing = finite(spacing_mm)
    if (first.ndim != 2 or second.ndim != 2 or first.shape[1] != second.shape[1]
            or not first.shape[1] or spacing.shape not in ((), (first.shape[1],))
            or np.any(spacing <= 0) or not np.isfinite(first).all() or not np.isfinite(second).all()
            or not np.isfinite([dt_s, max_speed_mm_s]).all() or min(dt_s, max_speed_mm_s) <= 0):
        raise ValueError('Calibrated point arrays and positive time required.')
    delta = (second[None, :] - first[:, None]) * spacing
    distance = np.linalg.norm(delta, axis=-1)
    gate = dt_s * max_speed_mm_s
    # One omitted match must cost more than the whole feasible distance budget.
    unmatched = min(len(first), len(second)) + 1
    real_costs = np.where(distance <= gate, distance / gate, unmatched + 1)
    costs = np.column_stack((real_costs, np.full((len(first), len(first)), unmatched)))
    i, j = linear_sum_assignment(costs)
    matched = j < len(second)
    i, j = i[matched], j[matched]
    return i, j, delta[i, j] / dt_s


# ========================= 03. Spectral Calibration ==========================
def spectral_unmix(intensity,dark,white,coefficients,path_mm):
    """Beer–Lambert teaching model; coefficients per concentration per mm."""
    s,d,w,a=map(finite,(intensity,dark,white,coefficients))
    if s.shape!=d.shape or d.shape!=w.shape or a.ndim!=2 or a.shape[0]!=s.size or path_mm<=0 or np.any(w<=d):
        raise ValueError('Matched spectral calibration required.')
    transmission=(s-d)/(w-d)
    if np.any((transmission<=0)|(transmission>1)) or np.linalg.matrix_rank(a)<a.shape[1]:
        raise ValueError('Invalid transmission or rank-deficient spectral model.')
    y=-np.log(transmission); c,residual=nnls(path_mm*a,y)
    return c,float(residual),float(np.linalg.cond(a))

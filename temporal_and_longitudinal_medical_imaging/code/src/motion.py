# ==================== Presented by: Reza Saadatyar (2026) ======================
"""Known image motion and forward-flow metrics on a common 2D grid."""

import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
import cv2

# ========================= 01. Motion and Coordinate Maps ====================
def grid_xy(shape):
    y,x=np.indices(shape,dtype=float)
    return np.stack((x,y),axis=-1)

def sample(image, xy, order=1, cval=np.nan):
    """Sample at x,y locations from an image indexed [y,x]."""
    return map_coordinates(np.asarray(image,float),[xy[...,1],xy[...,0]],
                           order=order,mode="constant",cval=cval)

def known_pair(kind="translation", size=64, seed=62):
    """Return image A, image B, forward A-to-B field in pixels and valid mask."""
    rng=np.random.default_rng(seed)
    g=grid_xy((size,size))
    x,y=g[...,0],g[...,1]
    a=gaussian_filter(rng.random((size,size)),1)
    a=(a-a.min())/(a.max()-a.min())
    a=.6*a+.4*((x-30)**2+(y-30)**2<12**2)
    centre=(size-1)/2
    if kind=="translation" or kind=="contrast":
        matrix=np.eye(2)
        shift=np.array([2.,-3.])
        target=g+shift
        inverse=g-shift
    elif kind=="rotation":
        theta=np.deg2rad(7)
        matrix=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        target=(g-centre)@matrix.T+centre
        inverse=(g-centre)@matrix+centre
    elif kind=="shear":
        target=g.copy()
        target[...,0]+=2*np.sin(y/8)
        inverse=g.copy()
        inverse[...,0]-=2*np.sin(y/8)
    else:
        raise ValueError(kind)
    b=sample(a,inverse,cval=0)
    if kind=="contrast":
        b=np.clip(.65*b+.15+rng.normal(0,.015,b.shape),0,1)
    valid=np.all((target>=3)&(target<=size-4),axis=-1)
    return a.astype(np.float32),b.astype(np.float32),(target-g).astype(np.float32),valid

def farneback(a,b):
    a,b=(np.uint8(np.clip(v,0,1)*255) for v in (a,b))
    return cv2.calcOpticalFlowFarneback(a,b,None,.5,3,15,4,5,1.2,0)

def block_flow(a,b,radius=3,search=5):
    """Dense local SSD search on the valid interior; unestimated borders NaN."""
    if a.shape!=b.shape or a.ndim!=2:
        raise ValueError("Expected equal 2D image grids.")
    h,w=a.shape
    out=np.full((h,w,2),np.nan)
    edge=radius+search
    for y in range(edge,h-edge):
        for x in range(edge,w-edge):
            template=np.ascontiguousarray(a[y-radius:y+radius+1,x-radius:x+radius+1],dtype=np.float32)
            region=np.ascontiguousarray(b[y-edge:y+edge+1,x-edge:x+edge+1],dtype=np.float32)
            score=cv2.matchTemplate(region,template,cv2.TM_SQDIFF)
            dy,dx=np.unravel_index(np.argmin(score),score.shape)
            out[y,x]=[dx-search,dy-search]
    return out

def track_points(a,b,points):
    p=np.asarray(points,np.float32).reshape(-1,1,2)
    q,status,_=cv2.calcOpticalFlowPyrLK(np.uint8(a*255),np.uint8(b*255),p,None)
    if q is None:
        return np.full(p[:,0].shape,np.nan),np.zeros(len(p),bool)
    return q[:,0],status[:,0].astype(bool)

# ======================== 02. Field Composition and QC =======================
def compose_forward(first,second):
    """Apply second in the target of first: f(x)+g(x+f(x))."""
    if first.shape!=second.shape or first.ndim!=3 or first.shape[-1]!=2:
        raise ValueError("Expected matched forward [H,W,2] fields.")
    at=grid_xy(first.shape[:2])+first
    return first+np.stack([sample(second[...,k],at) for k in range(2)],axis=-1)

def jacobian(flow):
    """det(I + Du), x/y components in same-grid voxel units."""
    u,v=flow[...,0],flow[...,1]
    uy,ux=np.gradient(u)
    vy,vx=np.gradient(v)
    return (1+ux)*(1+vy)-uy*vx

def field_metrics(estimate,reference,valid,spacing_xy=(1.,1.)):
    if estimate.shape!=reference.shape or valid.shape!=reference.shape[:2]:
        raise ValueError("Field or validity shape mismatch.")
    spacing=np.asarray(spacing_xy,float)
    if spacing.shape!=(2,) or np.any(spacing<=0) or not np.isfinite(spacing).all():
        raise ValueError("Expected positive physical spacing.")
    keep=valid&np.isfinite(estimate).all(-1)&np.isfinite(reference).all(-1)
    if not keep.any():
        return {"epe":np.nan,"angular_deg":np.nan,"coverage":0.}
    e=estimate[keep]*spacing
    r=reference[keep]*spacing
    cosine=(1+(e*r).sum(-1))/(np.sqrt(1+(e*e).sum(-1))*np.sqrt(1+(r*r).sum(-1)))
    return {"epe":float(np.linalg.norm(e-r,axis=-1).mean()),
            "angular_deg":float(np.degrees(np.arccos(np.clip(cosine,-1,1))).mean()),
            "coverage":float(keep.sum()/valid.sum())}

def forward_backward_error(forward,backward):
    composed=compose_forward(forward,backward)
    return np.linalg.norm(composed,axis=-1)

def trajectory(fields,points):
    points=np.asarray(points,float)
    result=[points.copy()]
    for f in fields:
        delta=np.stack([sample(f[...,k],points) for k in range(2)],axis=-1)
        points=points+delta
        result.append(points.copy())
    return np.asarray(result)



def prepare_motion_cases(pairs):
    """Freeze the shared valid support from the block-matching baseline."""
    prepared = {}
    for kind, seed, first, second, reference, valid in pairs:
        blocks = block_flow(first, second)
        common = valid & np.isfinite(blocks).all(-1)
        if not common.any():
            raise RuntimeError(f"No common valid motion region: {kind}, seed {seed}.")
        prepared[kind, seed] = first, second, reference, valid, common, blocks
    return prepared


def motion_method_evidence(cases, method, *, predictor=None):
    """Score one method on the identical shared support and return its fields."""
    import pandas as pd

    records, fields = [], {}
    for (kind, seed), (first, second, reference, valid, common, blocks) in cases.items():
        if method == "identity":
            flow = np.zeros_like(reference)
        elif method == "oracle":
            flow = reference
        elif method == "block_ssd":
            flow = blocks
        elif method == "farneback":
            flow = farneback(first, second)
        elif method == "cnn" and predictor is not None:
            flow = predictor(first, second)
        else:
            raise ValueError(f"Unavailable motion predictor: {method}.")
        determinant = jacobian(flow)
        keep = common & np.isfinite(determinant)
        records.append({
            "seed": seed, "experiment": kind, "method": method, "unit": "pixel",
            **field_metrics(flow, reference, common),
            "reference_coverage": float(common.sum() / valid.sum()),
            "nonpositive_jacobian_fraction": float((determinant[keep] <= 0).mean()) if keep.any() else np.nan,
        })
        fields[kind, seed] = flow
    return pd.DataFrame(records), fields

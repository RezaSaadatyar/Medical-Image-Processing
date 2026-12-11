# ==================== Presented by: Reza Saadatyar (2026) ======================
"""Explicit timebases, validity masks and synthetic independent video sequences."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

# =========================== 01. Timebase and QC =============================
def timebase_qc(t, frame_index=None, nominal_fps=None):
    """Require finite, strictly ordered seconds and unique increasing indices."""
    t = np.asarray(t, dtype=float)
    i = np.arange(len(t)) if frame_index is None else np.asarray(frame_index)
    if t.ndim != 1 or len(t) < 2 or i.shape != t.shape:
        raise ValueError("Expected matched one-dimensional frame indices and seconds.")
    if not np.isfinite(t).all() or not np.isfinite(i).all():
        raise ValueError("Non-finite timestamp or index.")
    if not np.issubdtype(i.dtype, np.integer):
        raise ValueError("Frame indices must be integers.")
    dt = np.diff(t)
    if np.any(dt <= 0) or np.any(np.diff(i) <= 0):
        raise ValueError("Duplicate or non-monotonic frame/timestamp.")
    if nominal_fps is not None and (not np.isfinite(nominal_fps) or nominal_fps <= 0):
        raise ValueError("Nominal FPS must be positive.")
    return {"frames": len(t), "duration_s": float(t[-1]-t[0]),
            "median_dt_s": float(np.median(dt)), "median_fps": float(1/np.median(dt)),
            "jitter_sd_s": float(np.std(dt)), "missing_indices": int(np.sum(np.diff(i)-1)),
            "nominal_fps": nominal_fps}

def resample_time(values, observed_t, requested_t, causal=False, max_gap=None):
    """Interpolate offline or hold previous observation causally; never extrapolate."""
    t, q, v = np.asarray(observed_t,float), np.asarray(requested_t,float), np.asarray(values)
    timebase_qc(t)
    if v.shape[0] != len(t) or not np.isfinite(v).all() or q.ndim != 1 or not np.isfinite(q).all():
        raise ValueError("Invalid time-aligned values.")
    if max_gap is not None and (not np.isfinite(max_gap) or max_gap < 0):
        raise ValueError("max_gap must be non-negative.")
    right = np.searchsorted(t, q, side="left")
    hi = np.clip(right, 0, len(t)-1)
    exact = t[hi] == q
    lo = np.clip(right-1, 0, len(t)-1)
    lo = np.where(exact,hi,lo)
    valid = (q >= t[0]) & (q <= t[-1])
    gap = q-t[lo] if causal else t[hi]-t[lo]
    if max_gap is not None:
        valid &= gap <= max_gap
    if causal:
        result = v[lo].astype(float)
    else:
        span = t[hi]-t[lo]
        w = np.divide(q-t[lo],span,out=np.zeros_like(q),where=span>0)
        w = w.reshape((-1,)+(1,)*(v.ndim-1))
        result = (1-w)*v[lo]+w*v[hi]
    result[~valid] = np.nan
    return result, valid

# ====================== 02. Independent Procedure Splits =====================
def split_groups(groups, seed=61, fractions=(.7,.15,.15)):
    groups = np.unique(np.asarray(groups,dtype=str))
    if len(groups) < 3 or len(fractions)!=3 or min(fractions)<=0 or not np.isclose(sum(fractions),1):
        raise ValueError("Need at least three groups and three positive fractions.")
    ids = np.random.default_rng(seed).permutation(groups)
    a = min(len(ids)-2,max(1,int(fractions[0]*len(ids))))
    b = min(len(ids)-1,max(a+1,int(sum(fractions[:2])*len(ids))))
    return {g:s for s,part in zip(("train","val","test"),(ids[:a],ids[a:b],ids[b:])) for g in part}

def check_split(groups, splits):
    if len(groups)!=len(splits) or not len(groups):
        raise ValueError("Missing group assignments.")
    table = pd.DataFrame({"group":groups,"split":splits})
    if set(table.split)!={"train","val","test"} or (table.groupby("group").split.nunique()>1).any():
        raise ValueError("Incomplete splits or independent unit leakage.")

# ====================== 03. Synthetic Temporal Benchmark =====================
def make_sequences(n=48, length=30, size=48, seed=61):
    """Artificial moving shapes, phases, binary tool proxy and landmark.

    All labels arise from a known generator, not surgical observations.
    Each procedure has a variable valid length and irregular clock.
    """
    if n<3 or length<18 or size<24:
        raise ValueError("Insufficient teaching sequence dimensions.")
    rng=np.random.default_rng(seed)
    ids=np.array([f"sim_{k:04d}" for k in range(n)])
    mapping=split_groups(ids,seed)
    splits=np.array([mapping[k] for k in ids])
    x=np.zeros((n,length,1,size,size),np.float32)
    t=np.full((n,length),np.nan)
    y=np.full((n,length),-100,np.int64)
    tools=np.zeros((n,length),np.float32)
    xy=np.full((n,length,2),np.nan,np.float32)
    valid=np.zeros((n,length),bool)
    yy,xx=np.indices((size,size))
    for i in range(n):
        count=int(rng.integers(length-5,length+1))
        clock=np.r_[0,np.cumsum(rng.uniform(.08,.13,count-1))]
        cuts=np.sort(rng.choice(np.arange(6,count-5),2,replace=False))
        cuts[1]=max(cuts[0]+2,cuts[1])
        phases=np.searchsorted(cuts,np.arange(count),side="right")
        direction=rng.choice([-1,1])
        origin=rng.uniform(.37,.63,2)*size
        for j,k in enumerate(phases):
            cx=origin[0]+direction*4*np.sin(2*np.pi*j/count)
            cy=origin[1]+3*np.cos(2*np.pi*j/count)
            radius=3.5+1.3*k
            shape=(xx-cx)**2+(yy-cy)**2<=radius**2
            tool=(j%7)<3
            bar=(abs(xx-(cx+8))<1.5)&(abs(yy-cy)<7) if tool else False
            x[i,j,0]=np.clip(.17+.48*shape+.27*bar+rng.normal(0,.07,(size,size)),0,1)
            xy[i,j]=[cx,cy]
            tools[i,j]=tool
        t[i,:count],y[i,:count],valid[i,:count]=clock,phases,True
    check_split(ids,splits)
    return {"images":x,"time_s":t,"phase":y,"tool":tools,"xy":xy,"valid":valid,
            "procedure_id":ids,"split":splits}

def save_sequences(path, data):
    """Save only the synthetic teaching benchmark to a flat restorable NPZ."""
    path=Path(path)
    temporary=path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file,**data)
    temporary.replace(path)

def load_sequences(path):
    with np.load(path,allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    validate_sequences(data)
    return data

def validate_sequences(d):
    x,t,y,v=d["images"],d["time_s"],d["phase"],d["valid"]
    if x.ndim!=5 or x.shape[:2]!=t.shape or t.shape!=y.shape or y.shape!=v.shape:
        raise ValueError("Expected [N,T,C,H,W] and aligned frame arrays.")
    if len(d["procedure_id"])!=len(x) or len(set(d["procedure_id"]))!=len(x):
        raise ValueError("Procedure identity mismatch.")
    if d["tool"].shape!=v.shape or d["xy"].shape!=(*v.shape,2):
        raise ValueError("Auxiliary target shape mismatch.")
    check_split(d["procedure_id"],d["split"])
    if not np.isfinite(x).all() or not np.isfinite(d["xy"][v]).all() or np.any(y[~v]!=-100):
        raise ValueError("Invalid pixels, point labels or padding.")
    for clock,mask in zip(t,v):
        if np.any(np.diff(mask.astype(int))>0) or not np.isnan(clock[~mask]).all():
            raise ValueError("Expected contiguous valid frames and NaN padded times.")
        timebase_qc(clock[mask])
    return d

def sequence_manifest(d):
    validate_sequences(d)
    rows=[]
    for i,group in enumerate(d["procedure_id"]):
        rows.append({"procedure_id":str(group),"split":str(d["split"][i]),
                     "source":"synthetic_v9","time_unit":"s","spatial_unit":"pixel",
                     "clock_origin":"first frame","axis_order":"T,C,H,W",
                     **timebase_qc(d["time_s"][i,d["valid"][i]])})
    return pd.DataFrame(rows)


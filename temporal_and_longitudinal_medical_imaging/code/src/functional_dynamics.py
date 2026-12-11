# ==================== Presented by: Reza Saadatyar (2026) ======================
"""Regional fMRI time series, censoring, connectivity and stationary nulls."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import signal

# ====================== 01. Aligned Parcellation and QC =======================
def regional_series(bold,atlas,chunk=24):
    """BOLD [X,Y,Z,T], integer atlas [X,Y,Z]; read only time chunks."""
    a=np.asarray(atlas)
    if len(bold.shape)!=4 or tuple(bold.shape[:3])!=a.shape:
        raise ValueError("BOLD and atlas grids differ.")
    if not np.isfinite(a).all() or np.any(a<0) or not np.all(a==np.round(a)):
        raise ValueError("Atlas must have non-negative integer labels.")
    labels=np.unique(a)
    labels=labels[labels>0]
    if len(labels)<2:
        raise ValueError("At least two regions required.")
    t=bold.shape[-1]
    series=np.empty((t,len(labels)))
    for start in range(0,t,chunk):
        block=np.asarray(bold[...,start:start+chunk],dtype=np.float32)
        for j,label in enumerate(labels):
            values=block[a==label]
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite BOLD within atlas region {label}.")
            series[start:start+block.shape[-1],j]=values.mean(0)
    return series,labels,np.array([(a==k).sum() for k in labels])

def framewise_displacement(motion,radius_mm=50.):
    """Power-style FD: translations in mm, rotations in rad."""
    m=np.asarray(motion,float)
    if m.ndim!=2 or m.shape[1]!=6 or not np.isfinite(m).all() or radius_mm<=0:
        raise ValueError("Expected six finite motion parameters and positive radius.")
    d=np.abs(np.diff(m,axis=0))
    return np.r_[np.nan,d[:,:3].sum(1)+radius_mm*d[:,3:].sum(1)]

def dvars(voxels):
    """Unstandardised RMS temporal difference; [voxel,T] input."""
    x=np.asarray(voxels,float)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError("Expected finite voxel-by-time array.")
    return np.r_[np.nan,np.sqrt(np.mean(np.diff(x,axis=1)**2,axis=0))]

def censor(fd,threshold_mm=.5,dvars_values=None,dvars_threshold=None):
    fd=np.asarray(fd,float)
    if fd.ndim!=1 or threshold_mm<=0:
        raise ValueError("Invalid FD or threshold.")
    keep=np.isfinite(fd)&(fd<=threshold_mm)&(fd>=0)
    if dvars_threshold is not None:
        dv=np.asarray(dvars_values,float)
        if dv.shape!=fd.shape or dvars_threshold<=0:
            raise ValueError("DVARS timing/threshold mismatch.")
        keep &= np.isfinite(dv)&(dv<=dvars_threshold)
    return keep

# ======================= 02. Nuisance and Contiguous Time =====================
def regress_nuisance(series,confounds,valid,tr):
    y,c,v=np.asarray(series,float),np.asarray(confounds,float),np.asarray(valid,bool)
    if y.ndim!=2 or c.ndim!=2 or len(y)!=len(c) or v.shape!=(len(y),) or not np.isfinite(tr) or tr<=0:
        raise ValueError("Expected time-aligned series, nuisance regressors and seconds.")
    if not np.isfinite(y[v]).all() or not np.isfinite(c[v]).all():
        raise ValueError("Non-finite retained observations.")
    time=np.arange(len(y))*tr
    time=(time-time.mean())/max(time.std(),1e-8)
    X=np.column_stack([np.ones(len(y)),time,c])
    rank=np.linalg.matrix_rank(X[v])
    if v.sum()<=rank+3:
        raise ValueError("Insufficient retained degrees of freedom.")
    beta=np.linalg.lstsq(X[v],y[v],rcond=None)[0]
    residual=np.full(y.shape,np.nan)
    residual[v]=y[v]-X[v]@beta
    return residual,{"retained_frames":int(v.sum()),"retained_s":float(v.sum()*tr),
                     "design_rank":int(rank),"residual_df":int(v.sum()-rank)}

def blocks(valid):
    v=np.asarray(valid,bool)
    starts=np.flatnonzero(v&~np.r_[False,v[:-1]])
    ends=np.flatnonzero(v&~np.r_[v[1:],False])+1
    return list(zip(starts,ends))

def filter_blocks(series,valid,tr,low=.01,high=.1,min_cycles=2):
    """Optional zero-phase bandpass only within sufficiently long retained blocks."""
    if not 0<low<high<.5/tr:
        raise ValueError("Bandpass must lie within the Nyquist interval.")
    x=np.asarray(series,float)
    out=np.full(x.shape,np.nan)
    use=np.zeros(len(x),bool)
    sos=signal.butter(2,[low,high],btype="bandpass",fs=1/tr,output="sos")
    for a,b in blocks(valid):
        if (b-a)*tr<min_cycles/low:
            continue
        out[a:b]=signal.sosfiltfilt(sos,x[a:b],axis=0)
        use[a:b]=True
    if not use.any():
        raise ValueError("No contiguous retained block supports the chosen filter.")
    return out,use

# ======================= 03. Connectivity and Null Models ====================
def connectivity(series):
    x=np.asarray(series,float)
    if x.ndim!=2 or len(x)<4 or not np.isfinite(x).all() or np.any(x.std(0)<1e-10):
        raise ValueError("Need finite non-constant regional series.")
    r=np.corrcoef(x,rowvar=False)
    z=np.arctanh(np.clip(r,-1+1e-7,1-1e-7))
    np.fill_diagonal(z,0.)
    return r,z

def window_connectivity(series,valid,tr,window_s=60.,step_s=10.):
    x=np.asarray(series,float)
    v=np.asarray(valid,bool)
    w,s=round(window_s/tr),max(1,round(step_s/tr))
    if w<4 or len(v)!=len(x):
        raise ValueError("Window must contain at least four aligned frames.")
    indices=[]
    matrices=[]
    for a,b in blocks(v):
        for start in range(a,b-w+1,s):
            _,z=connectivity(x[start:start+w])
            indices.append((start,start+w,(start+(w-1)/2)*tr))
            matrices.append(z)
    if not matrices:
        raise ValueError("No complete contiguous window.")
    return np.asarray(indices),np.asarray(matrices)

def phase_randomise(series,rng):
    """Common random Fourier phases retain each cross-spectrum on a regular grid."""
    x=np.asarray(series,float)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError("Stationary-null series must be finite and contiguous.")
    spectrum=np.fft.rfft(x,axis=0)
    phase=np.ones(len(spectrum),complex)
    end=len(spectrum)-1 if len(x)%2==0 else len(spectrum)
    phase[1:end]=np.exp(1j*rng.uniform(0,2*np.pi,end-1))
    return np.fft.irfft(spectrum*phase[:,None],n=len(x),axis=0)

def dynamic_stat(series,tr,window_s,step_s):
    _,z=window_connectivity(series,np.ones(len(series),bool),tr,window_s,step_s)
    if len(z)<2:
        raise ValueError("Need at least two windows.")
    upper=np.triu_indices(z.shape[1],1)
    return float(z[:,upper[0],upper[1]].std(0,ddof=1).mean())

def stationary_null(series,tr,window_s=60.,step_s=10.,reps=99,seed=65):
    if reps<1:
        raise ValueError("Positive null repetitions required.")
    rng=np.random.default_rng(seed)
    observed=dynamic_stat(series,tr,window_s,step_s)
    null=np.array([dynamic_stat(phase_randomise(series,rng),tr,window_s,step_s) for _ in range(reps)])
    return observed,null,float((1+(null>=observed).sum())/(reps+1))

def repeatability_edges(first,second):
    a,b=np.asarray(first,float),np.asarray(second,float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[0]!=a.shape[1] or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Expected matched finite square connectivity matrices.")
    ix=np.triu_indices(len(a),1)
    d=b[ix]-a[ix]
    return {"edge_mae_fisher_z":float(np.abs(d).mean()),
            "edge_rmse_fisher_z":float(np.sqrt(np.mean(d*d)))}

# =========================== 04. CVR Lag Example =============================
def lag_fit(stimulus,response,tr,max_lag_s=20.):
    """Positive lag means the response follows the independent stimulus."""
    x,y=np.asarray(stimulus,float),np.asarray(response,float)
    if x.ndim!=1 or x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all() or tr<=0:
        raise ValueError("Expected aligned, finite stimulus and response.")
    candidates=np.arange(-round(max_lag_s/tr),round(max_lag_s/tr)+1)
    margin=int(np.abs(candidates).max())
    if len(x)-2*margin<8:
        raise ValueError("Insufficient common support.")
    target=np.arange(margin,len(x)-margin)
    scores=[]
    for lag in candidates:
        a=x[target-lag]; b=y[target]
        if a.std()==0 or b.std()==0:
            scores.append(-np.inf)
        else:
            scores.append(np.corrcoef(a,b)[0,1])
    best=int(candidates[np.argmax(scores)])
    if not np.isfinite(max(scores)):
        raise ValueError("Undefined lag correlation.")
    a=x[target-best]
    beta=np.linalg.lstsq(np.column_stack([np.ones(len(a)),a]),y[target],rcond=None)[0]
    return {"lag_s":float(best*tr),"slope":float(beta[1]),"correlation":float(max(scores))}

# ======================== 05. Authorised BIDS Derivatives =====================
def load_derivative(record):
    """Read explicitly paired, documented derivative files; never correct raw BOLD."""
    import nibabel as nib
    root=Path(record["derivative_root"]).resolve()
    description=json.loads((root/"dataset_description.json").read_text())
    if description.get("DatasetType")!="derivative" or not description.get("GeneratedBy"):
        raise ValueError("Require documented BIDS derivative provenance.")
    def under(name):
        path=(root/record[name]).resolve()
        if root not in path.parents or not path.is_file():
            raise FileNotFoundError(f"Missing or external derivative path: {name}")
        return path
    bold=nib.load(under("bold"))
    atlas=nib.load(under("atlas"))
    meta=json.loads(under("metadata").read_text())
    tr=float(meta["RepetitionTime"])
    if tr<=0 or not np.isfinite(tr):
        raise ValueError("Invalid RepetitionTime in seconds.")
    if len(bold.shape)!=4 or atlas.shape!=bold.shape[:3] or not np.allclose(atlas.affine,bold.affine,atol=1e-4):
        raise ValueError("Atlas/BOLD physical grid mismatch.")
    table=pd.read_csv(under("confounds"),sep="\t")
    if len(table)!=bold.shape[-1]:
        raise ValueError("Confounds do not align to all BOLD frames.")
    cols=record["confound_columns"]
    if not cols or len(set(cols))!=len(cols):
        raise ValueError("Choose an explicit unique nuisance regressor list.")
    confounds=table[cols].to_numpy(float)
    fd=table["framewise_displacement"].to_numpy(float)
    series,labels,counts=regional_series(bold.dataobj,np.asanyarray(atlas.dataobj))
    provenance={"source_version":record["source_version"],"subject_id":record["subject_id"],
                "run_id":record["run_id"],"tr_s":tr,"atlas_labels":labels.tolist(),
                "atlas_voxels":counts.tolist(),"generated_by":description["GeneratedBy"],
                "affine_xyz_to_world":bold.affine.tolist(),
                "spatial_unit":bold.header.get_xyzt_units()[0]}
    return series,confounds,fd,tr,provenance


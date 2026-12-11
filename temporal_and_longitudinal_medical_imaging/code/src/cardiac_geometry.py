# ==================== Presented by: Reza Saadatyar (2026) ======================
"""Cardiac phase geometry, physical measurements and reference error."""

from pathlib import Path
import numpy as np
import pandas as pd

# ======================== 01. Physical Measurement ==========================
def voxel_volume_ml(affine):
    a=np.asarray(affine,float)
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[-1],[0,0,0,1]):
        raise ValueError("Expected a finite homogeneous voxel-to-mm affine.")
    volume=abs(np.linalg.det(a[:3,:3]))
    if volume<=0:
        raise ValueError("Singular spatial affine.")
    return volume/1000

def mask_volume_ml(mask,affine):
    mask=np.asarray(mask)
    if mask.ndim!=3:
        raise ValueError("Physical volume requires a 3D mask.")
    return float(np.count_nonzero(mask)*voxel_volume_ml(affine))

def mask_area_mm2(mask,spacing_xy):
    spacing=np.asarray(spacing_xy,float)
    if np.asarray(mask).ndim!=2 or spacing.shape!=(2,) or not np.isfinite(spacing).all() or (spacing<=0).any():
        raise ValueError("A 2D mask requires two positive pixel spacings.")
    return float(np.count_nonzero(mask)*np.prod(spacing))

def ejection_fraction(edv,esv):
    edv,esv=float(edv),float(esv)
    if not np.isfinite([edv,esv]).all() or edv<=0 or esv<0 or esv>edv:
        raise ValueError("Invalid EDV/ESV pair; require EDV>0 and 0<=ESV<=EDV.")
    return 100*(edv-esv)/edv

def biplane_discs(diameter_2ch_mm,diameter_4ch_mm,disc_height_mm):
    a,b,h=map(lambda x:np.asarray(x,float),(diameter_2ch_mm,diameter_4ch_mm,disc_height_mm))
    if a.shape!=b.shape or a.ndim!=1 or np.any(a<0) or np.any(b<0) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Aligned two-view diameters required.")
    if not np.isfinite(h).all() or np.any(h<=0) or (h.ndim and h.shape!=a.shape):
        raise ValueError("Positive common disc heights required.")
    return float(np.sum(np.pi*a*b*h/4)/1000)

def phase_indices(curve):
    v=np.asarray(curve,float)
    if v.ndim!=1 or len(v)<2 or not np.isfinite(v).all() or (v<0).any():
        raise ValueError("Expected finite non-negative volume curve.")
    return int(np.argmax(v)),int(np.argmin(v))

def length_strain_proxy(length,reference):
    length=np.asarray(length,float)
    if not np.isfinite(length).all() or np.any(length<0) or not np.isfinite(reference) or reference<=0:
        raise ValueError("Positive finite reference length and finite measured lengths required.")
    return (length-reference)/reference

def point_distance_mm(a,b,affine):
    a,b=np.asarray(a,float),np.asarray(b,float)
    matrix=np.asarray(affine,float)
    voxel_volume_ml(matrix)
    if a.shape!=b.shape or a.shape[-1]!=3 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Expected matching finite xyz points.")
    return np.linalg.norm((a-b)@matrix[:3,:3].T,axis=-1)

# ======================== 02. Synthetic 3D+t Cine ===========================
def synthetic_cine(frames=20):
    """Known ellipsoid sampled on z,y,x voxel grid; synthetic phase only."""
    t=np.arange(frames)/frames
    affine=np.diag([1.6,1.6,2.5,1.])
    z,y,x=np.indices((32,48,48))
    xx,yy,zz=(x-23.5)*1.6,(y-23.5)*1.6,(z-15.5)*2.5
    scale=1-.25*(1-np.cos(2*np.pi*t))/2
    radii=np.stack([22*scale,20*scale,32*scale],1)
    masks=np.array([(xx/a)**2+(yy/b)**2+(zz/c)**2<=1 for a,b,c in radii])
    truth=4*np.pi*np.prod(radii,axis=1)/3/1000
    return t,affine,masks,truth,radii

# ===================== 03. Local ACDC Reference Geometry =====================
def inspect_acdc(root):
    """Read authorised labelled ACDC folders; ED/ES only, no dense mask claim."""
    import nibabel as nib
    records=[]
    for cfg in sorted(Path(root).rglob("Info.cfg")):
        fields=dict(line.split(":",1) for line in cfg.read_text().splitlines() if ":" in line)
        fields={k.strip():v.strip() for k,v in fields.items()}
        patient=cfg.parent.name
        ed,es=int(fields["ED"]),int(fields["ES"])
        measures={}
        for phase,number in (("ED",ed),("ES",es)):
            prefix=f"{patient}_frame{number:02d}"
            source=cfg.parent/(prefix+".nii.gz")
            label=cfg.parent/(prefix+"_gt.nii.gz")
            if not source.is_file() or not label.is_file():
                raise FileNotFoundError(f"Missing paired ACDC image/reference for {patient}, {phase}.")
            im,gt=nib.load(source),nib.load(label)
            if im.shape!=gt.shape or not np.allclose(im.affine,gt.affine,atol=1e-4):
                raise ValueError("ACDC reference grid differs from image.")
            if gt.header.get_xyzt_units()[0]!="mm":
                raise ValueError("Expected ACDC spatial units in mm.")
            # Native nibabel x,y,z order: count volume independent of axis permutation.
            mask=np.asanyarray(gt.dataobj)==3
            measures[phase]=mask_volume_ml(mask,gt.affine)
        records.append({"patient_id":patient,"ed_frame_source":ed,"es_frame_source":es,
                        "edv_ml":measures["ED"],"esv_ml":measures["ES"],
                        "ef_pct":ejection_fraction(measures["ED"],measures["ES"])})
    if not records:
        raise FileNotFoundError("No labelled ACDC patient folders; verify authorised source extraction.")
    if len({r["patient_id"] for r in records})!=len(records):
        raise ValueError("Repeated ACDC patient identity.")
    return pd.DataFrame(records)

def fetal_biometry(points_xy,spacing_xy):
    p=np.asarray(points_xy,float)
    spacing=np.asarray(spacing_xy,float)
    if p.shape!=(2,2) or spacing.shape!=(2,) or not np.isfinite(p).all() or not np.isfinite(spacing).all() or (spacing<=0).any():
        raise ValueError("Expected two calibrated landmarks in x,y order.")
    return float(np.linalg.norm((p[1]-p[0])*spacing))


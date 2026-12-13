# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Synthetic nuclei, instance metrics and physical morphometry."""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed


# ==================== 01. Known Synthetic Cell Reference =====================

def nuclei_phantom(seed=17, size=96, count=13):
    """Generate distinct integer instance labels, including touching irregular cells."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((size, size))
    labels = np.zeros((size, size), np.int32)
    for i in range(1, count+1):
        cy, cx = rng.integers(9, size-9, 2)
        ry, rx = rng.uniform(3, 8, 2)
        mask = ((yy-cy)/ry)**2+((xx-cx)/rx)**2 <= 1
        if i % 3 == 0:
            mask |= ((yy-cy-3)/ry)**2+((xx-cx+4)/rx)**2 <= .65
        labels[mask & (labels == 0)] = i
    # Relabel surviving instances consecutively; retain touching identities.
    ids = np.unique(labels)
    for k, i in enumerate(ids[ids > 0], 1):
        labels[labels == i] = k
    grey = np.clip(.75 - .48*(labels > 0) + rng.normal(0,.075,labels.shape),0,1)
    return grey.astype(np.float32), labels


def classical_instances(image):
    """Threshold, distance maxima, watershed; no use of reference masks."""
    from skimage.filters import threshold_otsu

    image = np.asarray(image, float)
    foreground = ndi.binary_fill_holes(image < threshold_otsu(image))
    foreground = ndi.binary_opening(foreground)
    distance = ndi.distance_transform_edt(foreground)
    coords = peak_local_max(distance, min_distance=3, labels=foreground)
    markers = np.zeros(image.shape, np.int32)
    if len(coords):
        markers[tuple(coords.T)] = np.arange(1, len(coords)+1)
    return watershed(-distance, markers, mask=foreground).astype(np.int32)


def radial_targets(labels, rays=16, max_radius=24):
    """Star-convex teaching targets: per-foreground-pixel first exit distances."""
    labels = np.asarray(labels)
    if labels.ndim != 2 or rays < 4 or max_radius < 1:
        raise ValueError("Invalid radial target specification.")
    yy, xx = np.indices(labels.shape)
    result = np.zeros((rays, *labels.shape), np.float32)
    for j, angle in enumerate(np.linspace(0, 2*np.pi, rays, endpoint=False)):
        active = labels > 0
        for r in range(1, max_radius+1):
            y = np.rint(yy+r*np.sin(angle)).astype(int)
            x = np.rint(xx+r*np.cos(angle)).astype(int)
            valid = (y>=0)&(y<labels.shape[0])&(x>=0)&(x<labels.shape[1])
            same = labels[np.clip(y,0,labels.shape[0]-1),
                          np.clip(x,0,labels.shape[1]-1)] == labels
            active &= valid & same
            result[j, active] = r
    return result


def radial_instances(probability, radii, threshold=.5, min_distance=4):
    """Educational star-polygon decoding; confidence-priority overlap suppression."""
    from skimage.draw import polygon

    p = np.asarray(probability, float)
    r = np.asarray(radii, float)
    if r.ndim != 3 or r.shape[1:] != p.shape:
        raise ValueError("Radial prediction dimensions differ.")
    centres = peak_local_max(p, min_distance=min_distance, threshold_abs=threshold)
    angles = np.linspace(0,2*np.pi,len(r),endpoint=False)
    out = np.zeros(p.shape, np.int32)
    for y, x in sorted(centres, key=lambda q: -p[tuple(q)]):
        radius = np.clip(r[:,y,x],1, max(p.shape))
        rr, cc = polygon(y+radius*np.sin(angles), x+radius*np.cos(angles), shape=p.shape)
        if not len(rr) or np.mean(out[rr,cc]>0) > .35:
            continue
        keep = out[rr,cc] == 0
        out[rr[keep],cc[keep]] = out.max()+1
    return out


# =================== 02. Instance Matching and Morphometry ===================

def instance_metrics(reference, prediction, threshold=.5):
    """Strict IoU > threshold, one-to-one matching; AJI+ uses positive IoU pairs."""
    r, p = np.asarray(reference), np.asarray(prediction)
    if r.shape != p.shape or r.ndim != 2 or (r<0).any() or (p<0).any():
        raise ValueError("Expected aligned non-negative 2D instance masks.")
    ri, pi = np.unique(r[r>0]), np.unique(p[p>0])
    intersections = np.zeros((len(ri),len(pi)), float)
    for i, k in enumerate(ri):
        values, counts = np.unique(p[r==k], return_counts=True)
        lookup = dict(zip(values, counts))
        intersections[i] = [lookup.get(j,0) for j in pi]
    ra = np.array([(r==k).sum() for k in ri])
    pa = np.array([(p==k).sum() for k in pi])
    union = ra[:,None]+pa[None,:]-intersections
    iou = np.divide(intersections,union,out=np.zeros_like(intersections),where=union>0)
    valid = iou > threshold
    a,b = linear_sum_assignment(-(valid*(1+iou/(max(iou.shape,default=1)+1))))
    keep = valid[a,b]
    a,b = a[keep],b[keep]
    tp, fp, fn = len(a),len(pi)-len(a),len(ri)-len(a)
    den = tp+.5*(fp+fn)
    ai,bi = linear_sum_assignment(-iou)
    positive = iou[ai,bi]>0
    ai,bi=ai[positive],bi[positive]
    intersection=intersections[ai,bi].sum()
    aji_den=ra.sum()+pa.sum()-intersection
    dice_den=(r>0).sum()+(p>0).sum()
    return dict(tp=tp,fp=fp,fn=fn,pq=float(iou[a,b].sum()/den) if den else np.nan,
                aji_plus=float(intersection/aji_den) if aji_den else np.nan,
                detection_f1=2*tp/(2*tp+fp+fn) if den else np.nan,
                dice=2*np.count_nonzero((r>0)&(p>0))/dice_den if dice_den else np.nan,
                splits=int(((intersections>0).sum(1)>1).sum()),
                merges=int(((intersections>0).sum(0)>1).sum()),
                count_bias=len(pi)-len(ri))


def morphology(labels, image, mpp=None):
    """Region morphology; anisotropic contour perimeter only with calibrated pitch."""
    from skimage.measure import moments_hu, moments_normalized, moments_central, find_contours

    rows=[]
    for prop in regionprops(np.asarray(labels, int), intensity_image=np.asarray(image)):
        y,x=prop.centroid
        hu=moments_hu(moments_normalized(moments_central(prop.image.astype(float))))
        physical_perimeter=np.nan
        if mpp is not None:
            pitch=np.asarray(mpp,float)
            if pitch.shape!=(2,) or not np.isfinite(pitch).all() or (pitch<=0).any():
                raise ValueError("Expected positive calibrated x/y pitch.")
            contours=find_contours(np.pad(prop.image.astype(float),1),.5)
            physical_perimeter=sum(float(np.linalg.norm(np.diff(c,axis=0)*pitch[::-1],axis=1).sum())
                                   for c in contours)
        row=dict(instance_id=prop.label,x_px=x,y_px=y,area_px=prop.area,
                 perimeter_px=prop.perimeter,perimeter_um=physical_perimeter,
                 eccentricity=prop.eccentricity,
                 solidity=prop.solidity,mean_intensity=prop.intensity_mean,
                 intensity_sd=float(np.std(prop.image_intensity[prop.image])),
                 shape_complexity=(prop.perimeter**2/(4*np.pi*prop.area)),
                 area_um2=np.nan if mpp is None else prop.area*mpp[0]*mpp[1],
                 x_um=np.nan if mpp is None else x*mpp[0],
                 y_um=np.nan if mpp is None else y*mpp[1])
        row.update({f"hu_{i+1}":v for i,v in enumerate(hu)})
        rows.append(row)
    return pd.DataFrame(rows)


def cellpose_instances(image, model):
    """Explicitly supplied authorised Cellpose model; backend version is caller-owned."""
    result=model.eval(np.asarray(image))
    labels=np.asarray(result[0],dtype=np.int32)
    if labels.shape != np.asarray(image).shape[:2]:
        raise ValueError("Cellpose mask geometry mismatch.")
    return labels


# ===================== 03. Reference Shape and Match Errors ===================
def reference_shape_matches(reference,prediction,mpp=None,threshold=.5):
    """Per-reference detection and centroid error; no unmatched-error imputation."""
    r,p=np.asarray(reference,int),np.asarray(prediction,int)
    if r.shape!=p.shape or r.ndim!=2:
        raise ValueError("Aligned instance masks required.")
    rp,pp=regionprops(r),regionprops(p)
    iou=np.zeros((len(rp),len(pp)))
    for i,a in enumerate(rp):
        for j,b in enumerate(pp):
            inter=np.count_nonzero((r==a.label)&(p==b.label))
            iou[i,j]=inter/(a.area+b.area-inter)
    valid=iou>threshold
    i,j=linear_sum_assignment(-(valid*(1+iou/(max(iou.shape,default=1)+1))))
    mapping={int(a):int(b) for a,b in zip(i,j) if valid[a,b]}
    rows=[]
    for k,a in enumerate(rp):
        b=pp[mapping[k]] if k in mapping else None
        delta=np.asarray(a.centroid)-np.asarray(b.centroid) if b is not None else None
        rows.append(dict(reference_id=a.label,reference_area_px=a.area,
                         reference_eccentricity=a.eccentricity,
                         reference_solidity=a.solidity,detected=b is not None,
                         matched_prediction_id=b.label if b is not None else np.nan,
                         centroid_error_px=float(np.linalg.norm(delta)) if delta is not None else np.nan,
                         centroid_error_um=float(np.linalg.norm(delta*np.asarray(mpp)[::-1]))
                         if delta is not None and mpp is not None else np.nan))
    return pd.DataFrame(rows)


def load_annotated_instances(path):
    """Read explicitly prepared, permitted real arrays; never invent identities."""
    with np.load(path,allow_pickle=False) as f:
        required={"images","labels","donor_id","specimen_id","split","mpp"}
        if not required.issubset(f.files):
            raise ValueError("Expected images, labels, donor_id, specimen_id, split and mpp.")
        data={k:f[k] for k in required}
    images,labels=data["images"],data["labels"]
    if images.ndim!=3 or not images.size or images.shape!=labels.shape or not np.isfinite(images).all():
        raise ValueError("Expected aligned grayscale [N,H,W] images and integer masks.")
    if images.min()<0 or images.max()>1 or labels.dtype.kind not in "iu" or (labels<0).any():
        raise ValueError("Images must be [0,1]; masks non-negative integers.")
    n=len(images)
    for k in ("donor_id","specimen_id","split"):
        if data[k].shape!=(n,) or data[k].dtype.kind not in "US" or np.any(data[k]==""):
            raise ValueError("Missing or invalid aligned "+k)
    pitch = data["mpp"]
    if pitch.shape != (n, 2) or pitch.dtype.kind not in "fiu":
        raise ValueError("MPP must contain numeric x/y values per image.")
    calibrated = np.isfinite(pitch).all(axis=1) & (pitch > 0).all(axis=1)
    unknown = np.isnan(pitch).all(axis=1)
    if not np.all(calibrated | unknown):
        raise ValueError("MPP must be positive for both axes or unknown on both axes.")
    groups=pd.DataFrame({k:data[k] for k in ("donor_id","specimen_id","split")})
    if not set(groups.split)<={"train","val","test"} or (
            groups.groupby("donor_id").split.nunique()>1).any() or (
            groups.groupby("specimen_id")[["donor_id","split"]].nunique()>1).to_numpy().any():
        raise ValueError("Donor/specimen linkage or split isolation is invalid.")
    return data

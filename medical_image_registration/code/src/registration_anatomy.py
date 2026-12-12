# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Physical mask geometry and independent synthetic anatomical atlases."""

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes, mesh_surface_area

from registration_geometry import apply_affine


# ================ 01. Physical Volume and Surface Extraction =================
def physical_volume_mm3(mask, affine):
    a = np.asarray(affine, float)
    apply_affine(a, np.zeros((1,3)))
    return float(np.count_nonzero(mask) * abs(np.linalg.det(a[:3,:3])))


def mask_to_mesh(mask, affine):
    """Vertices in LPS mm, faces are zero-based triangles; pad boundary explicitly."""
    mask = np.asarray(mask, bool)
    if mask.ndim != 3 or not mask.any():
        raise ValueError("Expected a non-empty 3D mask.")
    boundary = any(np.take(mask,[0,-1],axis=i).any() for i in range(3))
    vertices, faces, _, _ = marching_cubes(np.pad(mask.astype(np.float32),1),
                                           level=0.5, allow_degenerate=False)
    world = apply_affine(affine, (vertices-1)[:,::-1])
    faces = faces.astype(np.int64)
    # Reorient closed surfaces towards positive signed enclosed volume.
    tri = world[faces]
    signed = np.einsum("ij,ij->i", tri[:,0], np.cross(tri[:,1],tri[:,2])).sum()/6
    if signed < 0:
        faces = faces[:, [0,2,1]]
    return world, faces, bool(boundary)


# =================== 02. Mesh Topology and Surface Quality ===================
def mesh_qc(vertices, faces):
    v, f = np.asarray(vertices,float), np.asarray(faces,np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("Expected V by 3 vertices and F by 3 faces.")
    if not len(v) or not len(f) or not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):
        raise ValueError("Invalid mesh indices or vertices.")
    directed = np.concatenate([f[:,[0,1]], f[:,[1,2]], f[:,[2,0]]])
    edges, inverse, counts = np.unique(np.sort(directed,axis=1),axis=0,
                                       return_inverse=True,return_counts=True)
    orientation = np.bincount(inverse.ravel(),weights=np.where(directed[:,0]<directed[:,1],1,-1),
                              minlength=len(edges))
    adj = sparse.coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),
                            shape=(len(v),len(v))).tocsr()
    n_components, _ = connected_components(adj+adj.T,directed=False)
    tri = v[f]
    areas = 0.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    signed = float(np.einsum("ij,ij->i",tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()/6)
    boundary, nonmanifold = int((counts==1).sum()),int((counts>2).sum())
    inconsistent = int(((counts==2)&(orientation!=0)).sum())
    return {"vertices":len(v),"faces":len(f),"edges":len(edges),
            "components":int(n_components),"euler_characteristic":len(v)-len(edges)+len(f),
            "boundary_edges":boundary,"nonmanifold_edges":nonmanifold,
            "inconsistent_winding_edges":inconsistent,
            "degenerate_faces":int((areas<=1e-12).sum()),
            "closed_edge_manifold":bool(boundary==0 and nonmanifold==0 and inconsistent==0),
            "surface_area_mm2":float(mesh_surface_area(v,f)),
            "signed_mesh_volume_mm3":signed}


# ============ 03. Synthetic Correspondence and Conditional Atlas =============
def corresponding_ellipsoids(n=24, seed=17):
    """Generate independent synthetic shapes with known point correspondence."""
    rng = np.random.default_rng(seed)
    theta = np.linspace(0.12,np.pi-0.12,16)
    phi = np.linspace(0,2*np.pi,32,endpoint=False)
    t,p = np.meshgrid(theta,phi,indexing="ij")
    unit = np.stack([np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)],axis=-1).reshape(-1,3)
    covariate = rng.uniform(-1,1,n)
    axes = np.array([24.,18.,14.]) + covariate[:,None]*[3.,1.,-2.]
    axes += rng.normal(0,0.6,axes.shape)
    centres = rng.normal(0,3,(n,1,3))
    points = unit[None,:,:]*axes[:,None,:]+centres
    # Translation is known in this teaching experiment; remove it explicitly.
    return points-centres,covariate,axes,centres[:,0]


def fit_shape_atlas(points_train, covariate_train, n_components=3):
    """Conditional mean and residual PCA; fit only on the supplied training shapes."""
    points = np.asarray(points_train,float)
    flat = points.reshape(len(points),-1)
    design = np.column_stack([np.ones(len(points)),covariate_train])
    coefficients = np.linalg.lstsq(design,flat,rcond=None)[0]
    residual = flat-design@coefficients
    _, singular, vt = np.linalg.svd(residual,full_matrices=False)
    k = min(n_components,len(singular))
    return coefficients, vt[:k], singular[:k]**2/max(len(points)-1,1)


def predict_atlas_mean(coefficients,covariate,point_shape):
    design = np.column_stack([np.ones(len(covariate)),covariate])
    return (design@coefficients).reshape((len(covariate),*point_shape))


def atlas_shape_errors(method, shape_ids, estimates, references):
    """Measure one atlas model's errors on corresponding held-out shapes."""
    if estimates.shape != references.shape or len(shape_ids) != len(references):
        raise ValueError("Atlas estimates and references must share the same point correspondence.")
    errors = np.linalg.norm(estimates - references, axis=-1)
    return [
        {"shape_id": int(shape_id), "method": method,
         "mean_point_error_mm": float(error.mean()), "median_point_error_mm": float(np.median(error))}
        for shape_id, error in zip(shape_ids, errors, strict=True)
    ]


def parcel_endpoint_edges(parcel_labels, endpoint_pairs_xyz, affine):
    """Connectivity interface: count supplied streamline endpoints by parcel ID.
    This does not reconstruct tracts or infer connectivity from anatomy alone.
    """
    labels = np.asarray(parcel_labels)
    points = np.asarray(endpoint_pairs_xyz,float)
    if labels.ndim!=3 or not np.issubdtype(labels.dtype,np.integer) or points.ndim!=3 or points.shape[1:]!=(2,3):
        raise ValueError("Expected discrete 3D parcels and paired physical endpoints.")
    xyz = np.rint(apply_affine(np.linalg.inv(affine),points)).astype(int)
    zyx = xyz[...,::-1]
    valid = np.all((zyx>=0)&(zyx<np.asarray(labels.shape)),axis=(1,2))
    pair = zyx[valid]
    ids = labels[pair[...,0],pair[...,1],pair[...,2]]
    ids = ids[(ids>0).all(axis=1)]
    unique,counts = np.unique(np.sort(ids,axis=1),axis=0,return_counts=True)
    return [{"parcel_a":int(a),"parcel_b":int(b),"endpoint_count":int(c)}
            for (a,b),c in zip(unique,counts)], int(len(points)-len(ids))


def fit_or_restore_atlas(points_train,covariate_train,checkpoint,*,n_components=3,resume=False):
    """Completed analytical fit reuse; no artificial epoch or optimiser state."""
    from pathlib import Path
    from hashlib import sha256
    from core.checkpoint import experiment_signature
    path=Path(checkpoint)
    def ident(a):
        a=np.ascontiguousarray(a)
        return [list(a.shape),str(a.dtype),sha256(a.tobytes()).hexdigest()]
    fingerprint=experiment_signature({"points":ident(points_train),"covariate":ident(covariate_train),"n_components":n_components})
    if resume and path.exists():
        with np.load(path,allow_pickle=False) as saved:
            if str(saved["signature"])!=fingerprint:raise ValueError("Atlas configuration changed.")
            return tuple(saved[k] for k in ("coefficients","basis","eigenvalues"))
    result=fit_shape_atlas(points_train,covariate_train,n_components)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp")
    with temp.open("wb") as out:
        np.savez_compressed(out,signature=fingerprint,coefficients=result[0],basis=result[1],eigenvalues=result[2])
    temp.replace(path)
    return result

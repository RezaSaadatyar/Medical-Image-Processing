# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Pullback warping, similarity, physical surface distances and topology."""

import numpy as np
from scipy import ndimage as ndi

# ================ 01. Coordinate Convention and Interpolation ================
def identity_field(shape):
    return np.zeros((3, *shape), dtype=np.float32)

def sampling_grid(field):
    """Array order z,y,x; field components dz,dy,dx in prepared voxels."""
    u = np.asarray(field)
    if u.ndim != 4 or u.shape[0] != 3 or not np.isfinite(u).all():
        raise ValueError("Expected finite [3,D,H,W] displacement.")
    return np.indices(u.shape[1:], dtype=np.float32) + u

def warp(moving, field, order=1):
    if moving.shape != field.shape[1:]:
        raise ValueError("Moving image and displacement grid differ.")
    if order not in (0,1):
        raise ValueError("Use nearest-neighbour or linear interpolation.")
    return ndi.map_coordinates(moving, sampling_grid(field), order=order,
                               mode="grid-constant", cval=0., prefilter=False)

def sitk_field(transform, reference):
    """Convert a physical xyz transform into array-ordered voxel offsets."""
    import SimpleITK as sitk
    image = sitk.TransformToDisplacementField(
        transform, sitk.sitkVectorFloat64, reference.GetSize(),
        reference.GetOrigin(), reference.GetSpacing(), reference.GetDirection())
    world = sitk.GetArrayFromImage(image)
    direction = np.asarray(reference.GetDirection()).reshape(3,3)
    # Row vectors: world @ direction is displacement along grid axes.
    local = (world @ direction)/np.asarray(reference.GetSpacing())
    return np.moveaxis(local[..., ::-1], -1, 0).astype(np.float32)

# =============== 02. Image Similarity and Deformation Geometry ===============
def ncc(a, b):
    a, b = np.asarray(a,float).ravel(), np.asarray(b,float).ravel()
    a, b = a-a.mean(), b-b.mean()
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a @ b / denom) if denom else np.nan

def mutual_information(a, b, bins=32):
    counts, _, _ = np.histogram2d(np.ravel(a), np.ravel(b),
                                  bins=bins, range=((0,1),(0,1)))
    p = counts / counts.sum()
    q = p.sum(0)[None,:]*p.sum(1)[:,None]
    valid = p>0
    return float(np.sum(p[valid]*np.log(p[valid]/q[valid])))

def jacobian_determinant(field):
    """det(I+du/dx); same input/output grid makes determinant unit-invariant."""
    u = np.asarray(field, np.float64)
    if u.ndim != 4 or u.shape[0] != 3 or min(u.shape[1:]) < 2:
        raise ValueError("Expected three displacement components on a 3D grid.")
    matrix = np.empty((*u.shape[1:],3,3), dtype=np.float64)
    for i in range(3):
        for j, grad in enumerate(np.gradient(u[i])):
            matrix[...,i,j] = grad + (i==j)
    return np.linalg.det(matrix)

def dice(a,b):
    a,b = np.asarray(a,bool),np.asarray(b,bool)
    denom = a.sum()+b.sum()
    return float(2*(a&b).sum()/denom) if denom else np.nan

def surface_distances(a,b,spacing_zyx):
    a,b = np.asarray(a,bool),np.asarray(b,bool)
    if not a.any() or not b.any():
        return np.nan, np.nan
    structure = ndi.generate_binary_structure(3,1)
    sa = a & ~ndi.binary_erosion(a, structure=structure)
    sb = b & ~ndi.binary_erosion(b, structure=structure)
    da = ndi.distance_transform_edt(~sa, sampling=spacing_zyx)[sb]
    db = ndi.distance_transform_edt(~sb, sampling=spacing_zyx)[sa]
    # Symmetric mean and max of directed 95th percentiles.
    return float((da.mean()+db.mean())/2), float(max(np.percentile(da,95),
                                                        np.percentile(db,95)))

def evaluate_field(case, field):
    warped = warp(case["moving"],field,1)
    mask = warp(case["moving_mask"],field,0)>0
    fixed_mask = case["fixed_mask"]>0
    spacing = case["spacing_xyz"][::-1]
    asd, hd95 = surface_distances(fixed_mask,mask,spacing)
    jac = jacobian_determinant(field)
    grid = sampling_grid(field)
    inside = np.logical_and.reduce([(grid[i]>=0)&(grid[i]<=field.shape[i+1]-1)
                                    for i in range(3)])
    lengths = np.sqrt(np.sum((field*spacing[:,None,None,None])**2, axis=0))
    return {"dice":dice(fixed_mask,mask), "asd_mm":asd,"hd95_mm":hd95,
            "ncc":ncc(case["fixed"],warped),
            "mi_nats":mutual_information(case["fixed"],warped),
            "nonpositive_jacobian_fraction":float((jac<=0).mean()),
            "mean_displacement_mm":float(lengths.mean()),
            "out_of_bounds_fraction":float((~inside).mean()),
            "empty_warped_mask":bool(not mask.any())}

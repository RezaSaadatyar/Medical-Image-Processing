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
    if order not in (0, 1, 3):
        raise ValueError("Use nearest-neighbour, linear or cubic interpolation.")
    image = np.asarray(moving) if order == 0 else np.asarray(moving, dtype=np.float32)
    return ndi.map_coordinates(image, sampling_grid(field), order=order,
                               mode="grid-constant", cval=0., prefilter=(order > 1))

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
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Similarity requires paired finite arrays.")
    counts, _, _ = np.histogram2d(a, b, bins=bins)
    if not counts.sum():
        return np.nan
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
    union = np.logical_or(fixed_mask, mask).sum()
    voxel_mm3 = float(np.prod(spacing))
    original_volume = float(np.count_nonzero(case["moving_mask"]) * voxel_mm3)
    warped_volume = float(mask.sum() * voxel_mm3)
    return {"dice":dice(fixed_mask,mask), "iou":float((fixed_mask & mask).sum()/union) if union else np.nan,
            "asd_mm":asd,"hd95_mm":hd95, "hausdorff_mm":hausdorff_mm(fixed_mask,mask,spacing),
            "fixed_volume_mm3":float(fixed_mask.sum()*voxel_mm3),
            "moving_volume_mm3":original_volume, "warped_volume_mm3":warped_volume,
            "relative_volume_change":(warped_volume-original_volume)/original_volume if original_volume else np.nan,
            "mean_jacobian":float(jac.mean()), "negative_jacobian_fraction":float((jac<0).mean()),
            "physical_smoothness":physical_smoothness(field,spacing),
            "ncc":ncc(case["fixed"],warped),
            "mi_nats":mutual_information(case["fixed"],warped),
            "nonpositive_jacobian_fraction":float((jac<=0).mean()),
            "mean_displacement_mm":float(lengths.mean()),
            "out_of_bounds_fraction":float((~inside).mean()),
            "empty_warped_mask":bool(not mask.any())}


# ============== 03. Physical Coordinates and Affine Resampling ===============
def voxel_to_world_affine(spacing_xyz, origin_xyz, direction):
    """Map xyz voxel-centre indices to LPS physical coordinates in mm."""
    spacing = np.asarray(spacing_xyz, dtype=float)
    origin = np.asarray(origin_xyz, dtype=float)
    direction = np.asarray(direction, dtype=float).reshape(3, 3)
    if spacing.shape != (3,) or origin.shape != (3,):
        raise ValueError("Expected three spacing and origin values.")
    if not np.isfinite(np.r_[spacing, origin, direction.ravel()]).all():
        raise ValueError("Non-finite spatial metadata.")
    if (spacing <= 0).any() or not np.allclose(direction.T @ direction, np.eye(3), atol=1e-4):
        raise ValueError("Expected positive spacing and orthonormal direction.")
    a = np.eye(4)
    a[:3, :3] = direction @ np.diag(spacing)
    a[:3, 3] = origin
    return a


def apply_affine(matrix, points_xyz):
    """Apply a homogeneous 4 by 4 affine to points [..., 3] in xyz order."""
    a = np.asarray(matrix, dtype=float)
    p = np.asarray(points_xyz, dtype=float)
    if (a.shape != (4, 4) or p.shape[-1:] != (3,) or
            not np.isfinite(a).all() or not np.isfinite(p).all() or
            not np.allclose(a[3], [0, 0, 0, 1]) or
            abs(np.linalg.det(a[:3, :3])) < 1e-12):
        raise ValueError("Expected a finite invertible affine and xyz points.")
    return p @ a[:3, :3].T + a[:3, 3]


def case_affine(case):
    return voxel_to_world_affine(case["spacing_xyz"], case["origin_xyz"],
                                 case["direction"])


def lps_ras(points):
    """LPS and RAS differ by reversal of the first two physical axes."""
    return np.asarray(points) * np.array([-1, -1, 1])


def rigid_matrix(angles_rad, translation_mm, centre_mm=(0, 0, 0)):
    """Extrinsic x, y, z rotation, applied in that order around a centre."""
    x, y, z = np.asarray(angles_rad, dtype=float)
    cx, cy, cz = np.cos([x, y, z])
    sx, sy, sz = np.sin([x, y, z])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    r = rz @ ry @ rx
    centre = np.asarray(centre_mm, dtype=float)
    a = np.eye(4)
    a[:3, :3] = r
    a[:3, 3] = centre + np.asarray(translation_mm) - r @ centre
    return a


def resample_affine(moving, fixed_shape, fixed_affine, moving_affine,
                    fixed_to_moving, order=1, cval=0.0):
    """Pull resample across possibly unequal grids using physical xyz mapping."""
    if order not in (0, 1, 3):
        raise ValueError("Supported orders are 0, 1 and 3.")
    # Convert xyz matrix to the zyx array order used by scipy.ndimage.
    for a in (fixed_affine, moving_affine, fixed_to_moving):
        apply_affine(a, np.zeros((1, 3)))
    mapping = np.linalg.solve(moving_affine, fixed_to_moving @ fixed_affine)
    reverse = np.eye(3)[::-1]
    return ndi.affine_transform(
        np.asarray(moving) if order == 0 else np.asarray(moving, np.float32),
        reverse @ mapping[:3, :3] @ reverse,
        offset=reverse @ mapping[:3, 3], output_shape=tuple(fixed_shape),
        order=order, mode="grid-constant", cval=cval, prefilter=order > 1)


# ============= 04. Field Composition and Spatial Quality Control =============
def compose_fields(outer, inner):
    """Displacement of outer(inner(x)); components in shared zyx voxels."""
    if outer.shape != inner.shape:
        raise ValueError("Composition requires a shared grid.")
    grid = sampling_grid(inner)
    sampled = np.stack([ndi.map_coordinates(v, grid, order=1,
                         mode="nearest", prefilter=False) for v in outer])
    return inner + sampled


def integrate_velocity(velocity, steps=5):
    """Scaling and squaring of a stationary voxel velocity on a common grid."""
    if not isinstance(steps, int) or steps < 0:
        raise ValueError("Integration steps must be a nonnegative integer.")
    sampling_grid(velocity)
    field = np.asarray(velocity, dtype=np.float32) / (2 ** steps)
    for _ in range(steps):
        field = compose_fields(field, field)
    return field


def inverse_consistency_mm(forward, backward, spacing_xyz):
    """Return residual magnitudes at valid forward-mapped voxel centres."""
    grid = sampling_grid(forward)
    valid = np.logical_and.reduce([
        (grid[i] >= 0) & (grid[i] <= forward.shape[i+1]-1)
        for i in range(3)])
    residual = compose_fields(backward, forward)
    scale = np.asarray(spacing_xyz)[::-1, None, None, None]
    error = np.linalg.norm(residual * scale, axis=0)
    return error[valid], float(valid.mean())


def landmark_tre_mm(points_fixed_xyz, reference_moving_xyz, transform):
    """Evaluate an explicit physical fixed-to-moving affine at paired points."""
    pred = apply_affine(transform, points_fixed_xyz)
    ref = np.asarray(reference_moving_xyz, dtype=float)
    if ref.shape != pred.shape or not np.isfinite(ref).all():
        raise ValueError("Reference landmarks must be finite and paired.")
    return np.linalg.norm(pred-ref, axis=-1)


def field_landmark_tre_mm(field, points_fixed_xyz, reference_moving_xyz, affine):
    """Same-grid displacement field; reject landmarks outside the fixed grid."""
    p = apply_affine(np.linalg.inv(affine), points_fixed_xyz)
    zyx = p[..., ::-1].T
    if p.ndim != 2 or any(np.any((zyx[i]<0) | (zyx[i]>field.shape[i+1]-1))
                         for i in range(3)):
        raise ValueError("Landmarks must lie inside the fixed grid.")
    offsets = np.stack([ndi.map_coordinates(v, zyx, order=1,
                       mode="nearest", prefilter=False) for v in field], axis=-1)
    pred = apply_affine(affine, p + offsets[:, ::-1])
    ref = np.asarray(reference_moving_xyz, dtype=float)
    if ref.shape != pred.shape or not np.isfinite(ref).all():
        raise ValueError("Reference landmarks must be finite and paired.")
    return np.linalg.norm(pred-ref, axis=-1)


def physical_smoothness(field, spacing_zyx):
    s = np.asarray(spacing_zyx, float)
    physical = field*s[:, None, None, None]
    return float(np.mean([np.mean(np.diff(physical, axis=i+1)**2)/s[i]**2
                         for i in range(3)]))


def hausdorff_mm(a, b, spacing_zyx):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if not a.any() or not b.any():
        return np.nan
    sa = a & ~ndi.binary_erosion(a)
    sb = b & ~ndi.binary_erosion(b)
    return float(max(ndi.distance_transform_edt(~sa, sampling=spacing_zyx)[sb].max(),
                     ndi.distance_transform_edt(~sb, sampling=spacing_zyx)[sa].max()))


def geometry_metadata(case, case_id, method, source, split):
    """Serializable spatial contract; array field is a pullback, not a push."""
    return {"schema": "MIP05.spatial.v1", "case_id": int(case_id),
            "source": source, "split": split, "method": method,
            "method_version": "V9", "fixed": "expiration", "moving": "inspiration",
            "physical_frame": "LPS", "physical_units": "mm",
            "array_order": "zyx", "field_components": "dz,dy,dx",
            "field_units": "prepared voxels", "transform_direction": "fixed_to_moving",
            "spacing_xyz": np.asarray(case["spacing_xyz"]).tolist(),
            "origin_xyz": np.asarray(case["origin_xyz"]).tolist(),
            "direction": np.asarray(case["direction"]).tolist(),
            "voxel_xyz_to_lps_mm": case_affine(case).tolist(),
            "shape_zyx": list(case["fixed"].shape),
            "qc_status": "computed_not_independently_validated"}


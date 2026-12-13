# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Physical-coordinate rigid, affine, B-spline and Demons registration."""

from time import perf_counter

import numpy as np
import SimpleITK as sitk

from registration_data import as_sitk
from registration_geometry import (apply_affine, identity_field, landmark_tre_mm,
                                   mutual_information, ncc, sitk_field)

# ================== 01. Multiresolution Global Registration ==================
def registration_method(iterations, metric="correlation", *, learning_rate=1.,
                        shrink=(4, 2, 1), sigma=(2, 1, 0), mi_bins=32,
                        convergence=1e-6, window=10, max_step_mm=None):
    reg = sitk.ImageRegistrationMethod()
    if metric == "correlation":
        reg.SetMetricAsCorrelation()
    elif metric == "ssd":
        reg.SetMetricAsMeanSquares()
    elif metric == "mi":
        reg.SetMetricAsMattesMutualInformation(mi_bins)
    else:
        raise ValueError(metric)
    reg.SetMetricSamplingStrategy(reg.NONE)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetShrinkFactorsPerLevel(list(shrink))
    reg.SetSmoothingSigmasPerLevel(list(sigma))
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    step_options = {}
    if max_step_mm is not None:
        if not np.isfinite(max_step_mm) or max_step_mm <= 0:
            raise ValueError("The physical registration step must be positive and finite.")
        step_options = dict(estimateLearningRate=reg.EachIteration, lineSearchUpperLimit=1.0,
                            maximumStepSizeInPhysicalUnits=float(max_step_mm))
    reg.SetOptimizerAsGradientDescentLineSearch(
        learningRate=learning_rate, numberOfIterations=iterations,
        convergenceMinimumValue=convergence, convergenceWindowSize=window, **step_options)
    reg.SetOptimizerScalesFromPhysicalShift()
    return reg

def rigid_transform(fixed, moving, metric="correlation", *, iterations=100, callback=None,
                    max_step_voxels=None, **kwargs):
    initial = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY)
    rigid = sitk.Euler3DTransform(initial)
    max_step_mm = None if max_step_voxels is None else max_step_voxels * min(fixed.GetSpacing())
    method = registration_method(iterations, metric, max_step_mm=max_step_mm, **kwargs)
    attach_trace(method,callback)
    method.SetInitialTransform(rigid, inPlace=True)
    method.Execute(fixed, moving)
    return rigid

def affine_transform(fixed, moving, rigid, metric="correlation", *, iterations=100, callback=None,
                     max_step_voxels=None, **kwargs):
    affine = sitk.AffineTransform(3)
    affine.SetCenter(rigid.GetCenter())
    affine.SetMatrix(rigid.GetMatrix())
    affine.SetTranslation(rigid.GetTranslation())
    max_step_mm = None if max_step_voxels is None else max_step_voxels * min(fixed.GetSpacing())
    method = registration_method(iterations, metric, max_step_mm=max_step_mm, **kwargs)
    attach_trace(method,callback)
    method.SetInitialTransform(affine, inPlace=True)
    method.Execute(fixed, moving)
    return affine

# =============== 02. Local Deformation after Affine Alignment ================
def bspline_transform(fixed, moving, affine, metric="correlation", *, mesh=(4,4,4), iterations=60, shrink=(2,1), sigma=(1,0), mi_bins=32, convergence=1e-5, max_evaluations=200, callback=None):
    spline = sitk.BSplineTransformInitializer(fixed, list(mesh), order=3)
    reg = sitk.ImageRegistrationMethod()
    if metric == "mi":
        reg.SetMetricAsMattesMutualInformation(mi_bins)
    elif metric == "correlation":
        reg.SetMetricAsCorrelation()
    elif metric == "ssd":
        reg.SetMetricAsMeanSquares()
    else:
        raise ValueError(metric)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetShrinkFactorsPerLevel(list(shrink))
    reg.SetSmoothingSigmasPerLevel(list(sigma))
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetMovingInitialTransform(affine)
    reg.SetInitialTransform(spline, inPlace=True)
    # LBFGSB is used without optimizer scales, which it does not support.
    reg.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=convergence,
                             numberOfIterations=iterations,
                             maximumNumberOfFunctionEvaluations=max_evaluations)
    attach_trace(reg,callback)
    reg.Execute(fixed, moving)
    # Composite applies the last transform first: affine(spline(x)).
    return sitk.CompositeTransform([affine, spline])

def demons_transform(fixed, moving, affine, *, iterations=60, sigma=1.5, callback=None):
    aligned = sitk.Resample(moving, fixed, affine, sitk.sitkLinear,
                            0., sitk.sitkFloat32)
    method = sitk.DemonsRegistrationFilter()
    method.SetNumberOfIterations(iterations)
    method.SetStandardDeviations(sigma)
    if callback is not None:
        method.AddCommand(sitk.sitkIterationEvent,lambda:callback({"level":0,"iteration":int(method.GetElapsedIterations()),"metric_value":float(method.GetMetric())}))
    displacement = method.Execute(fixed, aligned)
    local = sitk.DisplacementFieldTransform(sitk.Cast(displacement, sitk.sitkVectorFloat64))
    return sitk.CompositeTransform([affine, local])

# ======================== 03. Common Field Interface =========================
def attach_trace(method,callback):
    if callback is not None:
        method.AddCommand(sitk.sitkIterationEvent,lambda:callback({
            "level":int(method.GetCurrentLevel()),"iteration":int(method.GetOptimizerIteration()),
            "metric_value":float(method.GetMetricValue())}))

def classical_field(name, case, metric="correlation", return_transform=False, *, settings=None, callback=None):
    cfg=dict(settings or {})
    def stage_options(stage):
        return dict(cfg.get(stage,{}),callback=(lambda row:callback(dict(row,stage=stage))) if callback else None)

    started = perf_counter()
    if name == "identity":
        field = identity_field(case["fixed"].shape)
        elapsed = perf_counter()-started
        return (field, elapsed, sitk.Transform(3, sitk.sitkIdentity)) if return_transform else (field, elapsed)
    fixed, moving = as_sitk(case["fixed"],case), as_sitk(case["moving"],case)
    rigid = rigid_transform(fixed,moving,metric,**stage_options("rigid"))
    if name == "rigid":
        transform = rigid
    else:
        affine = affine_transform(fixed,moving,rigid,metric,**stage_options("affine"))
        if name == "affine":
            transform = affine
        elif name == "bspline":
            transform = bspline_transform(fixed,moving,affine,metric,**stage_options("bspline"))
        elif name == "demons":
            if metric != "correlation":
                raise ValueError("Demons requires comparable intensities.")
            transform = demons_transform(fixed,moving,affine,**stage_options("demons"))
        else:
            raise ValueError(name)
    field = sitk_field(transform,fixed)
    elapsed = perf_counter()-started
    return (field, elapsed, transform) if return_transform else (field, elapsed)


# =================== 04. Recover Physical Affine Matrices ====================
def homogeneous_from_transform(transform):
    """Recover the physical matrix of a linear SimpleITK transform."""
    if not transform.IsLinear():
        raise ValueError("Nonlinear transform cannot be represented by one affine.")
    origin = np.asarray(transform.TransformPoint((0., 0., 0.)))
    a = np.eye(4)
    a[:3, 3] = origin
    for j in range(3):
        a[:3, j] = np.asarray(transform.TransformPoint(tuple(np.eye(3)[j]))) - origin
    return a


def known_transform_evidence(name, fixed, matrices, points):
    """Measure landmark TRE for one method on the same known physical transforms."""
    if name not in {"identity", "rigid", "affine"}:
        raise ValueError(f"Unsupported known-transform method: {name}")
    points = np.asarray(points)
    rows = []
    for kind, matrix in matrices:
        ground_truth = sitk.AffineTransform(3)
        ground_truth.SetMatrix(tuple(matrix[:3, :3].ravel()))
        ground_truth.SetTranslation(tuple(matrix[:3, 3]))
        moving = sitk.Resample(fixed, fixed, ground_truth.GetInverse(), sitk.sitkLinear, 0.)
        estimated = np.eye(4)
        if name != "identity":
            transform = rigid_transform(fixed, moving)
            if name == "affine":
                transform = affine_transform(fixed, moving, transform)
            estimated = homogeneous_from_transform(transform)
        reference = apply_affine(matrix, points)
        for i, error in enumerate(landmark_tre_mm(points, reference, estimated)):
            rows.append({"experiment": kind, "method": name, "landmark": i, "tre_mm": error})
    return rows


def similarity_proxy_evidence(metric, fixed, moving, reference_image, points, truth):
    """Score one similarity objective on the independent contrast proxy."""
    transform = rigid_transform(fixed, moving, metric)
    aligned = sitk.GetArrayFromImage(sitk.Resample(moving, fixed, transform, sitk.sitkLinear, 0.))
    target = np.asarray([truth.TransformPoint(point) for point in points])
    errors = landmark_tre_mm(np.asarray(points), target, homogeneous_from_transform(transform))
    return {"metric": metric, "mean_tre_mm": errors.mean(), "ncc": ncc(reference_image, aligned),
            "mi_nats": mutual_information(reference_image, aligned)}


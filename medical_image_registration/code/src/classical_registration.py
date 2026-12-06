# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Physical-coordinate rigid, affine, B-spline and Demons registration."""

from time import perf_counter

import numpy as np
import SimpleITK as sitk

from registration_data import as_sitk
from registration_geometry import identity_field, sitk_field

# ================== 01. Multiresolution Global Registration ==================
def registration_method(iterations, metric="correlation"):
    reg = sitk.ImageRegistrationMethod()
    if metric == "correlation":
        reg.SetMetricAsCorrelation()
    elif metric == "ssd":
        reg.SetMetricAsMeanSquares()
    elif metric == "mi":
        reg.SetMetricAsMattesMutualInformation(32)
    else:
        raise ValueError(metric)
    reg.SetMetricSamplingStrategy(reg.NONE)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetShrinkFactorsPerLevel([4,2,1])
    reg.SetSmoothingSigmasPerLevel([2,1,0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetOptimizerAsGradientDescentLineSearch(
        learningRate=1.0, numberOfIterations=iterations,
        convergenceMinimumValue=1e-6, convergenceWindowSize=10)
    reg.SetOptimizerScalesFromPhysicalShift()
    return reg

def rigid_transform(fixed, moving, metric="correlation"):
    initial = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY)
    rigid = sitk.Euler3DTransform(initial)
    method = registration_method(100, metric)
    method.SetInitialTransform(rigid, inPlace=True)
    method.Execute(fixed, moving)
    return rigid

def affine_transform(fixed, moving, rigid, metric="correlation"):
    affine = sitk.AffineTransform(3)
    affine.SetCenter(rigid.GetCenter())
    affine.SetMatrix(rigid.GetMatrix())
    affine.SetTranslation(rigid.GetTranslation())
    method = registration_method(100, metric)
    method.SetInitialTransform(affine, inPlace=True)
    method.Execute(fixed, moving)
    return affine

# =============== 02. Local Deformation after Affine Alignment ================
def bspline_transform(fixed, moving, affine, metric="correlation"):
    spline = sitk.BSplineTransformInitializer(fixed, [4,4,4], order=3)
    reg = sitk.ImageRegistrationMethod()
    if metric == "mi":
        reg.SetMetricAsMattesMutualInformation(32)
    elif metric == "correlation":
        reg.SetMetricAsCorrelation()
    elif metric == "ssd":
        reg.SetMetricAsMeanSquares()
    else:
        raise ValueError(metric)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetShrinkFactorsPerLevel([2,1])
    reg.SetSmoothingSigmasPerLevel([1,0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetMovingInitialTransform(affine)
    reg.SetInitialTransform(spline, inPlace=True)
    # LBFGSB is used without optimizer scales, which it does not support.
    reg.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5,
                             numberOfIterations=60,
                             maximumNumberOfFunctionEvaluations=200)
    reg.Execute(fixed, moving)
    # Composite applies the last transform first: affine(spline(x)).
    return sitk.CompositeTransform([affine, spline])

def demons_transform(fixed, moving, affine):
    aligned = sitk.Resample(moving, fixed, affine, sitk.sitkLinear,
                            0., sitk.sitkFloat32)
    method = sitk.DemonsRegistrationFilter()
    method.SetNumberOfIterations(60)
    method.SetStandardDeviations(1.5)
    displacement = method.Execute(fixed, aligned)
    local = sitk.DisplacementFieldTransform(sitk.Cast(displacement, sitk.sitkVectorFloat64))
    return sitk.CompositeTransform([affine, local])

# ======================== 03. Common Field Interface =========================
def classical_field(name, case, metric="correlation", return_transform=False):
    started = perf_counter()
    if name == "identity":
        field = identity_field(case["fixed"].shape)
        elapsed = perf_counter()-started
        return (field, elapsed, sitk.Transform(3, sitk.sitkIdentity)) if return_transform else (field, elapsed)
    fixed, moving = as_sitk(case["fixed"],case), as_sitk(case["moving"],case)
    rigid = rigid_transform(fixed,moving,metric)
    if name == "rigid":
        transform = rigid
    else:
        affine = affine_transform(fixed,moving,rigid,metric)
        if name == "affine":
            transform = affine
        elif name == "bspline":
            transform = bspline_transform(fixed,moving,affine,metric)
        elif name == "demons":
            if metric != "correlation":
                raise ValueError("Demons requires comparable intensities.")
            transform = demons_transform(fixed,moving,affine)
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

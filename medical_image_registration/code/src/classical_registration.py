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

def affine_transform(fixed, moving, rigid):
    affine = sitk.AffineTransform(3)
    affine.SetCenter(rigid.GetCenter())
    affine.SetMatrix(rigid.GetMatrix())
    affine.SetTranslation(rigid.GetTranslation())
    method = registration_method(100)
    method.SetInitialTransform(affine, inPlace=True)
    method.Execute(fixed, moving)
    return affine

# =============== 02. Local Deformation after Affine Alignment ================
def bspline_transform(fixed, moving, affine):
    spline = sitk.BSplineTransformInitializer(fixed, [4,4,4], order=3)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsCorrelation()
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
def classical_field(name, case):
    started = perf_counter()
    if name == "identity":
        return identity_field(case["fixed"].shape), perf_counter()-started
    fixed, moving = as_sitk(case["fixed"],case), as_sitk(case["moving"],case)
    rigid = rigid_transform(fixed,moving)
    if name == "rigid":
        transform = rigid
    else:
        affine = affine_transform(fixed,moving,rigid)
        if name == "affine":
            transform = affine
        elif name == "bspline":
            transform = bspline_transform(fixed,moving,affine)
        elif name == "demons":
            transform = demons_transform(fixed,moving,affine)
        else:
            raise ValueError(name)
    field = sitk_field(transform,fixed)
    return field, perf_counter()-started

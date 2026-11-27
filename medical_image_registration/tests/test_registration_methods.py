# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Offline checks on controlled geometry and model shapes; no data downloads."""

from pathlib import Path
import sys
import unittest

import numpy as np
import SimpleITK as sitk
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"/"src"))
from registration_data import partition_cases, reference_grid
from registration_geometry import (identity_field, warp, sitk_field,
                                   jacobian_determinant, dice, surface_distances)
from learning_registration import torch_warp, build_model, smoothness


# ==================== 01. Synthetic Geometry and Sampling ====================
class RegistrationTests(unittest.TestCase):
    def test_identity_and_integer_translation(self):
        x = np.arange(64,dtype=np.float32).reshape(4,4,4)
        u = identity_field(x.shape)
        np.testing.assert_array_equal(warp(x,u),x)
        u[2] = 1
        np.testing.assert_array_equal(warp(x,u)[...,:-1],x[...,1:])
        self.assertTrue((warp(x,u)[...,-1]==0).all())

    def test_physical_field_with_rotated_direction(self):
        image = sitk.Image([6,7,8],sitk.sitkFloat32)
        image.SetSpacing((1.,2.,3.))
        image.SetDirection((0.,-1.,0.,1.,0.,0.,0.,0.,1.))
        tx = sitk.TranslationTransform(3,(-4.,1.,6.))
        u = sitk_field(tx,image)
        np.testing.assert_allclose(u[:,3,3,3],[2,2,1],atol=1e-5)

    def test_jacobian_for_known_scaling(self):
        u = identity_field((5,6,7))
        u[2] = .25*np.indices(u.shape[1:])[2]
        np.testing.assert_allclose(jacobian_determinant(u),1.25)

    def test_surface_distance_in_physical_units(self):
        a = np.zeros((5,5,5),bool)
        b = a.copy()
        a[2,2,2] = True
        b[3,2,2] = True
        self.assertEqual(dice(a,b),0.)
        self.assertEqual(surface_distances(a,b,(3.,2.,1.)),(3.,3.))
        self.assertTrue(np.isnan(surface_distances(a,np.zeros_like(a),(1,1,1))[0]))

    def test_reference_extent_and_partition(self):
        image = sitk.Image([20,30,40],sitk.sitkFloat32)
        image.SetSpacing((1.,2.,3.))
        ref = reference_grid(image)
        np.testing.assert_allclose((np.array(ref.GetSize())-1)*ref.GetSpacing(),
                                   (np.array(image.GetSize())-1)*image.GetSpacing())
        splits = partition_cases(range(1,21))
        self.assertEqual(splits,partition_cases(range(1,21)))
        self.assertEqual(list(splits.values()).count("train"),14)

    def test_differentiable_sampling(self):
        x = np.random.default_rng(17).random((8,8,8),dtype=np.float32)
        u = identity_field(x.shape)
        u[2] = .5
        tensor = torch.from_numpy(u)[None].requires_grad_()
        result = torch_warp(torch.from_numpy(x)[None,None],tensor)
        np.testing.assert_allclose(result.detach().numpy()[0,0],warp(x,u),atol=2e-6)
        result.sum().backward()
        self.assertTrue(torch.isfinite(tensor.grad).all())
        self.assertEqual(float(smoothness(tensor.detach(),[1.,2.,3.])),0.)

    def test_initial_model_shapes(self):
        x = torch.zeros(1,1,16,16,16)
        with torch.inference_mode():
            for name in ("cnn_dense","attention_dense"):
                field = build_model(name).eval()(x,x)
                self.assertEqual(tuple(field.shape),(1,3,16,16,16))
                self.assertEqual(float(field.abs().max()),0.)


if __name__ == "__main__":
    unittest.main()

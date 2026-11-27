# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Controlled geometry and model tests; no source download or training."""

from pathlib import Path
import sys
import unittest

import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"/"src"))
from volume_data import spacing_mm, prepared_affine, native_prediction, partition
from volume_metrics import metrics
from volume_models import slice_input, patch_start, build_model
from volume_config import MODELS, PATCH


# =================== 01. Geometry and Numerical Evaluation ===================
class VolumeMethodsTests(unittest.TestCase):
    def test_physical_spacing_and_extent(self):
        affine=np.diag([1.,2.,3.,1.])
        source=nib.Nifti1Image(np.zeros((5,7,9),np.float32),affine)
        target=prepared_affine(source,(9,13,17))
        np.testing.assert_allclose(spacing_mm(target),[.5,1.,1.5])
        np.testing.assert_allclose(target@np.array([8,12,16,1]),
                                   affine@np.array([4,6,8,1]))
        shear=affine.copy()
        shear[0,1]=.5
        with self.assertRaises(ValueError):
            spacing_mm(shear)

    def test_native_identity_reprojection(self):
        mask=np.zeros((5,7,9),np.uint8)
        mask[1:3,2:5,3:7]=1
        affine=np.diag([1.,2.,3.,1.])
        ref=nib.Nifti1Image(mask,affine)
        restored=native_prediction(mask.transpose(2,1,0),affine,ref)
        np.testing.assert_array_equal(restored,mask)

    def test_known_surface_and_volume(self):
        a=np.zeros((5,5,5),bool)
        b=a.copy()
        a[1,2,2]=True
        b[2,2,2]=True
        result=metrics(a,b,[2.,3.,4.])
        self.assertEqual(result["dice"],0.)
        self.assertEqual(result["asd_mm"],2.)
        self.assertEqual(result["hd95_mm"],2.)
        self.assertAlmostEqual(result["reference_ml"],.024)
        self.assertTrue(np.isnan(metrics(a,np.zeros_like(a),[2,3,4])["hd95_mm"]))

    def test_identical_mask(self):
        mask=np.zeros((6,7,8),bool)
        mask[1:4,2:5,3:6]=True
        result=metrics(mask,mask,[1,1,1])
        self.assertEqual(result["dice"],1.)
        self.assertEqual(result["hd95_mm"],0.)
        self.assertEqual(result["absolute_volume_error_ml"],0.)

    def test_partition_and_boundary_samples(self):
        groups={str(i):[i] for i in range(41)}
        a=partition(groups)
        self.assertEqual(a,partition(groups))
        self.assertEqual(list(a.values()).count("train"),28)
        volume=np.broadcast_to(np.arange(4)[:,None,None],(4,5,5))
        np.testing.assert_array_equal(slice_input(volume,0,"unet_25d")[:,0,0],[0,0,1])
        np.testing.assert_array_equal(slice_input(volume,3,"unet_25d")[:,0,0],[2,3,3])
        self.assertEqual(patch_start((96,128,128),PATCH,(95,127,127)),(32,64,64))

    def test_gaussian_sliding_window_identity(self):
        x=torch.rand(1,1,24,28,32)
        y=sliding_window_inference(x,(16,16,16),2,lambda a:a,overlap=.5,mode="gaussian")
        torch.testing.assert_close(x,y,atol=1e-5,rtol=1e-5)

    def test_model_shapes(self):
        torch.set_num_threads(2)
        with torch.inference_mode():
            for name in MODELS:
                model=build_model(name).eval()
                x=(torch.zeros(1,1,*PATCH) if name in MODELS[2:] else
                   torch.zeros(1,1 if name=="unet_2d" else 3,64,64))
                y=model(x)
                self.assertEqual(tuple(y.shape),(1,2,*x.shape[2:]))


if __name__=="__main__":
    unittest.main()

# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Offline checks on controlled geometry and model shapes; no data downloads."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"python_modules"))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"/"src"))
from registration_data import mask_origin_offset, partition_cases, reference_grid
from registration_geometry import (identity_field, warp, sitk_field,
                                   jacobian_determinant, dice, surface_distances)
from learning_registration import (torch_warp, build_model, smoothness, integrate_velocity_torch,
                                   inverse_loss, supervised_field_loss, soft_dice_loss)
from registration_geometry import (voxel_to_world_affine, apply_affine, lps_ras, rigid_matrix,
    resample_affine, field_landmark_tre_mm, inverse_consistency_mm, integrate_velocity,
    ncc, mutual_information)
from registration_anatomy import physical_volume_mm3, mask_to_mesh, mesh_qc
from registration_experiment import load_candidate_results, load_spatial
from core.checkpoint import experiment_signature
from hashlib import sha256


# ==================== 01. Synthetic Geometry and Sampling ====================
class RegistrationTests(unittest.TestCase):
    def test_inspiration_mask_origin_respects_native_index_correspondence(self):
        scan = sitk.Image([6, 7, 8], sitk.sitkFloat32)
        scan.SetSpacing((1.75, 1.25, 1.75))
        scan.SetOrigin((-186., -111., 1644.))
        mask = sitk.Image(scan)
        mask.SetOrigin((-186.07, -111.606, 1644.5))
        np.testing.assert_allclose(mask_origin_offset(scan, mask),
                                   [-.07/1.75, -.606/1.25, .5/1.75])
        mask.SetOrigin((-186.07, -111.7, 1644.5))
        with self.assertRaisesRegex(ValueError, "half a voxel"):
            mask_origin_offset(scan, mask)

    def test_completed_case_table_rejects_changed_prepared_input(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "prepared").mkdir()
            source = root / "prepared" / "fixture.npz"
            data = b"prepared fixture"
            source.write_bytes(data)
            row = {"file": source.name, "case_id": 9, "split": "val"}
            signature = experiment_signature({
                "model": "identity", "row": row, "condition": "clean", "config": {},
                "file": sha256(data).hexdigest(), "checkpoint": None,
            })
            pd.DataFrame([dict(model="identity", case_id=9, split="val", condition="clean",
                               dice=1.0, field_signature=signature)]).to_csv(
                root / "02_val_identity_cases.csv", index=False,
            )
            table = load_candidate_results(root, root, "02", (row,), ("identity",))["identity"]
            self.assertEqual(table.dice.tolist(), [1.0])
            source.write_bytes(b"replacement paired data")
            with self.assertRaisesRegex(ValueError, "Stale case results"):
                load_candidate_results(root, root, "02", (row,), ("identity",))

    def test_cached_spatial_field_requires_matching_input(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            (cache / "prepared").mkdir()
            (cache / "spatial_v9").mkdir()
            source = cache / "prepared" / "case.npz"
            original = b"original prepared file"
            source.write_bytes(original)
            row = {"file": source.name, "case_id": "case", "split": "test"}
            signature = experiment_signature({
                "model": "identity", "row": row, "condition": "clean", "config": {},
                "file": sha256(original).hexdigest(), "checkpoint": None,
            })
            field = np.zeros((3, 2, 2, 2))
            np.savez(cache / "spatial_v9" / "06_test_case_identity.npz",
                     field_zyx=field, metadata_json=json.dumps({"signature": signature}))
            _, cached = load_spatial(cache, "06", row, "identity")
            np.testing.assert_array_equal(cached["field_zyx"], field)
            source.write_bytes(b"another prepared file")
            with self.assertRaisesRegex(ValueError, "Incompatible cached registration"):
                load_spatial(cache, "06", row, "identity")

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
            for name in ("cnn_dense","attention_dense","cnn_svf"):
                field = build_model(name).eval()(x,x)
                self.assertEqual(tuple(field.shape),(1,3,16,16,16))
                self.assertEqual(float(field.abs().max()),0.)

    def test_affine_round_trip_and_rotation(self):
        a=voxel_to_world_affine([1,2,3],[10,-4,8],[[0,-1,0],[1,0,0],[0,0,1]])
        p=np.array([[2.,1.,3.],[4.,5.,6.]])
        np.testing.assert_allclose(apply_affine(np.linalg.inv(a),apply_affine(a,p)),p,atol=1e-10)
        np.testing.assert_allclose(lps_ras(lps_ras(p)),p)
        r=rigid_matrix([0,0,np.pi/2],[0,0,0])
        np.testing.assert_allclose(apply_affine(r,[[1.,0.,0.]]),[[0.,1.,0.]],atol=1e-10)
        np.testing.assert_allclose(apply_affine(np.linalg.inv(r)@r,p),p,atol=1e-10)

    def test_physical_pullback_and_label_preservation(self):
        x=np.arange(64,dtype=np.float32).reshape(4,4,4)
        a=np.diag([2.,3.,4.,1.])
        np.testing.assert_allclose(resample_affine(x,x.shape,a,a,np.eye(4)),x,atol=1e-6)
        t=np.eye(4); t[0,3]=2
        y=resample_affine(x,x.shape,a,a,t)
        np.testing.assert_allclose(y[...,:-1],x[...,1:])
        labels=(x>20).astype(np.uint8)
        self.assertTrue(set(np.unique(resample_affine(labels,x.shape,a,a,t,0)))<={0,1})
        u=identity_field(x.shape); u[2]=1
        p=apply_affine(a,[[1,1,1]])
        np.testing.assert_allclose(field_landmark_tre_mm(u,p,p+[[2,0,0]],a),0)

    def test_similarity_and_inverse(self):
        x=np.arange(64,dtype=float).reshape(4,4,4)
        self.assertAlmostEqual(ncc(x,x),1.)
        self.assertGreater(mutual_information(x,x),0.)
        v=identity_field(x.shape); v[2]=.25
        u=integrate_velocity(v); w=integrate_velocity(-v)
        residual,coverage=inverse_consistency_mm(u,w,[2,3,4])
        self.assertGreater(coverage,0.)
        np.testing.assert_allclose(residual,0.,atol=1e-6)
        np.testing.assert_allclose(jacobian_determinant(u),1.,atol=1e-6)

    def test_velocity_and_losses(self):
        v=torch.zeros(1,3,8,8,8,requires_grad=True)
        field=integrate_velocity_torch(v)
        image=torch.zeros(1,1,8,8,8); image[:,:,2:6,2:6,2:6]=1
        loss=(supervised_field_loss(field,torch.zeros_like(field),[1.,2.,3.])
              + soft_dice_loss(image,image,field)
              + inverse_loss(field,-field,[1.,2.,3.]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(v.grad).all())

    def test_mesh_and_volume(self):
        mask=np.zeros((12,12,12),bool); mask[3:9,3:9,3:9]=True
        a=np.diag([2.,3.,4.,1.])
        self.assertAlmostEqual(physical_volume_mm3(mask,a),216*24.)
        v,f,clipped=mask_to_mesh(mask,a)
        q=mesh_qc(v,f)
        self.assertFalse(clipped)
        self.assertEqual(q["boundary_edges"],0)
        self.assertEqual(q["nonmanifold_edges"],0)
        self.assertEqual(q["components"],1)
        self.assertGreater(q["surface_area_mm2"],0)
        self.assertGreater(q["signed_mesh_volume_mm3"],0)


if __name__ == "__main__":
    unittest.main()


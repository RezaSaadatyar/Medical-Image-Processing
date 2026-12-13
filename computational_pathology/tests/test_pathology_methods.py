# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Synthetic checks of pathology data, colour, bag models and evaluation."""

from io import BytesIO
import sys
import tarfile
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"/"src"))
from pathology_config import BAG_MODELS
from pathology_data import validate_metadata,construct_bags,audit_bags,read_metadata
from pathology_preprocessing import (synthetic_slide,pyramid,tissue_mask,tile_coordinates,
                                     normalise_stain,optical_density,od_features,stain_shift)
from pathology_models import BagModel,PatchCNN
from pathology_features import bag_arrays
from pathology_metrics import metrics,threshold_on_validation,reconcile,paired_bootstrap
from pathology_training import bag_reference


# ============== 01. Synthetic Source and Representation Checks ===============
def fixture():
    rows=[]
    for centre in (0,1,2):
        for tile in range(40):
            rows.append({"patient":f"{centre:03d}","node":0,"slide":centre,
                         "center":centre,"x_coord":tile*96,"y_coord":0,
                         "tumor":int(tile<8)})
    return pd.DataFrame(rows)

class PathologyTests(unittest.TestCase):
    def test_source_and_disjoint_bags(self):
        data=validate_metadata(fixture())
        bags=construct_bags(data,pairs=2)
        self.assertEqual(len(bags),3*4*8)
        audit_bags(bags)
        self.assertFalse(bags.patch_id.duplicated().any())
        self.assertEqual(bags.groupby("bag_id").tumor.max().sum(),6)
        pd.testing.assert_frame_equal(bags,construct_bags(data,pairs=2))
        broken=fixture()
        broken.loc[0,"center"]=1
        with self.assertRaises(ValueError):
            validate_metadata(broken)

    def test_streamed_archive_metadata_preserves_patient_ids(self):
        contents = fixture().to_csv(index=False).encode()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.tar.gz"
            with tarfile.open(path, "w:gz") as archive:
                member = tarfile.TarInfo("camelyon_fixture/metadata.csv")
                member.size = len(contents)
                archive.addfile(member, BytesIO(contents))
            table = validate_metadata(read_metadata(path))
            self.assertEqual(table.patient.unique().tolist(), ["000", "001", "002"])

    def test_tissue_and_pyramid(self):
        rgb=synthetic_slide()
        levels=pyramid(rgb)
        self.assertEqual(levels[2].shape,(128,192,3))
        mask=tissue_mask(rgb)
        coords=tile_coordinates(mask)
        self.assertTrue(coords)
        self.assertTrue(all(v>=.5 for _,_,v in coords))
        self.assertEqual(int(tissue_mask(np.full((96,96,3),255,np.uint8)).sum()),0)

    def test_colour_representation(self):
        rgb=synthetic_slide()[180:276,280:376]
        ref=np.array([[55.,20.,-10.],[8.,5.,6.]])
        out=normalise_stain(rgb,ref)
        self.assertEqual(out.dtype,np.uint8)
        self.assertEqual(out.shape,rgb.shape)
        self.assertTrue(np.isfinite(optical_density(rgb)).all())
        self.assertEqual(od_features(rgb).shape,(16,))
        self.assertEqual(stain_shift(rgb).shape,rgb.shape)

    def test_bag_identity_and_feature_order(self):
        table=construct_bags(validate_metadata(fixture()),pairs=2)
        features=np.arange(len(table),dtype=np.float32)[:,None].repeat(512,axis=1)
        x,y,ids,patients=bag_arrays(table,features)
        ref=bag_reference(table)
        self.assertEqual(x.shape,(12,8,512))
        self.assertEqual(ids,ref.bag_id.tolist())
        np.testing.assert_array_equal(y,ref.label)
        self.assertEqual(patients,ref.patient.tolist())
        for i,key in enumerate(ids):
            expected=table[table.bag_id.eq(key)].sort_values("instance").index
            np.testing.assert_array_equal(x[i,:,0],expected)

    def test_model_permutation_and_attention(self):
        torch.set_num_threads(2)
        x=torch.randn(3,8,512)
        with torch.inference_mode():
            for name in BAG_MODELS:
                model=BagModel(name).eval()
                scores,weights=model(x,return_weights=True)
                self.assertEqual(scores.shape,(3,))
                torch.testing.assert_close(scores,model(x.flip(1)),atol=2e-6,rtol=2e-6)
                if name=="gated_mil":
                    torch.testing.assert_close(weights.sum(1),torch.ones(3))
            self.assertEqual(PatchCNN().eval()(torch.zeros(2,3,96,96)).shape,(2,))

    def test_metrics_threshold_and_reconciliation(self):
        y=[0,0,1,1]
        p=[.1,.3,.7,.9]
        self.assertEqual(metrics(y,p)["ap"],1.)
        self.assertAlmostEqual(threshold_on_validation(y,p),.7)
        ref=pd.DataFrame({"bag_id":["a","b","c","d"],"patient":["p","p","q","q"],"label":y})
        pred=ref.assign(model="mean_mil",score=p)
        reconcile(pred,ref,["mean_mil"],"bag_id")
        with self.assertRaises(ValueError):
            reconcile(pred.iloc[:2],ref,["mean_mil"],"bag_id")
        boot=paired_bootstrap(pred,"mean_mil","mean_mil",reps=20)
        self.assertEqual(boot["ap_difference"],0.)
        self.assertEqual(boot["lower_95"],0.)


if __name__=="__main__":
    unittest.main()

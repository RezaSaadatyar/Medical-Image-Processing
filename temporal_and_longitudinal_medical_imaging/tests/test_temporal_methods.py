# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Synthetic data, model and temporal leakage checks without downloads."""

from pathlib import Path
import sys
import unittest
from zipfile import ZipFile
from io import BytesIO

import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"/"src"))
from temporal_config import FRAMES, SIZE, MODELS
from temporal_data import source_splits, parse_cfg, prepare_cine, transform_clip
from temporal_models import build_model
from temporal_metrics import metrics, reconcile, paired_mae_difference
from longitudinal_demo import simulate, forecast_table, compare_forecasts


# ================= 01. Data, Models and Forecast Boundaries ==================
class TemporalTests(unittest.TestCase):
    def test_official_split_parser(self):
        buffer=BytesIO()
        with ZipFile(buffer,"w") as z:
            for split,i in (("training",1),("validation",2),("testing",3)):
                z.writestr(f"database_split/subgroup_{split}.txt",f"patient{i:04d}\n")
        with ZipFile(buffer) as z:
            self.assertEqual(source_splits(z),
                {"patient0001":"train","patient0002":"val","patient0003":"test"})

    def test_cfg_and_temporal_interpolation(self):
        ef,n,fps,quality=parse_cfg(b"EF: 42\nNbFrame: 3\nFrameRate: 50\nImageQuality: Good")
        self.assertEqual((ef,n,fps,quality),(42.,3,50.,"Good"))
        x=np.broadcast_to(np.array([0,127,255],np.float32),(5,6,3))
        cine,pos=prepare_cine(x,n)
        self.assertEqual(cine.shape,(FRAMES,SIZE,SIZE))
        np.testing.assert_allclose(cine[0],0)
        np.testing.assert_allclose(cine[-1],1)
        self.assertEqual(pos[-1],2)

    def test_temporal_perturbations(self):
        x=np.arange(FRAMES,dtype=np.float32)[:,None,None]
        np.testing.assert_array_equal(transform_clip(x,"reverse"),x[::-1])
        np.testing.assert_array_equal(np.sort(transform_clip(x,"shuffle"),axis=0),x)
        np.testing.assert_allclose(transform_clip(x,"sparse_4"),x,atol=1e-6)

    def test_model_shapes_and_mean_invariance(self):
        torch.set_num_threads(2)
        x=torch.rand(2,FRAMES,1,SIZE,SIZE)
        with torch.inference_mode():
            for name in MODELS[1:]:
                model=build_model(name).eval()
                y=model(x)
                self.assertEqual(tuple(y.shape),(2,))
                self.assertTrue(bool(((y>=0)&(y<=1)).all()))
                if name=="mean_pool":
                    torch.testing.assert_close(y,model(x.flip(1)),atol=1e-6,rtol=1e-6)

    def test_metrics_and_patient_alignment(self):
        m=metrics([30,50],[40,40])
        self.assertEqual(m["mae_pp"],10.)
        self.assertEqual(m["bias_pp"],0.)
        rows=[{"patient_id":"p1","ef":30.},{"patient_id":"p2","ef":50.}]
        table=pd.DataFrame({"model":["a","a"],"patient_id":["p1","p2"],
                            "reference_ef":[30.,50.],"prediction_ef":[40.,40.],
                            "condition":["clean","clean"]})
        reconcile(table,rows,["a"])
        with self.assertRaises(ValueError):
            reconcile(table.iloc[:1],rows,["a"])
        result=paired_mae_difference(table,"a",baseline="a",reps=20)
        self.assertEqual(result["difference_mae_pp"],0.)

    def test_future_measurement_is_not_a_feature(self):
        visits=simulate(n=20)
        features=forecast_table(visits)
        changed=visits.copy()
        changed.loc[changed.visit.eq(3),"index"]+=100
        changed_features=forecast_table(changed)
        pd.testing.assert_frame_equal(features.drop(columns="target"),
                                      changed_features.drop(columns="target"))
        np.testing.assert_allclose(changed_features.target-features.target,100)
        result=compare_forecasts(visits)
        val=set(result[result.split.eq("val")].subject)
        test=set(result[result.split.eq("test")].subject)
        self.assertFalse(val&test)
        self.assertEqual(len(result[result.split.eq("test")]),9)


if __name__=="__main__":
    unittest.main()

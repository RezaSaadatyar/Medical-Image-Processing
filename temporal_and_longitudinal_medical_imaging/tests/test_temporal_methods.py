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

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"python_modules"))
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



# ========================== 02. V9 Independent Checks =========================
class V9TemporalTests(unittest.TestCase):
    def test_timebase_causal_and_split(self):
        from timebase import timebase_qc,resample_time,make_sequences,validate_sequences
        t=np.array([0.,1.,3.])
        with self.assertRaises(ValueError):
            timebase_qc([0.,0.,1.])
        past,valid=resample_time([2.,4.,9.],t,[.5,2.],causal=True)
        np.testing.assert_allclose(past,[2.,4.])
        self.assertTrue(valid.all())
        data=validate_sequences(make_sequences(n=6,length=20,size=24))
        self.assertEqual(set(data["split"]),{"train","val","test"})

    def test_known_flow_and_composition(self):
        from motion import known_pair,jacobian,compose_forward,field_metrics,trajectory
        _,_,flow,valid=known_pair("translation")
        np.testing.assert_allclose(jacobian(flow),1.)
        self.assertAlmostEqual(field_metrics(flow,flow,valid)["epe"],0.)
        both=compose_forward(flow,flow)
        np.testing.assert_allclose(both[10:-10,10:-10],np.broadcast_to([4.,-6.],both[10:-10,10:-10].shape))
        np.testing.assert_allclose(trajectory([flow,flow],[[30.,30.]])[-1],[[34.,24.]])

    def test_causal_models_and_segments(self):
        from video_sequence import VideoPhaseModel,check_causality,segment_f1,edit_score,transition_metrics
        torch.set_num_threads(2)
        x=torch.rand(1,10,1,24,24)
        valid=torch.ones(1,10,dtype=torch.bool)
        times=torch.arange(10).float()[None]
        for kind in ("frame","rnn","gru","lstm","convlstm","tcn","attention"):
            model=VideoPhaseModel(kind,causal=True).eval()
            self.assertLess(check_causality(model,x,valid,times,5),1e-5)
        y=[0,0,1,1,2,2]
        self.assertEqual(segment_f1(y,y),1.)
        self.assertEqual(edit_score(y,y),1.)
        self.assertEqual(transition_metrics(y,y,np.arange(6.))["matched"],2)

    def test_cardiac_units(self):
        from cardiac_geometry import mask_volume_ml,ejection_fraction,biplane_discs
        self.assertAlmostEqual(mask_volume_ml(np.ones((5,10,10)),np.diag([2.,2.,2.,1.])),4.)
        self.assertAlmostEqual(ejection_fraction(100,40),60.)
        with self.assertRaises(ValueError):
            ejection_fraction(0,0)
        self.assertAlmostEqual(biplane_discs([10.],[10.],10.),np.pi/4)

    def test_fmri_censor_and_null(self):
        from functional_dynamics import blocks,window_connectivity,phase_randomise,lag_fit
        rng=np.random.default_rng(8)
        data=rng.normal(size=(60,3))
        valid=np.ones(60,bool);valid[20:25]=False
        idx,_=window_connectivity(data,valid,1.,10.,5.)
        for a,b,_ in idx:
            self.assertTrue(valid[int(a):int(b)].all())
        shifted=phase_randomise(data,rng)
        np.testing.assert_allclose(np.cov(data.T),np.cov(shifted.T),atol=1e-10)
        x=rng.normal(size=200)
        y=np.r_[np.zeros(3),x[:-3]]
        self.assertAlmostEqual(lag_fit(x,y,1.)["lag_s"],3.)

    def test_independent_change_and_stable_controls(self):
        from longitudinal_change import make_pairs,measure_change,change_metrics
        rows=make_pairs("retina",n=12)
        for split in ("train","val","test"):
            self.assertTrue(any(r["stable_control"] for r in rows if r["split"]==split))
        stable=next(r for r in rows if r["stable_control"])
        self.assertFalse(stable["reference_change"].any())
        m=measure_change(stable["mask0"],stable["mask1_fixed"],stable["spacing_axis"],stable["day1"])
        self.assertEqual(m["signed_change"],0.)
        ref=stable["reference_change"]
        self.assertEqual(change_metrics(ref,ref,np.ones_like(ref))["dice"],1.)

    def test_auxiliary_clock_and_controls(self):
        from gaze_video import align_points,auxiliary_control,gaussian_heatmaps,pck,GazePhaseModel,future_invariance
        t=np.array([0.,1.,2.])
        pts=np.array([[3.,4.],[4.,5.],[5.,6.]])
        out,valid,err=align_points(t,t-.02,pts,tolerance_s=.05,causal=True)
        np.testing.assert_allclose(out,pts)
        self.assertTrue(valid.all())
        self.assertTrue((err<=0).all())
        shuffled=auxiliary_control(pts,valid,"shuffled",np.random.default_rng(2))
        self.assertEqual(sorted(map(tuple,shuffled)),sorted(map(tuple,pts)))
        heat=gaussian_heatmaps(torch.tensor(pts),torch.tensor(valid),12,12)
        self.assertEqual(tuple(heat.shape),(3,12,12))
        self.assertEqual(pck(pts,pts,valid,(12,12)),1.)
        x=torch.rand(1,10,1,24,24)
        v=torch.ones(1,10,dtype=torch.bool)
        self.assertLess(future_invariance(GazePhaseModel(),x,v,5),1e-5)


if __name__=="__main__":
    unittest.main()


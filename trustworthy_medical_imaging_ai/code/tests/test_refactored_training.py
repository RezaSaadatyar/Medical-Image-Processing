"""Author-run tests for configurable models and complete group-optimiser recovery."""
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"python_modules"))
from trust_models import TinyCNN
from trust_training import train_model, selected_metrics, completed_fit


class RefactoredTrainingTests(unittest.TestCase):
    def test_configurable_model_and_metric_selection(self):
        model=TinyCNN(widths=(4,8,12),normalization="group",dropout=.1,kernel=5,pool_size=2)
        self.assertEqual(model(torch.rand(2,1,28,28)).shape,(2,2))
        names=("macro_f1","accuracy")
        self.assertEqual(tuple(selected_metrics(np.array([[.9,.1],[.1,.9]]),np.array([0,1]),names)),names)
        with self.assertRaises(ValueError):
            selected_metrics(np.array([[.9,.1],[.1,.9]]),np.array([0,1]),("unknown",))

    def test_group_resume_matches_uninterrupted(self):
        rng=np.random.default_rng(11)
        x=rng.random((8,28,28)).astype("float32");y=np.array([0,1,0,1,0,1,0,1])
        env=np.repeat([0,1],4)
        v=rng.random((4,28,28)).astype("float32");vy=np.array([0,1,0,1])
        def fit(path,epochs,resume):
            return train_model(x,y,environment=env,method="dro",validation=(v,vy),checkpoint=path,
                epochs=epochs,batch_size=4,model_options={"widths":[4,6]},
                options={"resume_training":resume,"metrics":["accuracy"],"verbose":False,"preview_every":0})
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            a,h=fit(root/"full.pt",2,False)
            fit(root/"partial.pt",1,False)
            b,j=fit(root/"partial.pt",2,True)
            assert [r["epoch"] for r in j]==[1,2]
            np.testing.assert_allclose([r["objective"] for r in h],[r["objective"] for r in j])
            for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p,q)

    def test_completed_cache_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"batch.joblib"
            self.assertEqual(completed_fit(p,{"x":1},[1,2],lambda:8),8)
            self.assertEqual(completed_fit(p,{"x":1},[1,2],lambda:9,resume=True),8)
            with self.assertRaises(ValueError):completed_fit(p,{"x":2},[1,2],lambda:9,resume=True)

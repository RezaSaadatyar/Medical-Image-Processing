"""CPU checks with the module's runtime dependencies installed."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python_modules"))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from probe_protocol import subset, probe

class TestProbes(unittest.TestCase):
    def test_reproducible_unequal_support(self):
        y=np.repeat([0,1,2],[2,5,8])
        idx=subset(y,4,7)
        np.testing.assert_array_equal(np.bincount(y[idx]),[2,4,4])
        np.testing.assert_array_equal(idx,subset(y,4,7))
        self.assertEqual(len(idx),len(set(idx)))

    def test_validation_cannot_refit_scaler(self):
        x=np.array([[0.],[2.],[4.],[6.]])
        clf=probe(x,np.array([0,0,1,1]))
        clf.predict(np.array([[1e5]]))
        np.testing.assert_array_equal(clf.steps[0][1].mean_,[3.])


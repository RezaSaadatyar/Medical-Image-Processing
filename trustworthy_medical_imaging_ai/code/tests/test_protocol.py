"""Run using python -m unittest discover -s trustworthy_medical_imaging_ai/code/tests."""
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.special import softmax
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from trust_study import bins, policy, scores, temperature

class TestAudit(unittest.TestCase):
    def test_empty_review_boundary(self):
        p = np.array([[.75,.25],[.5,.5]])
        report = policy(p,np.array([1,0]),.75)
        self.assertEqual((report['coverage'],report['risk'],report['review']),(.5,1.,1))
        self.assertTrue(np.isnan(policy(p,np.array([1,0]),.9)['risk']))

    def test_temperature_preserves_labels_and_reduces_overconfidence(self):
        z = np.tile([[8.,0.]],(10,1))
        y = np.array([0]*7+[1]*3)
        t = temperature(z,y)
        raw,scaled = softmax(z,axis=1),softmax(z/t,axis=1)
        np.testing.assert_array_equal(raw.argmax(1),scaled.argmax(1))
        self.assertLess(scores(scaled,y)['nll'],scores(raw,y)['nll'])
        self.assertAlmostEqual(scaled[0,0],.7,places=4)

    def test_probability_one_in_final_bin(self):
        y = np.array([0,1])
        p = np.array([[1.,0.],[0.,1.]])
        self.assertEqual(bins(p,y),[(9,2,1.,1.)])
        self.assertEqual(scores(p,y)['ece'],0.)

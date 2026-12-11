"""Optional source regression checks, not executed during refactor."""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"python_modules"),str(ROOT/"medical_image_registration"/"code"/"src")]
from learning_registration import build_model
from registration_reporting import registration_metrics, metric_names
from registration_geometry import identity_field

class ConfigTests(unittest.TestCase):
    def test_custom_model(self):
        model=build_model("attention_dense",channels=(4,8),normalization="none",dropout=.1,
                          token_grid=2,attention_heads=2,attention_layers=1)
        x=torch.zeros(1,1,8,8,8)
        self.assertEqual(tuple(model(x,x).shape),(1,3,8,8,8))
    def test_identity_metrics(self):
        x=np.zeros((8,8,8),np.float32);x[2:6,2:6,2:6]=1
        case=dict(fixed=x,moving=x,fixed_mask=x,moving_mask=x,spacing_xyz=np.array([1.,2.,3.]))
        m=registration_metrics(case,identity_field(x.shape),["iou","ncc","hd95_mm","nonpositive_jacobian_fraction"])
        self.assertEqual(m["dice"],1.)
        self.assertEqual(m["hd95_mm"],0.)
        self.assertEqual(m["nonpositive_jacobian_fraction"],0.)
    def test_selection_metric(self):
        self.assertEqual(metric_names(["ncc"]),["dice","ncc"])

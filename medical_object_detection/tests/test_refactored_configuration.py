"""Optional future tests; not executed during the refactor."""
from pathlib import Path
import sys
import unittest
import torch
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"python_modules"),str(ROOT/"medical_object_detection"/"code"/"src")]
from landmark_detection import HeatmapNet, CoordinateNet
from detection_reporting import metric_names, detection_metrics

class ConfigTests(unittest.TestCase):
    def test_custom_spatial_shapes(self):
        self.assertEqual(tuple(HeatmapNet(3,1,channels=(4,8),normalization="group",dropout=.1)(
            torch.zeros(2,1,8,8,8)).shape),(2,1,8,8,8))
        self.assertEqual(tuple(CoordinateNet(2,channels=(4,8),normalization="batch")(
            torch.zeros(2,1,48,48)).shape),(2,2,2))
    def test_selection_metric_preserved(self):
        self.assertEqual(metric_names(["precision"]),["ap_50_95","precision"])
        with self.assertRaises(ValueError):metric_names(["accuracy"])
    def test_perfect_box_metrics(self):
        rows=[{"image_id":1,"boxes":[[10,10,30,30]]}]
        pred=[{"image_id":1,"boxes":[[10,10,30,30]],"scores":[.9]}]
        values=detection_metrics(rows,pred,["precision","recall","f1"])
        for n in ("precision","recall","f1"):self.assertAlmostEqual(values[n],1.)

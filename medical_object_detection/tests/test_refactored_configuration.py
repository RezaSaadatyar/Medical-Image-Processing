"""Optional future tests; not executed during the refactor."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
import torch
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"python_modules"),str(ROOT/"medical_object_detection"/"code"/"src")]
from landmark_detection import HeatmapNet, CoordinateNet
from detection_reporting import metric_names, detection_metrics
from detection_evaluation import save_predictions, load_predictions

class ConfigTests(unittest.TestCase):
    def test_validation_predictions_match_fitted_weights(self):
        rows = [{"image_id": 1}]
        predictions = [{"image_id": 1, "boxes": [[10, 10, 30, 30]], "scores": [.9]}]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "validation.json"
            checkpoint = Path(directory) / "candidate.pt"
            checkpoint.write_bytes(b"original fitted weights")
            save_predictions(path, rows, predictions, checkpoint=checkpoint)
            self.assertEqual(load_predictions(path, rows, checkpoint=checkpoint), predictions)
            checkpoint.write_bytes(b"different fitted weights")
            with self.assertRaisesRegex(ValueError, "predictions and fitted weights differ"):
                load_predictions(path, rows, checkpoint=checkpoint)
            checkpoint.write_bytes(b"original fitted weights")
            path.write_text('[{"image_id": 1, "boxes": [], "scores": []}]')
            with self.assertRaisesRegex(ValueError, "predictions and fitted weights differ"):
                load_predictions(path, rows, checkpoint=checkpoint)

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


    def test_spatial_layer_configuration(self):
        model = HeatmapNet(ndim=3, outputs=1, channels=[4,8],
                           normalization=["none","group"], dropout=[0.,.1],
                           input_channels=2)
        self.assertEqual(tuple(model(torch.zeros(1,2,8,8,8)).shape), (1,1,8,8,8))

    def test_current_inference_configuration(self):
        rows = [{"image_id": 1}]
        predictions = [{"image_id": 1, "boxes": [], "scores": []}]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.json"
            checkpoint = Path(directory) / "selected.pt"
            checkpoint.write_bytes(b"selected state")
            save_predictions(path, rows, predictions, checkpoint=checkpoint,
                             inference={"tile":192, "overlap":48})
            self.assertEqual(load_predictions(path, rows, checkpoint=checkpoint,
                                             inference={"tile":192, "overlap":48}), predictions)
            with self.assertRaisesRegex(ValueError, "inference settings"):
                load_predictions(path, rows, checkpoint=checkpoint,
                                 inference={"tile":128, "overlap":48})

    def test_spatial_current_evidence(self):
        from landmark_detection import save_spatial_result, load_spatial_result
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "spatial.npz"
            checkpoint = root / "selected.pt"
            checkpoint.write_bytes(b"selected weights")
            arrays = {"points": np.zeros((2,1,2))}
            save_spatial_result(path, arrays, cohort={"seed":17},
                                configuration={"epochs":2}, checkpoint=checkpoint)
            result, configuration = load_spatial_result(path, cohort={"seed":17},
                                                         checkpoint=checkpoint)
            np.testing.assert_array_equal(result["points"], arrays["points"])
            self.assertEqual(configuration["epochs"], 2)
            with self.assertRaisesRegex(ValueError, "cohort differs"):
                load_spatial_result(path, cohort={"seed":18}, checkpoint=checkpoint)
            checkpoint.write_bytes(b"other weights")
            with self.assertRaisesRegex(ValueError, "fitted weights differ"):
                load_spatial_result(path, cohort={"seed":17}, checkpoint=checkpoint)

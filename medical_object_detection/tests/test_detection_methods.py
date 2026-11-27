# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Small numerical tests with synthetic boxes and images; no dataset download."""

from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "src"))
from detection_data import read_boxes, partition_groups
from detection_evaluation import (box_iou, non_maximum_suppression, prediction,
                                  reconcile, match_image, coco_metrics, froc_curve)
from classical_detection import sliding_windows, describe


# =============== 01. Geometry, Partition and Evaluation Checks ===============
class DetectionMethodsTests(unittest.TestCase):
    def test_overlap_and_nms(self):
        a = [0, 0, 10, 10]
        boxes = np.array([a, [5, 0, 15, 10], [30, 30, 40, 40]])
        np.testing.assert_allclose(box_iou(a, boxes), [1, 1/3, 0])
        self.assertEqual(non_maximum_suppression(
            [a, a, boxes[2]], [.9, .8, .7]), [0, 2])

    def test_box_schema(self):
        entry = {"width": 100, "height": 80, "bbox": [
            {"label": "polyp", "xmin": 10, "ymin": 20, "xmax": 50, "ymax": 60}]}
        self.assertEqual(read_boxes(entry, 100, 80), [[10,20,50,60]])
        with self.assertRaises(ValueError):
            read_boxes(entry, 80, 100)

    def test_partition_determinism(self):
        groups = {str(i): [i, i+20] for i in range(20)}
        first = partition_groups(groups)
        self.assertEqual(first, partition_groups(groups))
        self.assertEqual(set(first.values()), {"train", "val", "test"})
        self.assertEqual(len(first), 20)

    def test_duplicate_detection_is_false_positive(self):
        box = [10, 10, 100, 100]
        pred = prediction(1, [box, box], [.9, .8])
        self.assertEqual(match_image([box], pred, .5), (1, 1, 0))
        self.assertEqual(match_image([box], pred, .95), (0, 0, 1))

    def test_empty_predictions_and_complete_identity(self):
        rows = [{"image_id": 1, "boxes": [[10,10,100,100]]}]
        empty = prediction(1, [], [])
        self.assertEqual(reconcile(rows, [empty]), [empty])
        self.assertEqual(coco_metrics(rows, [empty])["ap_50_95"], 0)
        with self.assertRaises(ValueError):
            reconcile(rows, [])
        table = froc_curve(rows, [empty], [.5])
        self.assertEqual(table.sensitivity.iloc[0], 0)
        self.assertTrue(np.isnan(table.precision.iloc[0]))

    def test_perfect_coco_prediction(self):
        rows = [{"image_id": 1, "boxes": [[10,10,100,100]]}]
        pred = prediction(1, rows[0]["boxes"], [.9])
        self.assertAlmostEqual(coco_metrics(rows, [pred])["ap_50_95"], 1.0)

    def test_sliding_grid_and_hog(self):
        image = Image.fromarray(np.zeros((384,384,3), dtype=np.uint8))
        windows = sliding_windows()
        self.assertTrue((windows >= 0).all())
        self.assertTrue((windows <= 384).all())
        feature = describe(image, windows[0])
        self.assertEqual(feature.shape, (1764,))
        self.assertTrue(np.isfinite(feature).all())


if __name__ == "__main__":
    unittest.main()

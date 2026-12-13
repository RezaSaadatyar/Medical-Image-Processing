# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Small numerical tests with synthetic boxes and images; no dataset download."""

from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python_modules"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "src"))
from detection_data import read_boxes, partition_groups
from detection_evaluation import (box_iou, non_maximum_suppression, prediction,
                                  reconcile, match_image, coco_metrics, froc_curve)
from classical_detection import sliding_windows, describe
from detection_geometry import mask_to_boxes, scale_boxes, detection_details
from landmark_detection import gaussian_heatmaps, voxel_to_world, iou3d, HeatmapNet, heatmap_loss
from advanced_detection import tile_bounds, merge_tiles
import torch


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

    def test_mask_and_flip(self):
        mask = np.zeros((8, 10), dtype=bool)
        mask[2:5, 3:7] = True
        np.testing.assert_allclose(mask_to_boxes(mask), [[3, 2, 7, 5]])
        self.assertEqual(len(mask_to_boxes(np.zeros_like(mask))), 0)
        np.testing.assert_allclose(
            scale_boxes([[3, 2, 7, 5]], (8, 10), (16, 20), True),
            [[6, 4, 14, 10]])

    def test_spatial_reference_geometry(self):
        maps = gaussian_heatmaps([[4, 3]], (8, 10))
        self.assertEqual(np.unravel_index(maps[0].argmax(), (8, 10)), (3, 4))
        np.testing.assert_allclose(voxel_to_world([[2, 3, 4]], np.diag([1, 2, 3, 1])),
                                   [[2, 6, 12]])
        self.assertAlmostEqual(iou3d([0,0,0,2,2,2], [0,0,0,2,2,2]), 1)

    def test_small_heatmap_forward_and_loss(self):
        model = HeatmapNet(2, 2)
        logits = model(torch.zeros(1, 1, 8, 10))
        self.assertEqual(tuple(logits.shape), (1, 2, 8, 10))
        loss = heatmap_loss(logits, torch.zeros_like(logits))
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()

    def test_tile_coverage(self):
        coverage = np.zeros((384, 384), dtype=bool)
        for x1, y1, x2, y2 in tile_bounds(384, 384):
            coverage[y1:y2, x1:x2] = True
        self.assertTrue(coverage.all())

    def test_negative_reference(self):
        rows = [{"image_id":1,"boxes":[]}]
        preds = [prediction(1, [[10,10,20,20]], [.9])]
        refs, detections = detection_details(rows, preds, .5)
        self.assertEqual(len(refs), 0)
        self.assertEqual(detections[0]["error_type"], "unmatched")
        table = froc_curve(rows, preds, [.5])
        self.assertEqual(table.fp.iloc[0], 1)
        self.assertTrue(np.isnan(table.sensitivity.iloc[0]))


if __name__ == "__main__":
    unittest.main()


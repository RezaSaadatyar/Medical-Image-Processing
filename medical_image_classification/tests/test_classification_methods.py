# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Offline smoke tests for representations, predictions and evaluation."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "src"))
from classical_models import describe_patch
from config import N_CLASSES, MODEL_ORDER
from extended_models import moment_texture, extended_descriptors
from types import SimpleNamespace
from evaluation import (prediction_table, reconcile, metrics, fit_temperature,
                        risk_coverage, class_metrics, require_matching_fit)
from image_models import make_cnn, make_classifier
from data_loader import exact_disjoint_indices, select_source_rows


# ================= 01. Synthetic Numerical and Model Checks ==================
class ClassificationTests(unittest.TestCase):
    def test_exact_partition_separation(self):
        train = np.asarray([0, 1, 2, 3, 4, 4], dtype=np.uint8)[:, None, None]
        val = np.asarray([1, 2, 5], dtype=np.uint8)[:, None, None]
        test = np.asarray([2, 6], dtype=np.uint8)[:, None, None]
        ti, vi = exact_disjoint_indices(train, val, test)
        np.testing.assert_array_equal(ti, [0, 3, 4, 5])
        np.testing.assert_array_equal(vi, [0, 2])
        self.assertFalse(set(train[ti].ravel()) & set(val[vi].ravel()))
        self.assertFalse(set(train[ti].ravel()) & set(test.ravel()))
        self.assertFalse(set(val[vi].ravel()) & set(test.ravel()))
        np.testing.assert_array_equal(test.ravel(), [2, 6])
        data = SimpleNamespace(images=train.copy(), labels=np.arange(len(train)))
        data, labels = select_source_rows(data, data.labels, ti)
        np.testing.assert_array_equal(data.images, train[ti])
        np.testing.assert_array_equal(labels, ti)
        with self.assertRaises(ValueError):
            exact_disjoint_indices(test, val, test)

    def test_fixed_descriptor_shape(self):
        image = np.random.default_rng(17).integers(
            0, 256, (64, 64, 3), dtype=np.uint8)
        descriptor = describe_patch(image)
        self.assertEqual(descriptor.shape, (372,))
        self.assertTrue(np.isfinite(descriptor).all())
        np.testing.assert_allclose(descriptor[-48:].reshape(3, 16).sum(1), 1)

    def test_extended_descriptor(self):
        image = np.random.default_rng(17).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        for im in (image, np.zeros_like(image)):
            self.assertEqual(moment_texture(im).shape, (13,))
            self.assertTrue(np.isfinite(moment_texture(im)).all())
        source = SimpleNamespace(images=np.stack([image, image]))
        features = extended_descriptors(source)
        self.assertEqual(features.shape, (2, 385))
        np.testing.assert_allclose(features[0, :372], describe_patch(image))

    def test_roster_and_specificity(self):
        self.assertEqual(len(MODEL_ORDER), len(set(MODEL_ORDER)))
        labels = np.arange(N_CLASSES)
        per_class = class_metrics(labels, np.eye(N_CLASSES), [str(i) for i in labels])
        np.testing.assert_allclose(per_class.specificity, 1.0)

    def test_prediction_alignment(self):
        labels = np.arange(N_CLASSES)
        logits = np.eye(N_CLASSES) * 5
        table = prediction_table("synthetic", "val", labels[::-1],
                                 labels[::-1], logits[::-1])
        np.testing.assert_array_equal(reconcile(table, labels, "val").label,
                                      labels)
        with self.assertRaises(ValueError):
            reconcile(table.iloc[:-1], labels, "val")

    def test_fit_identity(self):
        labels = np.arange(N_CLASSES)
        table = prediction_table("synthetic", "val", labels, labels,
                                 np.eye(N_CLASSES), fit_id="fit-a")
        require_matching_fit(table, "fit-a", "synthetic")
        with self.assertRaises(ValueError):
            require_matching_fit(table, "fit-b", "synthetic")
        with self.assertRaises(ValueError):
            require_matching_fit(table.drop(columns="fit_id"), "fit-a",
                                 "synthetic")
        table.loc[0, "fit_id"] = None
        with self.assertRaises(ValueError):
            require_matching_fit(table, "fit-a", "synthetic")

    def test_stable_nll(self):
        labels = np.arange(N_CLASSES)
        logits = -1000 * np.eye(N_CLASSES)
        self.assertAlmostEqual(metrics(labels, logits)["nll"],
                               1000 + np.log(N_CLASSES - 1))

    def test_metrics_and_temperature(self):
        labels = np.arange(N_CLASSES)
        logits = np.eye(N_CLASSES) * 4
        self.assertAlmostEqual(metrics(labels, logits)["macro_f1"], 1.0)
        temperature = fit_temperature(labels, logits)
        self.assertGreater(temperature, 0)
        np.testing.assert_array_equal(logits.argmax(1),
                                      (logits / temperature).argmax(1))

    def test_risk_coverage_preserves_ties(self):
        labels = np.arange(N_CLASSES)
        logits = np.zeros((N_CLASSES, N_CLASSES))
        result = risk_coverage(labels, logits)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result.coverage.iloc[0], 1.0)
        self.assertAlmostEqual(result.risk.iloc[0], 1 - 1 / N_CLASSES)
        per_class = class_metrics(labels, logits, [str(i) for i in labels])
        self.assertTrue(np.isnan(per_class.precision.iloc[1]))

    def test_convolutional_output_shapes(self):
        x = torch.zeros(2, 3, 64, 64)
        with torch.inference_mode():
            for model in (make_cnn(), make_classifier("resnet18", pretrained=False)):
                self.assertEqual(tuple(model.eval()(x).shape), (2, N_CLASSES))


if __name__ == "__main__":
    unittest.main()

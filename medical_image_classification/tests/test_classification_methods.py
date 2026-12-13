# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Offline smoke tests for representations, predictions and evaluation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import medmnist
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
from data_loader import grouped_partition_rows, assemble_partition, assert_disjoint_images


# ================= 01. Synthetic Numerical and Model Checks ==================
class ClassificationTests(unittest.TestCase):
    def test_exact_partition_separation(self):
        arrays = {s: np.asarray(v, dtype=np.uint8)[:, None, None]
                  for s, v in {"train": [0, 1, 2, 3, 4, 4],
                               "val": [1, 2, 5], "test": [2, 6]}.items()}
        rows = grouped_partition_rows(arrays)
        self.assertEqual(len(rows), 11)
        self.assertFalse(rows[["source_split", "source_sample_id"]].duplicated().any())
        sources = {s: SimpleNamespace(imgs=x, labels=x.ravel().copy())
                   for s, x in arrays.items()}
        assigned = {s: assemble_partition(sources, rows[rows.split.eq(s)], s)
                    for s in arrays}
        np.testing.assert_array_equal(assigned["train"].labels, [0, 3, 4, 4])
        np.testing.assert_array_equal(assigned["val"].labels, [1, 5, 1])
        np.testing.assert_array_equal(assigned["test"].labels, [2, 6, 2, 2])
        assert_disjoint_images(*(assigned[s].imgs for s in ("train", "val", "test")))
        self.assertEqual(sum(len(x.imgs) for x in assigned.values()), 11)
        with self.assertRaises(ValueError):
            assert_disjoint_images(arrays["train"], arrays["val"], arrays["test"])

    def test_medmnist_reassigned_image_label_alignment(self):
        # Real MedMNIST indexing API, with synthetic pixels and no download.
        sources = {}
        for split, values in {"train": [0, 1, 2, 3],
                              "val": [1, 4], "test": [2, 5]}.items():
            data = medmnist.PathMNIST.__new__(medmnist.PathMNIST)
            data.imgs = np.stack([np.full((64, 64, 3), v, dtype=np.uint8)
                                  for v in values])
            data.labels = np.asarray(values, dtype=np.int64)[:, None]
            data.as_rgb = False
            data.transform = None
            data.target_transform = None
            sources[split] = data
        rows = grouped_partition_rows({s: d.imgs for s, d in sources.items()})
        for split, expected in {"train": [0, 3], "val": [1, 4, 1],
                                "test": [2, 5, 2]}.items():
            data = assemble_partition(sources, rows[rows.split.eq(split)], split)
            np.testing.assert_array_equal(data.labels.ravel(), expected)
            for i, value in enumerate(expected):
                image, target = data[i]
                np.testing.assert_array_equal(np.asarray(image),
                                              np.full((64, 64, 3), value, dtype=np.uint8))
                self.assertEqual(int(target[0]), value)
        np.testing.assert_array_equal(sources["train"].labels.ravel(), [0, 1, 2, 3])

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
        source = SimpleNamespace(imgs=np.stack([image, image]))
        features = extended_descriptors(source)
        self.assertEqual(features.shape, (2, 385))
        np.testing.assert_allclose(features[0, :372], describe_patch(image))

    def test_parallel_descriptor_cache(self):
        rng = np.random.default_rng(17)
        images = rng.integers(0, 256, (257, 64, 64, 3), dtype=np.uint8)
        source = SimpleNamespace(imgs=images)
        serial = extended_descriptors(source, workers=1)
        with TemporaryDirectory() as directory:
            parallel = extended_descriptors(source, workers=2, cache_dir=directory)
            np.testing.assert_allclose(parallel, serial, rtol=1e-6, atol=1e-7)
            cached = extended_descriptors(source, workers=1, cache_dir=directory)
            np.testing.assert_array_equal(cached, parallel)
            reverse = SimpleNamespace(imgs=images[::-1].copy())
            reversed_features = extended_descriptors(reverse, workers=1, cache_dir=directory)
            np.testing.assert_allclose(reversed_features, serial[::-1],
                                       rtol=1e-6, atol=1e-7)

    def test_roster_and_specificity(self):
        self.assertEqual(len(MODEL_ORDER), len(set(MODEL_ORDER)))
        labels = np.arange(N_CLASSES)
        per_class = class_metrics(labels, np.eye(N_CLASSES), [str(i) for i in labels])
        np.testing.assert_allclose(per_class.specificity, 1.0)
        np.testing.assert_allclose(per_class.auroc_ovr, 1.0)
        np.testing.assert_allclose(per_class.average_precision_ovr, 1.0)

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

    def test_frozen_transfer_head_mode(self):
        from training import frozen_transfer_train_mode
        from torch import nn

        for model in (make_classifier("resnet18_frozen", pretrained=False),
                      make_classifier("densenet121", pretrained=False),
                      make_classifier("efficientnet_b0", pretrained=False)):
            model.train()
            frozen_transfer_train_mode(model)
            head = model.fc if hasattr(model, "fc") else model.classifier
            self.assertTrue(head.training)
            self.assertFalse(model.training)
            self.assertTrue(all(not layer.training for layer in model.modules()
                                if isinstance(layer, nn.BatchNorm2d)))

    def test_current_test_prediction_record(self):
        from benchmark_evaluation import save_test_candidate, test_candidate_path
        from hashlib import sha256
        import pandas as pd

        labels = np.arange(N_CLASSES)
        table = prediction_table("small_cnn", "test", labels, labels,
                                 np.eye(N_CLASSES), fit_id="synthetic-fit")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.csv"
            manifest.write_text("synthetic cohort", encoding="utf-8")
            save_test_candidate(table, root, manifest)
            saved = pd.read_csv(test_candidate_path(root, "small_cnn"))
            self.assertTrue(saved.cohort_signature.eq(
                sha256(manifest.read_bytes()).hexdigest()).all())
            require_matching_fit(saved, "synthetic-fit", "small_cnn")
            np.testing.assert_array_equal(saved.label, labels)

    def test_convolutional_output_shapes(self):
        x = torch.zeros(2, 3, 64, 64)
        with torch.inference_mode():
            for model in (make_cnn(), make_classifier("resnet18", pretrained=False)):
                self.assertEqual(tuple(model.eval()(x).shape), (2, N_CLASSES))


if __name__ == "__main__":
    unittest.main()

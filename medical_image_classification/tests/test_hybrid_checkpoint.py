"""Offline tests for the Notebook 02 to 04 checkpoint handoff."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "src"))
from hybrid_checkpoint import validate_hybrid_checkpoint


class HybridCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.base = dict(model="cnn", epochs=8)
        arch = dict(input_channels=3, num_classes=9, dimensions=2, filters=(32, 64, 128),
                    dense_units=())
        cfg = dict(model="cnn", dataset="manifest", architecture=arch, settings=dict(epochs=50),
                   preprocessing=dict(image_size=64, normalization="ImageNet",
                                      validation_augmentation=False))
        self.saved = dict(recipe=dict(self.base, exploratory_configuration=deepcopy(cfg)),
                          effective_configuration=cfg, model_configuration=arch, fit_id="fit")

    def check(self):
        return validate_hybrid_checkpoint(self.saved, self.base, "manifest", 9)

    def test_recorded_override_and_default(self):
        self.assertEqual(self.check(), "fit")
        self.saved["recipe"] = self.base
        self.saved["effective_configuration"]["settings"]["epochs"] = 8
        self.assertEqual(self.check(), "fit")

    def test_reject_inconsistent_metadata(self):
        self.saved["effective_configuration"]["settings"]["epochs"] = 30
        with self.assertRaises(ValueError):
            self.check()

    def test_reject_incompatible_inputs(self):
        for field, value in (("dataset", "other"), ("model", "cnn_weighted"),
                             ("preprocessing", {}), ("architecture", {})):
            with self.subTest(field=field):
                saved = deepcopy(self.saved)
                saved["effective_configuration"][field] = value
                saved["recipe"]["exploratory_configuration"][field] = value
                with self.assertRaises(ValueError):
                    validate_hybrid_checkpoint(saved, self.base, "manifest", 9)

    def test_reject_wrong_width(self):
        self.saved["model_configuration"]["filters"] = (32, 64, 256)
        self.saved["recipe"]["exploratory_configuration"] = self.saved["effective_configuration"]
        with self.assertRaises(ValueError):
            self.check()

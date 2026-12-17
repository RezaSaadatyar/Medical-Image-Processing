"""Offline tests for the Notebook 02 to 04 checkpoint handoff."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "src"))
from fit_metadata import validate_fit
from hybrid_checkpoint import validate_hybrid_checkpoint


class HybridCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.base = dict(model="cnn", epochs=8)
        arch = dict(input_channels=3, num_classes=9, dimensions=2, filters=(32, 64, 128),
                    dense_units=())
        cfg = dict(model="cnn", dataset="manifest", architecture=arch, settings=dict(epochs=50, size=64, batch=128),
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

    def test_changed_training_defaults_do_not_block_evaluation(self):
        for name in ("cnn", "cnn_weighted", "resnet18", "vit_b16", "vit_cnn_moments"):
            with self.subTest(name=name):
                saved = deepcopy(self.saved)
                cfg = saved["effective_configuration"]
                cfg["model"] = name
                if name.startswith("vit"):
                    cfg["feature_signature"] = "features"
                    cfg["settings"]["size"] = cfg["preprocessing"]["image_size"] = 224
                saved["recipe"] = dict(model=name, epochs=8, exploratory_configuration=cfg)
                validate_fit(saved, dict(model=name, epochs=100, lr=0.01), "manifest")

    def test_reject_wrong_model_protocol_or_manifest(self):
        for reference, cohort in ((dict(model="cnn_weighted"), "manifest"),
                                  (dict(model="cnn", split_policy="other"), "manifest"),
                                  (self.base, "other")):
            with self.assertRaises(ValueError):
                validate_fit(self.saved, reference, cohort)

    def test_transfer_checkpoints_with_empty_feature_fields(self):
        from config import TRANSFER_ORDER
        for name in TRANSFER_ORDER:
            with self.subTest(name=name):
                cfg = deepcopy(self.saved["effective_configuration"])
                cfg.update(model=name, feature_signature=None, cnn_fit_id=None,
                           architecture=dict(pretrained=True, dropout=None,
                                             freeze_backbone=name == "resnet18_frozen"))
                saved = dict(recipe=dict(model=name, exploratory_configuration=deepcopy(cfg)),
                             effective_configuration=cfg, model_configuration=cfg["architecture"],
                             cnn_fit_id=None)
                validate_fit(saved, dict(model=name), "manifest")

    def test_encoder_requires_feature_signature(self):
        from config import ENCODER_ORDER
        for name in ENCODER_ORDER:
            with self.subTest(name=name):
                cfg = deepcopy(self.saved["effective_configuration"])
                cfg["model"] = name
                cfg["settings"]["size"] = cfg["preprocessing"]["image_size"] = 224
                saved = dict(recipe=dict(model=name), effective_configuration=cfg,
                             model_configuration=cfg["architecture"])
                with self.assertRaisesRegex(ValueError, "frozen features"):
                    validate_fit(saved, dict(model=name), "manifest")

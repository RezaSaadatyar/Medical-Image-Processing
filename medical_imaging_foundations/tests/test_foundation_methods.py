# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Focused numerical tests; no data downloads or model training."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "src"))
from foundation_processing import unit_scale, frequency_filter, make_phantom
from foundation_segmentation import overlap, clean_mask, watershed_labels
from foundation_features import masked_glcm, roi_features, full_reference_quality
from foundation_quality import reference_quality


# ==================== 01. Controlled Numerical Behaviour =====================
class FoundationMethodsTests(unittest.TestCase):
    def test_unit_scale_constant(self):
        np.testing.assert_array_equal(unit_scale(np.ones((4, 4))), 0)

    def test_phantom_and_frequency_reconstruction(self):
        clean, noisy, target = make_phantom()
        self.assertEqual(clean.shape, target.shape)
        self.assertTrue(target.any())
        self.assertFalse(target.all())
        low, high, _ = frequency_filter(noisy)
        np.testing.assert_allclose(low + high, noisy, atol=1e-12)

    def test_overlap_known_masks(self):
        a = np.array([[1, 1], [0, 0]], bool)
        b = np.array([[1, 0], [1, 0]], bool)
        self.assertAlmostEqual(overlap(a, b)["dice"], 0.5)
        self.assertAlmostEqual(overlap(a, b)["iou"], 1/3)
        self.assertTrue(np.isnan(overlap(~(a | b), np.zeros_like(a))["precision"]))

    def test_masked_glcm_excludes_background_pairs(self):
        image = np.array([[0., 1., 0.], [0., 1., 0.]])
        mask = np.array([[True, True, False], [False, False, False]])
        matrix, pairs = masked_glcm(image, mask, levels=2)
        self.assertEqual(pairs, 1)
        np.testing.assert_allclose(matrix, [[0, .5], [.5, 0]])

    def test_roi_area_and_reference_quality(self):
        image = np.ones((8, 8)) * 0.5
        mask = np.ones_like(image, dtype=bool)
        self.assertEqual(roi_features(image, mask, (.5, 2.))["area_mm2"], 64)
        self.assertEqual(full_reference_quality(image, image)["ssim"], 1)
        self.assertTrue(np.isinf(full_reference_quality(image, image)["psnr_db"]))


    def test_nonfinite_intensity_and_physical_parameters(self):
        image = np.ones((8, 8)) * 0.5
        mask = np.ones_like(image, dtype=bool)
        with self.assertRaises(ValueError):
            unit_scale(image, np.nan, 1)
        with self.assertRaises(ValueError):
            roi_features(image, mask, (np.nan, 1))
        with self.assertRaises(ValueError):
            masked_glcm(image, mask, high=np.inf)

    def test_zero_signal_reference_snr(self):
        zero = np.zeros((8, 8))
        one = np.ones_like(zero)
        for quality in (full_reference_quality, reference_quality):
            self.assertTrue(np.isneginf(quality(zero, one)["reference_snr_db"]))
            self.assertTrue(np.isnan(quality(zero, zero)["reference_snr_db"]))
            self.assertTrue(np.isposinf(quality(one, one)["reference_snr_db"]))

    def test_watershed_covers_disconnected_and_border_foreground(self):
        mask = np.zeros((64, 64), dtype=bool)
        mask[22:42, 22:42] = True
        mask[1:4, 1:4] = True
        mask[0, 63] = True
        labels, _ = watershed_labels(mask)
        np.testing.assert_array_equal(labels > 0, mask)
        self.assertEqual(len(np.unique(labels[mask])), 3)

    def test_clean_mask_preserves_binary_semantics(self):
        mask = np.zeros((16, 16), dtype=bool)
        mask[:10, :10] = True
        mask[15, 15] = True
        # The disk removes unsupported square corners but retains the border ROI.
        actual = clean_mask(mask)
        self.assertEqual(actual.dtype, np.dtype(bool))
        self.assertTrue(actual[0, 0])
        self.assertFalse(actual[15, 15])
        self.assertTrue(actual[5, 5])


if __name__ == "__main__":
    unittest.main()

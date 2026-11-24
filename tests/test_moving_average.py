"""Check the published moving-average score and its HABS mask."""
import unittest

import numpy as np

from starting_notebooks.pupillometry.config import PupilConfig
from starting_notebooks.pupillometry.processing.pipeline import clean_eye
from starting_notebooks.pupillometry.processing.robust import moving_average_error


class MovingAverageTests(unittest.TestCase):
    def test_window_scales_with_rate_and_restarts_after_missing_data(self):
        for rate, window in [(120, 23), (240, 46)]:
            with self.subTest(rate=rate):
                x = np.arange(120, dtype=float)
                x[50] = np.nan
                scores = moving_average_error(np.arange(len(x)) / rate, x)
                expected = np.full(len(x), (window - 1) / 2)
                expected[:window - 1] = np.nan
                expected[50:50 + window] = np.nan
                np.testing.assert_allclose(scores, expected)

    def test_production_mask_uses_published_cutoff(self):
        t = np.arange(500) / 120
        x = 4 + 0.03 * np.sin(5 * t)
        x[250] += 0.8
        config = PupilConfig()
        _, base, _ = clean_eye(t, x, "mask_only", config)
        trend = np.convolve(np.where(base, np.nan, x), np.ones(23) / 23, mode="valid")
        errors = np.abs(x[22:] - trend)
        expected = base.copy()
        expected[22:] |= errors > 18 * np.nanmedian(errors)
        output, rejected, _ = clean_eye(t, x, "mask_moving_average", config)
        self.assertTrue(rejected[250])
        np.testing.assert_array_equal(rejected, expected)
        np.testing.assert_array_equal(output[~rejected], x[~rejected])

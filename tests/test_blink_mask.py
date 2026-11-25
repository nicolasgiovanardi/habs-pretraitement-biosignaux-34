"""Blink unit regression and preservation of independent invalid masking."""
from dataclasses import replace
import unittest

import numpy as np

from starting_notebooks.pupillometry.config import PupilConfig
from starting_notebooks.pupillometry.processing.masking import (
    artefact_mask, blink_candidates, blink_mask, merge_blink_candidates,
)


class BlinkMaskTests(unittest.TestCase):
    def test_gap_is_time_not_sample_count(self):
        for rate in (100,200,400):
            t = np.rint(np.arange(100)/rate*1e6).astype(np.int64)
            candidate = np.zeros(100,bool)
            candidate[10:20] = True
            candidate[21:35] = True
            got = merge_blink_candidates(candidate,t,5000)
            self.assertEqual(bool(got[20]),rate>=200)
        t = np.arange(1000,dtype=np.int64)*5000
        candidate = np.zeros(len(t),bool)
        candidate[10:35] = candidate[400:425] = True
        np.testing.assert_array_equal(merge_blink_candidates(candidate,t,5000),candidate)

    def test_irregular_gap_and_flank_requirement(self):
        candidate = np.array([0,1,1,0,1,1,0],bool)
        t = np.array([0,1000,2000,3000,8001,9000,10000])
        self.assertFalse(merge_blink_candidates(candidate,t,5000)[3])
        t[4] = 8000
        self.assertTrue(merge_blink_candidates(candidate,t,5000)[3])
        candidate[1] = False
        self.assertFalse(merge_blink_candidates(candidate,t,5000)[3])

    def test_zero_differences_excluded_from_adaptive_delta(self):
        # 199 zero differences and one 0.125-mm nonzero difference.
        # Including zeros yields delta=0; excluding zeros yields delta=.625.
        x = np.r_[np.full(200,4.),4.125]
        self.assertFalse(blink_candidates(x).any())
        self.assertTrue(blink_candidates(x,delta=.1)[-1])
        self.assertFalse(blink_candidates(np.ones(100)).any())
        self.assertTrue(blink_candidates(np.array([np.nan,0.])).all())

    def test_duration_filter_after_merging(self):
        config = replace(PupilConfig(),mask_margin_s=0.)
        t = np.arange(300,dtype=np.int64)*5000
        x = np.full(300,4.)
        x[20:26] = np.nan
        x[27:33] = np.nan
        expected = np.zeros(300,bool)
        expected[20:33] = True
        np.testing.assert_array_equal(blink_mask(x,t,config),expected)
        x = np.full(300,4.)
        x[20:26] = x[28:34] = np.nan
        self.assertFalse(blink_mask(x,t,config).any())

    def test_long_and_short_pupil_loss_remain_invalid(self):
        config = replace(PupilConfig(),mask_margin_s=0.)
        t = np.arange(300)*.005
        x = np.full(300,4.)
        x[10] = 0
        x[50:160] = np.nan
        x[200] = 10.
        expected = ~np.isfinite(x)|(x<1)|(x>9)
        np.testing.assert_array_equal(artefact_mask(t,x,config),expected)

    def test_padding_applies_to_original_invalid_mask(self):
        t = np.arange(100)*.005
        x = np.full(100,4.)
        x[50] = np.nan
        config = PupilConfig()
        r = int(np.ceil(config.mask_margin_s/np.median(np.diff(t))))
        expected = np.zeros(100,bool)
        expected[50-r:51+r] = True
        np.testing.assert_array_equal(artefact_mask(t,x,config),expected)


if __name__=="__main__":
    unittest.main()

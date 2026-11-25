"""Synthetic blink ground-truth accounting and detector parity."""
import unittest
import numpy as np

from starting_notebooks.pupillometry.config import PupilConfig
from starting_notebooks.pupillometry.processing.masking import artefact_mask
from starting_notebooks.pupillometry.blink_synthetic import counts,synthesize,masks


class SyntheticBlinkTests(unittest.TestCase):
    def test_exact_and_missed_intervals(self):
        truth = np.zeros(40,bool)
        truth[5:10] = truth[20:25] = True
        exact = counts(truth,truth,100)
        self.assertEqual((exact["tp"],exact["fp"],exact["fn"]),(10,0,0))
        self.assertEqual(exact["matched_events"],2)
        self.assertEqual(exact["onset_abs_ms"],0.)
        empty = counts(truth,np.zeros_like(truth),100)
        self.assertEqual(empty["matched_events"],0)
        self.assertEqual(empty["fn"],10)

    def test_fragmentation_and_iou(self):
        truth = np.zeros(40,bool)
        truth[10:20] = True
        pred = np.zeros_like(truth)
        pred[10:14] = pred[15:20] = True
        row = counts(truth,pred,100)
        self.assertEqual(row["matched_events"],1)
        self.assertEqual(row["predicted_events"],2)
        self.assertEqual(row["overlap_events"],1)
        self.assertAlmostEqual(row["event_iou_sum"],.5)
        self.assertEqual(row["onset_abs_ms"],50.)

    def test_negative_exposure(self):
        truth = np.zeros(100,bool)
        pred = truth.copy()
        pred[10:20] = True
        row = counts(truth,pred,100)
        self.assertEqual(row["negative_trace_false_events"],1)
        self.assertAlmostEqual(row["negative_trace_minutes"],1/60)
        self.assertEqual(row["fp"],10)

    def test_generation_and_current_mask_parity(self):
        for scenario in ("complete","partial","clean_control","smooth_control","spike_control"):
            t,x,truth = synthesize(200,100,.6,.01,scenario,np.random.default_rng(3))
            self.assertEqual(int(truth.sum()),40 if scenario in ("complete","partial") else 0)
            self.assertEqual(bool(np.isnan(x).any()),scenario=="complete")
            cfg = PupilConfig()
            result = masks(t,x,cfg)
            np.testing.assert_array_equal(result["current_mask"],artefact_mask(t,x,cfg))
            self.assertTrue(all(p.dtype==bool and p.shape==truth.shape for p in result.values()))


if __name__=="__main__":
    unittest.main()

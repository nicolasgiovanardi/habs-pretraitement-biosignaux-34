"""Synthetic invariants for masking, retention, injections and timebase."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

import process
from starting_notebooks.pupillometry.batch import run_batch
from starting_notebooks.pupillometry.config import PupilConfig
from starting_notebooks.pupillometry.data.loader import (
    estimated_timestamps, read_record_map, channel_indices, channel_label_matches)
from starting_notebooks.pupillometry.processing.pipeline import clean_eye
from starting_notebooks.pupillometry.processing.robust import curvature_error, signed_innovation
from starting_notebooks.pupillometry.validation.budgets import compare_budgets
from starting_notebooks.pupillometry.validation.injections import injection_rows
from starting_notebooks.pupillometry.validation.run import run
from starting_notebooks.pupillometry.validation.summary import summarize
from starting_notebooks.pupillometry.validation.ratings import score


class ProcessingTests(unittest.TestCase):
    def test_curvature_vanishes_on_linear_signal_irregular_time(self):
        t = np.array([0., .1, .25, .31, .6])
        x = 4. + 2. * t
        np.testing.assert_allclose(curvature_error(t, x)[1:-1], 0, atol=1e-14)

    def test_signed_innovation_matches_interpolation_on_irregular_grid(self):
        t = np.array([0., .1, .25, .31, .6])
        x = np.array([4.0, 4.1, 4.8, 4.2, 4.5])
        w = (t[1:-1] - t[:-2]) / (t[2:] - t[:-2])
        expected = x[1:-1] - (x[:-2] + w * (x[2:] - x[:-2]))
        observed = signed_innovation(t, x)
        np.testing.assert_allclose(observed[1:-1], expected)
        self.assertTrue(np.isnan(observed[0]))
        self.assertTrue(np.isnan(observed[-1]))
        np.testing.assert_allclose(curvature_error(t, x)[1:-1], np.abs(expected))

    def test_signed_innovation_propagates_missing_neighbors(self):
        t = np.arange(9, dtype=float) / 100
        x = np.full(9, 4.)
        x[4] = np.nan
        innovation = signed_innovation(t, x)
        self.assertTrue(np.isnan(innovation[3:6]).all())
        self.assertTrue(np.isfinite(innovation[1:3]).all())
        self.assertTrue(np.isfinite(innovation[6:8]).all())

    def test_curvature_finds_single_spike_not_linear_trend(self):
        t = np.arange(21, dtype=float) / 100
        x = 4. + .4*t
        x[10] += .6
        residual = curvature_error(t, x)
        self.assertGreater(residual[10], .5)
        self.assertTrue(np.isnan(residual[0]))
        self.assertLess(residual[4], 1e-10)

    def test_clean_eye_checks_monotonic_timestamps(self):
        t = np.array([0., .1, .1, .2])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            clean_eye(t, np.array([4., 4., 4., 4.]), "mask_curvature", PupilConfig())

    def test_matched_retention_both_scopes(self):
        t = np.arange(600, dtype=float) * .01
        x = 4 + .03*np.sin(t*4) + .5*(np.arange(600) % 17 == 0)
        base = np.zeros(len(x), dtype=bool)
        base[240] = True
        rows = pd.DataFrame(compare_budgets(t, x, base, PupilConfig(),
                                            np.random.default_rng(14)))
        self.assertEqual(set(rows.scope), {"common_triples", "all_valid"})
        self.assertTrue(rows.feasible.all())
        self.assertEqual(len(rows), 18)
        for (scope, target), frame in rows.groupby(["scope", "target"]):
            self.assertEqual(frame.retained.nunique(), 1)
            self.assertEqual(frame.retained.iloc[0], round(len(x)*target/100))
            self.assertEqual(frame.method.nunique(), 3)
        sizes = rows.groupby("scope").candidate_count.first()
        self.assertGreater(sizes["all_valid"], sizes["common_triples"])

    def test_injections_report_new_and_existing_rejections(self):
        t = np.arange(3000, dtype=float) / 100
        x = 4 + .001*np.sin(t)
        masks = {k: np.zeros(len(x), dtype=bool)
                 for k in ("mask_only", "mask_curvature", "mask_speed_mad", "mask_size_zscore")}
        rows = pd.DataFrame(injection_rows(t, x, masks, PupilConfig(),
                                           np.random.default_rng(2)))
        self.assertFalse(rows.empty)
        self.assertEqual(set(rows.kind), {"spike", "step", "step_long", "dilation"})
        self.assertEqual(set(rows.context), {"clean"})
        self.assertTrue((rows.newly_detected <= rows.detected).all())
        self.assertTrue((rows.newly_centre_lost <= rows.centre_lost).all())

    def test_timebase_reports_grid_discrepancy_not_acquisition_error(self):
        t, rate, drift = estimated_timestamps(2., 11., 1001, 100.)
        self.assertEqual(len(t), 1001)
        self.assertAlmostEqual(rate, 1000/9)
        self.assertAlmostEqual(drift, 1.)
        with self.assertRaisesRegex(ValueError, "Invalid export timebase"):
            estimated_timestamps(3, 2, 10, 100)

    def test_standalone_eye_record_map_helpers(self):
        with TemporaryDirectory() as tmp:
            bdf = Path(tmp) / "P001_day-1_task-artefact_multimodal.bdf"
            bdf.with_suffix(".record_map").write_text('{"stream_map": {"one": {}}}')
            self.assertIn("stream_map", read_record_map(bdf))
            self.assertEqual(channel_indices({"channel_ranges": [4, 6]}), [4, 5, 6])
            self.assertEqual(channel_indices({"channel_indices": [2, 7]}), [2, 7])
            self.assertTrue(channel_label_matches("pupildiameter_left", "pupildiameter_le"))
            self.assertFalse(channel_label_matches("wrong", "pupildiameter_le"))

    def test_bad_dispatch_mode_rejected(self):
        with patch.object(process, "RUN", "validaton"):
            with self.assertRaisesRegex(ValueError, "Unknown HABS RUN"):
                process.process(Path("sample"), Path("out"))

    def test_negative_timebase_tolerance_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
            run("sample", "out/test", max_rate_discrepancy_pct=-.5)


class LeanBatchTests(unittest.TestCase):
    def test_batch_writes_only_recording_and_eye_quality_tables(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            output = root / "results"
            path = data / "CURATED" / "P001" / "P001_day-1_task-artefact_multimodal.bdf"
            summary = {
                "recording": path.stem, "participant": "P001",
                "task": "artefact", "pipeline": "mask_only",
                "eye": "left", "observed_retention_pct": 98.,
            }
            inventory = {
                "participant": "P001", "day": 1, "task": "artefact",
                "recording": path.stem, "samples": 1000,
            }
            with patch("starting_notebooks.pupillometry.batch.discover_recordings",
                       return_value=[path]), patch(
                "starting_notebooks.pupillometry.batch._safe_evaluate",
                return_value=((inventory, [summary]), None)):
                meta = run_batch(data, output, n_jobs=1)
            self.assertEqual(meta["processed_recordings"], 1)
            self.assertEqual(
                pd.read_csv(output / "quality_by_recording_eye.csv").pipeline.tolist(),
                ["mask_only"])
            self.assertTrue((output / "recordings.csv").is_file())
            self.assertTrue((output / "processing_errors.csv").is_file())
            self.assertFalse((output / "reconstruction_errors.csv").exists())
            self.assertFalse((output / "quality_by_trial_eye.csv").exists())

    def test_batch_rejects_output_inside_source(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "outside the input"):
                run_batch(root, root / "out")


class ReportingTests(unittest.TestCase):
    def test_scope_specific_summaries_do_not_pool_comparisons(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            budget = []
            for scope in ("common_triples", "all_valid"):
                for target in (97, 98, 99):
                    for participant in ("P100", "P101"):
                        for method, count in (("curvature", 6), ("speed", 4), ("size", 2)):
                            budget.append(dict(
                                participant=participant, recording=participant+"_day-1_task-video_multimodal",
                                eye="left", scope=scope, target=target, method=method,
                                feasible=True, retained=target, covered_jump_episodes=count,
                                raw_jump_episodes=10))
            pd.DataFrame(budget).to_csv(folder/"budgets.csv", index=False)
            injections = []
            for context in ("clean", "challenging"):
                for kind in ("spike", "step_long"):
                    for method in ("curvature", "speed", "size"):
                        injections.append(dict(
                            context=context, kind=kind, method=method, events=2,
                            detected=1, newly_detected=1, centre_lost=1,
                            newly_centre_lost=1, affected_samples=4,
                            affected_rejected=2, newly_affected_rejected=2,
                            neighbour_samples=4, neighbour_lost=0,
                            newly_neighbour_lost=0))
            pd.DataFrame(injections).to_csv(folder/"injections.csv", index=False)
            summarize(folder)
            result = pd.read_csv(folder/"retention_curve.csv")
            self.assertEqual(set(result.scope), {"common_triples", "all_valid"})
            self.assertEqual(len(result), 18)
            self.assertTrue((folder/"retention_curve_all_valid.png").is_file())

    def test_review_requires_agreement_to_create_adjudicated_cases(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            pd.DataFrame({
                "case": ["W001", "W002", "W003", "W004"],
                "group": [0, 1, 2, 3],
            }).to_csv(folder/"private_review_key.csv", index=False)
            a = folder/"a.csv"
            b = folder/"b.csv"
            pd.DataFrame({
                "case": ["W004", "W001", "W002", "W003"],
                "rating": ["likely artefact", "plausible signal",
                           "likely artefact", "uncertain"],
            }).to_csv(a, index=False)
            pd.DataFrame({
                "case": ["W001", "W002", "W003", "W004"],
                "rating": ["plausible signal", "plausible signal",
                           "uncertain", "likely artefact"],
            }).to_csv(b, index=False)
            score(folder, [a, b])
            consensus = pd.read_csv(folder/"review_consensus.csv")
            self.assertEqual(consensus.loc[consensus.case.eq("W002"), "consensus"].item(),
                             "disagreement")
            self.assertEqual(consensus.adjudicated.sum(), 2)
            self.assertTrue((folder/"review_method_descriptives.csv").is_file())
            bad = folder/"bad.csv"
            pd.DataFrame({"case": ["W001"]*4,
                          "rating": ["uncertain"]*4}).to_csv(bad, index=False)
            with self.assertRaises(ValueError):
                score(folder, [bad, b])


if __name__ == "__main__":
    unittest.main()

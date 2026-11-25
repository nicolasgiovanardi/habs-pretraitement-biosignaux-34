"""Efficiency benchmark tests: pairing and accounting, not machine speed."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.pupillometry.config import BENCHMARK_PIPELINES, BATCH_PIPELINES, PupilConfig
from src.pupillometry.config import REFERENCE_CONFIG
from src.experiments.efficiency import benchmark_frame, recording_order, summarize_real, summarize_scaling, synthetic_frame, panel_fingerprint, curvature_pairwise, scaling_pairwise


class EfficiencyTests(unittest.TestCase):
    def test_all_methods_paired_and_input_unchanged(self):
        frame = synthetic_frame(300)
        before = frame.copy(deep=True)
        calls = []
        def fake_clean(f, method, config):
            calls.append(method)
            return f.copy()
        rows = pd.DataFrame(benchmark_frame(frame, PupilConfig(), np.random.default_rng(42),
                                           repeats=2, memory=True, cleaner=fake_clean))
        pd.testing.assert_frame_equal(frame, before)
        self.assertEqual(len(calls), 4*len(BATCH_PIPELINES))
        self.assertEqual(len(rows), 2*len(BATCH_PIPELINES))
        self.assertTrue(rows.groupby("repeat").method.nunique().eq(len(BATCH_PIPELINES)).all())
        self.assertTrue(rows.wall_ns.gt(0).all())
        self.assertTrue(rows.peak_traced_bytes.ge(0).all())
        self.assertTrue(rows.eye_samples.eq(600).all())

    def test_speedup_direction_and_participant_aggregation(self):
        rows = []
        for person, recording, n in (("P1", "r1", 100), ("P1", "r2", 100), ("P2", "r3", 200)):
            for method in BATCH_PIPELINES:
                factor = 1 if method == "mask_curvature" else 2
                for repeat in range(3):
                    rows.append(dict(participant=person, recording=recording, method=method,
                                     repeat=repeat, wall_ns=n*factor, cpu_ns=n*factor,
                                     eye_samples=2*n, observed_samples=2*n,
                                     retained_samples=2*n, peak_traced_bytes=n))
        summary, _, paired = summarize_real(pd.DataFrame(rows), bootstrap=50)
        self.assertEqual(len(paired), 2*len(BATCH_PIPELINES))
        others = summary[summary.method.ne("mask_curvature")]
        np.testing.assert_allclose(others.curvature_speedup_geomean, 2.)
        np.testing.assert_allclose(others.curvature_speedup_ci_low, 2.)
        np.testing.assert_allclose(others.curvature_speedup_ci_high, 2.)
        self.assertTrue(others.curvature_faster_participants.eq(2).all())
        with self.assertRaises(ValueError):
            summarize_real(pd.DataFrame(rows[:-3]), bootstrap=50)

    def test_linear_synthetic_timing_has_unit_slope(self):
        rows = [dict(n_rows=n, method=m, wall_ns=n*10, cpu_ns=n*10,
                     eye_samples=2*n, observed_samples=2*n, retained_samples=2*n,
                     peak_traced_bytes=n)
                for n in (100, 1000, 10000) for m in BATCH_PIPELINES]
        table, slopes = summarize_scaling(pd.DataFrame(rows))
        self.assertEqual(len(table), 3*len(BATCH_PIPELINES))
        np.testing.assert_allclose(slopes.empirical_loglog_slope, 1.)

    def test_recording_order_balances_participants(self):
        paths = [Path(f"CURATED/P{i}/r{j}.bdf") for i in range(3) for j in range(2)]
        a = recording_order(paths, np.random.default_rng(9))
        b = recording_order(paths, np.random.default_rng(9))
        self.assertEqual(a, b)
        self.assertEqual(len({p.parent.name for p in a[:3]}), 3)
        self.assertEqual(set(a), set(paths))

    def test_panel_fingerprint_is_order_independent(self):
        rows = pd.DataFrame([
            dict(participant="P1", recording=r, method="mask_curvature",
                 eye_samples=200, observed_samples=200)
            for r in ("r1", "r2")
        ])
        self.assertEqual(panel_fingerprint(rows), panel_fingerprint(rows.iloc[::-1]))

    def test_adaptive_pairwise_reference_and_smoke(self):
        config = REFERENCE_CONFIG
        self.assertEqual(config.curvature_mad_multiplier, 8.)
        rows = benchmark_frame(synthetic_frame(1000), config, np.random.default_rng(42),
                               repeats=1, memory=False, methods=BENCHMARK_PIPELINES)
        self.assertEqual({r["method"] for r in rows}, set(BENCHMARK_PIPELINES))
        self.assertTrue(all(r["wall_ns"] > 0 for r in rows))
        artificial = pd.DataFrame([
            dict(participant=p, recording=p, method=m,
                 wall_ns=100 if m=="mask_curvature_mad" else 200, cpu_ns=100,
                 eye_samples=200, observed_samples=200, retained_samples=200,
                 peak_traced_bytes=100)
            for p in ("P1","P2") for m in BENCHMARK_PIPELINES])
        _, medians, _ = summarize_real(artificial, bootstrap=20, methods=BENCHMARK_PIPELINES)
        pairs = curvature_pairwise(medians, bootstrap=20)
        self.assertEqual(len(pairs), 3*(len(BENCHMARK_PIPELINES)-1))
        mad = pairs[pairs.reference.eq("mask_curvature_mad")]
        np.testing.assert_allclose(mad.speedup_geomean, 2.)
        scaling = pd.DataFrame(dict(n_rows=[100]*len(BENCHMARK_PIPELINES),
                                    method=BENCHMARK_PIPELINES,
                                    wall_ns=[100 if m=="mask_curvature_mad" else 200
                                             for m in BENCHMARK_PIPELINES]))
        self.assertEqual(len(scaling_pairwise(scaling)), len(pairs))

    def test_production_methods_smoke(self):
        rows = benchmark_frame(synthetic_frame(1000), PupilConfig(),
                               np.random.default_rng(42), repeats=1, memory=False)
        self.assertEqual({r["method"] for r in rows}, set(BATCH_PIPELINES))
        self.assertTrue(all(r["wall_ns"] > 0 for r in rows))


if __name__ == "__main__":
    unittest.main()

"""Synthetic geometry invariants and nine-method denominator tests."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

from starting_notebooks.pupillometry.config import BATCH_PIPELINES
from starting_notebooks.pupillometry.data.loader import recording_metadata
from starting_notebooks.pupillometry.geometry import (
    geometry_features, geometry_rows, summarize_geometry, FEATURE_COLUMNS,
    REJECTION_COLUMNS, MAP_COLUMNS,
)


class PupilGeometryTests(unittest.TestCase):
    def setUp(self):
        n = 401
        t = np.linspace(0, 4., n)
        x = np.linspace(-100., 100., n)
        y = 35*np.sin(2*np.pi*t/4.)
        self.frame = pd.DataFrame({
            "time_s": t, "gaze_x": x, "gaze_y": y,
            "pupildiameter_left": 4. + .0008*x,
            "pupildiameter_right": 3.9 + .0005*x,
        })
        for eye in ("left", "right"):
            for i, label in enumerate("xyz"):
                self.frame[f"eyeballcenter{label}_{eye}"] = (
                    10. + x/100. if i == 0 else np.ones(n)*i)
                self.frame[f"opticalaxis{label}_{eye}"] = (
                    .02*x/100. if i == 0 else (np.ones(n) if i == 2
                                               else np.zeros(n)))
        self.recording = SimpleNamespace(
            samples=self.frame, participant="P001", task="artefact",
            path=Path("P001_day-1_task-artefact_multimodal.bdf"),
        )

    def test_geometry_features_are_relative_and_valid(self):
        g = geometry_features(self.frame)
        self.assertAlmostEqual(g.axis_deflection_left_deg.iloc[200], 0., places=6)
        self.assertAlmostEqual(g.center_displacement_left_mm.iloc[200], 0., places=6)
        self.assertAlmostEqual(g.gaze_eccentricity_px.iloc[200], 0., places=6)
        self.assertGreater(g.axis_deflection_left_deg.iloc[0], 0.)
        self.assertGreater(g.center_displacement_left_mm.iloc[0], 0.)

    def test_nine_methods_share_bin_denominator(self):
        n = len(self.frame)
        kept = {method: {eye: np.ones(n, dtype=bool) for eye in
                         ("left", "right")} for method in BATCH_PIPELINES}
        kept["mask_curvature"]["left"][:40] = False
        features, masks, maps = geometry_rows(self.recording, kept)
        self.assertEqual(len(features), 10)
        self.assertEqual({r["method"] for r in masks}, set(BATCH_PIPELINES))
        raw = [r for r in masks if r["method"] == "raw"]
        self.assertTrue(all(row["rejected_samples"] == 0 for row in raw))
        for row in masks:
            self.assertEqual(row["observed_samples"],
                             row["retained_samples"]+row["rejected_samples"])
        self.assertTrue(maps)
        self.assertTrue(any(r["spearman_rho"] > .95 for r in features
                            if r["feature"] == "gaze_x"))

    def test_missing_geometry_is_explicit(self):
        only_pupil = self.frame[["time_s", "pupildiameter_left",
                                 "pupildiameter_right"]]
        g = geometry_features(only_pupil)
        self.assertTrue(g.gaze_eccentricity_px.isna().all())
        self.assertTrue(g.axis_deflection_left_deg.isna().all())

    def test_sample_record_map_has_16_oculometry_channels(self):
        path = Path("sample/CURATED/P001/"
                    "P001_day-1_task-artefact_multimodal.bdf")
        _, _, _, correction, _ = recording_metadata(path)
        labels = {item["name"]: item["units"] for item in correction["Channels"]}
        self.assertEqual(len(labels), 16)
        self.assertEqual(labels["gaze_x"], "pixel")
        self.assertEqual(labels["pupildiameter_left"], "mm")
        self.assertEqual(labels["eyeballcenterx_right"], "mm")
        self.assertEqual(labels["opticalaxisz_left"], "unitless")
        self.assertAlmostEqual(float(correction["EffectiveSamplingFrequency"]),
                               166.35764886442277)

    def test_participant_balancing_is_not_pooled_weighting(self):
        with TemporaryDirectory() as d:
            pd.DataFrame([
                dict(participant="P001", method="mask_curvature",
                     gaze_bin=0, observed_samples=100, rejected_samples=50),
                dict(participant="P002", method="mask_curvature",
                     gaze_bin=0, observed_samples=1000, rejected_samples=100),
            ]).to_csv(Path(d)/"geometry_rejection.csv", index=False)
            pd.DataFrame([dict(participant="P001", eye="left",
                               feature="gaze_x", spearman_rho=.2)]
                         ).to_csv(Path(d)/"geometry_features.csv", index=False)
            comparison = summarize_geometry(d).iloc[0]
            self.assertAlmostEqual(comparison.rejected_pct_participant_mean, 30.)
            self.assertAlmostEqual(comparison.rejected_pct_pooled, 150/1100*100)
            self.assertEqual(comparison.participants, 2)

    def test_geometry_summary_empty_bins(self):
        with TemporaryDirectory() as d:
            pd.DataFrame(columns=REJECTION_COLUMNS).to_csv(
                Path(d)/"geometry_rejection.csv", index=False)
            pd.DataFrame(columns=FEATURE_COLUMNS).to_csv(
                Path(d)/"geometry_features.csv", index=False)
            result = summarize_geometry(d)
            self.assertTrue(result.empty)
            self.assertTrue((Path(d)/"geometry_analysis.md").is_file())

    def test_bad_mask_shape_fails(self):
        n = len(self.frame)
        kept = {method: {eye: np.ones(n, bool) for eye in ("left", "right")}
                for method in BATCH_PIPELINES}
        kept["mask_only"]["right"] = np.ones(n-1, bool)
        with self.assertRaises(ValueError):
            geometry_rows(self.recording, kept)


if __name__ == "__main__":
    unittest.main()

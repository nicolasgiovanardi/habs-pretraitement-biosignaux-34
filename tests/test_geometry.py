"""Synthetic checks for timebase-aware gaze geometry diagnostics and plotting."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from starting_notebooks.pupillometry.geometry import (
    geometry_features, descriptive_rows, blocked_geometry_association,
    gaze_binned_rows, metadata_events, event_geometry_rows,
    method_geometry_rows,
)
from starting_notebooks.pupillometry.geometry_report import evaluate_recording, run
from starting_notebooks.pupillometry.geometry_plots import (
    plot_timeline, plot_gaze_maps, plot_axis_dependence,
    plot_mask_comparison, plot_event_windows, plot_method_geometry,
)


def fake_recording(folder, count=2500):
    t = np.arange(count, dtype=float) / 100
    gx = 850 + 90*np.sin(1.3*t)
    gy = 500 + 130*np.cos(1.7*t)
    s = 4 + .001*(gx - 850) + .003*np.sin(.2*t)
    f = pd.DataFrame({
        "time_s": t, "gaze_x": gx, "gaze_y": gy,
        "pupildiameter_left": s + .12,
        "pupildiameter_right": s - .11,
    })
    for eye, sign in (("left", 1), ("right", -1)):
        f[f"opticalaxisx_{eye}"] = .02*np.sin(t) * sign
        f[f"opticalaxisy_{eye}"] = .02*np.cos(t)
        f[f"opticalaxisz_{eye}"] = 1.
        f[f"eyeballcenterx_{eye}"] = 25*sign + .02*np.sin(t)
        f[f"eyeballcentery_{eye}"] = .03*np.cos(t)
        f[f"eyeballcenterz_{eye}"] = 55 + .02*np.cos(2*t)
    data = folder / "P001_day-1_task-artefact_multimodal.bdf"
    data.touch()
    metadata = {
        "dataset_export": {
            "segments": {"artefact": {"metadata_time_origin_s": 100.}}
        },
        "events": [{
            "marker_id": 17, "onset_s": 103., "duration_s": 5.,
            "trial_type": "artefact", "instruction_text": "eye movement"
        }],
    }
    (folder/"P001_day-1_metadata.json").write_text(json.dumps(metadata))
    info = {
        "effective_rate_hz": 100.,
        "reconstructed_rate_hz": 100.,
        "rate_discrepancy_percent": 0., "timebase_grid_drift_s": 0.,
        "timestamp_source": "synthetic test",
    }
    return SimpleNamespace(path=data, samples=f, participant="P001", day=1,
                           task="artefact", events=pd.DataFrame(), info=info)


def cleaned_frame(rec):
    f = rec.samples.copy()
    f["left_flagged"] = False
    f["right_flagged"] = False
    f["left_interpolated"] = False
    f["right_interpolated"] = False
    f["pupil_mean_mm"] = (f.pupildiameter_left + f.pupildiameter_right)/2
    return f


class GeometryTests(unittest.TestCase):
    def test_axis_deflection_is_relative_not_absolute(self):
        with TemporaryDirectory() as tmp:
            rec = fake_recording(Path(tmp))
            feat = geometry_features(rec.samples)
            self.assertTrue(np.isfinite(feat.axis_deflection_left_deg).all())
            self.assertTrue((feat.axis_deflection_left_deg >= 0).all())
            self.assertLess(float(np.nanmax(feat.axis_deflection_right_deg)), 10)
            self.assertTrue((feat.center_displacement_left_mm >= 0).all())
            self.assertTrue((feat.gaze_eccentricity_px >= 0).all())

    def test_bad_time_grid_rejected(self):
        with TemporaryDirectory() as tmp:
            rec = fake_recording(Path(tmp))
            rec.samples.loc[40, "time_s"] = rec.samples.time_s.iloc[39]
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                geometry_features(rec.samples)

    def test_blocked_regression_detects_noncausal_geometry_association(self):
        with TemporaryDirectory() as tmp:
            rec = fake_recording(Path(tmp))
            feature = geometry_features(rec.samples)
            result = blocked_geometry_association(
                rec.samples.time_s.to_numpy(),
                rec.samples.pupildiameter_left.to_numpy(),
                feature, "left", np.ones(len(rec.samples), dtype=bool))
            self.assertGreater(result["evaluated_samples"], 1500)
            self.assertGreater(result["mse_reduction_pct"], 50.)

    def test_gaze_bins_and_missingness_use_correct_denominators(self):
        with TemporaryDirectory() as tmp:
            rec = fake_recording(Path(tmp))
            cleaned = cleaned_frame(rec)
            cleaned.loc[:60, "left_flagged"] = True
            feat = geometry_features(rec.samples)
            binned = gaze_binned_rows(rec, feat, cleaned, bins=5, min_count=10)
            self.assertTrue(binned)
            self.assertLess(
                sum(row["retained_with_gaze"] for row in binned if row["eye"]=="left"),
                sum(row["total_with_gaze"] for row in binned if row["eye"]=="left"))
            self.assertTrue(all(0 <= row["retained_fraction"] <= 1 for row in binned))

    def test_events_are_shifted_from_canonical_to_segment_time(self):
        with TemporaryDirectory() as tmp:
            rec = fake_recording(Path(tmp))
            events = metadata_events(rec)
            self.assertEqual(len(events), 1)
            self.assertAlmostEqual(events[0]["onset_s"], 3.)
            rows = event_geometry_rows(rec, geometry_features(rec.samples),
                                       cleaned_frame(rec), events)
            self.assertEqual(rows[0]["marker"], 17)
            self.assertGreater(rows[0]["samples"], 400)

    def test_raw_method_is_never_counted_as_rejection(self):
        with TemporaryDirectory() as tmp:
            rec = fake_recording(Path(tmp))
            raw = cleaned_frame(rec)
            raw["left_flagged"] = True  # diagnostic flags, but raw values unchanged
            masked = cleaned_frame(rec)
            masked.loc[100:150, "pupildiameter_left"] = np.nan
            out = method_geometry_rows(
                rec, geometry_features(rec.samples), {"raw": raw, "masked": masked})
            self.assertEqual(sum(row["rejected_observed"] for row in out if row["method"]=="raw"), 0)
            self.assertGreater(sum(row["rejected_observed"] for row in out if row["method"]=="masked"), 0)

    def test_render_diagnostic_figures(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = fake_recording(root)
            clean = cleaned_frame(rec)
            features = geometry_features(rec.samples)
            events = metadata_events(rec)
            plot_timeline(rec, features, events, root/"timeline.png")
            self.assertTrue(plot_gaze_maps(
                pd.DataFrame(gaze_binned_rows(rec, features, clean, bins=6, min_count=5)),
                root/"maps.png"))
            plot_axis_dependence(rec, features, clean, root/"axis.png")
            self.assertTrue(plot_mask_comparison(
                rec, {"raw": clean, "mask_only": clean}, events, root/"masks.png"))
            self.assertTrue(plot_event_windows(rec, features, events, root/"events.png"))
            med = pd.DataFrame(method_geometry_rows(
                rec, features, {"raw": clean, "mask_only": clean}))
            self.assertTrue(plot_method_geometry(med, root/"method_geometry.png"))
            for p in ("timeline", "maps", "axis", "masks", "events", "method_geometry"):
                self.assertGreater((root/f"{p}.png").stat().st_size, 1000)

    @patch("starting_notebooks.pupillometry.geometry_report.clean_pupil")
    def test_full_report_without_real_bdf(self, cleaner):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root/"dataset"
            input_dir.mkdir()
            rec = fake_recording(input_dir)
            cleaner.side_effect = lambda samples, method, config: cleaned_frame(rec)
            with patch("starting_notebooks.pupillometry.geometry_report.discover_recordings",
                       return_value=[rec.path]), patch(
                "starting_notebooks.pupillometry.geometry_report.load_pupil_recording",
                return_value=rec):
                result = run(input_dir, root/"out", max_recordings=1, max_plots=0)
            self.assertEqual(result["processed"], 1)
            for name in ("geometry_correlations", "blocked_geometry_association",
                         "gaze_maps", "events_geometry", "method_geometry",
                         "method_overview", "recording_timebases"):
                self.assertTrue((root/"out"/f"{name}.csv").is_file())
            self.assertEqual(
                pd.read_csv(root/"out"/"method_overview.csv").method.nunique(), 10)


if __name__ == "__main__":
    unittest.main()

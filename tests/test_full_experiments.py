"""Orchestration tests; no real BDF recordings or benchmark timings required."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.pupillometry.experiments.full_experiments import run

ROOT = "src.pupillometry."
TARGETS = {
    "blink": "experiments.blink_synthetic.run",
    "study": "experiments.study.run_study",
    "validation": "validation.run.run",
    "summary": "validation.summary.summarize",
    "geometry": "diagnostics.geometry_report.run",
    "curvature": "experiments.curvature_experiments.run_curvature_experiments",
    "adaptive": "experiments.adaptive_experiments.run",
    "joint": "experiments.joint_curvature.run",
    "robustness": "experiments.joint_robustness.run",
    "efficiency": "benchmarks.efficiency.run_benchmark",
    "external": "experiments.external_validation.run",
    "uncertainty": "evaluation.uncertainty.run",
}


class FullSuiteTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root/"data"
        self.data.mkdir()
        self.out = self.root/"results"
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.mocks = {key: stack.enter_context(patch(ROOT+target,return_value={}))
                      for key,target in TARGETS.items()}
        self.mocks["joint"].return_value = {"selected_five_point_mad_multiplier":12.}

    def test_full_dependencies_and_calibrated_timing(self):
        result = run(self.data,self.out,n_jobs=2)
        self.assertEqual(result["status"],"completed")
        self.mocks["blink"].assert_called_once_with(self.out/"blink_synthetic",seed=42,repeats=4000)
        for name in TARGETS:
            if name=="external":
                self.mocks[name].assert_not_called()
            else:
                self.mocks[name].assert_called_once()
        kwargs = self.mocks["efficiency"].call_args.kwargs
        self.assertEqual(kwargs["max_recordings"],0)
        self.assertEqual(kwargs["five_point_mad_multiplier"],12.)
        self.mocks["robustness"].assert_called_once_with(self.data,self.out/"joint_robustness",
            joint_dir=self.out/"joint_curvature",n_jobs=2,seed=42,repeats=4000)
        self.assertTrue(kwargs["include_five_point"])
        self.assertEqual(result["stages"]["external_validation"]["status"],"skipped")
        self.assertEqual(self.mocks["uncertainty"].call_args.kwargs["adaptive_dir"],
                         self.out/"adaptive")
        self.assertTrue((self.out/"full_report.md").exists())
        self.assertEqual(json.loads((self.out/"full_manifest.json").read_text())["status"],
                         "completed")
        with self.assertRaises(ValueError):
            run(self.data,self.out)

    def test_no_feasible_mad_and_external(self):
        external = self.root/"external"/"manifest.json"
        external.parent.mkdir()
        external.write_text("{}")
        self.mocks["joint"].return_value = {"selected_five_point_mad_multiplier":None}
        result = run(self.data,self.out,external_manifest=external)
        kwargs = self.mocks["efficiency"].call_args.kwargs
        self.assertTrue(kwargs["include_five_point"])
        self.assertIsNone(kwargs["five_point_mad_multiplier"])
        self.assertIn("not included",result["five_point_mad_timing_status"])
        self.mocks["external"].assert_called_once_with(external,self.out/"external_validation",
                                                       n_jobs=12)
        self.assertEqual(self.mocks["uncertainty"].call_args.kwargs["external_dir"],
                         self.out/"external_validation")

    def test_failures_recorded_independent_stages_continue(self):
        self.mocks["validation"].side_effect = ValueError("validation test error")
        self.mocks["joint"].side_effect = RuntimeError("joint test error")
        self.mocks["adaptive"].side_effect = RuntimeError("adaptive test error")
        with self.assertRaisesRegex(RuntimeError,"Full suite incomplete"):
            run(self.data,self.out)
        self.mocks["summary"].assert_not_called()
        self.mocks["robustness"].assert_not_called()
        self.mocks["efficiency"].assert_called_once()
        self.assertIsNone(self.mocks["efficiency"].call_args.kwargs["five_point_mad_multiplier"])
        self.assertNotIn("adaptive_dir",self.mocks["uncertainty"].call_args.kwargs)
        manifest = json.loads((self.out/"full_manifest.json").read_text())
        self.assertEqual(manifest["status"],"incomplete")
        self.assertEqual(manifest["stages"]["validation_summary"]["status"],"skipped")
        self.assertEqual(manifest["stages"]["joint_curvature"]["error"],"joint test error")
        self.assertEqual(manifest["stages"]["uncertainty"]["status"],"completed")


if __name__=="__main__":
    unittest.main()

"""Paired, single-process benchmarks of the production pupil-masking pipelines."""
from .measurement import (
    benchmark_frame as benchmark_frame, panel_fingerprint as panel_fingerprint,
    recording_order as recording_order, synthetic_frame as synthetic_frame,
)
from .runner import run_benchmark as run_benchmark
from .summary import (
    curvature_pairwise as curvature_pairwise, scaling_pairwise as scaling_pairwise,
    summarize_real as summarize_real, summarize_scaling as summarize_scaling,
)

"""Curvature ablation and scaling experiments for HABS pupil preprocessing."""
from .common import THRESHOLDS_MM as THRESHOLDS_MM, split_participants as split_participants
from .morphology import (
    _aggregate_injections as _aggregate_injections, artifact_sensitivity_rows as artifact_sensitivity_rows,
    neighborhood_rows as neighborhood_rows,
)
from .perturbations import (
    _aggregate_noise as _aggregate_noise, noise_missingness_rows as noise_missingness_rows,
    sampling_rate_rows as sampling_rate_rows,
)
from .runner import run_curvature_experiments as run_curvature_experiments
from .thresholds import cohort_size_scaling as cohort_size_scaling
from src.pupillometry.curvature import local_linear_loo_score as local_linear_loo_score

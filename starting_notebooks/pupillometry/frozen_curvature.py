"""Frozen HABS-derived operating points for external validation and timing.

These historical operating points were selected under the old blink mask.
Version 2 freezes them as references with the corrected mask; their HABS
performance must be reevaluated. Never retune on an external cohort.
"""
from .config import PupilConfig

PROTOCOL_ID = "habs-curvature-three-point-v2"
MAD_MULTIPLIER = 8.0
QUANTILE_LEVEL = 0.977
FIXED_CUTOFF_MM = 0.293
MIN_SCORES = 40


def frozen_config():
    return PupilConfig(curvature_cutoff_mm=FIXED_CUTOFF_MM,
                       curvature_quantile=QUANTILE_LEVEL,
                       curvature_mad_multiplier=MAD_MULTIPLIER,
                       curvature_min_scores=MIN_SCORES)

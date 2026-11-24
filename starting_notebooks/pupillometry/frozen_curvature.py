"""Frozen HABS-derived operating points for external validation and timing.

These values were selected after examining HABS and must not be retuned on
an external evaluation cohort.
"""
from .config import PupilConfig

PROTOCOL_ID = "habs-curvature-three-point-v1"
MAD_MULTIPLIER = 8.0
QUANTILE_LEVEL = 0.977
FIXED_CUTOFF_MM = 0.293
MIN_SCORES = 40


def frozen_config():
    return PupilConfig(curvature_cutoff_mm=FIXED_CUTOFF_MM,
                       curvature_quantile=QUANTILE_LEVEL,
                       curvature_mad_multiplier=MAD_MULTIPLIER,
                       curvature_min_scores=MIN_SCORES)

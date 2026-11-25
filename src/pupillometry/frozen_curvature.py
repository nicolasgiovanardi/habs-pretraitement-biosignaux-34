"""Frozen reference settings for the joint comparison and timing.

The numerical references originate from the historical mask. The corrected
joint study evaluates them alongside the selected five-point quantile method.
"""
from .config import PupilConfig

MAD_MULTIPLIER = 8.0
QUANTILE_LEVEL = 0.977
FIXED_CUTOFF_MM = 0.293
MIN_SCORES = 40


def frozen_config():
    return PupilConfig(curvature_cutoff_mm=FIXED_CUTOFF_MM,
                       curvature_quantile=QUANTILE_LEVEL,
                       curvature_mad_multiplier=MAD_MULTIPLIER,
                       curvature_min_scores=MIN_SCORES)

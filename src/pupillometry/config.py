"""Settings for nine pupil-masking methods."""

from dataclasses import dataclass, field

BLINK_MASK_VERSION = "elapsed-gap-nonzero-diff-v2"


BATCH_PIPELINES = ("raw", "mask_only", "mask_speed_mad", "mask_size_zscore", "mask_curvature",
                   "mask_binocular_disagreement",
                   "mask_loess", "mask_kret_filter", "mask_moving_average")
AVAILABLE_PIPELINES = (*BATCH_PIPELINES, "mask_curvature_quantile", "mask_curvature_mad",
                       "mask_curvature5", "mask_curvature5_quantile", "mask_curvature5_mad")
BENCHMARK_PIPELINES = AVAILABLE_PIPELINES[:11]
CURVATURE_PIPELINES = tuple(m for m in AVAILABLE_PIPELINES if m.startswith("mask_curvature"))
CLEAR_METHOD = "mask_curvature5_quantile"
EYES = ("left", "right")


@dataclass(frozen=True)
class PupilConfig:
    # Exploratory settings, not thresholds validated for Neon or this dataset.
    diameter_min_mm: float = 1.0
    diameter_max_mm: float = 9.0
    blink_mask_version: str = field(default=BLINK_MASK_VERSION, init=False)
    blink_delta_mm: float | None = None
    blink_min_duration_s: float = 0.05
    blink_max_duration_s: float = 0.5
    blink_merge_gap_s: float = 0.005
    mask_margin_s: float = 0.02
    speed_mad_multiplier: float = 6.0  # Exploratory diagnostic, not a rejection rule.
    rejection_speed_mads: float = 16.0
    curvature_cutoff_mm: float = 0.293
    curvature_quantile: float = 0.977
    curvature_mad_multiplier: float = 6.0  # Exploratory until calibrated.
    curvature_min_scores: int = 40
    curvature5_mad_multiplier: float | None = None  # Requires independent calibration.
    binocular_sigma_floor_mm: float = 0.01
    binocular_min_dominance_mm: float = 0.03
    binocular_min_calibration_triples: int = 40
    disagreement_window_s: float = 1.0
    disagreement_sigma_multiplier: float = 6.0
    loess_span_s: float = 0.5
    loess_mad_multiplier: float = 6.0
    loess_floor_mm: float = 0.02
    kret_trend_mads: float = 16.0
    kret_trend_floor_mm: float = 0.02
    kret_gap_min_s: float = 0.075
    kret_edge_pad_s: float = 0.05
    kret_island_gap_s: float = 0.04
    kret_min_island_s: float = 0.05

    def __post_init__(self):
        from math import isfinite

        if self.blink_delta_mm is not None and (
                not isfinite(self.blink_delta_mm) or self.blink_delta_mm <= 0):
            raise ValueError("Blink delta must be finite and positive")
        if (not isfinite(self.blink_min_duration_s) or not isfinite(self.blink_max_duration_s)
                or not 0 <= self.blink_min_duration_s <= self.blink_max_duration_s
                or self.blink_max_duration_s <= 0):
            raise ValueError("Invalid blink duration range")
        for name in ("blink_merge_gap_s", "mask_margin_s"):
            if not isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not isfinite(self.speed_mad_multiplier) or self.speed_mad_multiplier <= 0:
            raise ValueError("Speed MAD multiplier must be finite and positive")
        if not isfinite(self.rejection_speed_mads) or self.rejection_speed_mads <= 0:
            raise ValueError("Rejection MAD multiplier must be finite and positive")
        if not isfinite(self.curvature_cutoff_mm) or self.curvature_cutoff_mm <= 0:
            raise ValueError("Curvature cutoff must be finite and positive")
        if not 0 < self.curvature_quantile < 1:
            raise ValueError("Curvature quantile must be in (0, 1)")
        if not isfinite(self.curvature_mad_multiplier) or self.curvature_mad_multiplier <= 0:
            raise ValueError("Curvature MAD multiplier must be finite and positive")
        if self.curvature5_mad_multiplier is not None and (
                not isfinite(self.curvature5_mad_multiplier) or self.curvature5_mad_multiplier <= 0):
            raise ValueError("Five-point MAD multiplier must be finite and positive")
        if not isinstance(self.curvature_min_scores, int) or self.curvature_min_scores < 1:
            raise ValueError("Curvature minimum score count must be a positive integer")
        if not isfinite(self.binocular_sigma_floor_mm) or self.binocular_sigma_floor_mm <= 0:
            raise ValueError("Binocular sigma floor must be finite and positive")
        if not isfinite(self.binocular_min_dominance_mm) or self.binocular_min_dominance_mm < 0:
            raise ValueError("Binocular dominance margin must be finite and nonnegative")
        if (not isinstance(self.binocular_min_calibration_triples, int)
                or self.binocular_min_calibration_triples < 3):
            raise ValueError("Binocular minimum calibration triples must be >= 3")
        for name in ("disagreement_window_s", "disagreement_sigma_multiplier",
                     "loess_span_s", "loess_mad_multiplier", "loess_floor_mm",
                     "kret_trend_mads", "kret_trend_floor_mm", "kret_gap_min_s",
                     "kret_edge_pad_s", "kret_island_gap_s", "kret_min_island_s"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


# Historical MAD comparator is frozen separately from generic defaults.
MAD_MULTIPLIER = 8.0
REFERENCE_CONFIG = PupilConfig(curvature_mad_multiplier=MAD_MULTIPLIER)

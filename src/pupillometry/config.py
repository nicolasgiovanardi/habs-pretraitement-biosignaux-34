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

        positive = (
            "speed_mad_multiplier", "rejection_speed_mads", "curvature_cutoff_mm",
            "curvature_mad_multiplier", "binocular_sigma_floor_mm",
            "disagreement_window_s", "disagreement_sigma_multiplier",
            "loess_span_s", "loess_mad_multiplier", "loess_floor_mm",
            "kret_trend_mads", "kret_trend_floor_mm", "kret_gap_min_s",
            "kret_edge_pad_s", "kret_island_gap_s", "kret_min_island_s",
        )
        optional = ("blink_delta_mm", "curvature5_mad_multiplier")
        for name in (*positive, *optional):
            value = getattr(self, name)
            if name in optional and value is None:
                continue
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("blink_merge_gap_s", "mask_margin_s", "binocular_min_dominance_mm"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not (isfinite(self.blink_min_duration_s) and isfinite(self.blink_max_duration_s)
                and 0 <= self.blink_min_duration_s <= self.blink_max_duration_s
                and self.blink_max_duration_s > 0):
            raise ValueError("Invalid blink duration range")
        if not 0 < self.curvature_quantile < 1:
            raise ValueError("Curvature quantile must be in (0, 1)")
        for name, minimum in (("curvature_min_scores", 1), ("binocular_min_calibration_triples", 3)):
            value = getattr(self, name)
            if not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")


# Historical MAD comparator is frozen separately from generic defaults.
MAD_MULTIPLIER = 8.0
REFERENCE_CONFIG = PupilConfig(curvature_mad_multiplier=MAD_MULTIPLIER)

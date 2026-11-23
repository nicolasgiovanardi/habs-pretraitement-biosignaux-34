"""Settings for pupil preprocessing and reconstruction evaluation."""

from dataclasses import asdict as config_dict, dataclass


PIPELINES = ("raw", "mask_only")
BATCH_PIPELINES = (*PIPELINES, "mask_speed_mad", "mask_size_zscore", "mask_curvature",
                   "mask_binocular_innovation", "mask_binocular_disagreement",
                   "mask_loess", "mask_kret_filter")
EYES = ("left", "right")


@dataclass(frozen=True)
class PupilConfig:
    # Exploratory settings, not thresholds validated for Neon or this dataset.
    diameter_min_mm: float = 1.0
    diameter_max_mm: float = 9.0
    blink_delta_mm: float | None = None
    blink_min_duration_s: float = 0.05
    blink_max_duration_s: float = 0.5
    blink_merge_gap_s: float = 0.005
    mask_margin_s: float = 0.02
    max_gap_s: float = 0.25
    speed_mad_multiplier: float = 6.0  # Exploratory diagnostic, not a rejection rule.
    max_trial_missing_fraction: float = 0.2  # Protocol choice, not a universal cutoff.
    rejection_speed_mads: float = 16.0
    curvature_cutoff_mm: float = 0.293
    # Binocular differential innovation: exploratory unsupervised within-recording scale.
    binocular_sigma_multiplier: float = 6.0
    binocular_sigma_floor_mm: float = 0.01
    binocular_min_dominance_mm: float = 0.03
    binocular_peak_ratio: float = 1.25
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

        if not isfinite(self.speed_mad_multiplier) or self.speed_mad_multiplier <= 0:
            raise ValueError("Speed MAD multiplier must be finite and positive")
        if not isfinite(self.rejection_speed_mads) or self.rejection_speed_mads <= 0:
            raise ValueError("Rejection MAD multiplier must be finite and positive")
        if not isfinite(self.curvature_cutoff_mm) or self.curvature_cutoff_mm <= 0:
            raise ValueError("Curvature cutoff must be finite and positive")
        if not isfinite(self.binocular_sigma_multiplier) or self.binocular_sigma_multiplier <= 0:
            raise ValueError("Binocular sigma multiplier must be finite and positive")
        if not isfinite(self.binocular_sigma_floor_mm) or self.binocular_sigma_floor_mm <= 0:
            raise ValueError("Binocular sigma floor must be finite and positive")
        if not isfinite(self.binocular_min_dominance_mm) or self.binocular_min_dominance_mm < 0:
            raise ValueError("Binocular dominance margin must be finite and nonnegative")
        if not isfinite(self.binocular_peak_ratio) or self.binocular_peak_ratio <= 1:
            raise ValueError("Binocular local-peak ratio must exceed one")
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
        if not 0 <= self.max_trial_missing_fraction <= 1:
            raise ValueError("Trial missing fraction must be between zero and one")


@dataclass(frozen=True)
class ReconstructionConfig:
    """Artificial-gap protocol, not a validated real-blink benchmark."""
    gap_durations_s: tuple[float, ...] = (0.05, 0.1, 0.2)
    max_gaps: int = 20
    seed: int = 42

    def __post_init__(self):
        from math import isfinite

        if not self.gap_durations_s or any(not isfinite(d) or d <= 0 for d in self.gap_durations_s):
            raise ValueError("Gap durations must be finite and positive")
        if len(set(self.gap_durations_s)) != len(self.gap_durations_s):
            raise ValueError("Gap durations must be distinct")
        if not isinstance(self.max_gaps, int) or self.max_gaps < 1:
            raise ValueError("max_gaps must be a positive integer")

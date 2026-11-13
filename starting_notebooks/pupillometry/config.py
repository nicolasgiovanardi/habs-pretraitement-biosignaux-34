"""Settings for pupil preprocessing and raw/processed mutual information."""

from dataclasses import asdict as config_dict, dataclass


PIPELINES = ("raw", "mask_only", "short_linear", "short_linear_lowpass")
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
    lowpass_hz: float = 4.0
    speed_mad_multiplier: float = 6.0  # Exploratory diagnostic, not a rejection rule.

    def __post_init__(self):
        from math import isfinite

        if not isfinite(self.speed_mad_multiplier) or self.speed_mad_multiplier <= 0:
            raise ValueError("Speed MAD multiplier must be finite and positive")


@dataclass(frozen=True)
class SignalInformationConfig:
    """Fixed resolution and sampling settings for raw/processed diameter MI."""
    bin_widths_mm: tuple[float, ...] = (0.05, 0.1, 0.2)
    sample_spacing_s: float = 0.2
    max_pairs: int = 5000
    min_pairs: int = 50
    min_shift_s: float = 2.0
    max_surrogates: int = 19
    seed: int = 42

    def __post_init__(self):
        from math import isfinite

        if not self.bin_widths_mm or any(not isfinite(w) or w <= 0 for w in self.bin_widths_mm):
            raise ValueError("Bin widths must be finite and positive")
        if len(set(self.bin_widths_mm)) != len(self.bin_widths_mm):
            raise ValueError("Bin widths must be distinct")
        if not isfinite(self.sample_spacing_s) or self.sample_spacing_s <= 0:
            raise ValueError("Sample spacing must be finite and positive")
        if not 2 <= self.min_pairs <= self.max_pairs:
            raise ValueError("Require 2 <= min_pairs <= max_pairs")
        if not isfinite(self.min_shift_s) or self.min_shift_s <= 0 or self.max_surrogates < 1:
            raise ValueError("Shift interval and surrogate count must be positive")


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

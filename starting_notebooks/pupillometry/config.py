"""Shared settings and workflow names for pupillometry analyses."""

from dataclasses import asdict, dataclass


PIPELINES = ("raw", "mask_only", "short_linear", "short_linear_lowpass")
EYES = ("left", "right")

DEFAULT_MI_FEATURES = (
    "pupil_baseline_mm", "pupil_response_mean", "pupil_response_sd",
    "pupil_slope_mm_s", "pupil_left_minus_right_mean",
    "geometry_gaze_x_mean", "geometry_opticalaxisz_left_mean",
    "quality_left_flagged_fraction", "quality_right_flagged_fraction",
)


@dataclass(frozen=True)
class PupilConfig:
    # Exploratory settings, not thresholds validated for Neon or this dataset.
    diameter_min_mm: float = 1.0
    diameter_max_mm: float = 9.0
    max_speed_mm_s: float = 50.0
    mask_margin_s: float = 0.02
    max_gap_s: float = 0.25
    lowpass_hz: float = 4.0
    baseline_s: float = 0.5
    min_baseline_coverage: float = 0.5
    min_trial_coverage: float = 0.7
    min_observed_coverage: float = 0.5
    target: str = "rating_arousal"
    exclude_flagged_labels: bool = True


@dataclass(frozen=True)
class InformationConfig:
    rating_min: float = 1.0
    rating_max: float = 9.0
    cut_points: tuple[float, ...] = (3.0, 6.0)
    neighbors: tuple[int, ...] = (3, 5, 8)
    min_trials: int = 20
    min_class_count: int = 3
    min_shift_trials: int = 3
    max_surrogates: int = 99
    seed: int = 42

    def __post_init__(self):
        if not self.rating_min < self.rating_max:
            raise ValueError("Invalid rating range")
        if not self.cut_points or tuple(sorted(set(self.cut_points))) != self.cut_points:
            raise ValueError("Cut points must be unique and increasing")
        if not self.rating_min < self.cut_points[0] or not self.cut_points[-1] < self.rating_max:
            raise ValueError("Cut points must lie inside the rating range")
        if not self.neighbors or any(k < 1 for k in self.neighbors):
            raise ValueError("At least one positive neighbor count is required")
        if self.min_trials < 3 or self.min_class_count < 2:
            raise ValueError("Need at least three trials and two observations per class")
        if self.min_shift_trials < 1 or self.max_surrogates < 1:
            raise ValueError("Need a positive shift margin and surrogate count")


def config_dict(config):
    return asdict(config)

"""Compatibility imports and CLI for the pupillometry package."""

if __package__:
    from .pupillometry.batch import main, run_batch
    from .pupillometry.config import EYES, PIPELINES, PupilConfig, config_dict
    from .pupillometry.decoding import evaluate_decodability
    from .pupillometry.diagnostics import quality_summary, reconstruction_check
    from .pupillometry.features import build_trial_features
    from .pupillometry.io import PupilRecording, discover_recordings, load_pupil_recording
    from .pupillometry.preprocessing import clean_pupil
else:
    from pupillometry.batch import main, run_batch
    from pupillometry.config import EYES, PIPELINES, PupilConfig, config_dict
    from pupillometry.decoding import evaluate_decodability
    from pupillometry.diagnostics import quality_summary, reconstruction_check
    from pupillometry.features import build_trial_features
    from pupillometry.io import PupilRecording, discover_recordings, load_pupil_recording
    from pupillometry.preprocessing import clean_pupil

__all__ = [
    "main",
    "run_batch",
    "EYES",
    "PIPELINES",
    "PupilConfig",
    "config_dict",
    "evaluate_decodability",
    "quality_summary",
    "reconstruction_check",
    "build_trial_features",
    "PupilRecording",
    "discover_recordings",
    "load_pupil_recording",
    "clean_pupil"
]


if __name__ == "__main__":
    raise SystemExit(main())

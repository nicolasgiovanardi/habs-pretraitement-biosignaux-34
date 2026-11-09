"""Compatibility imports and CLI for pupil preprocessing diagnostics."""

if __package__:
    from .pupillometry.batch import main, run_batch
    from .pupillometry.config import EYES, PIPELINES, PupilConfig, config_dict
    from .pupillometry.diagnostics import quality_summary
    from .pupillometry.io import PupilRecording, discover_recordings, load_pupil_recording
    from .pupillometry.preprocessing import clean_pupil
else:
    from pupillometry.batch import main, run_batch
    from pupillometry.config import EYES, PIPELINES, PupilConfig, config_dict
    from pupillometry.diagnostics import quality_summary
    from pupillometry.io import PupilRecording, discover_recordings, load_pupil_recording
    from pupillometry.preprocessing import clean_pupil

__all__ = [
    "main",
    "run_batch",
    "EYES",
    "PIPELINES",
    "PupilConfig",
    "config_dict",
    "quality_summary",
    "PupilRecording",
    "discover_recordings",
    "load_pupil_recording",
    "clean_pupil"
]


if __name__ == "__main__":
    raise SystemExit(main())

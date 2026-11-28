"""HABS entrypoint. Set RUN to choose the research workflows."""
from pathlib import Path
from importlib import import_module

RUN = "calibrated_robustness"  # "calibrated_robustness", "full", "all", "batch", "study", "validation", "geometry", "curvature", "efficiency", "adaptive", "joint_curvature", "gaze_residual"
MAX_RECORDINGS = None
MAX_GEOMETRY_RECORDINGS = 4


def process(data_dir: Path, out_dir: Path) -> None:
    extension_file = Path(__file__).with_name("habs_extension.json")
    if extension_file.is_file():
        import json
        from joblib import cpu_count
        from src.experiments.extensions import run
        settings = json.loads(extension_file.read_text())
        run(data_dir, out_dir / "extensions", n_jobs=min(8, cpu_count()), **settings)
        return

    shard_file = Path(__file__).with_name("habs_efficiency_shard.json")
    if shard_file.is_file():
        import json

        from src.experiments.efficiency import run_benchmark

        shard = json.loads(shard_file.read_text())
        print(f"Full-cohort efficiency shard: {shard}", flush=True)
        run_benchmark(data_dir, out_dir, max_recordings=0, include_five_point=True,
                      **shard)
        return

    if RUN == "calibrated_robustness":
        from joblib import cpu_count

        from src.experiments.calibration import run as calibrate
        from src.experiments.robustness import run as robustness

        workers = cpu_count()
        print(f"Five-point calibration and robustness: {workers} CPU workers", flush=True)
        joint_dir = out_dir / "joint_curvature"
        calibrate(data_dir, joint_dir, n_jobs=workers)
        robustness(data_dir, out_dir / "joint_robustness", joint_dir=joint_dir, n_jobs=workers)
    elif RUN == "all":
        from src.experiments.comparison import run_study
        from src.experiments.validation import run as validate
        from src.experiments.validation_summary import summarize
        from src.experiments.geometry import run as geometry
        run_study(data_dir, out_dir / "study", n_jobs=12)
        validate(data_dir, out_dir / "validation")
        summarize(out_dir / "validation")
        geometry(data_dir, out_dir / "geometry", task="all", max_recordings=None,
                 continue_on_error=False)
    else:
        # Single-experiment modes share the same entrypoint contract.
        modes = {
            "full": ("full", "run", {"n_jobs": 12}),
            "batch": ("comparison", "run_batch", {"max_recordings": MAX_RECORDINGS, "continue_on_error": True}),
            "study": ("comparison", "run_study", {}),
            "validation": ("validation", "run", {}),
            "geometry": ("geometry", "run", {"max_recordings": MAX_GEOMETRY_RECORDINGS}),
            "curvature": ("ablation", "run_curvature_experiments", {"n_jobs": 8}),
            "efficiency": ("efficiency", "run_benchmark", {}),
            "adaptive": ("calibration", "run_adaptive", {"n_jobs": 8}),
            "gaze_residual": ("gaze_residual", "run", {"n_jobs": 8}),
            "joint_curvature": ("calibration", "run", {"n_jobs": 12, "max_recordings": MAX_RECORDINGS}),
        }
        if RUN not in modes:
            raise ValueError(f"Unknown HABS RUN mode: {RUN!r}")
        module, function, options = modes[RUN]
        getattr(import_module(f"src.experiments.{module}"), function)(data_dir, out_dir, **options)

"""HABS entrypoint. Set RUN to choose the research workflows."""
from pathlib import Path

RUN = "calibrated_robustness"  # "calibrated_robustness", "full", "all", "batch", "study", "validation", "geometry", "curvature", "efficiency", "adaptive", "joint_curvature"
MAX_RECORDINGS = None
MAX_GEOMETRY_RECORDINGS = 4


def process(data_dir: Path, out_dir: Path) -> None:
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
    elif RUN == "full":
        from src.experiments.full import run
        run(data_dir, out_dir, n_jobs=12)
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
    elif RUN == "batch":
        from src.experiments.comparison import run_batch
        run_batch(data_dir, out_dir, max_recordings=MAX_RECORDINGS,
                  continue_on_error=True)
    elif RUN == "study":
        from src.experiments.comparison import run_study
        run_study(data_dir, out_dir)
    elif RUN == "validation":
        from src.experiments.validation import run
        run(data_dir, out_dir)
    elif RUN == "geometry":
        from src.experiments.geometry import run
        run(data_dir, out_dir, max_recordings=MAX_GEOMETRY_RECORDINGS)
    elif RUN == "curvature":
        from src.experiments.ablation import run_curvature_experiments
        run_curvature_experiments(data_dir, out_dir, n_jobs=8)
    elif RUN == "efficiency":
        from src.experiments.efficiency import run_benchmark

        run_benchmark(data_dir, out_dir)
    elif RUN == "adaptive":
        from src.experiments.calibration import run_adaptive as run
        run(data_dir, out_dir, n_jobs=8)
    elif RUN == "joint_curvature":
        from src.experiments.calibration import run
        run(data_dir, out_dir, n_jobs=12, max_recordings=MAX_RECORDINGS)
    else:
        raise ValueError(f"Unknown HABS RUN mode: {RUN!r}")

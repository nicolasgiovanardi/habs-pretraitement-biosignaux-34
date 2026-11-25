"""HABS entrypoint. Set RUN to choose the research workflows."""
from pathlib import Path

RUN = "calibrated_robustness"  # "calibrated_robustness", "full", "all", "batch", "study", "validation", "geometry", "curvature", "efficiency", "adaptive", "joint_curvature"
MAX_RECORDINGS = None
MAX_GEOMETRY_RECORDINGS = 4


def process(data_dir: Path, out_dir: Path) -> None:
    shard_file = Path(__file__).with_name("habs_efficiency_shard.json")
    if shard_file.is_file():
        import json
        from shutil import copyfile
        from tempfile import TemporaryDirectory

        from starting_notebooks.pupillometry.efficiency import run_benchmark

        shard = json.loads(shard_file.read_text())
        print(f"Full-cohort efficiency shard: {shard}", flush=True)
        with TemporaryDirectory() as temporary:
            tracking = Path(temporary) / "performance_tracking.csv"
            run_benchmark(data_dir, out_dir, max_recordings=0, include_five_point=True,
                          tracking_csv=tracking, **shard)
            copyfile(tracking, out_dir / tracking.name)
        return

    if RUN == "calibrated_robustness":
        from joblib import cpu_count

        from starting_notebooks.pupillometry.joint_curvature import run as calibrate
        from starting_notebooks.pupillometry.joint_robustness import run as robustness

        workers = cpu_count()
        print(f"Five-point calibration and robustness: {workers} CPU workers", flush=True)
        joint_dir = out_dir / "joint_curvature"
        calibrate(data_dir, joint_dir, n_jobs=workers)
        robustness(data_dir, out_dir / "joint_robustness", joint_dir=joint_dir, n_jobs=workers)
    elif RUN == "full":
        from starting_notebooks.pupillometry.full_experiments import run
        run(data_dir, out_dir, n_jobs=12)
    elif RUN == "all":
        from starting_notebooks.pupillometry.study import run_study
        from starting_notebooks.pupillometry.validation.run import run as validate
        from starting_notebooks.pupillometry.validation.summary import summarize
        from starting_notebooks.pupillometry.geometry_report import run as geometry
        run_study(data_dir, out_dir / "study", n_jobs=12)
        validate(data_dir, out_dir / "validation")
        summarize(out_dir / "validation")
        geometry(data_dir, out_dir / "geometry", task="all", max_recordings=None,
                 max_plots=1, continue_on_error=False)
    elif RUN == "batch":
        from starting_notebooks.pupillometry.batch import run_batch
        run_batch(data_dir, out_dir, max_recordings=MAX_RECORDINGS,
                  continue_on_error=True)
    elif RUN == "study":
        from starting_notebooks.pupillometry.study import run_study
        run_study(data_dir, out_dir)
    elif RUN == "validation":
        from starting_notebooks.pupillometry.validation.run import run
        run(data_dir, out_dir)
    elif RUN == "geometry":
        from starting_notebooks.pupillometry.geometry_report import run
        run(data_dir, out_dir, max_recordings=MAX_GEOMETRY_RECORDINGS)
    elif RUN == "curvature":
        from starting_notebooks.pupillometry.curvature_experiments import run_curvature_experiments
        run_curvature_experiments(data_dir, out_dir, n_jobs=8)
    elif RUN == "efficiency":
        from starting_notebooks.pupillometry.efficiency import run_benchmark
        from shutil import copyfile
        from tempfile import TemporaryDirectory

        # Keep the atomic history rename off the remote output filesystem.
        with TemporaryDirectory() as temporary:
            tracking = Path(temporary) / "performance_tracking.csv"
            run_benchmark(data_dir, out_dir, tracking_csv=tracking)
            copyfile(tracking, out_dir / tracking.name)
    elif RUN == "adaptive":
        from starting_notebooks.pupillometry.adaptive_experiments import run
        run(data_dir, out_dir, n_jobs=8)
    elif RUN == "joint_curvature":
        from starting_notebooks.pupillometry.joint_curvature import run
        run(data_dir, out_dir, n_jobs=12, max_recordings=MAX_RECORDINGS)
    else:
        raise ValueError(f"Unknown HABS RUN mode: {RUN!r}")

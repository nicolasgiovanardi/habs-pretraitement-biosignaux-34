"""Run the full HABS experiment suite and record stage outcomes."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import time


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def run(data_dir, out_dir, *, n_jobs=12, seed=42, bootstrap_repeats=4000,
        efficiency_max_recordings=0, efficiency_repeats=5, memory=True,
        geometry_max_plots=1, external_manifest=None):
    data, out = Path(data_dir).resolve(), Path(out_dir).resolve()
    if not data.is_dir():
        raise FileNotFoundError(data)
    if data == out or data in out.parents:
        raise ValueError("Output directory must be outside dataset")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Full suite requires a new or empty output directory")
    if (n_jobs<1 or bootstrap_repeats<1000 or efficiency_max_recordings<0
            or efficiency_repeats<1 or geometry_max_plots<0):
        raise ValueError("Invalid job, bootstrap, efficiency or plot settings")
    external = Path(external_manifest).resolve() if external_manifest is not None else None
    if external is not None:
        if not external.is_file():
            raise FileNotFoundError(external)
        if external.parent == out or external.parent in out.parents:
            raise ValueError("Output directory must be outside the independent input cohort")
    from ..config import BLINK_MASK_VERSION
    from .blink_synthetic import run as blink_synthetic
    from .study import run_study
    from ..validation.run import run as validate
    from ..validation.summary import summarize
    from ..diagnostics.geometry_report import run as geometry
    from .curvature_experiments import run_curvature_experiments
    from .adaptive_experiments import run as adaptive
    from .joint_curvature import run as joint
    from .joint_robustness import run as robustness
    from ..benchmarks.efficiency import run_benchmark
    from ..evaluation.uncertainty import run as uncertainty
    from .external_validation import run as external_run

    out.mkdir(parents=True,exist_ok=True)
    try:
        revision = subprocess.check_output(["git","rev-parse","HEAD"],
                    text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        revision = None
    manifest = dict(started_utc=utc_now(),git_commit=revision,data_dir=str(data),
                    seed=seed,n_jobs=n_jobs,bootstrap_repeats=bootstrap_repeats,
                    efficiency_max_recordings=efficiency_max_recordings,
                    efficiency_repeats=efficiency_repeats,memory_tracing=memory,
                    geometry_max_plots=geometry_max_plots,
                    external_manifest=str(external) if external else None,
                    historical_study_includes_pilot=True,
                    validation_adaptive_curvature_efficiency_exclude_pilot=True,
                    blink_mask_version=BLINK_MASK_VERSION,
                    historical_operating_points_require_reassessment=True,
                    retrospective_habs=True, stages={},status="running")
    def save():
        tmp = out/".full_manifest.tmp"
        tmp.write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding="utf-8")
        tmp.replace(out/"full_manifest.json")
    def skip(name,reason,required=False):
        manifest["stages"][name] = dict(status="skipped",reason=reason,required=required)
        save()
    def stage(name, fn, *, directory=None, required=True):
        record = dict(status="running",started_utc=utc_now(),
                      directory=directory or name,required=required)
        manifest["stages"][name] = record
        save()
        start = time.monotonic()
        print(f"[full] Starting {name}",flush=True)
        try:
            result = fn()
        except Exception as exc:
            record.update(status="failed",error_type=type(exc).__name__,error=str(exc))
            print(f"[full] FAILED {name}: {exc}",flush=True)
            result = None
        else:
            record["status"] = "completed"
            if isinstance(result,dict):
                for key in ("participants","recordings","processed","skipped","failed",
                            "development_participants","heldout_participants",
                            "selected_mad_multiplier","selected_five_point_mad_multiplier",
                            "methods","level_rows","contrast_rows","retention_tests"):
                    if key in result:
                        record[key] = result[key]
            print(f"[full] Completed {name}",flush=True)
        finally:
            record.update(ended_utc=utc_now(),elapsed_s=time.monotonic()-start)
            save()
        return result

    save()
    stage("blink_synthetic",lambda: blink_synthetic(out/"blink_synthetic",seed=seed,
                                                        repeats=bootstrap_repeats))
    # Study already contains the entire original batch; avoid repeating it.
    stage("study",lambda: run_study(data,out/"study",n_jobs=n_jobs))
    stage("validation",lambda: validate(data,out/"validation",n_jobs=n_jobs))
    if manifest["stages"]["validation"]["status"]=="completed":
        stage("validation_summary",lambda: summarize(out/"validation"),directory="validation")
    else:
        skip("validation_summary","Validation failed",required=True)
    stage("geometry",lambda: geometry(data,out/"geometry",task="all",max_recordings=None,
                                        max_plots=geometry_max_plots,continue_on_error=False))
    stage("curvature",lambda: run_curvature_experiments(data,out/"curvature",
                                                         n_jobs=n_jobs,seed=seed))
    stage("adaptive",lambda: adaptive(data,out/"adaptive",n_jobs=n_jobs,seed=seed))
    joint_meta = stage("joint_curvature",lambda: joint(data,out/"joint_curvature",n_jobs=n_jobs,
                                                       seed=seed,repeats=bootstrap_repeats))
    multiplier = None if joint_meta is None else joint_meta["selected_five_point_mad_multiplier"]
    if multiplier is not None and (not math.isfinite(multiplier) or multiplier<=0):
        raise ValueError("Invalid selected five-point MAD multiplier")
    manifest["five_point_mad_multiplier"] = multiplier
    manifest["five_point_mad_timing_status"] = ("included" if multiplier is not None else
        "not included: calibration failed or no feasible candidate")
    if manifest["stages"]["joint_curvature"]["status"]=="completed":
        stage("joint_robustness",lambda: robustness(data,out/"joint_robustness",
              joint_dir=out/"joint_curvature",n_jobs=n_jobs,seed=seed,repeats=bootstrap_repeats))
    else:
        skip("joint_robustness","Joint calibration failed; held-out inventory unavailable",required=True)
    # Fixed and quantile five-point methods remain benchmarkable without a MAD fit.
    stage("efficiency",lambda: run_benchmark(data,out/"efficiency",max_recordings=efficiency_max_recordings,
                      repeats=efficiency_repeats,seed=seed,memory=memory,include_five_point=True,
                      five_point_mad_multiplier=multiplier))
    if external is None:
        skip("external_validation","No independent cohort manifest supplied")
    else:
        stage("external_validation",lambda: external_run(external,out/"external_validation",
                                                         n_jobs=n_jobs))
    # Run postprocessing on the successfully completed stages only.
    sources = {}
    for name,arg in (("curvature","curvature_dir"),("adaptive","adaptive_dir"),
                     ("efficiency","efficiency_dir"),("external_validation","external_dir")):
        if manifest["stages"][name]["status"]=="completed":
            sources[arg] = out/name
    if sources:
        stage("uncertainty",lambda: uncertainty(out/"uncertainty",seed=seed,
                                                  repeats=bootstrap_repeats,**sources))
    else:
        skip("uncertainty","No successfully completed compatible experiment",required=True)
    failed = [name for name,r in manifest["stages"].items()
              if r["required"] and r["status"]!="completed"]
    manifest.update(status="incomplete" if failed else "completed",
                    failed_or_blocked_required_stages=failed,ended_utc=utc_now())
    save()
    lines = ["# Full HABS experiment suite","",
             f"Status: {manifest['status']}.",
             f"Five-point MAD multiplier: {multiplier}.",
             "Study includes the historical batch; pilot handling follows each original protocol.",
             "HABS inference remains retrospective. No natural artifact ground truth is supplied.",
             "GAN generation is not implemented. External evaluation requires independent data.",
             "", "| Stage | Status | Output directory |","| --- | --- | --- |"]
    for name,r in manifest["stages"].items():
        lines.append(f"| {name} | {r['status']} | {r.get('directory','—')} |")
    (out/"full_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    if failed:
        raise RuntimeError("Full suite incomplete: "+", ".join(failed)+
                           "; inspect full_manifest.json and stage outputs")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir",type=Path)
    parser.add_argument("out_dir",type=Path)
    parser.add_argument("--n-jobs",type=int,default=12)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--bootstrap-repeats",type=int,default=4000)
    parser.add_argument("--efficiency-max-recordings",type=int,default=0,
                        help="0 means every nonpilot recording")
    parser.add_argument("--efficiency-repeats",type=int,default=5)
    parser.add_argument("--no-memory",dest="memory",action="store_false")
    parser.add_argument("--geometry-max-plots",type=int,default=1)
    parser.add_argument("--external-manifest",type=Path)
    print(run(**vars(parser.parse_args())))


if __name__=="__main__":
    main()

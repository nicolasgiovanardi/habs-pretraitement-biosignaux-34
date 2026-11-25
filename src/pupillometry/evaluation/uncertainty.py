"""Participant-level uncertainty for saved experiment CSVs; no BDF reprocessing."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

ALPHA = .05
REPEATS = 4000
MARGIN_PP = .5


def holm(pvalues):
    """Holm step-down adjusted p-values; undefined tests count as p=1."""
    p = np.asarray(pvalues, float)
    finite = np.isfinite(p)
    safe = np.where(finite, p, 1.)
    order = np.argsort(safe, kind="stable")
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(
        (len(p)-np.arange(len(p)))*safe[order]))
    return np.where(finite, adjusted, np.nan)


def bootstrap_means(values, rng, repeats):
    """Resample complete participant rows; common draws across columns."""
    x = np.asarray(values, float)
    n = len(x)
    weights = rng.multinomial(n, np.full(n, 1/n), size=repeats)
    return (weights.astype(float) @ x)/n


def point_interval(values, rng, repeats=REPEATS, weights=None):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    n = len(x)
    row = dict(participants=n, estimate=float(x.mean()) if n else np.nan,
               percentile_low=np.nan, percentile_high=np.nan,
               bca_low=np.nan, bca_high=np.nan, interval_status="insufficient")
    if n < 2:
        return row
    if np.ptp(x) == 0:
        row.update(percentile_low=float(x[0]), percentile_high=float(x[0]),
                   interval_status="constant_empirical_sample")
        return row
    boot = bootstrap_means(x, rng, repeats) if weights is None else weights @ x/n
    lo, hi = np.quantile(boot, [.025,.975])
    row.update(percentile_low=lo, percentile_high=hi, interval_status="ok")
    # BCa for the participant mean: centered jackknife influence is
    # proportional to x_i - mean(x), hence acceleration has closed form.
    d = x-x.mean()
    d = d/np.max(np.abs(d))
    a = np.sum(d**3)/(6*np.sum(d*d)**1.5)
    # Midrank for ties; clamp only to the finite Monte Carlo resolution.
    prop = ((boot < x.mean()).sum()+.5*(boot == x.mean()).sum())/repeats
    z0 = ndtri(np.clip(prop,.5/repeats,1-.5/repeats))
    z = z0+ndtri(np.array([.025,.975]))
    den = 1-a*z
    if np.any(den <= 0):
        row["interval_status"] = "bca_unstable"
        return row
    probs = ndtr(z0+z/den)
    if (not np.isfinite(probs).all() or probs[0] >= probs[1]
            or probs[0] < 1/repeats or probs[1] > 1-1/repeats):
        row["interval_status"] = "bca_tail_unresolved"
        return row
    row["bca_low"], row["bca_high"] = np.quantile(boot, probs)
    return row


def simultaneous_band(wide, rng, repeats=REPEATS):
    """Approximate max-standardized-deviation bands on a complete-case cohort."""
    complete = wide.replace([np.inf,-np.inf],np.nan).dropna()
    x = complete.to_numpy(float)
    n = len(x)
    if n < 2:
        return {c: dict(band_participants=n, band_estimate=np.nan, band_low=np.nan,
                        band_high=np.nan, band_status="insufficient_complete_cases")
                for c in wide.columns}
    means = x.mean(axis=0)
    se = x.std(axis=0,ddof=1)/np.sqrt(n)
    varying = np.ptp(x,axis=0)>0
    low, high = means.copy(), means.copy()
    if varying.any():
        boot = bootstrap_means(x[:,varying],rng,repeats)
        maximum = np.max(np.abs((boot-means[varying])/se[varying]),axis=1)
        critical = np.quantile(maximum,.95)
        low[varying] -= critical*se[varying]
        high[varying] += critical*se[varying]
    return {c: dict(band_participants=n, band_estimate=means[i],
                    band_low=low[i], band_high=high[i],
                    band_status="ok" if varying[i] else "constant_empirical_sample")
            for i,c in enumerate(wide.columns)}


def mean_test(values, null=0., alternative="two-sided"):
    """Paired t approximation on participant contrasts; not exact without normality."""
    x = np.asarray(values,float)
    x = x[np.isfinite(x)]
    n = len(x)
    m = float(x.mean()) if n else np.nan
    result = dict(n=n, mean=m, se=np.nan, p=np.nan, lower95=np.nan, upper95=np.nan)
    if n < 2 or np.ptp(x)==0:
        return result
    se = x.std(ddof=1)/np.sqrt(n)
    z = (m-null)/se
    p = (student_t.sf(z,n-1) if alternative=="greater" else
         student_t.cdf(z,n-1) if alternative=="less" else
         2*student_t.sf(abs(z),n-1))
    q = student_t.ppf(.95,n-1)
    result.update(se=se,p=float(p),lower95=m-q*se,upper95=m+q*se)
    return result


def ratio_people(frame, keys, ratios, averages=()):
    """Pool valid counts within participant; undefined denominators stay missing."""
    groups = ["participant",*keys]
    result = frame[groups].drop_duplicates().set_index(groups)
    for metric,(num,den,scale) in ratios.items():
        valid = (np.isfinite(frame[num]) & np.isfinite(frame[den]) & (frame[den]>0))
        sums = frame.loc[valid].groupby(groups)[[num,den]].sum()
        result[metric] = scale*sums[num]/sums[den]
    for metric in averages:
        result[metric] = frame.groupby(groups)[metric].mean()
    return result.reset_index()


def condition_label(row, keys):
    return "|".join(f"{k}={row[k]}" for k in keys)


def curve_table(people, keys, metrics, family, rng, repeats, references=None):
    """Pointwise intervals plus simultaneous bands for levels and paired contrasts."""
    people = people.copy()
    label_column = "__condition_label"
    people[label_column] = [condition_label(r,keys) for r in people.to_dict("records")]
    if people.duplicated(["participant",label_column]).any():
        raise ValueError(f"Duplicate participant-condition rows: {family}")
    conditions = {condition_label(r,keys):r for r in people[keys].drop_duplicates().to_dict("records")}
    rows, contrasts = [], []
    # Marginal bootstrap draws can be reused by sample size. The complete-case
    # simultaneous bands still resample aligned participant rows together.
    # Keep the cache bounded for families with varying missingness.
    weight_cache = {}
    def point(values):
        x = np.asarray(values, float)
        x = x[np.isfinite(x)]
        n = len(x)
        if n < 2 or np.ptp(x) == 0:
            return point_interval(x,rng,repeats)
        if n not in weight_cache:
            if len(weight_cache) >= 4:
                del weight_cache[next(iter(weight_cache))]
            weight_cache[n] = rng.multinomial(n,np.full(n,1/n),size=repeats).astype(float)
        return point_interval(x,rng,repeats,weights=weight_cache[n])
    for metric in metrics:
        wide = people.pivot(index="participant",columns=label_column,values=metric).sort_index()
        band = simultaneous_band(wide,rng,repeats)
        for c in wide.columns:
            rows.append(dict(family=family,metric=metric,condition=c,
                             **point(wide[c]),**band[c]))
        if references is None:
            continue
        delta = {}
        for c, info in conditions.items():
            ref = references(info)
            if ref is None:
                continue
            label = condition_label(ref,keys)
            if c != label and label in wide:
                delta[c+" vs "+label] = wide[c]-wide[label]
        if not delta:
            continue
        paired = pd.DataFrame(delta,index=wide.index)
        bands = simultaneous_band(paired,rng,repeats)
        batch = []
        for c in paired:
            batch.append(dict(family=family,metric=metric,contrast=c,
                              **point(paired[c]),**bands[c],
                              p_raw=mean_test(paired[c])["p"]))
        for r,p in zip(batch,holm([r["p_raw"] for r in batch]),strict=True):
            r["p_holm"] = p
        contrasts.extend(batch)
    return rows,contrasts


def fixed_reference(key, value):
    return lambda row: dict(row,**{key:value})


def curvature_tables(folder, rng, repeats):
    folder = Path(folder)
    rows,contrasts = [],[]
    def add(people,keys,metrics,family,ref=None):
        a,b = curve_table(people,keys,metrics,family,rng,repeats,ref)
        rows.extend(a)
        contrasts.extend(b)

    q = pd.read_csv(folder/"curvature_threshold_sensitivity.csv")
    ratios = dict(retained_pct=("retained_samples","observed_samples",100),
                  jump_coverage_pct=("covered_jump_episodes","raw_jump_episodes",100),
                  residual_jumps_per_min=("residual_discontinuities","valid_pair_exposure_s",60),
                  curvature_rejected_pct=("curvature_rejected_samples","observed_samples",100))
    keys = ["threshold_mm"]
    add(ratio_people(q,keys,ratios),keys,list(ratios),"threshold",fixed_reference("threshold_mm",.293))

    inj = pd.read_csv(folder/"curvature_amplitude_duration.csv")
    # Impulses are one sample, not a fixed duration in seconds.
    inj.loc[inj["shape"].eq("impulse"),"duration_s"] = 0.
    ratios = dict(detection_pct=("detected_events","eligible_events",100),
                  center_lost_pct=("center_lost","eligible_events",100),
                  affected_rejected_pct=("affected_rejected","affected_samples",100),
                  neighbor_lost_pct=("neighbor_rejected","neighbor_samples",100))
    for (shape,sign), part in inj.groupby(["shape","sign"]):
        keys = ["amplitude_mm","duration_s"]
        add(ratio_people(part,keys,ratios),keys,list(ratios),f"injection:{shape}:sign={sign}")

    q = pd.read_csv(folder/"curvature_neighborhood_ablation.csv")
    q = q[q.feasible.astype(str).str.lower().eq("true")].copy()
    # Match recording-eyes across every stencil at a given retention level.
    # Older CSVs contain rates but not all numerator/denominator pairs.
    metrics = ["retained_pct","jump_coverage_pct","residual_jumps_per_min","score_eligible_pct"]
    unit = ["participant","recording","eye","target_retention_pct"]
    for metric in metrics:
        wide = q.pivot(index=unit,columns="window_points",values=metric).reindex(columns=[3,5,7,9]).dropna()
        people = wide.groupby(["participant","target_retention_pct"]).mean().stack().rename(metric).reset_index()
        if not people.empty:
            add(people,["target_retention_pct","window_points"],[metric],"neighborhood",
                fixed_reference("window_points",3))

    q = pd.read_csv(folder/"curvature_sampling_rate.csv")
    keys = ["target_rate_hz","threshold_strategy"]
    ratios = {}
    for metric,den in (("curvature_rejection_pct","eligible_scores"),
                       ("synthetic_step_detection_pct","synthetic_50ms_step_events"),
                       ("smooth_pulse_rejection_pct","synthetic_smooth_pulse_samples")):
        num = metric+"_numerator"
        q[num] = q[metric]*q[den]/100
        ratios[metric] = (num,den,100)
    # Within-rate strategy pairs are generated from the same segments;
    # different rates may have different eligible recordings/participants.
    add(ratio_people(q,keys,ratios),keys,list(ratios),"sampling_rate",
        fixed_reference("threshold_strategy","fixed"))

    q = pd.read_csv(folder/"curvature_noise_missingness.csv")
    ratios = dict(score_eligible_pct=("score_eligible_samples","available_samples",100),
                  curvature_rejection_pct=("curvature_rejected_samples","score_eligible_samples",100),
                  retained_of_original_valid_pct=("retained_samples","original_valid_samples",100),
                  missing_of_original_valid_pct=("missing_samples","original_valid_samples",100))
    zero = q[q.perturbation.eq("gaussian_noise") & q.level.eq(0)]
    for (kind,unit), part in q.groupby(["perturbation","level_unit"]):
        if kind != "gaussian_noise":
            part = pd.concat([part,zero.assign(perturbation=kind,level_unit=unit)],ignore_index=True)
        keys = ["level","replicate"]
        rep = ratio_people(part,keys,ratios)
        people = rep.groupby(["participant","level"],as_index=False)[list(ratios)].mean()
        add(people,["level"],list(ratios),f"noise_missingness:{kind}:{unit}",fixed_reference("level",0.))

    path = folder/"curvature_threshold_generalization.csv"
    if path.stat().st_size > 1:
        q = pd.read_csv(path)
        if not q.empty:
            keys = ["threshold_strategy"]
            add(q,keys,["retained_pct","jump_coverage_pct","residual_jumps_per_min"],
                "retrospective_threshold_generalization",
                fixed_reference("threshold_strategy","fixed_0.293mm"))
    return rows,contrasts


def retention_tests(people, family, margin=MARGIN_PP):
    """NI, TOST and joint improvement + NI, with distinct Holm families."""
    retention = people.pivot(index="participant",columns="candidate",values="retention_pct")
    coverage = people.pivot(index="participant",columns="candidate",values="jump_coverage_pct")
    rows = []
    for candidate in retention.columns:
        if candidate == "fixed":
            continue
        d = (retention[candidate]-retention["fixed"]).dropna()
        ni = mean_test(d,-margin,"greater")
        upper = mean_test(d,margin,"less")
        joint = pd.concat([d.rename("retention"),
                           (coverage[candidate]-coverage["fixed"]).rename("coverage")],axis=1).dropna()
        joint_ni = mean_test(joint.retention,-margin,"greater")
        superiority = mean_test(joint.coverage,0.,"greater")
        rows.append(dict(family=family,candidate=candidate,margin_pp=margin,
                         paired_participants=ni["n"],retention_difference_pp=ni["mean"],
                         one_sided_lower95_pp=ni["lower95"],tost_ci90_low_pp=ni["lower95"],
                         tost_ci90_high_pp=ni["upper95"],p_noninferiority=ni["p"],
                         p_equivalence=np.maximum(ni["p"],upper["p"]),
                         joint_participants=len(joint),
                         joint_retention_difference_pp=joint_ni["mean"],
                         joint_coverage_difference_pp=superiority["mean"],
                         p_joint_retention=joint_ni["p"],p_joint_coverage=superiority["p"],
                         p_joint=np.maximum(joint_ni["p"],superiority["p"])))
    for endpoint in ("noninferiority","equivalence","joint"):
        adjusted = holm([r["p_"+endpoint] for r in rows])
        for row,p in zip(rows,adjusted,strict=True):
            row["p_"+endpoint+"_holm"] = p
            row[endpoint+"_reject_null"] = bool(np.isfinite(p) and p<ALPHA)
    return rows


def adaptive_tables(path,family,rng,repeats,margin,test=True):
    p = pd.read_csv(path)
    metrics = [m for m in ("retention_pct","jump_coverage_pct","usable_windows_pct",
               "spike_detection_pct","step_detection_pct","step_affected_rejection_pct",
               "pulse_rejection_pct","pulse_total_rejection_pct","spike_initial_acceptance_pct",
               "residual_jumps_min") if m in p]
    a,b = curve_table(p,["candidate"],metrics,family,rng,repeats,fixed_reference("candidate","fixed"))
    if not test:
        for row in b:
            row["p_raw"] = row["p_holm"] = np.nan
    return a,b,retention_tests(p,family,margin) if test else []


def run(out_dir, *, curvature_dir=None, adaptive_dir=None, external_dir=None,
        efficiency_dir=None, repeats=REPEATS, seed=42, margin_pp=MARGIN_PP):
    if repeats < 1000 or not np.isfinite(margin_pp) or margin_pp<=0:
        raise ValueError("Need at least 1000 bootstrap repeats and a positive margin")
    if not any((curvature_dir,adaptive_dir,external_dir,efficiency_dir)):
        raise ValueError("Supply at least one experiment result directory")
    rng = np.random.default_rng(seed)
    levels,contrasts,tests = [],[],[]
    with threadpool_limits(limits=1):
        if curvature_dir:
            a,b = curvature_tables(curvature_dir,rng,repeats)
            levels.extend(a); contrasts.extend(b)
        if adaptive_dir:
            folder = Path(adaptive_dir)
            for name, test in (("development",False),("heldout",True)):
                path = folder/f"adaptive_{name}_participants.csv"
                if not path.exists() and name=="heldout":
                    continue
                a,b,c = adaptive_tables(path,"adaptive_"+name,rng,repeats,margin_pp,test)
                levels.extend(a); contrasts.extend(b); tests.extend(c)
        if external_dir:
            a,b,c = adaptive_tables(Path(external_dir)/"external_participants.csv",
                                    "external",rng,repeats,margin_pp)
            levels.extend(a); contrasts.extend(b); tests.extend(c)
        if efficiency_dir:
            p = pd.read_csv(Path(efficiency_dir)/"runtime_participant_speedups.csv")
            p["log_speedup"] = np.log(p.curvature_speedup.where(p.curvature_speedup>0))
            wide = p.pivot(index="participant",columns="method",values="log_speedup")
            for reference in ("mask_curvature","mask_curvature_quantile","mask_curvature_mad",
                              "mask_curvature5","mask_curvature5_quantile","mask_curvature5_mad"):
                if reference not in wide:
                    continue
                relative = wide.sub(wide[reference],axis=0).stack().rename("log_speedup").reset_index()
                a,b = curve_table(relative,["method"],["log_speedup"],
                                  "efficiency_reference:"+reference,
                                  rng,repeats,fixed_reference("method",reference))
                # Exponentiate log means, intervals and contrasts to speedup ratios.
                for r in a+b:
                    for field in ("estimate","percentile_low","percentile_high","bca_low","bca_high",
                                  "band_estimate","band_low","band_high"):
                        r[field] = np.exp(r[field])
                    r["metric"] = "geometric_speedup"
                levels.extend(a); contrasts.extend(b)
    out = Path(out_dir)
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(levels).to_csv(out/"uncertainty_pointwise_and_bands.csv",index=False)
    pd.DataFrame(contrasts).to_csv(out/"uncertainty_paired_contrasts.csv",index=False)
    test_columns = ["family","candidate","margin_pp","paired_participants",
                    "retention_difference_pp","one_sided_lower95_pp","tost_ci90_low_pp",
                    "tost_ci90_high_pp","p_noninferiority","p_equivalence","joint_participants",
                    "joint_retention_difference_pp","joint_coverage_difference_pp",
                    "p_joint_retention","p_joint_coverage","p_joint","p_noninferiority_holm",
                    "noninferiority_reject_null","p_equivalence_holm","equivalence_reject_null",
                    "p_joint_holm","joint_reject_null"]
    pd.DataFrame(tests,columns=test_columns).to_csv(out/"retention_hypothesis_tests.csv",index=False)
    metadata = dict(bootstrap_repeats=repeats,seed=seed,alpha=ALPHA,margin_pp=margin_pp,
                    margin_status="exploratory_project_choice_not_clinically_validated",
                    unit="participant",pointwise="percentile and BCa for participant means",
                    simultaneous="complete-case max standardized bootstrap deviations per family and metric",
                    multiplicity="Holm within family and metric; NI, TOST, joint separate families",
                    tests="paired t approximations, undefined for constant contrasts",
                    retrospective_habs=True,cohort_scaling="existing empirical subsampling intervals unchanged",
                    level_rows=len(levels),contrast_rows=len(contrasts),retention_tests=len(tests),
                    inputs={k:str(v) for k,v in dict(curvature=curvature_dir,adaptive=adaptive_dir,
                            external=external_dir,efficiency=efficiency_dir).items() if v})
    (out/"uncertainty_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir",type=Path)
    for name in ("curvature","adaptive","external","efficiency"):
        parser.add_argument(f"--{name}-dir",type=Path)
    parser.add_argument("--repeats",type=int,default=REPEATS)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--margin-pp",type=float,default=MARGIN_PP)
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()

"""Participant bootstrap intervals and paired hypothesis tests."""
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.stats import sem, ttest_1samp
from statsmodels.stats.multitest import multipletests


ALPHA = .05
REPEATS = 4000
MARGIN_PP = .5


def holm(pvalues):
    """Undefined tests remain missing but count toward the Holm family."""
    p = np.asarray(pvalues, float)
    if not p.size:
        return p
    finite = np.isfinite(p)
    adjusted = multipletests(np.where(finite, p, 1.), method="holm")[1]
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
    """One-sample t test on paired contrasts; constants stay undefined."""
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    result = dict(n=len(x), mean=float(x.mean()) if len(x) else np.nan,
                  se=np.nan, p=np.nan, lower95=np.nan, upper95=np.nan)
    if len(x) < 2 or np.ptp(x) == 0:
        return result
    test = ttest_1samp(x, null, alternative=alternative)
    interval = ttest_1samp(x, 0.).confidence_interval(confidence_level=.90)
    result.update(se=float(sem(x)), p=float(test.pvalue),
                  lower95=interval.low, upper95=interval.high)
    return result


def retention_tests(people, family, margin=MARGIN_PP, references=None):
    """NI, TOST and joint improvement + NI, with distinct Holm families."""
    retention = people.pivot(index="participant",columns="candidate",values="retention_pct")
    coverage = people.pivot(index="participant",columns="candidate",values="jump_coverage_pct")
    rows = []
    pairs = (references.items() if references is not None else
             ((c, "fixed") for c in retention if c != "fixed"))
    for candidate, reference in pairs:
        if candidate not in retention or reference not in retention:
            continue
        d = (retention[candidate]-retention[reference]).dropna()
        ni = mean_test(d,-margin,"greater")
        upper = mean_test(d,margin,"less")
        joint = pd.concat([d.rename("retention"),
                           (coverage[candidate]-coverage[reference]).rename("coverage")],axis=1).dropna()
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
    if references is not None:
        for row in rows:
            row["reference"] = references[row["candidate"]]
    return rows

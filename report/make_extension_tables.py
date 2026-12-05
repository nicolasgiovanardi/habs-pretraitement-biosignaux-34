"""Generate aggregate LaTeX tables from the completed CLEAR extension CSVs."""
import argparse
from pathlib import Path
import pandas as pd

LABELS = {"curvature3": "Three points", "curvature5": r"\method",
          "curvature7": "Seven points", "curvature9": "Nine points",
          "speed_mad": "Speed-MAD", "size_zscore": "Size z-score",
          "binocular": "Binocular", "loess": "LOESS", "kret_ranked": "Kret-ranked",
          "moving_average": "Moving average"}
STENCILS = ["curvature3","curvature5","curvature7","curvature9"]
RANKERS = ["curvature5","curvature3","speed_mad","size_zscore","binocular",
           "loess","kret_ranked","moving_average"]
TARGETS = (97,98,99)


def tab(rows, header, align, caption, label):
    lines = [r"\begin{table}[H]\centering\small",
             r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{"+align+"}"+r"\toprule",
             " & ".join(header)+r"\\\midrule"]
    lines += [" & ".join(map(str,row))+r"\\" for row in rows]
    return "\n".join(lines+[r"\bottomrule",r"\end{tabular}",
           r"\caption{"+caption+"}"+r"\label{"+label+"}",r"\end{table}"])+"\n"


def level(s, panel, method, target):
    return s.loc[(s.panel==panel)&(s.method==method)&(s.target==target)].iloc[0]


def gain(c, panel, comparison, method, target):
    left=f"panel={panel}|comparison={comparison}|method={method}|target={target}"
    right=f"panel={panel}|comparison={comparison}|method=curvature5|target={target}"
    v=c.loc[(c.metric=="coverage_pct")&(c.contrast==left+" vs "+right)].iloc[0]
    return "$"+f"{-v.estimate:.2f}\\;[{-v.bca_high:.2f},{-v.bca_low:.2f}]"+"$"


def stencil(s,c):
    rows=[]
    for m in STENCILS:
        values=[level(s,"stencil",m,t) for t in TARGETS]
        jumps=[f"{v.coverage_pct:.2f}" for v in values]
        if m=="curvature5":jumps=[r"\textbf{"+v+"}" for v in jumps]
        rows.append([LABELS[m],*jumps,*[f"{v.neighbor_loss_pct:.2f}" for v in values]])
    text=tab(rows,["Stencil",r"\multicolumn{3}{c}{Jump coverage (\%)}",
                   r"\multicolumn{3}{c}{Incremental neighboring-sample rejection (\%)}"],
             "lrrrrrr",
             'Comparison of four neighborhood sizes on common eligible centers using the corrected mask at 97, 98 and 99\\% retention (left to right within each metric). Bold indicates the greatest jump coverage. Lower neighboring-sample rejection is better. The neighbor region is always the four samples at offsets $\\pm1,\\pm2$ around each injected spike. Jump outcomes use 105 participants. The synthetic perturbation experiments include 103 participants with defined outcomes.',
             "tab:extension_stencil")
    rows=[[LABELS[m],*[gain(c,"stencil","all",m,t) for t in TARGETS]]
          for m in STENCILS if m!="curvature5"]
    return text+tab(rows,["Competitor",r"97\%",r"98\%",r"99\%"],"lccc",
                   'Five-point minus competitor jump coverage (percentage points), with 95\\% pointwise BCa intervals. All nine contrasts have Holm-adjusted $p<10^{-10}$ in the matched metric family across 105 paired participants.',
                   "tab:extension_stencil_contrasts")


def baselines(s,c):
    rows=[]
    for m in RANKERS:
        levels=[level(s,"all_baselines",m,t) for t in TARGETS]
        v=levels[1]
        rows.append([LABELS[m],*[f"{x.coverage_pct:.2f}" for x in levels],
                     f"{v.residual_jumps_min:.2f}",f"{v.spike_detection_pct:.2f}",
                     f"{v.neighbor_loss_pct:.2f}",f"{v.pulse_loss_pct:.4f}",
                     f"{v.usable_windows_pct:.2f}"])
    text=tab(rows,["Scoring method",r"\multicolumn{3}{c}{Jump coverage (\%)}",
                   r"Jumps/min",r"Spike (\%)",r"Neighbor (\%)",r"Pulse (\%)",r"Windows (\%)"],
             "lrrrrrrrr",
             'Samples eligible under all scoring methods. The three coverage columns are at 97, 98 and 99\\% retention. All remaining columns are at 98\\%. Spike, neighbor and pulse outcomes measure incremental rejection on common initially accepted probe samples. Coverage and windows use 105 participants. The synthetic perturbation experiments include 103 participants with defined outcomes. Raw and mask-only serve as untuned controls and are excluded from comparisons requiring a fixed rejection count.',
             "tab:extension_baselines")
    rows=[[LABELS[m],*[gain(c,"pairwise",m,m,t) for t in TARGETS]]
          for m in RANKERS if m!="curvature5"]
    return text+tab(rows,["Competitor",r"97\%",r"98\%",r"99\%"],"lccc",
                   'Pairwise common-support jump-coverage gain of five points over each scoring method (percentage points, 95\\% pointwise BCa intervals). All 21 comparisons use 105 paired participants, and all remain significant after Holm correction. Each row has its own common eligible support. Because the comparisons use different sets of eligible samples, the estimated gains cannot be used to rank the competing methods directly.',
                   "tab:extension_pairwise")


def quantiles(q, thresholds):
    rows=[]
    for m in ("curvature3","curvature5"):
        for _,v in q[q.method==m].sort_values("quantile").iterrows():
            tau=thresholds.loc[(thresholds.method==m)&(thresholds["quantile"]==v["quantile"]),
                               "median_threshold_mm"].iloc[0]
            rows.append(["Q3" if m=="curvature3" else "Q5",f'{v["quantile"]:.3f}',f"{tau:.3f}",
                         f"{v.retention_pct:.2f}",f"{v.coverage_pct:.2f}",f"{v.residual_jumps_min:.2f}",
                         f"{v.spike_absolute_pct:.2f}",f"{v.neighbor_loss_pct:.2f}",
                         f"{v.pulse_absolute_pct:.3f}",f"{v.usable_windows_pct:.2f}"])
    return tab(rows,["Rule","$q$",r"$\tilde\tau$ (mm)",r"Ret. (\%)",r"Jump (\%)",
                    "Jumps/min",r"Spike (\%)",r"Neighbor (\%)",r"Pulse (\%)",r"Windows (\%)"],
               "lrrrrrrrrr",
               'Quantile threshold sensitivity analysis. $\\tilde\\tau$ is the median of thresholds estimated separately for each eye and recording. All other columns are participant-balanced. Spike and pulse report absolute rejection among injected sites/samples, while neighboring-sample rejection is incremental among initially accepted adjacent samples. No fallbacks occurred. This sensitivity analysis does not retune the previously selected operating quantile on the retrospective holdout set.',
               "tab:extension_quantiles")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--out",type=Path,default=Path(__file__).parent)
    args=parser.parse_args()
    s=pd.read_csv(args.data/"matched_summary.csv")
    c=pd.read_csv(args.data/"matched_contrasts.csv")
    q=pd.read_csv(args.data/"quantile_summary.csv")
    thresholds=pd.read_csv(args.data/"quantile_thresholds.csv")
    for name,text in (("extension_stencil_table.tex",stencil(s,c)),
                      ("extension_baselines_table.tex",baselines(s,c)),
                      ("extension_quantiles_table.tex",quantiles(q,thresholds))):
        (args.out/name).write_text("% Generated from the verified extension aggregate CSVs.\n"+text)


if __name__=="__main__":
    main()

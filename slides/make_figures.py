"""Slide-specific rendering of the existing blink benchmark."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
with ZipFile(root.parent/"out/habs-available-experiment-results.zip") as archive:
    with archive.open("corrected_mask_partial_full_run/blink_synthetic/blink_synthetic_summary.csv") as stream:
        data=pd.read_csv(stream)
keys=["missing_range","blink_events_only","current_mask","template_plus_invalid"]
labels=["Missing/range","Blink events","Stage 1 mask","Template + invalid"]
plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.top":False,
                    "axes.spines.right":False})
fig,ax=plt.subplots(figsize=(4.5,2.7),layout="constrained")
y=np.arange(4)
for sign,scenario,color in [(-1,"complete","#757575"),(1,"partial","#006b77")]:
    s=data.loc[(data.scenario==scenario)&(data.metric=="event_recall")].set_index("method").loc[keys]
    ax.barh(y+sign*.17,100*s.estimate,height=.32,color=color,edgecolor="#444444",
            linewidth=.5,hatch="///" if sign==1 else "",label=scenario.capitalize())
ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,105)
ax.set_xlabel("Event recall (%)");ax.grid(axis="x",alpha=.18)
ax.legend(loc="lower center",bbox_to_anchor=(.5,1.02),ncol=2,frameon=False)
(root/"figures").mkdir(exist_ok=True)
fig.savefig(root/"figures/blink_recall_slides.pdf",bbox_inches="tight",pad_inches=.05)

# Focused Q5 recall plot for the live presentation; full grid in appendix.
plt.close(fig)
prevalence=pd.read_csv(root.parent/"out/clear-extension-full-1e69ca9/prevalence_summary.csv")
f=prevalence.loc[(prevalence.points==5)&(prevalence.amplitude_mm==.5)&(prevalence.prevalence>0)]
fig,ax=plt.subplots(figsize=(4.5,2.65),layout="constrained")
for pattern,color,marker,style,label in [
    ("isolated","#757575","o","-","Isolated spikes\n(recall upper bound)"),
    ("clustered","#006b77","s","--","Clustered")]:
    g=f.loc[f.pattern==pattern].sort_values("prevalence")
    x=np.arange(len(g))
    ax.plot(x,g.recall_pct,color=color,marker=marker,linestyle=style,
            linewidth=1.6,markersize=5,markerfacecolor="white",label=label)
ax.set_xticks(x,[f"{100*v:g}" for v in g.prevalence])
ax.set(xlabel="Injected sample prevalence (%)",ylabel="Recall (%)",ylim=(0,105))
ax.grid(axis="y",alpha=.22)
ax.legend(loc="lower left",frameon=False)
fig.savefig(root/"figures/prevalence_recall_slides.pdf",bbox_inches="tight",pad_inches=.05)
plt.close(fig)

# Keep presentation wording separate from the manuscript's figure assets.
quantiles=pd.read_csv(root.parent/"out/clear-extension-full-1e69ca9/quantile_summary.csv")
fig,axes=plt.subplots(1,2,figsize=(7.2,2.9),layout="constrained")
for points,color,marker in [(3,"#60666c","o"),(5,"#087e83","s")]:
    group=quantiles.loc[quantiles.method==f"curvature{points}"].sort_values("quantile")
    axes[0].plot(group.retention_pct,group.coverage_pct,label=f"Q{points}",
                 color=color,marker=marker)
    axes[1].plot(group["quantile"],group.spike_absolute_pct,label=f"Q{points} spike",
                 color=color,marker=marker)
    axes[1].plot(group["quantile"],group.pulse_absolute_pct,label=f"Q{points} pulse",
                 color=color,marker=marker,linestyle="--")
axes[0].set(xlabel="Retention (%)",ylabel="Jump coverage (%)",
            title="Retention versus jump coverage")
axes[1].set(xlabel="Quantile",ylabel="Absolute rejection (%)",title="Injected spike and pulse")
axes[0].legend(frameon=False,fontsize=9)
axes[1].legend(frameon=False,fontsize=8)
fig.savefig(root/"figures/extension_quantile_slides.pdf",bbox_inches="tight")
plt.close(fig)

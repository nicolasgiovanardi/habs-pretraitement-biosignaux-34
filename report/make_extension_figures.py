"""Regenerate aggregate figures from extension results; no raw data."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

COLORS = {3:"#60666c",5:"#087e83",7:"#b87509",9:"#7155a3"}
MARKERS = {3:"o",5:"s",7:"^",9:"D"}
plt.rcParams.update({"font.size":10,"axes.labelsize":10,"axes.titlesize":10,
                     "legend.fontsize":9,"xtick.labelsize":9,"ytick.labelsize":9,
                     "pdf.fonttype":42,"savefig.dpi":300})


def edges(x):
    d=np.diff(x)/2
    return np.r_[x[0]-d[0], x[:-1]+d, x[-1]+d[-1]]


def phase(data,out):
    f=pd.read_csv(data/"phase_diagram.csv")
    fig,axs=plt.subplots(2,3,figsize=(7.2,4.6),layout="constrained")
    a=axs[0,0]
    a.axvspan(4/17,2,color="#087e83",alpha=.13)
    for k,g in f.groupby("points"):
        x=g[["curvature_noise_ratio","bound_noise_ratio"]].drop_duplicates().sort_values("curvature_noise_ratio")
        a.plot(x.curvature_noise_ratio,x.bound_noise_ratio,label=f"{k} points",color=COLORS[k],
               linestyle={3:"--",5:"-",7:"-.",9:":"}[k],linewidth=1.6)
    a.set(xlim=(0,3),ylim=(0,30),xlabel=r"$Mh^2/\eta$",ylabel=r"$T_k/\eta$",title="Sufficient amplitude bound")
    a.legend(loc="upper left",frameon=False,fontsize=8)
    a=axs[1,0]
    a.set_axis_off()
    a.text(.02,.94,"Smallest sufficient bound",weight="bold",va="top",transform=a.transAxes)
    for i,(k,interval) in enumerate([(9,r"$[0,1/13)$"),(7,r"$(1/13,4/17)$"),(5,r"$(4/17,2)$"),(3,r"$(2,\infty)$")]):
        y=.73-.17*i
        a.plot([.02,.12],[y,y],color=COLORS[k],marker=MARKERS[k],transform=a.transAxes)
        a.text(.17,y,f"{k} points: "+interval,va="center",transform=a.transAxes)
    images=[]
    for k,a in zip((3,5,7,9),[axs[0,1],axs[0,2],axs[1,1],axs[1,2]],strict=True):
        g=f[f.points.eq(k)]
        w=g.pivot(index="amplitude_noise_ratio",columns="curvature_noise_ratio",values="midpoint_success_pct")
        xx=w.columns.to_numpy(float); yy=w.index.to_numpy(float)
        images.append(a.pcolormesh(edges(xx),edges(yy),w.to_numpy(),vmin=0,vmax=100,cmap="cividis",shading="flat"))
        z=g[["curvature_noise_ratio","bound_noise_ratio"]].drop_duplicates().sort_values("curvature_noise_ratio")
        ln,=a.plot(z.curvature_noise_ratio,z.bound_noise_ratio,"w--",linewidth=1.3)
        ln.set_path_effects([pe.Stroke(linewidth=2.6,foreground="#222222"),pe.Normal()])
        a.set(xlim=(0,3),ylim=(2,30),xlabel=r"$Mh^2/\eta$",ylabel=r"$A/\eta$",title=f"{k} points")
    fig.colorbar(images[-1],ax=axs[:,1:],label="Spike-only rejection (%)",shrink=.94)
    fig.savefig(out/"extension_phase.pdf",bbox_inches="tight")
    plt.close(fig)


def prevalence(data,out):
    f=pd.read_csv(data/"prevalence_summary.csv")
    fig,axs=plt.subplots(2,2,figsize=(7.2,4.5),layout="constrained",sharex=True,sharey=True)
    vals=sorted(f.prevalence.unique())
    for row,A in enumerate((.1,.5)):
        for col,m in enumerate(("recall_pct","precision_pct")):
            a=axs[row,col]
            for (k,pattern),g in f[f.amplitude_mm.eq(A)].groupby(["points","pattern"]):
                g=g.sort_values("prevalence")
                a.plot(range(len(vals)),g[m],label=f"Q{k}, {pattern}",
                       color=COLORS[k],marker=MARKERS[k],linestyle="-" if pattern=="isolated" else "--",
                       markersize=4,linewidth=1.5)
            if m=="recall_pct":
                ceiling=f[(f.points==5)&(f.amplitude_mm==A)&(f.pattern=="isolated")].sort_values("prevalence")
                a.plot(range(len(vals)),ceiling.recall_ceiling_pct,"k:",label="Q5 budget ceiling",linewidth=1.5)
            a.set(title=f"{A:g} mm | {m.split('_')[0].capitalize()}",ylim=(-2,103),
                  xticks=range(len(vals)),xticklabels=[f"{100*v:g}" for v in vals])
            a.grid(axis="y",alpha=.2)
            if col==0:a.set_ylabel("Rate (%)")
            if row==1:a.set_xlabel("Samples with injected artifacts (%)")
    handles,labels=axs[0,0].get_legend_handles_labels()
    try:
        fig.legend(handles,labels,loc="outside lower center",ncol=3,frameon=False)
    except ValueError:
        # Older Matplotlib versions do not support outside legend placement.
        fig.set_layout_engine(None)
        fig.subplots_adjust(left=.09,right=.98,bottom=.25,top=.94,hspace=.35,wspace=.12)
        fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.015),ncol=3,frameon=False)
    fig.savefig(out/"extension_prevalence.pdf",bbox_inches="tight")
    plt.close(fig)


def cohort(data,out):
    f=pd.read_csv(data/"matched_summary.csv")
    a=pd.read_csv(data/"matched_contrasts.csv")
    methods=["speed_mad","size_zscore","curvature3","binocular","loess","kret_ranked","moving_average"]
    labels=["Speed","Size","3-point","Binocular","LOESS","Kret-ranked","Moving avg."]
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.5),layout="constrained")
    for j,target in enumerate((97,98,99)):
        values=[]
        for m in methods:
            c=f"panel=pairwise|comparison={m}|method={m}|target={target} vs panel=pairwise|comparison={m}|method=curvature5|target={target}"
            z=a[(a.metric=="coverage_pct")&(a.contrast==c)]
            if z.empty:values.append((np.nan,np.nan,np.nan));continue
            v=z.iloc[0];values.append((-v.estimate,-v.bca_high,-v.bca_low))
        x,lo,hi=np.asarray(values).T
        y=np.arange(len(methods))+(j-1)*.2
        axs[0].scatter(x,y,label=f"{target}%",marker=("o","s","^")[j],s=22)
        for i,(l,h) in enumerate(zip(lo,hi)):
            if np.isfinite(l+h):axs[0].plot([l,h],[y[i],y[i]],color=f"C{j}",linewidth=1)
    axs[0].axvline(0,color="gray",linewidth=1)
    axs[0].set(yticks=np.arange(len(methods)),yticklabels=labels,xlabel="CLEAR minus competitor (pp)",title="Pairwise jump coverage")
    axs[0].invert_yaxis();axs[0].legend(frameon=False)
    for k in (3,5,7,9):
        g=f[(f.panel=="stencil")&(f.method==f"curvature{k}")].sort_values("target")
        axs[1].plot(g.target,g.coverage_pct,marker=MARKERS[k],color=COLORS[k],label=f"{k} points")
    axs[1].set(xlabel="Target retention (%)",ylabel="Jump coverage (%)",xticks=[97,98,99],title="Neighborhood size comparison")
    axs[1].legend(frameon=False)
    fig.savefig(out/"extension_matched.pdf",bbox_inches="tight");plt.close(fig)
    q=pd.read_csv(data/"quantile_summary.csv")
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.9),layout="constrained")
    for k in (3,5):
        g=q[q.method==f"curvature{k}"].sort_values("quantile")
        axs[0].plot(g.retention_pct,g.coverage_pct,label=f"Q{k}",color=COLORS[k],marker=MARKERS[k])
        axs[1].plot(g["quantile"],g.spike_absolute_pct,label=f"Q{k} spike",color=COLORS[k],marker=MARKERS[k])
        axs[1].plot(g["quantile"],g.pulse_absolute_pct,label=f"Q{k} pulse",color=COLORS[k],marker=MARKERS[k],linestyle="--")
    axs[0].set(xlabel="Retention (%)",ylabel="Jump coverage (%)",title="Retention versus jump coverage")
    axs[1].set(xlabel="Quantile",ylabel="Absolute rejection (%)",title="Injected spike and pulse")
    axs[0].legend(frameon=False);axs[1].legend(frameon=False,fontsize=8)
    fig.savefig(out/"extension_quantile.pdf",bbox_inches="tight");plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--out",type=Path,default=Path(__file__).parent/"figures")
    parser.add_argument("--cohort",action="store_true",help="Generate cohort figures only for a verified cohort")
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    phase(args.data,args.out);prevalence(args.data,args.out)
    if args.cohort:cohort(args.data,args.out)


if __name__=="__main__":
    main()

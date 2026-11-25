"""Regenerate figures/tables from supplied archive and latest standalone timing CSVs.
Usage: python make_figures.py /path/to/habs-available-experiment-results.zip /path/to/habs-full-cohort-compute-and-uncertainty.zip
"""
import sys, zipfile
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ROOT=Path(__file__).resolve().parent
F=ROOT/'figures'; F.mkdir(exist_ok=True)
Z=zipfile.ZipFile(sys.argv[1]); T=zipfile.ZipFile(sys.argv[2])
def timing(name):
    with T.open(name) as file: return pd.read_csv(file)
def read(name):
    with Z.open(name) as f: return pd.read_csv(f)
J='five_point_corrected_mask/joint_curvature/'
R='five_point_corrected_mask/joint_robustness/'
B='corrected_mask_partial_full_run/blink_synthetic/'
S='corrected_mask_partial_full_run/study/'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'figure.dpi':150})
C3='#64748b'; C5='#087f8c'; ACC='#d97706'; BG='#cbd5e1'
def save(fig,name):
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.04);plt.close(fig)
# Figure 1: schematic, deliberately not actual data.
fig,axs=plt.subplots(3,1,figsize=(3.35,3.25),sharex=True,layout='constrained')
t=np.arange(100); x=4+.09*np.sin(t/12); x[19:27]=np.nan; x[62]+=1.0; x[83]-=.6
base=np.zeros(100,bool);base[17:29]=1; extra=np.zeros(100,bool);extra[[62,83]]=1
for ax, y, title in zip(axs,[x,np.where(base,np.nan,x),np.where(base|extra,np.nan,x)],['Input (illustrative)','Stage 1: range / blink mask','Stage 2: local residual rejection']):
    ax.plot(t,y,color=C5,lw=1.3); ax.set_ylim(3.15,5.23);ax.set_title(title,loc='left',pad=3);ax.set_yticks([4,5]);ax.set_ylabel('mm');ax.grid(axis='y',alpha=.17)
axs[0].scatter(t[extra],x[extra],color=ACC,s=18,zorder=3)
for ax in axs[1:]:ax.axvspan(17,28,color=BG,alpha=.45)
axs[2].scatter(t[extra],x[extra],facecolors='none',edgecolors=ACC,s=25,zorder=3);axs[-1].set_xlabel('Sample index');save(fig,'pipeline')
# Figure 2: two-panel main quality results.
j=read(J+'joint_heldout_summary.csv').set_index('candidate'); names=['fixed','fixed5','mad3','mad5','quantile','quantile5']; labels=['Fixed 3','Fixed 5','MAD 3','MAD 5','Q 3','Q 5']
fig,ax=plt.subplots(figsize=(3.4,2.5),layout='constrained')
for a,b,lab in [('fixed','fixed5','Fixed'),('mad3','mad5','MAD'),('quantile','quantile5','Quantile')]:
    p=j.loc[[a,b]]; ax.plot(p.retention_pct,p.jump_coverage_pct,color='#9ca3af',lw=1.2,zorder=1)
    ax.scatter(p.retention_pct,p.jump_coverage_pct,c=[C3,C5],s=[37,55],marker='o',zorder=2)
for name,label in zip(names,labels):
    offsets={'fixed':(5,-11),'fixed5':(5,-2),'mad3':(4,-4),'mad5':(5,-10),'quantile':(-28,-12),'quantile5':(5,4)}
    ax.annotate(label,(j.loc[name,'retention_pct'],j.loc[name,'jump_coverage_pct']),xytext=offsets[name],textcoords='offset points',fontsize=8)
ax.set(xlabel='Observed retention (%)',ylabel='Jump coverage (%)',xlim=(97.35,97.84),ylim=(32,54));ax.grid(alpha=.2);save(fig,'joint_tradeoff')
# Figure 3: complete vs partial and negative control.
b=read(B+'blink_synthetic_summary.csv'); sel=['missing_range','blink_events_only','current_mask','template_plus_invalid']; blabel=['Missing/range','Blink events','Stage 1 mask','Template + invalid'];
fig,ax=plt.subplots(figsize=(3.35,2.5),layout='constrained'); y=np.arange(4);w=.32
for k,scenario,col in [(-1,'complete',C3),(1,'partial',C5)]:
    r=b[(b.scenario==scenario)&(b.metric=='event_recall')].set_index('method').loc[sel];ax.barh(y+k*w/2,100*r.estimate,height=w,color=col,label=scenario.capitalize())
ax.set_yticks(y,blabel);ax.invert_yaxis();ax.set(xlabel='Event recall (%)',xlim=(0,105));ax.legend(loc='lower right',frameon=False);ax.grid(axis='x',alpha=.18);save(fig,'blink_recall')
# Figure 4: runtime per recording.
r=timing('efficiency-full-cohort/runtime_summary.csv'); labels2={'raw':'Raw','mask_only':'Mask only','mask_speed_mad':'Speed MAD','mask_size_zscore':'Size z','mask_curvature':'Fixed 3','mask_curvature5':'Fixed 5','mask_curvature_quantile':'Q 3','mask_curvature5_quantile':'CLEAR','mask_curvature_mad':'MAD 3','mask_curvature5_mad':'MAD 5','mask_binocular_disagreement':'Binocular','mask_loess':'LOESS','mask_kret_filter':'Kret-inspired','mask_moving_average':'Moving avg.'}
r=r.sort_values('median_recording_wall_ms');fig,ax=plt.subplots(figsize=(3.35,3.4),layout='constrained');ax.barh(np.arange(len(r)),r.median_recording_wall_ms,color=[C5 if a=='mask_curvature5_quantile' else BG for a in r.method]);ax.set_yticks(np.arange(len(r)),[labels2[a] for a in r.method]);ax.invert_yaxis();ax.set_xlabel('Median wall time (ms)');ax.grid(axis='x',alpha=.2);save(fig,'runtime')
# Appendix: complete corrected initial panel.
s=read(S+'three_pillars.csv'); print('study columns',s.columns.tolist());
fig,ax=plt.subplots(figsize=(5.9,2.6),layout='constrained');xr='retained_pct_participant_mean';yr='jump_coverage_pct_participant_mean';
if xr not in s.columns: raise ValueError(s.columns)
for _,z in s.iterrows():
    ax.scatter(z[xr],z[yr],s=44,c=C5 if z.method=='mask_curvature' else C3); off={'raw':(-4,-12),'mask_only':(-4,6),'mask_size_zscore':(-39,-12),'mask_moving_average':(-49,5),'mask_speed_mad':(4,-12),'mask_binocular_disagreement':(5,4)}.get(z.method,(5,4));ax.annotate(labels2[z.method],(z[xr],z[yr]),xytext=off,textcoords='offset points',fontsize=8)
ax.set(xlabel='Observed retention (%)',ylabel='Jump coverage (%)',xlim=(91.5,101.5),ylim=(-6,80));ax.grid(alpha=.2);save(fig,'nine_methods')
# Robustness panels: paired participant means, all pointwise BCa from run.
r=read(R+'robustness_intervals.csv'); kv=r.condition.str.extract(r'target_rate_hz=([^|]+)\|points=(\d+)\|policy=(.+)'); r=r.assign(rate=pd.to_numeric(kv[0]),points=pd.to_numeric(kv[1]),policy=kv[2]);
fig,axs=plt.subplots(1,2,figsize=(6.6,2.6),layout='constrained');
for points,color in [(3,C3),(5,C5)]:
    d=r[(r.metric=='step_detection_pct')&(r.policy=='quantile')&(r.points==points)].sort_values('rate');
    axs[0].plot(d.rate,d.estimate,marker='o',color=color,label=f'{points} points');axs[0].fill_between(d.rate,d.bca_low,d.bca_high,color=color,alpha=.13)
q=read(R+'noise_missingness_participants.csv');q=q[(q.perturbation=='random_missingness')&(q.policy=='quantile')].groupby(['points','level'],as_index=False).score_eligible_pct.mean()
for points,color in [(3,C3),(5,C5)]:
    d=q[q.points==points];axs[1].plot(100*d.level,d.score_eligible_pct,marker='o',color=color,label=f'{points} points')
axs[0].set(xlabel='Target sampling rate (Hz)',ylabel='Step detection (%)',title='(a) Resampling');axs[1].set(xlabel='Random missing samples (%)',ylabel='Eligible centers (%)',title='(b) Missingness');
for a in axs:a.grid(alpha=.2);a.legend(frameon=False);save(fig,'robustness') if False else None
save(fig,'robustness')
# Amplitude-duration heatmaps for positive steps and ramps.
a=read(R+'amplitude_duration_participants.csv');a=a[(a.policy=='quantile')&(a.sign==1)];fig,axs=plt.subplots(2,2,figsize=(6.6,4.5),layout='constrained',sharex=True,sharey=True)
for i,shape in enumerate(['step','ramp']):
    for k,points in enumerate([3,5]):
        p=a[(a['shape']==shape)&(a.points==points)].pivot_table(index='amplitude_mm',columns='duration_s',values='event_detection_pct').sort_index(); ax=axs[i,k]; im=ax.imshow(p.values,origin='lower',aspect='auto',vmin=0,vmax=100,cmap='viridis');ax.set_xticks(range(len(p.columns)),[f'{v*1000:g}' for v in p.columns]);ax.set_yticks(range(len(p.index)),[f'{v:g}' for v in p.index]);ax.set_title(f'{shape.capitalize()}, {points} points');
        if k==0:ax.set_ylabel('Amplitude (mm)')
        if i==1:ax.set_xlabel('Duration (ms)')
fig.colorbar(im,ax=axs,label='Event detection (%)',shrink=.85);save(fig,'amplitude_duration')
# Noise / missingness / contiguous gaps, baseline-conditional.
q=read(R+'noise_missingness_participants.csv');q=q[q.policy=='quantile'];fig,axs=plt.subplots(1,3,figsize=(6.6,2.45),layout='constrained')
for ax,pert,label in zip(axs,['gaussian_noise','random_missingness','contiguous_gap'],['Noise SD / baseline SD','Missing fraction','Gap duration (s)']):
    d=q[q.perturbation==pert].groupby(['points','level'],as_index=False).retained_of_original_pct.mean();
    for points,color in [(3,C3),(5,C5)]:
        e=d[d.points==points];ax.plot(e.level,e.retained_of_original_pct,marker='o',color=color,label=f'{points} points')
    ax.set_xlabel(label);ax.ticklabel_format(axis='y',style='plain',useOffset=False);ax.grid(alpha=.2)
axs[0].set_ylim(97.68,97.72);axs[0].set_ylabel('Retained of original (%)');axs[0].legend(frameon=False);save(fig,'noise_missingness')
# Runtime scaling.
d=pd.concat([timing(n) for n in T.namelist() if n.endswith('/scaling_summary.csv')]).groupby(['n_rows','method'],as_index=False)[['wall_ms','peak_traced_mib']].median();fig,axs=plt.subplots(1,2,figsize=(6.6,2.6),layout='constrained');
for name,col,sty in [('mask_curvature_quantile',C3,'-'),('mask_curvature5_quantile',C5,'-'),('mask_curvature5_mad',ACC,'--'),('mask_loess','#a855f7','-.'),('mask_kret_filter','#444444',':')]:
    a=d[d.method==name].sort_values('n_rows');
    for ax,metric in zip(axs,['wall_ms','peak_traced_mib']):ax.plot(a.n_rows,a[metric],marker='o',ms=3,color=col,ls=sty,label=labels2[name]);ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('Samples per eye');ax.grid(alpha=.15,which='both')
axs[0].set_ylabel('Runtime (ms)');axs[1].set_ylabel('Peak traced allocation (MiB)');axs[1].legend(frameon=False,fontsize=7);save(fig,'scaling')

# Historical neighborhood-size grid (separate from corrected-mask results).
n = timing('uncertainty-final/uncertainty_pointwise_and_bands.csv')
n = n[n.family.eq('neighborhood')].copy()
n[['budget','points']] = n.condition.str.extract(r'target_retention_pct=(\d+)\|window_points=(\d+)').astype(int)
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.55), layout='constrained')
for ax, metric, ylabel, title in zip(axs, ['jump_coverage_pct','residual_jumps_per_min'], ['Jump coverage (%)','Residual jumps/min'], ['(a) Coverage','(b) Residual rate']):
    for k, color, marker in [(3,C3,'o'),(5,C5,'s'),(7,ACC,'^'),(9,'#7c3aed','D')]:
        g = n[(n.points==k)&(n.metric==metric)].sort_values('budget')
        ax.errorbar(g.budget,g.estimate,yerr=[g.estimate-g.bca_low,g.bca_high-g.estimate],color=color,marker=marker,linewidth=1.8 if k==5 else 1,capsize=2,label=f'{k} points')
    ax.set(xlabel='Target retention (%)',ylabel=ylabel,title=title,xticks=[97,98,99]);ax.grid(alpha=.2)
axs[0].legend(frameon=False,ncol=2,loc='best');save(fig,'neighborhood_grid')

# Mathematical illustration: exact response to a unit isolated impulse.
fig, axs = plt.subplots(2, 1, figsize=(3.35, 2.4), sharex=True, layout='constrained')
for ax, r, color in zip(axs, [1,2], [C3,C5]):
    k = np.arange(-3,4)
    vals = np.where(k==0,1.,np.where((np.abs(k)<=r)&(k!=0),-1/(2*r),0.))
    ax.axhline(0, color='0.55', lw=.7)
    ax.vlines(k,0,vals,color=color,lw=1.7)
    ax.scatter(k,vals,c=color,s=19,zorder=3)
    ax.set_ylim(-.64,1.12); ax.set_yticks([-.5,0,1]); ax.set_ylabel(f'{2*r+1} points')
    ax.grid(axis='y',alpha=.15)
axs[-1].set_xticks(k); axs[-1].set_xlabel('Offset from impulse (samples)')
save(fig,'impulse_intuition')

# Main-text companion to the coverage table: residual discontinuity burden.
fig, ax = plt.subplots(figsize=(3.35, 1.85), layout='constrained')
for budget,color,marker in [(97,'#64748b','o'),(98,C5,'s'),(99,ACC,'^')]:
    g=n[(n.budget==budget)&(n.metric=='residual_jumps_per_min')].sort_values('points')
    ax.plot(g.points,g.estimate,color=color,marker=marker,markersize=3.5,label=f'{budget}%')
ax.axvline(5,color='#9ca3af',linestyle=':',lw=1)
ax.set(xticks=[3,5,7,9],xlabel='Neighborhood size (points)',ylabel='Residual jumps/min')
ax.legend(title='Retention',frameon=False,ncol=3,fontsize=7,loc='upper center',bbox_to_anchor=(.5,1.28));ax.grid(axis='y',alpha=.18)
save(fig,'neighborhood_residual')

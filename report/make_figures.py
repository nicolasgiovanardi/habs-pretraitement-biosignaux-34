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
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'axes.titlesize':10,'legend.fontsize':10,'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,'figure.dpi':300})
C3='#757575'; C5='#006b77'; ACC='#b66b00'; BG='#d0d0d0'
def save(fig,name):
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.02);plt.close(fig)
# Figure 2: two-panel main quality results.
j=read(J+'joint_heldout_summary.csv').set_index('candidate'); names=['fixed','fixed5','mad3','mad5','quantile','quantile5']; labels=['Fixed 3','Fixed 5','MAD 3','MAD 5','Q 3','Q 5']
fig,ax=plt.subplots(figsize=(3.25,2.05),layout='constrained')
for a,b in [('fixed','fixed5'),('mad3','mad5'),('quantile','quantile5')]:
    p=j.loc[[a,b]]; ax.plot(p.retention_pct,p.jump_coverage_pct,color='#9ca3af',lw=1.2,zorder=1)
    ax.scatter(p.retention_pct.iloc[0],p.jump_coverage_pct.iloc[0],c=C3,s=37,marker='o',zorder=2); ax.scatter(p.retention_pct.iloc[1],p.jump_coverage_pct.iloc[1],c=C5,s=48,marker='s',zorder=2)
for name,label in zip(names,labels):
    offsets={'fixed':(-7,-13),'fixed5':(5,-2),'mad3':(6,5),'mad5':(5,-10),'quantile':(-35,-7),'quantile5':(4,4)}
    ax.annotate(label,(j.loc[name,'retention_pct'],j.loc[name,'jump_coverage_pct']),xytext=offsets[name],textcoords='offset points',fontsize=10)
ax.set(xlabel='Retention (%)',ylabel='Jump coverage (%)',xlim=(97.32,97.91),ylim=(30,55));ax.grid(alpha=.2);save(fig,'joint_tradeoff')
# Figure 3: complete vs partial and negative control.
b=read(B+'blink_synthetic_summary.csv'); sel=['missing_range','blink_events_only','current_mask','template_plus_invalid']; blabel=['Missing/range','Blink events','Stage 1 mask','Template + invalid'];
fig,ax=plt.subplots(figsize=(3.25,2.05),layout='constrained'); y=np.arange(4);w=.32
for k,scenario,col in [(-1,'complete',C3),(1,'partial',C5)]:
    r=b[(b.scenario==scenario)&(b.metric=='event_recall')].set_index('method').loc[sel];ax.barh(y+k*w/2,100*r.estimate,height=w,color=col,edgecolor='0.25',linewidth=.5,hatch='///' if k==1 else '',label=scenario.capitalize())
ax.set_yticks(y,blabel);ax.invert_yaxis();ax.set(xlabel='Event recall (%)',xlim=(0,105));ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False,fontsize=9);ax.grid(axis='x',alpha=.18);save(fig,'blink_recall')
# Figure 4: runtime per recording.
r=timing('efficiency-full-cohort/runtime_summary.csv'); labels2={'raw':'Raw','mask_only':'Mask only','mask_speed_mad':'Speed MAD','mask_size_zscore':'Size z','mask_curvature':'Fixed 3','mask_curvature5':'Fixed 5','mask_curvature_quantile':'Q 3','mask_curvature5_quantile':'CLEAR','mask_curvature_mad':'MAD 3','mask_curvature5_mad':'MAD 5','mask_binocular_disagreement':'Binocular','mask_loess':'LOESS','mask_kret_filter':'Kret-inspired','mask_moving_average':'Moving avg.'}
r=r.sort_values('median_recording_wall_ms');fig,ax=plt.subplots(figsize=(3.25,2.70),layout='constrained');ax.barh(np.arange(len(r)),r.median_recording_wall_ms,color=[C5 if a=='mask_curvature5_quantile' else BG for a in r.method]);ax.set_yticks(np.arange(len(r)),[labels2[a] for a in r.method]);ax.invert_yaxis();ax.set_xlabel('Median wall time (ms)');ax.grid(axis='x',alpha=.2);save(fig,'runtime')
# Appendix: complete corrected initial panel.
s=read(S+'three_pillars.csv')
fig,ax=plt.subplots(figsize=(5.05,2.80),layout='constrained');xr='retained_pct_participant_mean';yr='jump_coverage_pct_participant_mean';
if xr not in s.columns: raise ValueError(s.columns)
label_positions={'raw':(100.55,-2),'mask_only':(100.8,6),'mask_size_zscore':(96.7,20),'mask_moving_average':(96.4,12),'mask_speed_mad':(98.25,2),'mask_binocular_disagreement':(100.0,21),'mask_curvature':(98.25,39),'mask_kret_filter':(95.0,52),'mask_loess':(92.65,76)}
for _,z in s.iterrows():
    color=C5 if z.method=='mask_curvature' else C3
    ax.scatter(z[xr],z[yr],s=44,c=color,marker='s' if z.method=='mask_curvature' else 'o',zorder=3)
    tx,ty=label_positions[z.method]
    ax.annotate(labels2[z.method],(z[xr],z[yr]),xytext=(tx,ty),textcoords='data',ha='left' if tx>=z[xr] else 'right',va='center',fontsize=10,arrowprops=dict(arrowstyle='-',color='.45',lw=.65,shrinkA=2,shrinkB=3))
ax.set(xlabel='Observed retention (%)',ylabel='Jump coverage (%)',xlim=(91.5,103.8),ylim=(-8,82));ax.grid(alpha=.2);save(fig,'nine_methods')
# Robustness panels: paired participant means, all pointwise BCa from run.
r=read(R+'robustness_intervals.csv'); kv=r.condition.str.extract(r'target_rate_hz=([^|]+)\|points=(\d+)\|policy=(.+)'); r=r.assign(rate=pd.to_numeric(kv[0]),points=pd.to_numeric(kv[1]),policy=kv[2]);
fig,axs=plt.subplots(1,2,figsize=(5.55,2.65),layout='constrained');
for points,color in [(3,C3),(5,C5)]:
    d=r[(r.metric=='step_detection_pct')&(r.policy=='quantile')&(r.points==points)].sort_values('rate');
    axs[0].plot(d.rate,d.estimate,marker='o' if points==3 else 's',linestyle='--' if points==3 else '-',color=color,label=f'{points} points');axs[0].fill_between(d.rate,d.bca_low,d.bca_high,color=color,alpha=.13)
q=read(R+'noise_missingness_participants.csv');q=q[(q.perturbation=='random_missingness')&(q.policy=='quantile')].groupby(['points','level'],as_index=False).score_eligible_pct.mean()
for points,color in [(3,C3),(5,C5)]:
    d=q[q.points==points];axs[1].plot(100*d.level,d.score_eligible_pct,marker='o' if points==3 else 's',linestyle='--' if points==3 else '-',color=color,label=f'{points} points')
axs[0].set(xlabel='Target sampling rate (Hz)',ylabel='Step detection (%)',title='(a) Resampling');axs[1].set(xlabel='Random missing samples (%)',ylabel='Scorable samples (%)',title='(b) Missing samples');
for a in axs:a.grid(alpha=.2);a.legend(frameon=False)
save(fig,'robustness')
# Amplitude-duration heatmaps for positive steps and ramps.
a=read(R+'amplitude_duration_participants.csv');a=a[(a.policy=='quantile')&(a.sign==1)];fig,axs=plt.subplots(2,2,figsize=(6.45,4.4),layout='constrained',sharex=True,sharey=True)
for i,shape in enumerate(['step','ramp']):
    for k,points in enumerate([3,5]):
        p=a[(a['shape']==shape)&(a.points==points)].pivot_table(index='amplitude_mm',columns='duration_s',values='event_detection_pct').sort_index(); ax=axs[i,k]; im=ax.imshow(p.values,origin='lower',aspect='auto',vmin=0,vmax=100,cmap='cividis');ax.set_xticks(range(len(p.columns)),[f'{v*1000:g}' for v in p.columns]);ax.set_yticks(range(len(p.index)),[f'{v:g}' for v in p.index]);ax.set_title(f'{shape.capitalize()}, {points} points');
        if k==0:ax.set_ylabel('Amplitude (mm)')
        if i==1:ax.set_xlabel('Duration (ms)')
fig.colorbar(im,ax=axs,label='Event detection (%)',shrink=.85);save(fig,'amplitude_duration')
# Noise / missingness / contiguous gaps, baseline-conditional.
q=read(R+'noise_missingness_participants.csv');q=q[q.policy=='quantile'];fig,axs=plt.subplots(1,3,figsize=(6.45,2.45),layout='constrained')
for ax,pert,label in zip(axs,['gaussian_noise','random_missingness','contiguous_gap'],['Noise SD / baseline SD','Missing fraction','Gap duration (s)']):
    d=q[q.perturbation==pert].groupby(['points','level'],as_index=False).retained_of_original_pct.mean();
    for points,color in [(3,C3),(5,C5)]:
        e=d[d.points==points];ax.plot(e.level,e.retained_of_original_pct,marker='o' if points==3 else 's',linestyle='--' if points==3 else '-',color=color,label=f'{points} points')
    ax.set_xlabel(label);ax.ticklabel_format(axis='y',style='plain',useOffset=False);ax.grid(alpha=.2)
axs[0].set_ylim(97.68,97.72);axs[0].set_ylabel('Retained of original (%)');axs[0].legend(frameon=False);save(fig,'noise_missingness')
# Runtime scaling.
d=pd.concat([timing(n) for n in T.namelist() if n.endswith('/scaling_summary.csv')]).groupby(['n_rows','method'],as_index=False)[['wall_ms','peak_traced_mib']].median();fig,axs=plt.subplots(1,2,figsize=(5.55,2.65),layout='constrained');
for name,col,sty in [('mask_curvature_quantile',C3,'--'),('mask_curvature5_quantile',C5,'-'),('mask_curvature5_mad',ACC,'-.'),('mask_loess','#69559b',(0,(5,2,1,2,1,2))),('mask_kret_filter','#444444',':')]:
    a=d[d.method==name].sort_values('n_rows');
    for ax,metric in zip(axs,['wall_ms','peak_traced_mib']):ax.plot(a.n_rows,a[metric],marker='o',ms=3,color=col,ls=sty,label=labels2[name]);ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('Samples per eye');ax.grid(alpha=.15,which='both')
axs[0].set_ylabel('Runtime (ms)');axs[1].set_ylabel('Peak traced allocation (MiB)');axs[1].legend(frameon=False,fontsize=10);save(fig,'scaling')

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
ax.legend(frameon=False,ncol=3,fontsize=9,loc='upper center',bbox_to_anchor=(.5,1.24),columnspacing=.7,handletextpad=.3);ax.grid(axis='y',alpha=.18)
save(fig,'neighborhood_residual')

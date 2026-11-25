"""Aggregate exploratory analyses from the supplied HABS results archive.
No individual trace, participant identifier, or participant-level CSV is exported.
Usage: python make_eda_figures.py /path/to/habs-available-experiment-results.zip
"""
import sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

F=Path(__file__).resolve().parent/'figures'; F.mkdir(exist_ok=True)
Z=zipfile.ZipFile(sys.argv[1])
G='nine_method_study_validation_geometry/geometry/'
S='corrected_mask_partial_full_run/study/'
def read(path):
    with Z.open(path) as fh: return pd.read_csv(fh)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':8,'axes.titlesize':9,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42})
TEAL='#087f8c'; GRAY='#64748b'; ORANGE='#d97706'; colors=[GRAY,TEAL,ORANGE]
tasks=['artefact','emotion-video','resting-state']; labels=['Artifact','Video','Rest']
def save(fig,name):
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.035); plt.close(fig)
def interval(x):
    return np.nanquantile(x,[.25,.5,.75])
def bars(ax,vals,names,xlabel,cols=None):
    for i,(v,name) in enumerate(zip(vals,names)):
        q=interval(v); col=(cols or [TEAL]*len(vals))[i]
        ax.plot(q[[0,2]],[i,i],color=col,lw=3,solid_capstyle='round');ax.scatter(q[1],i,color=col,s=24,zorder=3,edgecolor='white',linewidth=.5)
    ax.set_yticks(range(len(names)),names);ax.invert_yaxis();ax.set_xlabel(xlabel);ax.grid(axis='x',alpha=.18)
# Timing: effective rates and endpoint disagreement, distinct from synchronization error.
t=read(S+'recordings.csv')
fig,axs=plt.subplots(2,1,figsize=(3.33,2.85),layout='constrained')
axs[0].hist(t.effective_rate_hz,bins=np.arange(75,205,5),color=TEAL,edgecolor='white',linewidth=.45)
axs[0].axvline(200,color=GRAY,ls='--',lw=1,label='Nominal 200 Hz');axs[0].set(xlabel='Record-map effective rate (Hz)',ylabel='Recordings');axs[0].legend(frameon=False,loc='upper left')
x=np.sort(t.timebase_grid_drift_s.to_numpy());axs[1].step(x,np.arange(1,len(x)+1)/len(x)*100,where='post',color=TEAL,lw=1.5);axs[1].set_xscale('log');axs[1].set(xlabel='Export-grid endpoint disagreement (s)',ylabel='Recordings (%)',ylim=(0,101));axs[1].grid(alpha=.18,which='major');save(fig,'eda_timing')
# Signal quality: recording-eye medians and quartiles; no pooled sample quantiles.
q=read(S+'quality.csv');raw=q[q.method.eq('raw')]
fig,axs=plt.subplots(2,1,figsize=(3.33,2.6),layout='constrained')
for i,k in enumerate(tasks):
    d=raw[raw.task.eq(k)]; y=i
    for metric,off,col,marker in [('median_abs_speed_mm_s',-.13,GRAY,'o'),('p95_abs_speed_mm_s',.13,TEAL,'s')]:
        v=interval(d[metric]);axs[0].plot(v[[0,2]],[y+off]*2,color=col,lw=2.5);axs[0].scatter(v[1],y+off,color=col,s=18,marker=marker,label=('Within-eye median' if off<0 else 'Within-eye P95') if i==0 else None,zorder=3)
axs[0].set_yticks(range(3),labels);axs[0].invert_yaxis();axs[0].set_xlabel('Absolute adjacent speed (mm/s)');axs[0].grid(axis='x',alpha=.15)
bars(axs[1],[raw.loc[raw.task.eq(k),'residual_discontinuity_rate_per_min'] for k in tasks],labels,'Raw suspicious episodes/min',colors);save(fig,'eda_quality')
# Rank correlations (combine same-eye geometry feature names, not different axes).
c=read(G+'geometry_correlations.csv');c['feature']=c.variable.replace({'axis_deflection_left_deg':'axis','axis_deflection_right_deg':'axis','center_displacement_left_mm':'center','center_displacement_right_mm':'center'})
features=['gaze_x','gaze_y','gaze_eccentricity_px','axis','center']; fn=['Gaze x','Gaze y','Gaze eccentricity','Axis deflection','Center displacement']
fig,ax=plt.subplots(figsize=(3.33,1.85),layout='constrained');bars(ax,[c.loc[c.feature.eq(f),'spearman_rho'] for f in features],fn,'Signed Spearman correlation');ax.axvline(0,color=GRAY,lw=.8,ls='--');ax.set_xlim(-1,1);save(fig,'eda_correlations')
print('Correlation feature summaries');print(c.groupby('feature').spearman_rho.agg(['count','median',lambda x:x.abs().median(),lambda x:x.quantile(.25),lambda x:x.quantile(.75)]))
# Blocked regression: medians and IQR; positive fraction in labels, negative results preserved.
a=read(G+'blocked_geometry_association.csv');a=a[np.isfinite(a.mse_reduction_pct)]
fig,ax=plt.subplots(figsize=(3.33,1.85),layout='constrained'); groups=[a]+[a[a.task.eq(k)] for k in tasks]; names=['All']+labels
bars(ax,[g.mse_reduction_pct for g in groups],[f'{n} ({(g.mse_reduction_pct>0).mean()*100:.1f}%)' for n,g in zip(names,groups)],'Held-out MSE reduction (%)',[TEAL,*colors]);ax.axvline(0,color=GRAY,lw=.8,ls='--');ax.set_xlim(-10,100);save(fig,'eda_geometry_regression')
# Spatial map: aggregate in normalized recording-relative bin coordinates.
g=read(G+'gaze_maps.csv'); valid=g.dropna(subset=['median_shift_mm']);p=valid.groupby(['participant','bin_x','bin_y']).median_shift_mm.median().reset_index();agg=p.groupby(['bin_x','bin_y']).median_shift_mm.agg(['median','size']);shift=agg['median'].where(agg['size']>=30).unstack('bin_x').reindex(index=range(16),columns=range(16));support=agg['size'].unstack('bin_x').reindex(index=range(16),columns=range(16));
lim=max(.05,float(np.nanmax(np.abs(shift.to_numpy()))));fig,ax=plt.subplots(figsize=(3.33,2.45),layout='constrained');im=ax.imshow(shift,origin='upper',cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest');ax.set_xticks([0,7,15],['Low','Mid','High']);ax.set_yticks([0,7,15],['Low','Mid','High']);ax.set(xlabel='Relative gaze x bin',ylabel='Relative gaze y bin');fig.colorbar(im,ax=ax,shrink=.84,label='Median shift (mm)');save(fig,'eda_gaze_map')
span=valid.groupby(['recording','eye']).median_shift_mm.agg(['min','max','count']);span=span[span['count']>=2];print('gaze map valid rows',len(valid),'valid eyes',len(span),'shift span quartiles',interval(span['max']-span['min']),'aggregate supported bins',int(shift.notna().sum().sum()),'color scale',lim,'support min/max',support.min().min(),support.max().max())
# Equal quantile bins: only recording-eyes with all eight nonempty bins for all nine methods.
m=read(G+'method_geometry.csv');keys=['participant','recording','eye'];complete=m.groupby(keys).agg(rows=('method','size'),methods=('method','nunique'),bins=('eccentricity_bin','nunique'));complete=complete[(complete.rows==72)&(complete.methods==9)&(complete.bins==8)].reset_index()[keys];m=m.merge(complete,on=keys,validate='many_to_one');r=m.groupby(['method','eccentricity_bin'])[['rejected_observed','observed_samples']].sum();r['pct']=100*r.rejected_observed/r.observed_samples
methods=['raw','mask_only','mask_speed_mad','mask_size_zscore','mask_curvature','mask_binocular_disagreement','mask_loess','mask_kret_filter','mask_moving_average']; ml=['Raw','Mask only','Speed MAD','Size z','Fixed 3','Binocular','LOESS','Kret-inspired','Moving avg.']
fig,ax=plt.subplots(figsize=(3.33,2.65),layout='constrained');vals=r.pct.unstack().reindex(methods).to_numpy();im=ax.imshow(vals,aspect='auto',cmap='YlGnBu',vmin=0,vmax=np.ceil(np.nanmax(vals)));ax.set_yticks(range(9),ml);ax.set_xticks(range(8),range(1,9));ax.set_xlabel('Within-recording eccentricity octile');ax.set_title('Observed samples rejected (%)');
for i in range(9):
    for j in range(8): ax.text(j,i,f'{vals[i,j]:.2f}' if i==1 else f'{vals[i,j]:.1f}',ha='center',va='center',fontsize=5.6,color='white' if vals[i,j]>np.nanmax(vals)*.55 else '#1f2937')
for s in ax.spines.values():s.set_visible(False)
fig.colorbar(im,ax=ax,shrink=.8,pad=.025);save(fig,'eda_gaze_rejection')
print('complete bins',len(complete), 'participants',complete.participant.nunique());print(r.pct.unstack().to_string())
# Artifact instructions: within-person event medians, then participant medians/IQR.
e=read(G+'events_geometry.csv');e=e[e.task.eq('artefact')].copy();e['axis_deg']=e[['left_median_axis_deflection_deg','right_median_axis_deflection_deg']].mean(axis=1);e['pupil_mm']=e[['left_median_retained_diameter_mm','right_median_retained_diameter_mm']].mean(axis=1);e['mask_loss_pct']=e[['left_rejected_pct','right_rejected_pct']].mean(axis=1)
markers=[10000,10004,10006,10008,10010,10012,10014,10016,10018]; el=['Quiet rest','Eyes closed','Blink','Eyes horizontal','Eyes vertical','Head rotation','Head tilt','Jaw clench','Swallow']; metrics=['axis_deg','pupil_mm','median_abs_interocular_difference_mm','mask_loss_pct']; ep=e.groupby(['participant','marker'])[metrics].median().reset_index();
fig,axs=plt.subplots(1,2,figsize=(3.33,2.55),layout='constrained',gridspec_kw={'width_ratios':[1.4,1]});bars(axs[0],[ep.loc[ep.marker.eq(k),'axis_deg'] for k in markers],el,'Axis deflection (deg)');bars(axs[1],[ep.loc[ep.marker.eq(k),'median_abs_interocular_difference_mm'] for k in markers],['']*len(markers),'|L - R| (mm)',[GRAY]*len(markers));axs[1].tick_params(axis='y',length=0);save(fig,'eda_instructions')
print('artifact events',len(e),'participants',e.participant.nunique(),'events with positive loss',int((e.mask_loss_pct>0).sum())); print(ep.groupby('marker')[metrics].agg(['count','median']).to_string())
print('mask loss by marker',e.groupby('marker').mask_loss_pct.agg(['size',lambda x:(x>0).sum(),'median','max']).to_string())

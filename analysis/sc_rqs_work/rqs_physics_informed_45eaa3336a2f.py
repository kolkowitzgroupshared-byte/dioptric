import os,sys,json,datetime,itertools
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
sys.path.insert(0,r'C:\Users\matth\GitHub\dioptric')
from analysis.sc_rqs_work.sc_rqs_multimask_reconstruction import matrix
from majorroutines.widefield.rqs_multimask_correlation import digest,split_design
root=Path(r'\\192.168.0.197\G\nvdata\pc_Purcell\branch_master')
group=root.parent/'branch_sc_analysis'/'rqs_multimask_correlation'/'2026_12'/'45eaa3336a2f'
prior=group/'01_standard_reconstruction'
stem=prior/'RQS_45eaa3336a2f_partial_64_settings'
meta=json.loads(stem.with_suffix('.json').read_text());z=np.load(stem.with_suffix('.npz'))
sel=z['selected'];nv=np.flatnonzero(sel);G=z['G'][sel];E=z['G_even'][sel];O=z['G_odd'][sel];A=z['A'];f=z['f_hz'];rows=[]
for path in meta['source_files']:
 m=json.loads(Path(path).read_text());q=m['rqs_correlation_protocol'];parent=m['rqs_multimask_batch']['parent_protocol']
 assert digest(q)==q['sha256'] and digest(parent)==parent['sha256']==meta['parent_sha256']
 assert split_design(parent,m['rqs_multimask_batch']['batch_size'])[m['rqs_multimask_batch']['batch_index']]['sha256']==q['sha256']
 rows.extend([next(s for s in q['steps'] if s['sample_id']==j) for j in q['global_sample_ids']])
assert len(rows)==64 and np.allclose(matrix(parent,rows,f),A)
# Midpoint quadrature, matched nominal spectral span of 27 original bins, 8.2 to 451 kHz.
fine=np.linspace(8.2,451,887);df=fine[1]-fine[0];K=matrix(parent,rows,fine*1000)
f0=parent['larmor_hz']/1000
def norm(x):return x/x.sum()
def peak(center,width):return norm(np.exp(-4*np.log(2)*((fine-center)/width)**2))
t=(fine-fine.min())/(fine.max()-fine.min());bg=np.stack([norm(1-t),norm(t)],axis=1)
centers=np.unique(np.r_[np.arange(20,51,1.),f0]);widths=np.array([2.,4.,6.,8.,10.,15.,20.,25.,30.])
templates=np.array([peak(c,w) for c in centers for w in widths])
shapepars=np.array([(c,w) for c in centers for w in widths])
fixed=peak(f0,10.)
# Separate alternatives, not selected on test data. Gaussian shape is phenomenological.
# Each column of basis is unit mass, coefficients are total relative phase-variance powers.
models={'background':[(bg,np.array([np.nan,np.nan]))],
'fixed_peak':[(fixed[:,None],np.array([f0,10.]))],
'fixed_peak_bg':[(np.column_stack([fixed,bg]),np.array([f0,10.]))],
'free_peak_bg':[(np.column_stack([v,bg]),cw) for v,cw in zip(templates,shapepars)]}
D={k:[K@b for b,_ in v] for k,v in models.items()}
L=np.diff(np.eye(len(f)),n=2,axis=0)
# Exhaustive active-set solution for <=3 nonnegative amplitudes, offset analytically removed.
# Vectorizes over observations, including ensemble as an extra row.
def smallfit(X,Y,tr):
 a=X[tr];mu=a.mean(0);x=a-mu;y=Y-Y.mean(1,keepdims=True)
 n,p=Y.shape[0],a.shape[1];best=np.sum(y*y,axis=1);coef=np.zeros((n,p))
 for l in range(1,p+1):
  for ids in itertools.combinations(range(p),l):
   ids=list(ids);sub=x[:,ids];b=y@np.linalg.pinv(sub).T
   valid=(b>=-1e-10).all(1);b=np.maximum(b,0)
   err=np.sum((y-b@sub.T)**2,axis=1);take=valid&(err<best-1e-13)
   best[take]=err[take];coef[take]=0
   coef[np.ix_(take,ids)]=b[take]
 c=Y.mean(1)-coef@mu
 return best,coef,c
def estimate(name,Y,tr,te,return_profile=False):
 if name=='27_bin':
  x=A[tr];mu=x.mean(0);C=x-mu;Z=np.vstack([C,np.sqrt(.03)*np.linalg.norm(x,2)*L])
  p=np.array([nnls(Z,np.r_[y-y.mean(),np.zeros(len(L))],maxiter=2000)[0] for y in Y])
  c=Y.mean(1)-p@mu
  return dict(pred=p@A[te].T+c[:,None],coef=p,offset=c)
 if name=='constant':
  c=Y.mean(1);return dict(pred=np.broadcast_to(c[:,None],(len(Y),len(te))).copy(),offset=c)
 best=np.full(len(Y),np.inf);idx=np.zeros(len(Y),int);coeff=np.zeros((len(Y),D[name][0].shape[1]));offset=np.zeros(len(Y))
 prof=[]
 for j,x in enumerate(D[name]):
  e,b,c=smallfit(x,Y,tr);take=e<best-1e-12
  best[take]=e[take];idx[take]=j;coeff[take]=b[take];offset[take]=c[take]
  if return_profile:prof.append(e)
 pred=np.array([D[name][j][te]@b+c for j,b,c in zip(idx,coeff,offset)])
 shape=np.array([models[name][j][1] for j in idx])
 spec=np.array([models[name][j][0]@b for j,b in zip(idx,coeff)])
 return dict(pred=pred,coef=coeff,offset=offset,shape=shape,spec=spec,index=idx,sse=best,profile=np.array(prof))
def withmean(x):return np.vstack([x,x.mean(0)])
Y=withmean(G);Ey=withmean(E);Oy=withmean(O);N=len(G);allidx=np.arange(64)
# Independent random train/test setting splits and independent shot halves.
rng=np.random.default_rng(20261206);splits=[rng.permutation(64) for _ in range(8)]
names=['constant','27_bin','background','fixed_peak','fixed_peak_bg','free_peak_bg']
full={};half={};cv={};metrics={};saved={'nv_indices':nv,'G':G,'G_even':E,'G_odd':O,'A':A,'f_hz':f,'fine_khz':fine,'shape_grid':shapepars,'fine_A':K}
for name in names:
 full[name]=estimate(name,Y,allidx,allidx,return_profile=name=='free_peak_bg')
 if name!='constant':half[name]=[estimate(name,y,allidx,allidx) for y in [Ey,Oy]]
 mse=[];base=[];indices=[];preds=[]
 for perm in splits:
  tr,te=perm[:48],perm[48:]
  for y,h in [(Ey,Oy),(Oy,Ey)]:
   r=estimate(name,y[:,tr],tr,te);mse.append(np.mean((r['pred']-h[:,te])**2,axis=1));base.append(np.mean((y[:,tr].mean(1)[:,None]-h[:,te])**2,axis=1))
   indices.append(te);preds.append(r['pred'])
 mse=np.array(mse);base=np.array(base);ratio=mse/(base+1e-15);cv[name]=dict(mse=mse,ratio=ratio,pred=np.array(preds))
 m=dict(median_nv_ratio=float(np.median(ratio[:,:N])),median_nv_rmse=float(np.median(np.sqrt(mse[:,:N]))),fraction_nv_better=float(np.mean(ratio[:,:N]<1-1e-10)),ensemble_median_ratio=float(np.median(ratio[:,N])),ensemble_pooled_ratio=float(mse[:,N].sum()/base[:,N].sum()),ensemble_full_rmse=float(np.sqrt(np.mean((full[name]['pred'][-1]-Y[-1])**2))),ensemble_cv_rmse=float(np.sqrt(mse[:,N].mean())))
 if 'shape' in full[name]:
  r=full[name];m.update(ensemble_center_khz=None if np.isnan(r['shape'][-1,0]) else float(r['shape'][-1,0]),ensemble_fwhm_khz=None if np.isnan(r['shape'][-1,1]) else float(r['shape'][-1,1]),ensemble_coeff=r['coef'][-1].tolist())
  if 'peak' in name:
   amp=r['coef'][:-1,0];ea,oa=[a['coef'][:-1,0] for a in half[name]]
   m.update(nv_positive_peak=int((amp>1e-9).sum()),ensemble_peak_half_amplitudes=[float(a['coef'][-1,0]) for a in half[name]],nv_peak_split_corr=float(np.corrcoef(ea,oa)[0,1]) if ea.std()*oa.std()>0 else None,peak_half_centers=[float(a['shape'][-1,0]) for a in half[name]],peak_half_widths=[float(a['shape'][-1,1]) for a in half[name]])
 metrics[name]=m
 for k,v in full[name].items():saved[name+'_full_'+k]=v
 saved[name+'_cv_mse']=mse;saved[name+'_cv_ratio']=ratio
 if name in half:
  for k in ['coef','shape','pred']:
   if k in half[name][0]:saved[name+'_half_'+k]=np.stack([v[k] for v in half[name]])
 print('RESULT',name,json.dumps(m),flush=True)
# Direct peak-added vs background-only, not just constant baseline. Paired held-out errors.
tests={}
for name in ['fixed_peak_bg','free_peak_bg']:
 mm=cv[name]['mse'];bb=cv['background']['mse'];ratio=mm/(bb+1e-15)
 tests[name]=dict(nv_median_ratio_vs_bg=float(np.median(ratio[:,:N])),nv_fraction_better_vs_bg=float(np.mean(ratio[:,:N]<1-1e-10)),ensemble_median_ratio_vs_bg=float(np.median(ratio[:,N])),ensemble_pooled_ratio_vs_bg=float(mm[:,N].sum()/bb[:,N].sum()),ensemble_folds_better=int((mm[:,N]<bb[:,N]).sum()))
 print('PEAK TEST',name,json.dumps(tests[name]),flush=True)
# Independent batch setting block holdout, same training/test shot halves: stringent shift diagnostic.
batch={}
for name in ['constant','27_bin','background','fixed_peak_bg','free_peak_bg']:
 er=[];b0=[]
 for tr,te in [(np.arange(32),np.arange(32,64)),(np.arange(32,64),np.arange(32))]:
  for y,h in [(Ey,Oy),(Oy,Ey)]:
   pred=estimate(name,y[:,tr],tr,te)['pred']
   er.append(np.mean((pred-h[:,te])**2,axis=1));b0.append(np.mean((y[:,tr].mean(1)[:,None]-h[:,te])**2,axis=1))
 er=np.array(er);b0=np.array(b0);batch[name]=dict(nv_median_ratio=float(np.median(er[:,:N]/(b0[:,:N]+1e-15))),ensemble_pooled_ratio=float(er[:,N].sum()/b0[:,N].sum()))
# Profile shape for ensemble; shape identification conditional on peak; no formal CI.
r=full['free_peak_bg'];prof=r['profile'][:,-1].reshape(len(centers),len(widths));delta=prof-prof.min()
summary=dict(group_id=meta['group_id'],n_settings=64,n_nvs=N,expected_larmor_khz=f0,models=metrics,peak_added_tests=tests,batch_holdout=batch,shape_grid_centers_khz=centers.tolist(),shape_grid_fwhm_khz=widths.tolist(),notes=['Gaussian peak is a phenomenological prior, not a quantum bath linewidth model. Fixed center from saved field, fixed 10 kHz FWHM is an illustrative prior. Free grid is 20-50 kHz plus exact Larmor, FWHM 2-30 kHz. Peak and background powers nonnegative; free additive intercept. Background is nonnegative mixture of two linear ramps over 8.2-451 kHz.','16 paired 48/16 setting and shot-half tests, 95 NVs, 1520 NV-fold comparisons (not independent). All shape/amplitude choices made on training observations only. No independent external dataset.','Relative integrated phase-variance weights, not magnetic PSD. Sign +1 and ideal pulses inherited. Drift and possible batch offset unresolved. Fine grid approximates continuous forward integral; no claim of fine frequency resolution. Width is not calibrated and can be poorly identified.'])
print('BATCH',json.dumps(batch),flush=True)
out=group/'03_physics_informed'/('physics_informed_'+datetime.datetime.now().strftime('%H%M%S'));out.mkdir(exist_ok=False)
(out/'physics_informed_summary.json').write_text(json.dumps(summary,indent=2));np.savez_compressed(out/'physics_informed_results.npz',**saved)
# Persist script next to outputs for reproducibility.
import shutil
shutil.copy2(__file__,out/'physics_informed_analysis.py')
labels=['Constant','27 bins','Background','Fixed peak','Fixed + bg','Free + bg'];x=np.arange(len(names))
def fig1():
 fig,ax=plt.subplots(2,2,figsize=(12,8.5),layout='constrained');fig.suptitle('RQS | Physics-informed spectral estimator\n64 measured settings / 95 consistently selected NVs',fontsize=17)
 a=ax[0,0];a.bar(x-.18,[metrics[m]['median_nv_ratio'] for m in names],.36,label='Median NV');a.bar(x+.18,[metrics[m]['ensemble_pooled_ratio'] for m in names],.36,label='Ensemble pooled');a.axhline(1,ls='--',c='gray');a.set_xticks(x,labels,rotation=20,ha='right');a.set(ylabel='Held-out MSE / constant baseline',title='Prediction on independent settings and shots');a.legend(fontsize=8)
 a=ax[0,1];a.plot(f/1000,full['27_bin']['coef'][-1]/16.4,'.-',label='27-bin (density equivalent)')
 for m in ['background','fixed_peak_bg','free_peak_bg']:a.plot(fine,full[m]['spec'][-1]/df,label=m.replace('_',' '))
 a.axvline(f0,ls=':',c='gray');a.set(xlim=(8.2,150),xlabel='Frequency (kHz)',ylabel='Relative power / kHz',title='Ensemble spectra (low-frequency zoom)');a.legend(fontsize=8)
 a=ax[1,0];a.plot(Y[-1],'.',label='Measured ensemble')
 for m in ['27_bin','background','fixed_peak_bg','free_peak_bg']:a.plot(full[m]['pred'][-1],lw=1,label=m.replace('_',' '))
 a.set(xlabel='Acquired setting ID',ylabel='G',title='Full-data fits');a.legend(fontsize=7,ncol=2)
 a=ax[1,1];im=a.pcolormesh(centers,widths,delta.T,shading='nearest');fig.colorbar(im,ax=a,label='Training SSE above minimum');a.axvline(f0,ls=':',c='white');a.set(xlabel='Peak center (kHz)',ylabel='FWHM (kHz)',title='Ensemble shape profile (not a confidence interval)')
 for a in ax.flat:a.grid(alpha=.12)
 return fig
def fig2():
 fig,ax=plt.subplots(2,2,figsize=(12,8.5),layout='constrained');fig.suptitle('Individual NV inference and reproducibility',fontsize=17)
 for a,m in [(ax[0,0],'fixed_peak_bg'),(ax[0,1],'free_peak_bg')]:
  ea,oa=[v['coef'][:-1,0] for v in half[m]]
  lim=max(ea.max(),oa.max(),1e-3);a.scatter(ea,oa,s=12,alpha=.7);a.plot([0,lim],[0,lim],ls='--',c='gray');a.set(xlabel='Even-run peak power',ylabel='Odd-run peak power',title=m.replace('_',' ')+' amplitude')
 a=ax[1,0];r=full['free_peak_bg'];ok=r['coef'][:-1,0]>1e-9;a.scatter(r['shape'][:-1,0][ok],r['shape'][:-1,1][ok],c=r['coef'][:-1,0][ok],s=22);a.axvline(f0,ls='--',c='gray');a.set(xlabel='Peak center (kHz)',ylabel='FWHM (kHz)',title='Free-shape fits with positive peak power')
 a=ax[1,1]
 for m in ['fixed_peak_bg','free_peak_bg']:a.hist(np.clip(cv[m]['mse'][:,:N]/(cv['background']['mse'][:,:N]+1e-15),0,3).ravel(),bins=35,histtype='step',label=m.replace('_',' '))
 a.axvline(1,ls='--',c='gray');a.set(xlabel='Held-out MSE / background-only MSE (clipped at 3)',ylabel='NV-fold comparisons',title='Does adding the peak improve prediction?');a.legend(fontsize=8)
 for a in ax.flat:a.grid(alpha=.12)
 return fig
def fig3():
 fig=plt.figure(figsize=(12,9));fig.text(.07,.94,'PHYSICS-INFORMED RQS / METHODS AND LIMITATIONS',fontsize=12,weight='bold');fig.text(.07,.88,'Reduced-dimensional model comparison',fontsize=23,weight='bold')
 fig.text(.07,.79,r'$P(f)=a\,\mathcal{N}(f;f_c,w)+b_{\ell}B_{\ell}(f)+b_h B_h(f),\quad a,b_\ell,b_h\geq0$',fontsize=17)
 fig.text(.07,.73,'Gaussian peak of unit integrated power; two smooth nonnegative linear background ramps.\nForward response integrates each template against the actual ideal filter kernel A(f), plus free offset.\nFixed center = 33.3996 kHz, FWHM = 10 kHz (assumed); free center 20-50 kHz, width 2-30 kHz.\nAll parameters fitted on training data only. 27-bin benchmark uses lambda 0.03.',fontsize=11,va='top',linespacing=1.5)
 lines=['Model                             Median NV ratio     Ensemble pooled ratio     Ensemble CV RMSE']
 for m,l in zip(names,labels):lines.append(f"{l:30s} {metrics[m]['median_nv_ratio']:>10.3f} {metrics[m]['ensemble_pooled_ratio']:>23.3f} {metrics[m]['ensemble_cv_rmse']:>24.4f}")
 fig.text(.07,.56,'\n'.join(lines),family='monospace',fontsize=10,va='top',linespacing=1.55)
 fig.text(.07,.31,'16 paired holdouts from 8 setting splits; independent even/odd runs, 48 train / 16 test.\nRepeated folds share data. Scores below one favor the model, not evidence of a physical detection.\nGaussian linewidth is phenomenological; amplitude can be zero; free shape then unidentified.\nFine-grid quadrature is numerical integration, not increased spectral resolution. Sign +1 inherited.\nIdeal classical filters; relative phase variance. Drift metadata and batch systematics unresolved.\nFull 128-setting acquisition and external validation are still needed.',fontsize=11,va='top',linespacing=1.5)
 return fig
with PdfPages(out/'RQS_physics_informed_estimator.pdf') as pdf:
 for i,fig in enumerate([fig1(),fig2(),fig3()],1):pdf.savefig(fig);fig.savefig(out/f'preview_{i}.png',dpi=110);plt.close(fig)
 # all consistently selected NVs; compare traces and density, exclude unselected from inference.
 for start in range(0,N,4):
  fig,axes=plt.subplots(4,2,figsize=(12,10),layout='constrained');fig.suptitle('Individual NV comparisons | measured 64 settings',fontsize=17)
  for j,(a,b) in enumerate(axes):
   i=start+j
   if i>=N:a.axis('off');b.axis('off');continue
   a.plot(G[i],'.',ms=2.7,label='Measured')
   for m in ['27_bin','fixed_peak_bg','free_peak_bg']:a.plot(full[m]['pred'][i],lw=.85,label=m.replace('_',' '))
   a.set(title=f'NV {nv[i]:03d} | correlations',xlabel='Setting',ylabel='G')
   b.plot(f/1000,full['27_bin']['coef'][i]/16.4,'.-',ms=2,label='27 bins')
   for m in ['fixed_peak_bg','free_peak_bg']:b.plot(fine,full[m]['spec'][i]/df,lw=1,label=m.replace('_',' '))
   b.axvline(f0,ls=':',c='gray');b.set(xlim=(8.2,150),title=f'NV {nv[i]:03d} | low-frequency spectrum',xlabel='Frequency (kHz)',ylabel='Relative power/kHz')
   if j==0:a.legend(fontsize=7,ncol=2);b.legend(fontsize=7)
   for t in (a,b):t.grid(alpha=.12);t.tick_params(labelsize=8)
  pdf.savefig(fig)
  if start==0:fig.savefig(out/'preview_4.png',dpi=105)
  plt.close(fig)
 count=pdf.get_pagecount();assert count==27
print('SAVED',str(out),'PAGES',count,flush=True)

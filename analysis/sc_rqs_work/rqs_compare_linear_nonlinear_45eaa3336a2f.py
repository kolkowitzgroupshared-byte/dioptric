import os,sys,json,datetime
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from scipy.optimize import nnls,least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
sys.path.insert(0,r'C:\Users\matth\GitHub\dioptric')
from analysis.sc_rqs_work.sc_rqs_multimask_reconstruction import response,matrix
from majorroutines.widefield.rqs_multimask_correlation import digest,split_design
root=Path(r'\\192.168.0.197\G\nvdata\pc_Purcell\branch_master')
group=root.parent/'branch_sc_analysis'/'rqs_multimask_correlation'/'2026_12'/'45eaa3336a2f'
prior=group/'01_standard_reconstruction'
stem=prior/'RQS_45eaa3336a2f_partial_64_settings'
meta=json.loads(stem.with_suffix('.json').read_text());z=np.load(stem.with_suffix('.npz'))
A=z['A'];f=z['f_hz'];sel=z['selected'];G=z['G'][sel];n=len(G);nums=[];ra=[];rb=[];rows=[]
for path in meta['source_files']:
 p=Path(path);m=json.loads(p.read_text());q=m['rqs_correlation_protocol'];parent=m['rqs_multimask_batch']['parent_protocol']
 assert digest(q)==q['sha256'] and digest(parent)==parent['sha256']==meta['parent_sha256']
 assert split_design(parent,m['rqs_multimask_batch']['batch_size'])[m['rqs_multimask_batch']['batch_index']]['sha256']==q['sha256']
 assert all(sorted(x)==list(range(128)) for x in m['step_ind_master_list'])
 c=np.load(p.with_suffix('.npz'))['counts'][:,sel];assert np.isfinite(c).all()
 ra.append(c[1,:,:,:,::2].mean(axis=(2,3),dtype=np.float64));rb.append(c[1,:,:,:,1::2].mean(axis=(2,3),dtype=np.float64))
 num=[]
 for sid in q['global_sample_ids']:
  ix=[i for i,s in enumerate(q['steps']) if s['sample_id']==sid];w=np.array([q['steps'][i]['weight'] for i in ix]);assert len(ix)==4 and w.sum()==0
  num.append(np.take(c[0],ix,axis=2).mean(axis=3,dtype=np.float64)@w/2)
  rows.append(q['steps'][ix[0]])
 nums.append(np.stack(num,axis=2));del c
assert np.allclose(matrix(parent,rows,f),A)
num=np.concatenate(nums,axis=2);dr=np.mean(np.array(ra)-np.array(rb),axis=0)
T=parent['duration_us']*1e-6
powers={k:abs(response(f,v['pulse_centers_ns'],T))**2 for k,v in parent['masks'].items()}
H=np.array([(powers[r['r']]+powers[r['s']])/2 for r in rows])
# Classical zero-mean Gaussian phases: E sin(phi_r)sin(phi_s) = exp(-H p) sinh(A p).
# Evaluate as difference of two nonnegative exponential arguments (stable at large p).
U=H-A;V=H+A;assert np.min(U)>-1e-10 and np.min(V)>-1e-10
U=np.maximum(U,0);V=np.maximum(V,0)
L=np.diff(np.eye(len(f)),n=2,axis=0);lam=.03
def shots(ix):
 den=dr[:,ix].mean(1);x=num[:,ix,:]/den[:,None,None]
 mean=x.mean(1);var=x.var(1,ddof=1)/len(ix)
 # Ensemble weights estimated from synchronous run means within each batch; no assumed independent NV noise.
 e=x.mean(0);ev=e.var(0,ddof=1)/len(ix)
 return mean,var,e.mean(0),ev
F,Fvar,FE,FEvar=shots(np.arange(400));E,Evar,EE,EEvar=shots(np.arange(0,400,2));O,Ovar,OE,OEvar=shots(np.arange(1,400,2))
assert np.allclose(F,G,atol=1e-9) and np.allclose(E,z['G_even'][sel]) and np.allclose(O,z['G_odd'][sel])
print('INPUT verified',F.shape,'phase-noise median',np.median(np.sqrt(Fvar)),flush=True)
models=['linear','weighted_linear','gaussian','weighted_gaussian']
def weights(var):
 # Fixed 50% shrinkage toward training median; no test observations used.
 v=.5*var+.5*np.median(var);w=1/np.sqrt(np.maximum(v,1e-15));return w/np.sqrt(np.mean(w*w))
def pred(p,idx,nonlin):
 if not nonlin:return A[idx]@p
 return .5*(np.exp(-U[idx]@p)-np.exp(-V[idx]@p))
def fit(y,var,idx,model):
 wt=weights(var) if model.startswith('weighted') else np.ones(len(y))
 a=A[idx];u=U[idx];v=V[idx];w2=wt**2;w2/=w2.sum()
 def center(x):
  return x-(w2@x)
 C=center(a);scale=np.linalg.norm(wt[:,None]*a,2);pen=np.sqrt(lam)*scale*L
 init=nnls(np.vstack([wt[:,None]*C,pen]),np.r_[wt*center(y),np.zeros(len(L))],maxiter=2000)[0]
 if 'gaussian' not in model:return init,float(w2@(y-a@init)),True,False
 def fun(p):
  h=.5*(np.exp(-u@p)-np.exp(-v@p))
  return np.r_[wt*center(h-y),pen@p]
 def jac(p):
  j=.5*(-np.exp(-u@p)[:,None]*u+np.exp(-v@p)[:,None]*v)
  return np.vstack([wt[:,None]*center(j),pen])
 fit1=least_squares(fun,np.maximum(init,1e-9),jac=jac,bounds=(0,np.inf),ftol=1e-6,xtol=1e-6,gtol=1e-7,max_nfev=90)
 # Compare a larger-phase start; retain the better training objective only.
 fit2=least_squares(fun,np.maximum(3*init,0.02),jac=jac,bounds=(0,np.inf),ftol=1e-6,xtol=1e-6,gtol=1e-7,max_nfev=90)
 best=min((fit1,fit2),key=lambda x:x.cost);p=best.x
 return p,float(w2@(y-pred(p,idx,True))),bool(best.success),bool(abs(fit1.cost-fit2.cost)>1e-4*max(1e-9,min(fit1.cost,fit2.cost)))
rng=np.random.default_rng(20261206);folds=[rng.permutation(64) for _ in range(3)];allidx=np.arange(64)
results={};arrays={'f_hz':f,'A':A,'H':H,'G':F,'G_even':E,'G_odd':O,'var_full':Fvar,'nv_indices':np.flatnonzero(sel)}
for model in models:
 coeff=[];offset=[];ok=[];multi=[]
 for y,var in zip(F,Fvar):
  p,c,s,m=fit(y,var,allidx,model);coeff.append(p);offset.append(c);ok.append(s);multi.append(m)
 P=np.array(coeff);c=np.array(offset);nonlin='gaussian' in model
 fullpred=np.array([pred(p,allidx,nonlin)+b for p,b in zip(P,c)])
 ep,ec,es,em=fit(FE,FEvar,allidx,model)
 err=[];base=[];enserr=[];ensbase=[];success=[];different=[]
 for i,perm in enumerate(folds):
  tr,te=perm[:48],perm[48:]
  for g,gv,h,ge,gev,he in [(E,Evar,O,EE,EEvar,OE),(O,Ovar,E,OE,OEvar,EE)]:
   for j in range(n):
    p,c,s,m=fit(g[j,tr],gv[j,tr],tr,model)
    err.append(np.mean((pred(p,te,nonlin)+c-h[j,te])**2));base.append(np.mean((g[j,tr].mean()-h[j,te])**2));success.append(s);different.append(m)
   p,c,s,m=fit(ge[tr],gev[tr],tr,model);enserr.append(np.mean((pred(p,te,nonlin)+c-he[te])**2));ensbase.append(np.mean((ge[tr].mean()-he[te])**2))
  print('FOLD',model,i+1,'of 3',flush=True)
 rr=np.array(err)/(np.array(base)+1e-15);ee=np.array(enserr)/(np.array(ensbase)+1e-15)
 residual=F-fullpred
 result=dict(cv_median_ratio=float(np.median(rr)),cv_fraction_better=float(np.mean(rr<1)),cv_median_rmse=float(np.median(np.sqrt(err))),ensemble_cv_median_ratio=float(np.median(ee)),ensemble_cv_ratios=ee.tolist(),full_median_rmse=float(np.median(np.sqrt(np.mean(residual**2,1)))),ensemble_full_rmse=float(np.sqrt(np.mean((pred(ep,allidx,nonlin)+ec-FE)**2))),ensemble_peak_khz=float(f[ep.argmax()]/1000),ensemble_max_Hp=float(np.max(H@ep)),ensemble_median_Hp=float(np.median(H@ep)),full_converged=int(sum(ok)),cv_converged=int(sum(success)),cv_total=len(success),full_multistart_disagreement=int(sum(multi)),cv_multistart_disagreement=int(sum(different)))
 results[model]=result
 arrays.update({model+'_P':P,model+'_pred':fullpred,model+'_ensemble':ep,model+'_ensemble_pred':pred(ep,allidx,nonlin)+ec,model+'_cv_ratio':rr,model+'_cv_ensemble_ratio':ee})
 print('RESULT',model,json.dumps(result),flush=True)
# Unregularized per-bin SD = sqrt(diag((Ac.T Ac)^-1)) * empirical median setting SD.
C=A-A.mean(0);_,sv,vh=np.linalg.svd(C,full_matrices=False);eta=np.sqrt(np.sum((vh.T/sv)**2,axis=1))
sigma=float(np.median(np.sqrt(Fvar)))
# Linear ridge diagnostic: unconstrained resolution matrix (not the constrained estimator covariance).
K=np.linalg.solve(C.T@C+lam*np.linalg.norm(A,2)**2*(L.T@L),C.T)
ridge_eta=np.sqrt(np.sum(K*K,axis=1))
summary=dict(source=str(stem),models=results,median_run_based_setting_sem=sigma,unregularized_eta_range=[float(eta.min()),float(eta.max())],unregularized_sd_range=[float(eta.min()*sigma),float(eta.max()*sigma)],ridge_sd_range=[float(ridge_eta.min()*sigma),float(ridge_eta.max()*sigma)],notes=['Classical stationary zero-mean Gaussian phase hypothesis, ideal instantaneous pulses, sign +1 inherited. Not a quantum spin-bath forward model.','3 deterministic 48/16 setting folds, both train/test shot-half directions, 95 NVs; 570 paired NV-fold comparisons. No test tuning.','Weights estimated from training run variance with 50% median shrinkage; denominator uncertainty and cross-setting covariance not modeled.','Fixed lambda .03, same second-difference penalty scaling as prior; nonlinear two starts, local solutions possible.','Unregularized uncertainty assumes independent equal noise; ridge uncertainty omits bias and nonnegative constraints.'])
print('FINAL',json.dumps(summary),flush=True)
out=group/'02_linear_vs_nonlinear'/('model_comparison_'+datetime.datetime.now().strftime('%H%M%S'));out.mkdir(exist_ok=False)
(out/'model_comparison.json').write_text(json.dumps(summary,indent=2));np.savez_compressed(out/'model_comparison.npz',**arrays,eta=eta,ridge_eta=ridge_eta)
labels=['Linear','Weighted linear','Gaussian nonlinear','Weighted nonlinear'];fk=f/1000
def page1():
 fig,ax=plt.subplots(2,2,figsize=(12,8.5),layout='constrained');fig.suptitle('RQS | Linear vs finite-phase Gaussian inversion\n64 settings / 95 NVs / 800 shots per phase',fontsize=17)
 ax[0,0].plot(fk,eta*sigma,'.-',label='Unregularized');ax[0,0].plot(fk,ridge_eta*sigma,'.-',label='Unconstrained regularized');ax[0,0].set(xlabel='Frequency (kHz)',ylabel='Estimated bin SD',title='Noise amplification (not confidence intervals)');ax[0,0].legend()
 for model,label in zip(models,labels):ax[0,1].plot(fk,arrays[model+'_ensemble'],'.-',label=label,ms=3)
 ax[0,1].axvline(parent['larmor_hz']/1000,ls='--',color='gray');ax[0,1].set(xlabel='Frequency (kHz)',ylabel='Relative bin power',title='Ensemble fitted spectra');ax[0,1].legend(fontsize=8)
 ax[1,0].bar(np.arange(4)-.18,[results[m]['cv_median_ratio'] for m in models],.36,label='Median NV');ax[1,0].bar(np.arange(4)+.18,[results[m]['ensemble_cv_median_ratio'] for m in models],.36,label='Ensemble');ax[1,0].axhline(1,ls='--',color='gray');ax[1,0].set_xticks(range(4),labels,rotation=15,ha='right');ax[1,0].set(ylabel='Held-out MSE / constant baseline',title='Predictive performance (lower is better)');ax[1,0].legend()
 ax[1,1].plot(FE,'.',label='Measured ensemble')
 for model,label in zip(models,labels):ax[1,1].plot(arrays[model+'_ensemble_pred'],'.-',ms=2,lw=1,label=label)
 ax[1,1].set(xlabel='Measured mask-delay setting',ylabel='G',title='Full-data ensemble fits');ax[1,1].legend(fontsize=7)
 for a in ax.flat:a.grid(alpha=.15)
 return fig
def page2():
 fig=plt.figure(figsize=(12,8.5));fig.text(.07,.94,'METHOD AND LIMITS',fontsize=12,weight='bold',color='#2563eb');fig.text(.07,.88,'Finite-phase Gaussian forward model',fontsize=22,weight='bold')
 fig.text(.07,.77,r'$G_j = c+\exp[-(V_r+V_s)/2]\sinh(C_{rs}),\quad C_{rs}=A_jp,\quad (V_r+V_s)/2=H_jp$',fontsize=16)
 fig.text(.07,.69,'The linear approximation follows when phase variances and covariance are small.\nBoth models use nonnegative powers, a free intercept and the same scaled second-difference penalty.',fontsize=12,va='top')
 ss='\\n'.join([]) if False else '\n'.join(f"{label}: median NV MSE ratio {results[m]['cv_median_ratio']:.3f}; ensemble ratio {results[m]['ensemble_cv_median_ratio']:.3f}; peak {results[m]['ensemble_peak_khz']:.1f} kHz; CV convergence {results[m]['cv_converged']}/{results[m]['cv_total']}." for m,label in zip(models,labels))
 fig.text(.07,.58,ss,fontsize=11,va='top',linespacing=1.7)
 fig.text(.07,.35,'Three fixed random 48/16 setting splits, both independent even/odd run directions.\nWeights: training-only run variance, shrunk halfway to median. Two nonlinear starts; local optima possible.\nThe sign convention is inherited. Ideal classical Gaussian phases are not a quantum 13C model.\nNo missing settings imputed; drift-log corruption remains unresolved. Relative power, not calibrated PSD.\nA lower in-sample residual does not establish a better model; use held-out performance.',fontsize=11,va='top',linespacing=1.6)
 return fig
with PdfPages(out/'RQS_linear_vs_nonlinear.pdf') as pdf:
 for i,fig in enumerate([page1(),page2()],1):
  pdf.savefig(fig);fig.savefig(out/f'preview_{i}.png',dpi=110);plt.close(fig)
 assert pdf.get_pagecount()==2
print('SAVED',str(out),flush=True)

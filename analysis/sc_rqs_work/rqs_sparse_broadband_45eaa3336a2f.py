import os,sys,json,datetime,itertools,shutil,csv
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from scipy.linalg import solve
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
sel=z['selected'];nv=np.flatnonzero(sel);G=z['G'][sel];E=z['G_even'][sel];O=z['G_odd'][sel];A=z['A'];f=z['f_hz'];rows=[];nums=[];refs=[]
for path in meta['source_files']:
 p=Path(path);m=json.loads(p.read_text());q=m['rqs_correlation_protocol'];parent=m['rqs_multimask_batch']['parent_protocol']
 assert digest(q)==q['sha256'] and digest(parent)==parent['sha256']==meta['parent_sha256']
 assert split_design(parent,m['rqs_multimask_batch']['batch_size'])[m['rqs_multimask_batch']['batch_index']]['sha256']==q['sha256']
 assert all(sorted(x)==list(range(128)) for x in m['step_ind_master_list'])
 x=np.load(p.with_suffix('.npz'))['counts'][:,sel];assert np.isfinite(x).all()
 a=x[1,:,:,:,::2].mean(axis=(2,3),dtype=np.float64);b=x[1,:,:,:,1::2].mean(axis=(2,3),dtype=np.float64);refs.append(a-b);n=[]
 for sid in q['global_sample_ids']:
  ix=[i for i,s in enumerate(q['steps']) if s['sample_id']==sid];w=np.array([q['steps'][i]['weight'] for i in ix]);assert len(ix)==4 and w.sum()==0
  n.append(np.take(x[0],ix,axis=2).mean(axis=3,dtype=np.float64)@w/2);rows.append(q['steps'][ix[0]])
 nums.append(np.stack(n,axis=2));del x
assert len(rows)==64 and np.allclose(matrix(parent,rows,f),A)
num=np.concatenate(nums,axis=2);ref=np.mean(refs,axis=0)
def shot(ix):
 den=ref[:,ix].mean(1);g=num[:,ix,:]/den[:,None,None]
 return g.mean(1),g.var(1,ddof=1)/len(ix)
F,Fv=shot(np.arange(400));Eh,Ev=shot(np.arange(0,400,2));Oh,Ov=shot(np.arange(1,400,2))
assert np.allclose(F,G) and np.allclose(Eh,E) and np.allclose(Oh,O)
N=len(nv);print('Verified raw count pooling and saved correlations',F.shape,flush=True)
def wm(x):return np.vstack([x,x.mean(0)])
F=wm(F);E=wm(E);O=wm(O)
fine=np.arange(8.2,451.01,.5);K=matrix(parent,rows,fine*1000);f0=parent['larmor_hz']/1000
def norm(a):return a/a.sum()
g=norm(np.exp(-4*np.log(2)*((fine-f0)/10.)**2));t=(fine-fine.min())/(fine.max()-fine.min())
# Bath center fixed by B, width fixed a priori at 10 kHz; no catalog used. Near-bath unknowns allowed.
bath=K@g;bg=K@np.stack([norm(1-t),norm(t)],axis=1)
freq=np.arange(10.,451.,2.);atoms=matrix(parent,rows,freq*1000);X=np.column_stack([bath,bg,atoms])
alphas=np.array([1.,.75,.5,.25,.125,.0625])
ridge=1e-8;tol=2e-9;L=np.diff(np.eye(len(f)),n=2,axis=0)
max_kkt=0.;failures=0;solves=0
# Solve convex nonnegative quadratic with linear penalty by primal active-set.
# X normalized to unit weighted centered response; tiny numerical ridge ensures positive definiteness.
def qp(H,h,x=None):
 global max_kkt,failures,solves
 n=len(h);x=np.zeros(n) if x is None else x.copy();active=x>tol
 for it in range(5*n):
  grad=h-H@x;add=np.argmax(np.where(~active,grad,-np.inf))
  if not active.any() or np.max(np.abs(grad[active]),initial=0)>tol or grad[add]>tol and not active[add]:
   # Add only if current passive set already optimal or empty.
   if (not active.any() or np.max(np.abs(grad[active]),initial=0)<=tol) and grad[add]>tol and not active[add]:active[add]=True
   if not active.any():break
   while active.any():
    ix=np.flatnonzero(active);s=np.zeros(n);s[ix]=solve(H[np.ix_(ix,ix)],h[ix],assume_a='pos',check_finite=False)
    if np.all(s[ix]>tol):x=s;break
    neg=ix[s[ix]<=tol];den=x[neg]-s[neg];ok=den>0
    step=np.min(x[neg][ok]/den[ok],initial=1.);step=max(0.,min(1.,step))
    x+=step*(s-x);drop=active&(x<=tol);x[drop]=0;active[drop]=False
   if not active.any():x[:]=0
  else:break
  grad=h-H@x
  if np.max(np.abs(grad[x>tol]),initial=0)<=tol and np.max(grad[x<=tol],initial=0)<=tol:break
 err=max(np.max(np.abs((h-H@x)[x>tol]),initial=0),np.max((h-H@x)[x<=tol],initial=0),0.)
 max_kkt=max(max_kkt,float(err));solves+=1
 if err>1e-6:failures+=1;raise RuntimeError(f'KKT failure {err}')
 return x
def setting_weights(var,tr):
 # Common weights across selected NVs; shrink setting variance toward its median, train only.
 v=var[:,tr];v=v/np.maximum(np.median(v,axis=1,keepdims=True),1e-15)
 v=np.median(v,axis=0);v=.5*v+.5*np.median(v)
 w=1/np.sqrt(np.maximum(v,1e-12));return w/np.sqrt(np.mean(w*w))
def fitpath(Y,var,tr,te):
 w=setting_weights(var,tr);ww=w*w;ww/=ww.sum()
 raw=X[tr];mu=ww@raw;C=w[:,None]*(raw-mu)
 scale=np.linalg.norm(C,axis=0);assert np.min(scale)>1e-10
 C/=scale
 ymu=Y@ww;y=w[None,:]*(Y-ymu[:,None]);h=y@C;H=C.T@C+ridge*np.eye(C.shape[1])
 preds=np.empty((len(alphas),len(Y),len(te)));co=np.empty((len(alphas),len(Y),X.shape[1]));offsets=np.empty((len(alphas),len(Y)));lmax=[]
 for j,hh in enumerate(h):
  base=nnls(np.vstack([C[:,:3],np.sqrt(ridge)*np.eye(3)]),np.r_[y[j],np.zeros(3)],maxiter=100)[0]
  x=np.r_[base,np.zeros(len(freq))]
  maxpen=max(0.,np.max(hh[3:]-H[3:]@x));lmax.append(maxpen)
  for k,alpha in enumerate(alphas):
   h2=hh.copy();h2[3:]-=alpha*maxpen
   x=qp(H,h2,x);p=x/scale;c=ymu[j]-mu@p
   preds[k,j]=X[te]@p+c;co[k,j]=p;offsets[k,j]=c
  assert np.max(co[0,j,3:])<1e-6
 return preds,co,offsets,np.array(lmax)
def baseline27(Y,tr,te):
 x=A[tr];mu=x.mean(0);C=x-mu;Z=np.vstack([C,np.sqrt(.03)*np.linalg.norm(x,2)*L])
 p=np.array([nnls(Z,np.r_[y-y.mean(),np.zeros(len(L))],maxiter=2000)[0] for y in Y])
 return p@A[te].T+(Y.mean(1)-p@mu)[:,None]
def bathonly(Y,var,tr,te):
 w=setting_weights(var,tr);ww=w*w;ww/=ww.sum();b=bath[tr];mu=ww@b;x=b-mu;ym=Y@ww;v=np.maximum(((Y-ym[:,None])*ww)@x/(ww@(x*x)),0)
 return ym[:,None]+v[:,None]*(bath[te]-mu)
# Inner validation uses same training shot half only, splits training settings into 3 folds.
# Population selection uses pooled normalized MSE across NVs; ensemble choice independent.
# Choose largest alpha within one standard error of minimum (conservative).
def tune(Y,var,tr,seed):
 rng=np.random.default_rng(seed);parts=np.array_split(rng.permutation(tr),3);loss=[]
 for val in parts:
  train=np.setdiff1d(tr,val);pred,_,_,_=fitpath(Y[:,train],var,train,val)
  err=np.mean((pred-Y[:,val][None,:,:])**2,axis=2)
  base=np.mean((Y[:,train].mean(1)[:,None]-Y[:,val])**2,axis=1)
  loss.append(np.column_stack([np.mean(err[:,:N]/(base[None,:N]+1e-15),axis=1),err[:,-1]/(base[-1]+1e-15)]))
 loss=np.array(loss);mean=loss.mean(0);se=loss.std(0,ddof=1)/np.sqrt(3);best=mean.argmin(0)
 chosen=[int(np.flatnonzero(mean[:,k]<=mean[best[k],k]+se[best[k],k]+1e-12)[0]) for k in range(2)]
 return chosen,mean,se
rng=np.random.default_rng(20261206);splits=[rng.permutation(64) for _ in range(8)]
names=['constant','27_bin','bath_only','bath_bg','sparse'];errors={m:[] for m in names};outer_alpha=[];outer_co=[];outer_pred=[];outer_test=[];train_info=[]
for j,perm in enumerate(splits):
 tr,te=perm[:48],perm[48:]
 for direction,(y,var,test) in enumerate([(E,Ev,O),(O,Ov,E)]):
  chosen,_,_=tune(y,var,tr,20270000+2*j+direction)
  pred,coef,offset,_=fitpath(y[:,tr],var,tr,te);k=np.r_[np.full(N,chosen[0]),chosen[1]];s=pred[k,np.arange(N+1)]
  predictions={'constant':np.broadcast_to(y[:,tr].mean(1)[:,None],s.shape),'27_bin':baseline27(y[:,tr],tr,te),'bath_only':bathonly(y[:,tr],var,tr,te),'bath_bg':pred[0],'sparse':s}
  for m,pp in predictions.items():errors[m].append(np.mean((pp-test[:,te])**2,1))
  outer_alpha.append(alphas[k]);outer_co.append(coef[k,np.arange(N+1)]);outer_pred.append(s);outer_test.append(te);train_info.append([j,direction])
 print('OUTER',j+1,'/8','alphas',alphas[chosen].tolist(),'KKT',max_kkt,flush=True)
errors={m:np.array(e) for m,e in errors.items()};base=errors['constant'];metrics={}
for m,e in errors.items():
 ratio=e/(base+1e-15);metrics[m]=dict(median_nv_ratio=float(np.median(ratio[:,:N])),median_nv_rmse=float(np.median(np.sqrt(e[:,:N]))),fraction_nv_better=float(np.mean(ratio[:,:N]<1-1e-10)),ensemble_pooled_ratio=float(e[:,-1].sum()/base[:,-1].sum()),ensemble_median_ratio=float(np.median(ratio[:,-1])))
 print('CV',m,json.dumps(metrics[m]),flush=True)
extra=errors['sparse']/(errors['bath_bg']+1e-15)
print('SPARSE VS BATH_BG',float(np.median(extra[:,:N])),float(errors['sparse'][:,-1].sum()/errors['bath_bg'][:,-1].sum()),flush=True)
# Full-data and independent halves tuned separately using their own data.
allix=np.arange(64);fits={};choices={}
for j,(name,y,var) in enumerate([('full',F,Fv),('even',E,Ev),('odd',O,Ov)]):
 chosen,loss,se=tune(y,var,allix,20280000+j)
 pred,coef,offset,_=fitpath(y,var,allix,allix);k=np.r_[np.full(N,chosen[0]),chosen[1]];fits[name]=dict(pred=pred[k,np.arange(N+1)],coef=coef[k,np.arange(N+1)],offset=offset[k,np.arange(N+1)],bathbg_pred=pred[0],bathbg_coef=coef[0],inner_loss=loss,inner_se=se);choices[name]=alphas[chosen].tolist()
 print('FINAL TUNE',name,choices[name],flush=True)
# Batch holdout (train on one batch, test on other independent half).
batch_errors={m:[] for m in names}
for j,(tr,te) in enumerate([(np.arange(32),np.arange(32,64)),(np.arange(32,64),np.arange(32))]):
 for direction,(y,var,test) in enumerate([(E,Ev,O),(O,Ov,E)]):
  chosen,_,_=tune(y,var,tr,20290000+2*j+direction);pr,co,_,_=fitpath(y[:,tr],var,tr,te);k=np.r_[np.full(N,chosen[0]),chosen[1]]
  for m,pp in {'constant':np.broadcast_to(y[:,tr].mean(1)[:,None],(N+1,len(te))),'27_bin':baseline27(y[:,tr],tr,te),'bath_only':bathonly(y[:,tr],var,tr,te),'bath_bg':pr[0],'sparse':pr[k,np.arange(N+1)]}.items():batch_errors[m].append(np.mean((pp-test[:,te])**2,1))
batch_errors={m:np.array(v) for m,v in batch_errors.items()};bb=batch_errors['constant'];batch={m:{'median_nv_ratio':float(np.median(e[:,:N]/(bb[:,:N]+1e-15))),'ensemble_pooled_ratio':float(e[:,-1].sum()/bb[:,-1].sum())} for m,e in batch_errors.items()}
# Group adjacent nonzero atoms; group center is power-weighted. Match only within 10 kHz.
def groups(p):
 ids=np.flatnonzero(p>max(1e-9,1e-4*p.max(initial=0)));out=[]
 if not len(ids):return out
 for j in np.split(ids,np.flatnonzero(np.diff(ids)>2)+1):
  out.append((float(np.average(freq[j],weights=p[j])),float(p[j].sum())))
 return sorted(out,key=lambda x:-x[1])
# Report split-half matches and outer prediction. Near bath and high band flagged.
pF=fits['full']['coef'][:,3:];pE=fits['even']['coef'][:,3:];pO=fits['odd']['coef'][:,3:];candidates=[]
for i in range(N+1):
 for center,power in groups(pF[i]):
  e=[q for q in groups(pE[i]) if abs(q[0]-center)<=10];o=[q for q in groups(pO[i]) if abs(q[0]-center)<=10]
  em=min(e,key=lambda q:abs(q[0]-center)) if e else (None,None);om=min(o,key=lambda q:abs(q[0]-center)) if o else (None,None)
  match=bool(e and o and abs(em[0]-om[0])<=10)
  # outer folds training-only candidate recovery; support in +/-10 kHz; not independent replications
  support=np.mean(np.sum(np.array(outer_co)[:,i,3:][:,abs(freq-center)<=10],axis=1)>1e-8)
  improvement=float(np.sum(errors['sparse'][:,i])/max(np.sum(errors['bath_bg'][:,i]),1e-15))
  candidates.append(dict(nv_index=int(nv[i]) if i<N else 'ensemble',center_khz=center,power=power,even_center_khz=em[0],odd_center_khz=om[0],half_match=match,outer_support=float(support),heldout_ratio_vs_bath_bg=improvement,near_bath=bool(abs(center-f0)<=15),above_target=bool(center>335)))
strong=[r for r in candidates if r['half_match'] and r['outer_support']>=.5 and r['heldout_ratio_vs_bath_bg']<1 and not r['near_bath'] and not r['above_target']]
summary=dict(group_id=meta['group_id'],settings=64,nv_count=N,bath_center_khz=f0,bath_assumed_fwhm_khz=10,frequency_grid_khz=[10,450,2],metrics=metrics,sparse_vs_bath_bg={'median_nv_ratio':float(np.median(extra[:,:N])),'ensemble_pooled_ratio':float(errors['sparse'][:,-1].sum()/errors['bath_bg'][:,-1].sum())},batch_holdout=batch,alpha_grid=alphas.tolist(),selected_alpha_fraction=choices,outer_nv_alpha_counts={str(a):int(np.sum(np.array(outer_alpha)[:,0]==a)) for a in alphas},outer_ensemble_alpha_counts={str(a):int(np.sum(np.array(outer_alpha)[:,-1]==a)) for a in alphas},nonzero_full_nvs=int(np.count_nonzero(np.any(pF[:N]>1e-8,1))),matched_candidate_count=sum(r['half_match'] for r in candidates),screened_candidates=strong,ensemble_candidates=[r for r in candidates if r['nv_index']=='ensemble'],solver={'solves':solves,'max_kkt_residual':max_kkt,'failures':failures,'numerical_ridge':ridge},notes=['64 acquired settings, no imputation. Bath fixed from B and assumed width 10 kHz; two nonnegative smooth background basis functions, free offset. Unknown narrow lines across 10-450 kHz including bath region; >335 kHz exploratory.','Nonnegative L1 applied to weighted centered unit-norm response coefficients; penalty = alpha times training residual maximum after bath/background fit. Therefore physical amplitudes are not equally penalized. Tiny numerical ridge.','Training-only common inverse-variance setting weights, 50% shrinkage. Unmodeled reference uncertainty and cross-setting covariance. Inner 3-fold setting CV, conservative one-SE selection pooled across NVs, separate ensemble selection. Outer 8 setting splits x 2 independent run halves.','Repeated folds are not independent. Candidate screens are descriptive, not corrected significance tests. Near-bath narrow components can be confounded with assumed bath shape. Strongly coupled quantum dynamics not modeled; drift flags unresolved.'])
print('SUMMARY',json.dumps(summary),flush=True)
out=group/'05_sparse_broadband'/('sparse_broadband_'+datetime.datetime.now().strftime('%H%M%S'));out.mkdir(exist_ok=False)
(out/'summary.json').write_text(json.dumps(summary,indent=2));shutil.copy2(__file__,out/'sparse_broadband_analysis.py')
with (out/'candidate_lines.csv').open('w',newline='') as ff:
 fields=['nv_index','center_khz','power','even_center_khz','odd_center_khz','half_match','outer_support','heldout_ratio_vs_bath_bg','near_bath','above_target'];wr=csv.DictWriter(ff,fieldnames=fields);wr.writeheader();wr.writerows(candidates)
save=dict(nv_indices=nv,freq_khz=freq,fine_khz=fine,bath_template=g,bath_kernel=bath,background_kernel=bg,line_kernel=atoms,G=F,G_even=E,G_odd=O,outer_alpha=outer_alpha,outer_coef=outer_co,outer_test=outer_test,outer_pred=outer_pred)
for name,v in fits.items():
 for key,a in v.items():save[name+'_'+key]=a
for name,v in errors.items():save['cv_'+name]=v
for name,v in batch_errors.items():save['batch_cv_'+name]=v
np.savez_compressed(out/'sparse_broadband_results.npz',**save)
labels=['Constant','27 bins','Bath only','Bath + bg','Sparse']
def page1():
 fig,ax=plt.subplots(2,2,figsize=(12,8.5),layout='constrained');fig.suptitle('RQS | Bath-informed sparse broadband reconstruction\n64 acquired settings / 95 NVs / 800 shots per phase',fontsize=16)
 a=ax[0,0];x=np.arange(len(names));a.bar(x-.18,[metrics[m]['median_nv_ratio'] for m in names],.36,label='Median NV');a.bar(x+.18,[metrics[m]['ensemble_pooled_ratio'] for m in names],.36,label='Ensemble pooled');a.axhline(1,c='gray',ls='--');a.set_xticks(x,labels,rotation=20,ha='right');a.set(ylabel='Held-out MSE / constant',title='Nested validation | lower is better');a.legend(fontsize=8)
 a=ax[0,1];a.plot(F[-1],'.',label='Measured');a.plot(fits['full']['bathbg_pred'][-1],label='Bath + background');a.plot(fits['full']['pred'][-1],label='Sparse');a.set(xlabel='Setting ID',ylabel='G',title='Ensemble correlation');a.legend(fontsize=8)
 a=ax[1,0]
 for name,marker in [('full','o'),('even','^'),('odd','s')]:
  p=fits[name]['coef'][-1,3:];ix=p>1e-9;a.scatter(freq[ix],p[ix],marker=marker,s=28,label=name)
 a.axvline(f0,c='gray',ls=':');a.axvline(335,c='gray',ls='--');a.set(xlim=(8,452),xlabel='Frequency (kHz)',ylabel='Integrated line power',title='Ensemble unknown lines (not detections)');a.legend(fontsize=8)
 a=ax[1,1];a.hist(np.clip(extra[:,:N],0,3).ravel(),bins=35);a.axvline(1,c='gray',ls='--');a.set(xlabel='Held-out MSE / bath + bg (clipped at 3)',ylabel='NV-fold comparisons',title='Incremental value of unknown lines')
 for a in ax.flat:a.grid(alpha=.15)
 return fig
def page2():
 fig=plt.figure(figsize=(12,9));fig.text(.065,.94,'METHOD / INTERPRETATION',fontsize=12,weight='bold',color='#2563eb');fig.text(.065,.88,'Blind sparse lines with a known bath reference',fontsize=22,weight='bold')
 fig.text(.065,.79,r'$G=c+a q_{\rm bath}+B b + A p,\qquad a,b,p\geq0$',fontsize=17)
 fig.text(.065,.73,'Bath at 33.3996 kHz, assumed FWHM 10 kHz. Two nonnegative background ramps.\nUnknown lines from 10 to 450 kHz in 2 kHz steps; no hyperfine catalog used.\nL1 penalizes unit-norm centered response amplitudes. Shared training-only noise weights.\nNested 3-fold inner selection; conservative one-standard-error rule; separate ensemble choice.',fontsize=11,va='top',linespacing=1.5)
 lines=[f"Full-data alpha fraction: NV {choices['full'][0]:g}; ensemble {choices['full'][1]:g}.",f"NVs with nonzero unknown lines: {summary['nonzero_full_nvs']}/{N}.",f"Descriptive candidate screens passing split halves, fold support and predictive gain: {len(strong)}.",f"Maximum solver KKT residual {max_kkt:.2g}; {solves:,} solves, {failures} failures."]
 fig.text(.065,.51,'\n'.join(lines),fontsize=12,va='top',linespacing=1.55)
 fig.text(.065,.32,'A zero sparse result means no extra line justified under the selected model, not absence of nuclei.\nFine-grid spacing is not resolution. Adjacent atoms grouped; near-bath features can be shape mismatch.\nAbove 335 kHz is exploratory. Candidate screens are not multiplicity-corrected significance tests.\nIdeal linear filter model, sign +1 inherited; unknown strongly coupled quantum response.\nUnreliable drift log; no missing settings imputed. Repeat after all 128 settings and independent data.',fontsize=11,va='top',linespacing=1.5)
 return fig
def page3():
 fig,ax=plt.subplots(2,2,figsize=(12,8.5),layout='constrained');fig.suptitle('Individual spectral-line stability and validation',fontsize=16)
 for name,a in [('full',ax[0,0]),('even',ax[0,1]),('odd',ax[1,0])]:
  data=fits[name]['coef'][:N,3:];im=a.imshow(np.log1p(data),aspect='auto',extent=[freq[0]-1,freq[-1]+1,N-.5,-.5],interpolation='nearest');fig.colorbar(im,ax=a,label='log(1 + line power)');a.axvline(f0,c='white',ls=':');a.set(xlabel='Frequency (kHz)',ylabel='Selected NV order',title=name+' sparse spectrum')
 a=ax[1,1];x=np.arange(len(names));a.bar(x-.18,[batch[m]['median_nv_ratio'] for m in names],.36,label='Median NV');a.bar(x+.18,[batch[m]['ensemble_pooled_ratio'] for m in names],.36,label='Ensemble');a.axhline(1,c='gray',ls='--');a.set_xticks(x,labels,rotation=20,ha='right');a.set(ylabel='MSE / constant',title='Whole-batch holdout');a.legend(fontsize=8)
 return fig
with PdfPages(out/'RQS_sparse_broadband.pdf') as pdf:
 for i,fig in enumerate([page1(),page2(),page3()],1):pdf.savefig(fig);fig.savefig(out/f'preview_{i}.png',dpi=110);plt.close(fig)
 for start in range(0,N,4):
  fig,axes=plt.subplots(4,2,figsize=(12,10),layout='constrained');fig.suptitle('Individual NVs | sparse lines and correlation predictions',fontsize=16)
  for j,(a,b) in enumerate(axes):
   i=start+j
   if i>=N:a.axis('off');b.axis('off');continue
   a.plot(F[i],'.',ms=2.5,label='Measured');a.plot(fits['full']['bathbg_pred'][i],lw=.9,label='Bath + bg');a.plot(fits['full']['pred'][i],lw=.9,label='Sparse');a.set(title=f'NV {nv[i]:03d} | correlation',xlabel='Setting',ylabel='G')
   for name,mark in [('full','o'),('even','^'),('odd','s')]:
    p=fits[name]['coef'][i,3:];ix=p>1e-9;b.scatter(freq[ix],p[ix],marker=mark,s=13,label=name)
   b.axvline(f0,c='gray',ls=':');b.axvline(335,c='gray',ls='--');b.set(xlim=(8,452),ylim=(0,max(1e-3,1.12*max(v['coef'][i,3:].max() for v in fits.values()))),title=f'NV {nv[i]:03d} | unknown lines',xlabel='Frequency (kHz)',ylabel='Integrated line power')
   if j==0:a.legend(fontsize=7,ncol=2);b.legend(fontsize=7)
   for q in (a,b):q.grid(alpha=.12);q.tick_params(labelsize=8)
  pdf.savefig(fig)
  if start==0:fig.savefig(out/'preview_4.png',dpi=105)
  plt.close(fig)
 count=pdf.get_pagecount();assert count==27
print('SAVED',out,'PAGES',count,'PDF_BYTES',(out/'RQS_sparse_broadband.pdf').stat().st_size,flush=True)

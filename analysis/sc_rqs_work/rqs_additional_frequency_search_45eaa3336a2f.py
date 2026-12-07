import os,sys,json,datetime
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
sys.path.insert(0,r'C:\Users\matth\GitHub\dioptric')
from analysis.sc_rqs_work.sc_rqs_multimask_reconstruction import matrix
root=Path(r'\\192.168.0.197\G\nvdata\pc_Purcell\branch_master')
group=root.parent/'branch_sc_analysis'/'rqs_multimask_correlation'/'2026_12'/'45eaa3336a2f'
prior=group/'01_standard_reconstruction'
z=np.load(prior/'RQS_45eaa3336a2f_partial_64_settings.npz')
meta=json.loads((prior/'RQS_45eaa3336a2f_partial_64_settings.json').read_text())
sel=z['selected'];nv=np.flatnonzero(sel);G=z['G'][sel];E=z['G_even'][sel];O=z['G_odd'][sel]
rows=[]
for path in meta['source_files']:
 m=json.loads(Path(path).read_text());q=m['rqs_correlation_protocol'];p=m['rqs_multimask_batch']['parent_protocol']
 rows.extend([next(s for s in q['steps'] if s['sample_id']==j) for j in q['global_sample_ids']])
assert np.allclose(matrix(p,rows,z['f_hz']),z['A'])
# Fixed bath template (prior, not a claimed measured width); nonnegative bath amplitude.
fine=np.arange(8.2,451.01,.5);K=matrix(p,rows,fine*1000);f0=p['larmor_hz']/1000
g=np.exp(-4*np.log(2)*((fine-f0)/10.)**2);g/=g.sum();bath=K@g
# Search outside bath region, restricted to current nominal target band in primary analysis.
# Separate high-band exploratory results; grid spacing is not resolution.
freq=np.arange(50,451,2.);atoms=matrix(p,rows,freq*1000)
# analytically fit offset, nonnegative bath amplitude and optional nonnegative line amplitude.
# for each candidate, choose best among boundary and joint solutions, using training only.
def fit(Y,tr,te,extra=True):
 B=bath[tr];B=B-B.mean();bb=B@B;y=Y-Y.mean(1,keepdims=True)
 v=y@B;ab=np.maximum(v/bb,0);baseline=np.sum((y-ab[:,None]*B)**2,1)
 c0=Y.mean(1)-ab*bath[tr].mean();basepred=c0[:,None]+ab[:,None]*bath[te]
 if not extra:return basepred,ab,baseline
 X=atoms[tr];xc=X-X.mean(0);xx=(xc*xc).sum(0);bx=B@xc;yx=y@xc;det=bb*xx-bx**2
 # candidates nearly degenerate with bath or constant excluded
 valid=(det>1e-10)&(xx>1e-8)
 a=np.divide(v[:,None]*xx-yx*bx,det,out=np.zeros_like(yx),where=valid)
 b=np.divide(bb*yx-v[:,None]*bx,det,out=np.zeros_like(yx),where=valid)
 # choose improvement vs bath baseline; 2-active fit or extra-only fit.
 b_only=np.maximum(yx/np.maximum(xx,1e-15),0)
 ss=np.sum(y*y,1)[:,None]
 err_only=ss-2*b_only*yx+b_only*b_only*xx
 err_joint=ss-2*a*v[:,None]-2*b*yx+a*a*bb+b*b*xx+2*a*b*bx
 err_joint=np.where((a>=0)&(b>=0)&valid,err_joint,np.inf)
 use=err_joint<err_only;err=np.where(use,err_joint,err_only);aa=np.where(use,a,0);ba=np.where(use,b,b_only)
 err[:,~valid]=np.inf
 j=err.argmin(1);i=np.arange(len(Y));improve=err[i,j]<baseline-1e-12
 amp=np.where(improve,ba[i,j],0);a=np.where(improve,aa[i,j],ab);c=Y.mean(1)-a*bath[tr].mean()-amp*X.mean(0)[j]
 pred=c[:,None]+a[:,None]*bath[te]+amp[:,None]*atoms[te][:,j].T
 return pred,a,amp,j,np.where(improve,err[i,j],baseline)
def withmean(x):return np.vstack([x,x.mean(0)])
F=withmean(G);Eh=withmean(E);Oh=withmean(O);n=len(G);allix=np.arange(64)
full=fit(F,allix,allix);ef=fit(Eh,allix,allix);of=fit(Oh,allix,allix)
# first-half train, independent second half tested across 16 unseen settings, vice versa.
rng=np.random.default_rng(20261206);errors=[];baselines=[];peaks=[];amps=[]
for _ in range(8):
 perm=rng.permutation(64);tr,te=perm[:48],perm[48:]
 for y,h in [(Eh,Oh),(Oh,Eh)]:
  a=fit(y[:,tr],tr,te);b=fit(y[:,tr],tr,te,False)
  errors.append(np.mean((a[0]-h[:,te])**2,1));baselines.append(np.mean((b[0]-h[:,te])**2,1));peaks.append(freq[a[3]]);amps.append(a[2])
err=np.array(errors);base=np.array(baselines);ratio=err/(base+1e-15)
# Split-half frequency matching alone is descriptive, not a detection (look-elsewhere).
diff=abs(freq[ef[3]]-freq[of[3]]);pos=(ef[2]>1e-9)&(of[2]>1e-9)
# Candidate frequency selected only on training half, test amplitude in held-out shot half;
# no optimization on test frequencies. Estimate residualized matched-filter amplitude signed.
def heldout_scores(train,test):
 tr=fit(train,allix,allix);x=atoms[:,tr[3]].T;v=x-x.mean(1,keepdims=True);b=bath-bath.mean()
 v-=((v@b)/(b@b))[:,None]*b
 # held-out estimates not clipped, no selection on test
 y=test-test.mean(1,keepdims=True);return (y*v).sum(1)/np.maximum((v*v).sum(1),1e-15)
ho1=heldout_scores(Eh,Oh);ho2=heldout_scores(Oh,Eh)
# Empirical distribution of per-NV frequency scan sensitivity (projection out bath and offset).
b=bath-bath.mean();X=atoms-atoms.mean(0);X-=np.outer(b,b@X/(b@b));sens=np.linalg.norm(X,axis=0)
summary=dict(nv_count=n,settings=64,bath_center_khz=f0,bath_assumed_width_khz=10,search_khz=[float(freq.min()),float(freq.max())],nominal_target_max_khz=p['nominal_target_max_hz']/1000,median_nv_ratio=float(np.median(ratio[:,:n])),fraction_nv_tests_better=float(np.mean(ratio[:,:n]<1-1e-10)),ensemble_pooled_ratio=float(err[:,-1].sum()/base[:,-1].sum()),ensemble_full_candidate_khz=float(freq[full[3][-1]]),ensemble_full_candidate_amp=float(full[2][-1]),ensemble_split_candidate_khz=[float(freq[ef[3][-1]]),float(freq[of[3][-1]])],both_half_nonzero=int(pos[:n].sum()),both_half_within_10khz=int((pos[:n]&(diff[:n]<=10)).sum()),both_half_within_5khz=int((pos[:n]&(diff[:n]<=5)).sum()),signed_validation_amplitude_positive_both=int(((ho1[:n]>0)&(ho2[:n]>0)).sum()),notes=['Exploratory bath + one arbitrary narrow line; ideal classical PSD kernel, not an exact strongly coupled nuclear spin response.','No historical site identities imposed. Search 50-450 kHz excludes bath vicinity; current design nominal target 335 kHz, >335 kHz exploratory. No detection claim or multiple-testing significance.','16 repeated held-out setting and shot-half splits, bath reference fixed center/assumed 10 kHz width. Shape assumption and drift issue remain.'])
print('SUMMARY',json.dumps(summary),flush=True)
out=group/'04_additional_frequency_search'/('additional_frequency_search_'+datetime.datetime.now().strftime('%H%M%S'));out.mkdir(exist_ok=False)
(out/'summary.json').write_text(json.dumps(summary,indent=2));np.savez_compressed(out/'candidate_search.npz',nv_indices=nv,freq_khz=freq,sensitivity=sens,full_candidate_freq=freq[full[3]],full_candidate_amp=full[2],even_candidate_freq=freq[ef[3]],odd_candidate_freq=freq[of[3]],even_amp=ef[2],odd_amp=of[2],heldout_amp_odd=ho1,heldout_amp_even=ho2,cv_ratio=ratio,cv_freq=peaks,cv_amp=amps)
import shutil
shutil.copy2(__file__,out/'additional_frequency_search.py')
fig,ax=plt.subplots(2,2,figsize=(12,8.5),layout='constrained');fig.suptitle('Exploratory additional-frequency search | bath reference + one unknown line',fontsize=16)
a=ax[0,0];a.plot(freq,sens);a.axvline(335,ls='--',c='gray');a.set(xlabel='Candidate frequency (kHz)',ylabel='Residualized kernel norm',title='Sensitivity after removal of bath and offset')
a=ax[0,1];a.scatter(freq[ef[3][:n]],freq[of[3][:n]],c=np.minimum(ef[2][:n],of[2][:n]),s=22);a.plot([50,450],[50,450],'--',c='gray');a.set(xlabel='Even-run selected frequency (kHz)',ylabel='Odd-run selected frequency (kHz)',title='Independent half candidate agreement')
a=ax[1,0];a.hist(np.clip(ratio[:,:n],0,3).ravel(),bins=35);a.axvline(1,ls='--',c='gray');a.set(xlabel='Held-out MSE / bath-only MSE (clipped at 3)',ylabel='NV-fold comparisons',title='Does adding an unknown line help?')
a=ax[1,1];a.plot(F[-1],'.',label='Measured ensemble');a.plot(fit(F,allix,allix,False)[0][-1],label='Bath only');a.plot(full[0][-1],label='Bath + line');a.set(xlabel='Setting',ylabel='G',title='Ensemble comparison');a.legend(fontsize=8)
for a in ax.flat:a.grid(alpha=.15)
with PdfPages(out/'RQS_additional_frequency_search.pdf') as pdf:pdf.savefig(fig)
fig.savefig(out/'preview.png',dpi=110);plt.close(fig)
print('SAVED',out,flush=True)

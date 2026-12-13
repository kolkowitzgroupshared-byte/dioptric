"""Reproducible offline pilot. Python 3 / NumPy / SciPy / matplotlib. No hardware."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
import argparse,json,datetime,hashlib,subprocess,shutil,time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import logsumexp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from physics import Mask,Control,CentralSpin,kernels,linear,gaussian,from_protocol,TREF
from inference import Hypotheses,Posterior,nuisance,choose
from design import bank,doptimal,nuisance_orthogonal_design,maximin_pair
ROOT=Path(r'\\192.168.0.197\G\nvdata\pc_Purcell')
GROUP=ROOT/'branch_sc_analysis/rqs_multimask_correlation/2026_12/45eaa3336a2f'
SOURCE=GROUP/'01_standard_reconstruction/2026_12_07-07_23_38_791647'
STEM='RQS_45eaa3336a2f_partial_96_settings'
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def run():
    rng=np.random.default_rng(20261207)
    meta=json.loads((SOURCE/(STEM+'.json')).read_text())
    raw_path=Path(meta['source_files'][2]);raw=json.loads(raw_path.read_text());p=raw['rqs_multimask_batch']['parent_protocol']
    original=from_protocol(p);assert len(set(original))==128
    z=np.load(SOURCE/(STEM+'.npz'));sel=z['selected'];g=z['G'][sel];E=z['G_even'][sel];O=z['G_odd'][sel];n=len(g)
    A0=kernels(original[:96],z['f_hz'])[0];err=float(np.max(abs(A0-z['A'])));assert err<1e-12
    noise=np.sqrt(np.mean(((E-O)/2)**2,axis=1));noise=np.clip(noise,.035,.6)
    # Real half-difference noise scale; diagonal likelihood pilot, no full correlation correction.
    ns=float(np.median(noise));fL=p['larmor_hz'];h=Hypotheses()
    cs,tags=bank(original);N=len(cs);B=nuisance(cs,fL);M=h.predict(cs)
    f=np.arange(8.2,442.8+1e-6,8.2)*1000;A=kernels(cs,f)[0]
    # Optical/readout overhead dominates this proxy. Not a measured equal-wall-time comparison.
    # 0.45 s per phase shot inferred approximately from previous batch elapsed time.
    cost=(.45+np.array([c.active_ns for c in cs])*1e-9)/.45
    base=np.arange(96);allow=np.ones(N,bool);allow[base]=False
    # Reserve common validation settings, outside the original planned 128.
    eligible=np.flatnonzero(allow&(np.arange(N)>=128));val=rng.choice(eligible,24,replace=False)
    allow[val]=False
    plans={'original':np.arange(128)}
    # Design from the same 96 measurements; no alteration of existing rows.
    def restriction(*families):
        return allow & np.isin(tags,families)
    plans['long_delay']=doptimal(A,B,restriction('long_self','original'),32,initial=base,cost=cost)
    plans['cross_mask']=doptimal(A,B,restriction('cross','long_self','original'),32,initial=base,cost=cost)
    plans['nuisance_orthogonal']=nuisance_orthogonal_design(A,B,allow,32,cost=cost,initial=base)
    plans['superresolution_proxy']=maximin_pair(A,B,allow,32,initial=base)
    # Real-data posterior and proposed extension; candidates are never executed.
    post=Posterior(h,M[base],B[base],g,noise[:,None])
    pk,lines,fm=h.summary(post.weights)
    selected,mi=choose(post,M,B,A,noise[:,None],allow,32,cost)
    plans['adaptive_real']=np.r_[base,selected]
    print('BASELINE VERIFIED',err,'NVs',n,'noise',ns,'candidate count',N,flush=True)
    print('REAL DATA P(K>0) median',float(np.median(1-pk[:,0])),'max',float(np.max(1-pk[:,0])),'proposed categories',dict(zip(*np.unique(tags[selected],return_counts=True))),flush=True)
    # Two complementary observables: exact algebra on ideal filter matrices.
    r0=next(i for i,t in enumerate(tags) if t=='cross');c=cs[r0];rev=Control(c.second,c.first,c.lag_ns)
    a=kernels([c,rev],f)[0];assert not np.allclose(a[0],a[1])
    # bath cancellation on ideal monochromatic line (diagnostic, no new information from subtraction).
    x=original[0];other=Control(x.first,x.second,x.lag_ns+1e9/fL)
    ba=kernels([x,other],[fL])[0];bath_err=float(abs(ba[0,0]-ba[1,0]));assert bath_err<1e-12
    # Quantum exact simulation: test weak limit across actual distinct controls.
    qc=original[:16];q0=CentralSpin(fL,[(0.,0.,0.)]).predict(qc);assert abs(q0).max()<1e-12
    q=CentralSpin(fL,[(0.,10.,0.)]).predict(qc)
    approx=linear(qc,[fL],[(np.pi*10*TREF*1e-9)**2])
    weak=float(np.max(abs(q-approx)));assert weak<1e-12
    # Small synthetic strong-coupling example, no experimental claim.
    qcontrols=[cs[i] for i in np.r_[base[:12],selected[:8],val[:8]]]
    truth=(53000.,41000.,0.);qtruth=CentralSpin(fL,[truth]).predict(qcontrols)
    # Demonstrate ideal-model fit on noiseless 20 rows and independent 8 held-out rows.
    def residual(v):
        return CentralSpin(fL,[(v[0]*1000,v[1]*1000,0.)]).predict(qcontrols[:20])-qtruth[:20]
    fits=[least_squares(residual,x0,bounds=([-250,0],[250,250]),max_nfev=35) for x0 in ([30,30],[80,60],[-30,60])]
    best=min(fits,key=lambda x:np.linalg.norm(x.fun));qpred=CentralSpin(fL,[(best.x[0]*1000,best.x[1]*1000,0.)]).predict(qcontrols[20:])
    qfit={'truth_hz':truth,'fit_hz':[float(best.x[0]*1000),float(best.x[1]*1000),0.],'train_rmse':float(np.sqrt(np.mean(best.fun**2))),'holdout_rmse':float(np.sqrt(np.mean((qpred-qtruth[20:])**2))),'weak_max_abs_error':weak,'decoupled_max_abs':float(abs(q0).max())}
    print('QUANTUM',json.dumps(qfit),flush=True)
    # Model library test: 30 synthetic NVs, unknown continuous (off-grid) frequencies.
    # 10 null, 10 single, 10 double (including five close pairs); varied noise/contrast.
    nt=30;truths=[];powers=[];clean=[];clean_gauss=[]
    for j in range(nt):
        f1=float(rng.uniform(55e3,410e3));f2=float(np.clip(f1+rng.choice([-1,1])*rng.uniform(6e3,16e3),50e3,435e3)) if j>=25 else float(rng.uniform(55e3,430e3))
        K=0 if j<10 else 1 if j<20 else 2
        freq=[f1,f2][:K];amp=list(rng.uniform(.06,.3,K));truths.append(freq);powers.append(amp)
        # Independent smooth, uncertain bath width/center plus weak background.
        fine=np.arange(8.,461.,2.)*1000;bg=np.exp(-4*np.log(2)*((fine-(fL+rng.normal(0,1500)))/rng.uniform(7000,22000))**2)
        bg=bg/bg.sum()*rng.uniform(.12,.45)+rng.uniform(.0,.12)/len(bg)
        allf=np.r_[fine,freq];allp=np.r_[bg,amp];offset=rng.normal(0,.035)
        ac,v1,v2=kernels(cs,allf);s=ac@allp
        clean.append(s+offset);clean_gauss.append(np.exp(-.5*((v1+v2)@allp))*np.sinh(s)+offset)
    sig=rng.choice(noise,nt);clean=np.array(clean);clean_gauss=np.array(clean_gauss)
    # Same noise realizations and common independent validation settings across designs.
    train_noise=rng.normal(size=(nt,N))*sig[:,None];validation_noise=rng.normal(size=(nt,len(val)))*sig[:,None]
    results={};details={}
    for model,truthdata in [('linear',clean),('gaussian_mismatch',clean_gauss)]:
        y=truthdata+train_noise;yv=truthdata[:,val]+validation_noise
        testplans={k:v for k,v in plans.items() if k!='adaptive_real'}
        # Adaptive on simulated population, same 96 common rows; 2 successive 16-row blocks.
        ix=base.copy();ok=allow.copy()
        for j in range(2):
            pp=Posterior(h,M[ix],B[ix],y[:,ix],sig[:,None]);take,_=choose(pp,M,B,A,sig[:,None],ok,16,cost)
            ix=np.r_[ix,take];ok[take]=False
        testplans['bayesian_adaptive']=ix
        res={}
        for name,ix in testplans.items():
            assert len(ix)==128 and len(set(ix))==128 and not set(ix)&set(val)
            pp=Posterior(h,M[ix],B[ix],y[:,ix],sig[:,None]);prob=1-pp.weights[:,0];bf=pp.validation_bf(M[val],B[val],yv,sig[:,None])
            detect=(prob>=.8)&(bf>=np.log(3))
            # MAP model conditional on K>0; line matching (one-to-one within 8.2 kHz).
            ll=h.lines[np.argmax(pp.weights[:,1:],axis=1)+1];candidates=[[float(h.f[int(k)]) for k in row[:2] if k>=0] for row in ll]
            tp=fp=fn=0;false_nv=0
            for j,(t,c) in enumerate(zip(truths,candidates)):
                pool=list(c) if detect[j] else []
                if not t and pool:false_nv+=1
                for q in t:
                    if pool and min(abs(q-x) for x in pool)<=8200:
                        k=int(np.argmin(abs(np.array(pool)-q)));pool.pop(k);tp+=1
                    else:fn+=1
                fp+=len(pool)
            res[name]={'true_lines':tp,'missed_lines':fn,'false_lines':fp,'false_null_nvs':false_nv,'detected_nvs':int(detect.sum()),'recall':tp/max(tp+fn,1),'precision':tp/max(tp+fp,1),'mean_active_us':float(np.mean([cs[i].active_ns for i in ix])/1000),'time_proxy_relative':float(cost[ix].sum()/cost[plans['original']].sum()),'extension_families':{str(k):int(v) for k,v in zip(*np.unique(tags[ix[96:]],return_counts=True))}}
            details[model+'_'+name]={'posterior_signal_prob':prob.tolist(),'validation_log_bf':bf.tolist(),'detected':detect.tolist(),'candidate_hz':candidates,'indices':ix.tolist()}
        results[model]=res
        print('BENCH',model,json.dumps(res),flush=True)
    # Model-dependent proposals on real data; batch 3 as held-out validation (not blind because previous exploration used it).
    post64=Posterior(h,M[:64],B[:64],g[:,:64],noise[:,None])
    bf3=post64.validation_bf(M[64:96],B[64:96],g[:,64:],noise[:,None])
    flags=(1-post64.weights[:,0]>=.8)&(bf3>=np.log(3))
    print('REAL exploratory batch3 flags',int(flags.sum()),flush=True)
    out=GROUP/'08_ai_spectroscopy_compiler'/datetime.datetime.now().strftime('%Y_%m_%d-%H_%M_%S_%f');out.mkdir(parents=True,exist_ok=False)
    summary={'schema':'offline_pilot_v1','group':meta['group_id'],'parent_sha256':meta['parent_sha256'],'source_hashes':{str(x):sha(x) for x in [SOURCE/(STEM+'.npz'),SOURCE/(STEM+'.json'),raw_path]},'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).parent).decode().strip(),'settings':96,'nvs':n,'median_noise':ns,'candidate_count':N,'matrix_max_abs_error':err,'bath_cancellation_error':bath_err,'quantum_checks':qfit,'real_model_dependent':{'median_signal_probability':float(np.median(1-pk[:,0])),'max_signal_probability':float(np.max(1-pk[:,0])),'batch3_exploratory_flags':int(flags.sum())},'simulation_results':results,'limitations':['Finite grid hypothesis bank, not continuous-frequency posterior.','Gaussian diagonal likelihood with signed nuisance coefficients; noise scale estimated from full shot-half differences, not learned photon likelihood or drift covariance.','Adaptive utility is approximate Gaussian MI, not exact expected information gain.','Synthetic benchmark 30 NVs, not statistically powered; heuristic posterior and validation thresholds not FDR-calibrated. Gaussian truth tests forward-model mismatch only.','All controls are ideal-pulse candidates; no hardware validation, no QUA or acquisition export. Optical overhead/time proxy approximate; equal 128 settings, not verified wall time.','Exact Hamiltonian demonstration noiseless, single nucleus, ideal pulses; strong coupling on real data not validated.','Superresolution proxy targets adjacent kernel differences; not a demonstrated two-line superresolution protocol.','Sequential weak measurements, quantum quenches, multi-field and higher-order protocol search not implemented in this pilot.']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    (out/'benchmark_details.json').write_text(json.dumps({'truth_hz':truths,'truth_powers':powers,'methods':details},indent=2))
    (out/'proposed_controls_SIMULATION_ONLY.json').write_text(json.dumps({'WARNING':'NOT an executable protocol; no QUA timing validation; do not run on hardware','controls':[{'candidate_index':int(i),'family':str(tags[i]),**cs[i].record()} for i in selected]},indent=2))
    np.savez_compressed(out/'pilot_arrays.npz',f_hz=h.f,posterior_k=pk,posterior_frequency_probability=fm,nv_names=z['nv_names'][sel],noise=noise,selected_indices=selected,real_batch3_validation_log_bf=bf3,real_batch3_flags=flags,information_proxy=mi[:,selected],candidate_A=A,validation_indices=val,**{k+'_indices':v for k,v in plans.items()})
    for file in Path(__file__).parent.glob('*.py'):shutil.copy2(file,out/file.name)
    fig,ax=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for a,model in zip(ax,results):
        names=list(results[model]);x=np.arange(len(names));a.bar(x-.2,[results[model][k]['true_lines'] for k in names],.4,label='Correct matches');a.bar(x+.2,[results[model][k]['false_lines'] for k in names],.4,label='False matches');a.set_xticks(x,names,rotation=35,ha='right');a.set_title(model);a.set_ylabel('Lines (30 injected total)');a.legend()
    fig.suptitle('Exploratory blind-injection benchmark; heuristic detection threshold');fig.savefig(out/'benchmark.png',dpi=150);plt.close(fig)
    print('SAVED',out,flush=True)
if __name__=='__main__':run()

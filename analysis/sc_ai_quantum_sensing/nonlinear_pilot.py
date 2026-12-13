"""Nonlinear pilot and independently calibrated injection benchmark.
Read-only experimental data; generated controls are never executable.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
import json,datetime,shutil
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares,linear_sum_assignment
from scipy.special import logit
from pilot import SOURCE,STEM,GROUP,sha
from physics import Mask,Control,kernels,from_protocol,CentralSpin,linear,TREF
from inference import choose,nuisance
from nonlinear import NonlinearBank,GroupedPosterior
from design import bank,doptimal,nuisance_orthogonal_design,maximin_pair
def run():
    rng=np.random.default_rng(20261208);meta=json.loads((SOURCE/(STEM+'.json')).read_text())
    p=json.loads(Path(meta['source_files'][2]).read_text())['rqs_multimask_batch']['parent_protocol']
    original=from_protocol(p);z=np.load(SOURCE/(STEM+'.npz'));sel=z['selected'];g=z['G'][sel];E=z['G_even'][sel];O=z['G_odd'][sel]
    noise=np.clip(np.sqrt(np.mean(((E-O)/2)**2,axis=1)),.035,.6);fL=p['larmor_hz']
    cs,tags=bank(original);N=len(cs);h=NonlinearBank(cs,fL);M=h.models;B=h.B;f=np.arange(8.2,442.8+1e-6,8.2)*1000
    A=kernels(cs,f)[0];Bn=nuisance(cs,fL);cost=(.45+np.array([c.active_ns for c in cs])*1e-9)/.45
    base=np.arange(96);allow=np.arange(N)>=96
    # Common reserved independent validation controls, selected via design not measured outcomes.
    val=doptimal(A,Bn,np.arange(N)>=128,40,cost=cost)
    allow[val]=False
    post=GroupedPosterior(h,M[base],B[base],g,noise[:,None])
    w=h.aggregate(post.weights);pk,_,fm=h.base.summary(w)
    # Limit proposal to validated original-duration masks in one track and broad ideal controls in another.
    same=np.array([c.first in {x.first for x in original} and c.second in {x.second for x in original} for c in cs])
    ext,mi=choose(post,M,B,A,noise[:,None],allow,32,cost)
    ext2,_=choose(post,M,B,A,noise[:,None],allow&same,32,cost)
    plans={'original':np.arange(128),
           'long_delay':doptimal(A,Bn,allow&np.isin(tags,['original','long_self']),32,initial=base,cost=cost),
           'cross_mask':doptimal(A,Bn,allow&np.isin(tags,['original','long_self','cross']),32,initial=base,cost=cost),
           'nuisance_orthogonal':nuisance_orthogonal_design(A,Bn,allow,32,cost=cost,initial=base),
           'superresolution_proxy':maximin_pair(A,Bn,allow,32,initial=base),
           'nonlinear_adaptive':np.r_[base,ext],
           'nonlinear_existing_masks':np.r_[base,ext2]}
    print('NONLINEAR REAL posterior median/max P(K>0)',float(np.median(1-pk[:,0])),float(np.max(1-pk[:,0])),flush=True)
    for label,ix in [('unrestricted',ext),('existing_masks',ext2)]:
        print('PROPOSAL',label,dict(zip(*np.unique(tags[ix],return_counts=True))),flush=True)
    post64=GroupedPosterior(h,M[:64],B[:64],g[:,:64],noise[:,None]);bf3=post64.validation_bf(M[64:96],B[64:96],g[:,64:],noise[:,None])
    flags=((1-h.aggregate(post64.weights)[:,0])>=.8)&(bf3>=np.log(3));print('NONLINEAR batch3 flags',int(flags.sum()),flush=True)
    # Independent off-grid null calibration and held-out test environments.
    # All plans selected from real (not synthetic) data, thus fixed before test draws.
    union=np.unique(np.concatenate([val,*plans.values()]));mapping={i:j for j,i in enumerate(union)};controls=[cs[i] for i in union]
    fbg=np.arange(8.,461.,2.)*1000;Ab,Vb1,Vb2=kernels(controls,fbg);Ncal=48;Ntest=48;nt=Ncal+Ntest
    truth=[];power=[];clean=[]
    for i in range(nt):
        j=i-Ncal;K=0 if i<Ncal or j<16 else 1 if j<32 else 2
        f1=rng.uniform(55e3,410e3);f2=rng.uniform(55e3,430e3) if j<40 else np.clip(f1+rng.choice([-1,1])*rng.uniform(5e3,16e3),50e3,435e3)
        fs=np.array([f1,f2][:K]);amps=rng.uniform(.04,.48,K);truth.append(fs.tolist());power.append(amps.tolist())
        bg=np.exp(-4*np.log(2)*((fbg-(fL+rng.normal(0,1200)))/rng.uniform(7000,26000))**2)
        bg=bg/bg.sum()*rng.uniform(.10,.65)+rng.uniform(0,.15)/len(bg)
        s=Ab@bg;d=.5*(Vb1+Vb2)@bg
        if K:
            a,v1,v2=kernels(controls,fs);s+=a@amps;d+=.5*(v1+v2)@amps
        clean.append(.5*(np.exp(np.minimum(s-d,0))-np.exp(np.minimum(-s-d,0)))+rng.normal(0,.035))
    sig=rng.choice(noise,nt);clean=np.array(clean)
    train=clean+rng.normal(size=clean.shape)*sig[:,None]
    validation=clean[:,[mapping[x] for x in val]]+rng.normal(size=(nt,len(val)))*sig[:,None]
    results={};details={}
    for name,ix in plans.items():
        assert len(ix)==128 and len(set(ix))==128 and not set(ix)&set(val)
        pp=GroupedPosterior(h,M[ix],B[ix],train[:,[mapping[x] for x in ix]],sig[:,None])
        w=h.aggregate(pp.weights);prob=1-w[:,0];bf=pp.validation_bf(M[val],B[val],validation,sig[:,None])
        # Both posterior probability and predictive support must be large; threshold calibrated
        # using only independent simulated nulls, 95% empirical quantile + conservative fixed floor.
        score=np.minimum(logit(np.clip(prob,1e-12,1-1e-12))-np.log(4),bf-np.log(3))
        threshold=max(0.,float(np.quantile(score[:Ncal],.95,method='higher')))
        detect=score>=threshold
        ll=h.base.lines[np.argmax(w[:,1:],axis=1)+1]
        cand=[[float(h.base.f[int(k)]) for k in row[:2] if k>=0] for row in ll]
        tp=fp=fn=0;two_resolved=0;nullfp=0;freqerr=[]
        for j in range(Ncal,nt):
            actual=truth[j];c=cand[j] if detect[j] else []
            nmatched=0
            if actual and c:
                err=np.abs(np.array(actual)[:,None]-np.array(c)[None,:])
                rr,cc=linear_sum_assignment(err)
                matched=err[rr,cc]<=8200;nmatched=int(matched.sum());freqerr.extend(err[rr[matched],cc[matched]].tolist())
            tp+=nmatched;fp+=len(c)-nmatched;fn+=len(actual)-nmatched
            if len(actual)==2 and nmatched==2:two_resolved+=1
            if not actual and c:nullfp+=1
        results[name]={'true_lines':tp,'false_lines':fp,'missed_lines':fn,'test_null_false_positive_nvs':nullfp,'test_null_nvs':16,'two_line_cases_resolved':two_resolved,'recall':tp/max(tp+fn,1),'precision':tp/max(tp+fp,1),'median_frequency_error_hz':float(np.median(freqerr)) if freqerr else None,'threshold':threshold,'calibration_null_positive':int(detect[:Ncal].sum()),'heldout_test_signal_detected':int(detect[Ncal+16:].sum()),'extension_families':{str(k):int(v) for k,v in zip(*np.unique(tags[ix[96:]],return_counts=True))},'time_proxy_relative':float(cost[ix].sum()/cost[plans['original']].sum())}
        details[name]={'posterior_signal_prob':prob.tolist(),'validation_log_bf':bf.tolist(),'detect':detect.tolist(),'candidates_hz':cand,'indices':ix.tolist()}
        print('NONLINEAR BENCH',name,json.dumps(results[name]),flush=True)
    # Global coarse-to-local Hamiltonian fitting: avoid the local-minimum failure of the first pilot.
    qc=[cs[i] for i in np.r_[base[:16],ext[:12],val[:12]]];truth_q=(53000.,41000.,0.)
    y=CentralSpin(fL,[truth_q]).predict(qc)
    # Grid screening with 12 controls, score top seeds on all 28 training controls; holdout untouched.
    coarse=[]
    for a in np.arange(-150.,151.,10.):
        for b in np.arange(0.,151.,10.):
            q=CentralSpin(fL,[(a*1000,b*1000,0.)]).predict(qc[:12]);coarse.append((float(np.sum((q-y[:12])**2)),a,b))
    def fit_seed(v,yy):
        def res(x):return CentralSpin(fL,[(x[0]*1000,x[1]*1000,0.)]).predict(qc[:28])-yy[:28]
        return least_squares(res,v,bounds=([-150,0],[150,150]),max_nfev=55)
    seeds=sorted(coarse)[:12];fits=[fit_seed([a,b],y) for _,a,b in seeds]
    best=min(fits,key=lambda x:np.linalg.norm(x.fun));pred=CentralSpin(fL,[(best.x[0]*1000,best.x[1]*1000,0.)]).predict(qc[28:])
    qfit={'truth_hz':truth_q,'fit_hz':[float(best.x[0]*1000),float(best.x[1]*1000),0.],'train_rmse':float(np.sqrt(np.mean(best.fun**2))),'holdout_rmse':float(np.sqrt(np.mean((pred-y[28:])**2))),'coarse_grid_points':len(coarse),'noiseless_only':True}
    print('GLOBAL QUANTUM FIT',qfit,flush=True)
    out=GROUP/'08_ai_spectroscopy_compiler'/datetime.datetime.now().strftime('%Y_%m_%d-%H_%M_%S_%f');out.mkdir(parents=True,exist_ok=False)
    report={'schema':'nonlinear_pilot_v2','source_npz_sha256':sha(SOURCE/(STEM+'.npz')),'nvs':len(g),'hypotheses':len(h.k),'candidate_controls':N,'real_model_dependent':{'median_signal_probability':float(np.median(1-pk[:,0])),'max_signal_probability':float(np.max(1-pk[:,0])),'batch3_exploratory_flags':int(flags.sum())},'results':results,'quantum_fit':qfit,'calibration_nulls':Ncal,'test_nvs':Ntest,'notes':['Approximate grouped Gaussian MI, explicitly discounts bath/background nuisance variation. Six bath variants; finite grid/line-power bank; no true continuous posterior.','48 null simulations for empirical threshold, independent test 16 null + 16 single + 16 double; limited sample, model-matched Gaussian truth, not measured FDR.','Fixed designs proposed from real data, simulated independent environments; not closed-loop adaptive on heldout synthetic population.','All proposals simulation-only, no hardware certification; actual contrast, finite pulse errors, non-Gaussian readout and drift covariance not yet modeled.','Synthetic Hamiltonian fit tests ideal single-spin noiseless identifiability only; not experimental inference.']}
    (out/'summary.json').write_text(json.dumps(report,indent=2));(out/'benchmark_details.json').write_text(json.dumps({'truth_hz':truth,'truth_powers':power,'methods':details},indent=2))
    (out/'proposed_controls_SIMULATION_ONLY.json').write_text(json.dumps({'WARNING':'Not executable; no QUA timing validation','unrestricted':[{'family':str(tags[i]),**cs[i].record()} for i in ext],'existing_masks':[{'family':str(tags[i]),**cs[i].record()} for i in ext2]},indent=2))
    np.savez_compressed(out/'results.npz',f_hz=h.base.f,posterior_k=pk,posterior_frequency_probability=fm,real_batch3_validation_log_bf=bf3,real_batch3_flags=flags,nv_names=z['nv_names'][sel],validation_indices=val,**{k+'_indices':v for k,v in plans.items()})
    for f in Path(__file__).parent.glob('*.py'):shutil.copy2(f,out/f.name)
    print('SAVED NONLINEAR',out,flush=True)
if __name__=='__main__':run()

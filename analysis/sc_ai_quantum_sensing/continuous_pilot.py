"""Continuous-frequency SMC + robust nonlinear timing search, read-only pilot."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
import json,datetime,shutil,hashlib,subprocess
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logit
from physics import kernels,from_protocol
from design import bank,doptimal
from inference import nuisance
from nonlinear import NonlinearBank,GroupedPosterior
from continuous import KernelTable,infer,report,log_predictive,decode
from robust_design import RobustUtility,select,refine
from pilot import SOURCE,STEM,GROUP,sha
PREV=GROUP/'08_ai_spectroscopy_compiler/2026_12_07-12_06_09_941928'
def run():
    rng=np.random.default_rng(20261209)
    meta=json.loads((SOURCE/(STEM+'.json')).read_text())
    raw=Path(meta['source_files'][2]);p=json.loads(raw.read_text())['rqs_multimask_batch']['parent_protocol']
    original=from_protocol(p);fL=p['larmor_hz'];z=np.load(SOURCE/(STEM+'.npz'))
    sel=z['selected'];G=z['G'][sel];E=z['G_even'][sel];O=z['G_odd'][sel];names=z['nv_names'][sel]
    noise=np.clip(np.sqrt(np.mean(((E-O)/2)**2,axis=1)),.035,.6)
    assert G.shape==(83,96) and np.max(abs(kernels(original[:96],z['f_hz'])[0]-z['A']))<1e-12
    cs,tags=bank(original);N=len(cs);base=np.arange(96)
    f=np.arange(8.2,442.81,8.2)*1000;A=kernels(cs,f)[0];B=nuisance(cs,fL)
    # Validation setting reservation fixed by design alone, shared by all strategies.
    cost=1+np.array([c.active_ns for c in cs])*1e-9/.45
    val=doptimal(A,B,np.arange(N)>=128,40,cost=cost);allow=np.arange(N)>=96;allow[val]=False
    previous=np.load(PREV/'results.npz');assert np.array_equal(val,previous['validation_indices'])
    prior_plan=previous['nonlinear_adaptive_indices'];assert len(prior_plan)==128 and not set(prior_plan)&set(val)
    table=KernelTable(cs,fL);train=table.subset(base)
    # Check interpolation against direct exact modulation at off-grid frequencies,
    # including maximum delay; compare absolute error in A and D (no model fit).
    freq=rng.uniform(12300,450000,40);i=(freq/table.df).astype(int);w=freq/table.df-i
    inds=np.r_[base[:10],val[:10]];a,v1,v2=kernels([cs[j] for j in inds],freq)
    ia=table.A[inds][:,i]*(1-w)+table.A[inds][:,i+1]*w
    id=table.D[inds][:,i]*(1-w)+table.D[inds][:,i+1]*w
    error=float(max(np.max(abs(a-ia)),np.max(abs(.5*(v1+v2)-id))))
    assert error<.025
    results=[];real=[];repeat=[]
    for j,(y,s) in enumerate(zip(G,noise)):
        q=infer(train,y,s,10000+j,n=256,move=3);results.append(q);real.append(report(q))
        if j%20==0:print('REAL SMC',j+1,'/',len(G),'P(signal)',round(real[-1]['signal_prob'],3),flush=True)
    # Independent particle runs on fixed, evenly spaced subset; record disagreement.
    for j in np.linspace(0,len(G)-1,8,dtype=int):
        q=infer(train,G[j],noise[j],30000+j,n=512,move=4)
        repeat.append(dict(index=int(j),first=real[j]['signal_prob'],repeat=float(q['pk'][1:].sum())))
    print('REAL SMC COMPLETE','median probability',float(np.median([v['signal_prob'] for v in real])),'repeat max difference',max(abs(x['first']-x['repeat']) for x in repeat),flush=True)
    utility=RobustUtility(results,noise,fL)
    u,pop=utility.evaluate(cs,table);ext=select(u,cs,A,allow,32)
    # Refine 4 high-scoring pulse/lag candidates with a subset selected independent of measured peaks.
    # Scores accepted only when the full population robust utility improves, not the subset alone.
    ix=np.linspace(0,len(G)-1,12,dtype=int)
    local=RobustUtility([results[j] for j in ix],noise[ix],fL,seed=777)
    all_controls=list(cs);refined=ext.copy();logs=[]
    for j in sorted(range(len(ext)),key=lambda k:u[ext[k]],reverse=True)[:4]:
        old=cs[ext[j]]
        new,before,after=refine(old,lambda c:local.evaluate([c])[0][0],max_evals=26)
        # Use the same posterior samples for original and new full-pop evaluation.
        full_after=float(utility.evaluate([new])[0][0]);full_before=float(u[ext[j]])
        accept=bool(new not in all_controls and full_after>full_before*1.001)
        if accept:refined[j]=len(all_controls);all_controls.append(new)
        logs.append(dict(original_index=int(ext[j]),local_before=before,local_after=after,full_before=full_before,full_after=full_after,accepted=accept))
    print('ROBUST PROPOSAL',dict(zip(*np.unique(tags[ext],return_counts=True))),'refinements',logs,flush=True)
    plans={'original':np.arange(128),'previous_nonlinear':prior_plan,'robust_continuous':np.r_[base,refined]}
    for plan in plans.values():assert len(set(plan))==128 and not set(plan)&set(val)
    # Make first real-data outputs durable before the injection benchmark.
    out=GROUP/'09_continuous_robust_ai'/datetime.datetime.now().strftime('%Y_%m_%d-%H_%M_%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    source_hash=sha(SOURCE/(STEM+'.npz'))
    (out/'real_posterior_summary.json').write_text(json.dumps(dict(nv_names=names.tolist(),posteriors=real,independent_repeats=repeat),indent=2))
    np.savez_compressed(out/'real_posterior_particles.npz',pk=np.array([q['pk'] for q in results]),**{f'k{k}_u':np.array([q['models'][k]['x'] for q in results]) for k in range(3)})
    (out/'proposed_controls_SIMULATION_ONLY.json').write_text(json.dumps(dict(WARNING='Offline proposals only. No executable QUA, no hardware validation.',controls=[all_controls[j].record() for j in refined],local_refinements=logs),indent=2))
    np.savez_compressed(out/'design_scores.npz',robust_utility=u,scenario_population_scores=pop,original_candidate_indices=ext,refined_candidate_indices=refined,validation_indices=val,**plans)
    print('REAL RESULTS SAVED',out,flush=True)
    # Independent synthetic test: nuisance variation (off-table widths, shifts and attenuation);
    # independent null calibration and test. Same noise draw per physical row, same validation cost.
    union=np.unique(np.concatenate([val,*plans.values()]));mapping={int(j):i for i,j in enumerate(union)}
    uc=[all_controls[j] for j in union];ut=KernelTable(uc,fL)
    fine=np.arange(8000.,461000.,1000.);a,v1,v2=kernels(uc,fine);d=.5*(v1+v2)
    lag=np.array([c.lag_ns/1000 for c in uc]);dur=np.array([(c.first.duration_ns+c.second.duration_ns)/1000 for c in uc])
    ncal=32;ntest=48;nt=ncal+ntest
    truth=[];amplitudes=[];clean=[]
    for i in range(nt):
        j=i-ncal;k=0 if j<16 else 1 if j<32 else 2
        f1=rng.uniform(50e3,425e3);f2=(rng.uniform(50e3,435e3) if j<40 else np.clip(f1+rng.choice([-1,1])*rng.uniform(3e3,15e3),45e3,440e3))
        fs=np.array([f1,f2][:k]);ps=rng.uniform(.04,.48,k);truth.append(fs.tolist());amplitudes.append(ps.tolist())
        bg=np.exp(-4*np.log(2)*((fine-(fL+rng.uniform(-2500,2500)))/rng.uniform(6500,30000))**2)
        bg=bg/bg.sum()*rng.uniform(.06,.72)+rng.uniform(0,.16)/len(bg)
        S=a@bg;D=d@bg
        if k:
            aa,vv1,vv2=kernels(uc,fs);S+=aa@ps;D+=.5*(vv1+vv2)@ps
        # Stress truth uses different continuous nuisance draws, slight lag-dependent envelope
        # not exactly in fitted exponential family. No claim of real measured coherence.
        att=np.exp(-lag*rng.uniform(0,1.1)/60-dur*rng.uniform(0,1.1)/45-(lag/300)**2*rng.uniform(0,1))
        y=(rng.uniform(.78,1.22)*att)*.5*(np.exp(np.minimum(S-D,0))-np.exp(np.minimum(-S-D,0)))
        clean.append(y+rng.normal(0,.035))
    clean=np.asarray(clean);sig=rng.choice(noise,nt);Y=clean+rng.normal(size=clean.shape)*sig[:,None]
    vi=np.array([mapping[int(j)] for j in val]);V=clean[:,vi]+rng.normal(size=(nt,len(vi)))*sig[:,None]
    vt=ut.subset(vi);allres={};details={}
    def evaluate(label,reps,bfs):
        probs=np.array([q['signal_prob'] for q in reps]);bfs=np.array(bfs)
        score=np.minimum(logit(np.clip(probs,1e-12,1-1e-12))-np.log(4),bfs-np.log(3))
        threshold=max(0.,float(np.quantile(score[:ncal],.95,method='higher')))
        det=score>=threshold;tp=fp=fn=nullfp=two=0;err=[];cov=[]
        for j in range(ncal,nt):
            t=truth[j];c=reps[j]['frequencies_hz'] if det[j] else [];matched=0
            if t and c:
                e=np.abs(np.array(t)[:,None]-np.array(c)[None,:]);rr,cc=linear_sum_assignment(e);good=e[rr,cc]<=8200
                matched=int(good.sum());err.extend(e[rr[good],cc[good]].tolist())
                if 'conditional_90_intervals_hz' in reps[j]:
                    for i,k in zip(rr[good],cc[good]):
                        lo,hi=reps[j]['conditional_90_intervals_hz'][k];cov.append(lo<=t[i]<=hi)
            tp+=matched;fp+=len(c)-matched;fn+=len(t)-matched;nullfp+=int(not t and bool(c));two+=int(len(t)==2 and matched==2)
        result=dict(correct=tp,false=fp,missed=fn,recall=tp/max(tp+fn,1),precision=tp/max(tp+fp,1),median_error_hz=float(np.median(err)) if err else None,null_false_positives=nullfp,null_test_count=16,calibration_false_positives=int(det[:ncal].sum()),threshold=threshold,two_line_cases_resolved=two,conditional_interval_coverage_matched=float(np.mean(cov)) if cov else None,matched_interval_count=len(cov))
        allres[label]=result;details[label]=dict(reports=reps,predictive_log_bf=bfs.tolist(),detected=det.tolist())
        print('BENCHMARK',label,json.dumps(result),flush=True)
    # Same synthetic environments, same 128+40 settings for each method.
    # Continuous SMC and previous discrete Bayesian model are compared on each same plan.
    hb=NonlinearBank(uc,fL)
    for label,plan in plans.items():
        ids=np.array([mapping[int(j)] for j in plan]);tt=ut.subset(ids)
        reps=[];bfs=[]
        for j in range(nt):
            q=infer(tt,Y[j,ids],sig[j],50000+j,n=192,move=3)
            reps.append(report(q));bfs.append(log_predictive(vt,V[j],sig[j],q))
        evaluate(label+'_continuous',reps,bfs)
        pp=GroupedPosterior(hb,hb.models[ids],hb.B[ids],Y[:,ids],sig[:,None]);w=hb.aggregate(pp.weights)
        ll=hb.base.lines[np.argmax(w[:,1:],axis=1)+1]
        reps=[dict(signal_prob=float(1-v[0]),frequencies_hz=[float(hb.base.f[int(k)]) for k in row[:2] if k>=0]) for v,row in zip(w,ll)]
        bfs=pp.validation_bf(hb.models[vi],hb.B[vi],V,sig[:,None]);evaluate(label+'_discrete',reps,bfs)
        (out/'benchmark_partial.json').write_text(json.dumps(allres,indent=2))
    summary=dict(schema='continuous_robust_v1',source_sha256=source_hash,parent_sha256=meta['parent_sha256'],settings=96,real_nvs=len(G),candidate_count=N,frequency_interpolation_max_abs_error=error,real_probability_median=float(np.median([v['signal_prob'] for v in real])),repeat_probability_differences=repeat,local_refinements=logs,robust_families={str(k):int(v) for k,v in zip(*np.unique(tags[ext],return_counts=True))},benchmark=allres,calibration_nulls=ncal,test_nvs=ntest,validation_settings=len(val),notes=['Continuous frequencies and powers under finite K=0/1/2 prior; numerical kernel interpolation and bath interpolation. Evidence estimates from finite SMC particles, not exact posterior.','Reported intervals conditional on model order; potentially multimodal, not a detection claim. No real-data discovery claim.','Gaussian diagonal noise, measured half-difference scale, illustrative attenuation and contrast priors; not calibrated finite pulses, coherence, photon noise or drift.','Robust score is moment-based target information proxy under three stress scenarios, not exact mutual information; local Powell search and 4 ns rounding, not a global optimum.','Synthetic truth independent off-grid with nuisance variation; 32 calibration nulls, 16 test nulls, 48 test lines; limited statistical power. Both methods share identical truth and noise.','Same measurement counts, not verified equal wall time. All proposed controls offline only.'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    (out/'benchmark_details.json').write_text(json.dumps(dict(truth_hz=truth,truth_powers=amplitudes,results=details),indent=2))
    for file in Path(__file__).parent.glob('*.py'):shutil.copy2(file,out/file.name)
    print('COMPLETE',out,flush=True)
if __name__=='__main__':run()

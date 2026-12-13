"""Independent noise/shot-budget stress sweep; no acquisitions."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
import json
from pathlib import Path
import numpy as np
from scipy.special import logit
from scipy.optimize import linear_sum_assignment
from physics import Mask,Control,kernels,from_protocol
from design import bank
from continuous import KernelTable,infer,report,log_predictive
from robust_design import select
from pilot import SOURCE,STEM,GROUP
P=GROUP/'09_continuous_robust_ai/2026_12_07-12_41_41_795223'
def run():
    rng=np.random.default_rng(20261210);meta=json.loads((SOURCE/(STEM+'.json')).read_text())
    p=json.loads(Path(meta['source_files'][2]).read_text())['rqs_multimask_batch']['parent_protocol']
    original=from_protocol(p);fL=p['larmor_hz'];cs,tags=bank(original);z=np.load(SOURCE/(STEM+'.npz'))
    sel=z['selected'];noise=np.clip(np.sqrt(np.mean(((z['G_even'][sel]-z['G_odd'][sel])/2)**2,axis=1)),.035,.6)
    q=np.load(P/'design_scores.npz');val=q['validation_indices'];base=np.arange(96)
    f=np.arange(8.2,442.81,8.2)*1000;A=kernels(cs,f)[0]
    allowed=np.arange(len(cs))>=96;allowed[val]=False;existing={x.first for x in original}
    restricted=allowed&np.array([c.first in existing and c.second in existing for c in cs])
    ext=select(q['robust_utility'],cs,A,restricted,32)
    new=json.loads((P/'proposed_controls_SIMULATION_ONLY.json').read_text())['controls']
    def mask(m):return Mask(m['duration_ns'],tuple(m['centers_ns']),tuple(m['axes_deg']))
    robust=[Control(mask(c['first']),mask(c['second']),c['lag_ns']) for c in new]
    designs={'original':list(original),'robust_refined':list(original[:96])+robust,'robust_existing_masks':list(original[:96])+[cs[j] for j in ext]}
    controls=list(dict.fromkeys([*original[:96],*[c for d in designs.values() for c in d],*[cs[j] for j in val]]))
    loc={c:j for j,c in enumerate(controls)};vi=np.array([loc[cs[j]] for j in val])
    tab=KernelTable(controls,fL);vt=tab.subset(vi);ncal=24;ntest=48;nt=ncal+ntest
    fine=np.arange(8000,461000,1000.);a,v1,v2=kernels(controls,fine);d=.5*(v1+v2)
    lag=np.array([c.lag_ns/1000 for c in controls]);dur=np.array([(c.first.duration_ns+c.second.duration_ns)/1000 for c in controls])
    truth=[];clean=[]
    for i in range(nt):
        j=i-ncal;k=0 if j<16 else 1 if j<32 else 2
        f1=rng.uniform(50e3,425e3);f2=(rng.uniform(50e3,435e3) if j<40 else np.clip(f1+rng.choice([-1,1])*rng.uniform(4e3,16e3),45e3,440e3))
        fs=np.array([f1,f2][:k]);ps=rng.uniform(.04,.48,k);truth.append(fs.tolist())
        bg=np.exp(-4*np.log(2)*((fine-(fL+rng.uniform(-2500,2500)))/rng.uniform(6500,30000))**2);bg=bg/bg.sum()*rng.uniform(.06,.72)+rng.uniform(0,.16)/len(bg)
        S=a@bg;D=d@bg
        if k:
            aa,vv1,vv2=kernels(controls,fs);S+=aa@ps;D+=.5*(vv1+vv2)@ps
        att=np.exp(-lag*rng.uniform(0,1.1)/60-dur*rng.uniform(0,1.1)/45-(lag/300)**2*rng.uniform(0,1))
        clean.append(rng.uniform(.78,1.22)*att*.5*(np.exp(np.minimum(S-D,0))-np.exp(np.minimum(-S-D,0)))+rng.normal(0,.035))
    clean=np.array(clean);sig=rng.choice(noise,nt);eps=rng.normal(size=clean.shape);epsv=rng.normal(size=(nt,len(vi)))
    records={};detail={}
    # Common independent truth and noise across designs and averaging levels.
    for mult in (1,4,16):
        s=sig/np.sqrt(mult);Y=clean+eps*s[:,None];V=clean[:,vi]+epsv*s[:,None]
        for label,cc in designs.items():
            ids=np.array([loc[c] for c in cc]);assert len(set(ids))==128 and not set(ids)&set(vi)
            tt=tab.subset(ids);reps=[];bfs=[]
            for j in range(nt):
                p=infer(tt,Y[j,ids],s[j],70000+mult*1000+j,n=256,move=4)
                reps.append(report(p));bfs.append(log_predictive(vt,V[j],s[j],p))
            prob=np.array([x['signal_prob'] for x in reps]);bf=np.array(bfs)
            score=np.minimum(logit(np.clip(prob,1e-12,1-1e-12))-np.log(4),bf-np.log(3))
            threshold=max(0.,float(np.quantile(score[:ncal],.95,method='higher')));det=score>=threshold
            tp=fp=fn=nullfp=two=0;errs=[]
            for j in range(ncal,nt):
                t=truth[j];c=reps[j]['frequencies_hz'] if det[j] else [];matched=0
                if t and c:
                    e=np.abs(np.array(t)[:,None]-np.array(c)[None,:]);ii,jj=linear_sum_assignment(e);good=e[ii,jj]<=8200
                    matched=int(good.sum());errs.extend(e[ii[good],jj[good]].tolist())
                tp+=matched;fp+=len(c)-matched;fn+=len(t)-matched;nullfp+=int(not t and bool(c));two+=int(len(t)==2 and matched==2)
            key=f'{mult}x_{label}'
            records[key]=dict(correct=tp,false=fp,missed=fn,recall=tp/max(tp+fn,1),precision=tp/max(tp+fp,1),median_error_hz=float(np.median(errs)) if errs else None,null_false_positives=nullfp,two_resolved=two,threshold=threshold)
            detail[key]=dict(reports=reps,bf=bfs,detected=det.tolist())
            print('SWEEP',key,records[key],flush=True)
            (P/'shot_noise_sweep_partial.json').write_text(json.dumps(records,indent=2))
    (P/'shot_noise_sweep.json').write_text(json.dumps(dict(results=records,truth_hz=truth,calibration_nulls=ncal,test_nvs=ntest,notes=['Independent synthetic cohort; matched draws for comparisons.','All 128 train and 40 heldout settings scaled by same shot multiplier: not a claim that existing 96 can be retrospectively improved.','Assumes independent noise scaling and stable contrast; drift floor and overhead not modeled.','Reported thresholds calibrated on simulated nulls, not a real FDR guarantee.']),indent=2))
    (P/'shot_noise_sweep_details.json').write_text(json.dumps(detail,indent=2))
    (P/'existing_masks_SIMULATION_ONLY.json').write_text(json.dumps(dict(WARNING='not validated hardware protocol',families={str(k):int(v) for k,v in zip(*np.unique(tags[ext],return_counts=True))},controls=[cs[j].record() for j in ext]),indent=2))
    print('SWEEP COMPLETE',flush=True)
if __name__=='__main__':run()

"""Exploratory independent-run, held-out-row comparison of RQS inverse estimators.
No raw-data edits or hardware access. Fixed models; not a final model-selection test.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
ROOT=Path(r"\\192.168.0.197\G\nvdata\pc_Purcell\branch_sc_analysis\rqs_multimask_correlation\sc_rqs_sample_noise_diagnostics\2026_12\2026_12_04-21_03_33")
rng=np.random.default_rng(512)
folds=np.array_split(rng.permutation(128),4)
def fit(A,Y,tr,te,smooth=0.,ridge=0.):
    a=A[tr]; am=a.mean(0); x=a-am; y=Y[:,tr]; ym=y.mean(1)
    l=np.diff(np.eye(a.shape[1]),n=2,axis=0)
    z=np.vstack([x,np.sqrt(smooth)*l,np.sqrt(ridge)*np.eye(a.shape[1])])
    p=np.array([nnls(z,np.r_[v-m,np.zeros(len(l)+a.shape[1])],maxiter=2000)[0] for v,m in zip(y,ym)])
    return p@(A[te]-am).T+ym[:,None]
def compare(A,E,O,smooth,ridge):
    es=[];bs=[]; ee=[];bb=[]
    for te in folds:
        tr=np.setdiff1d(np.arange(128),te)
        for y,t in [(E,O),(O,E)]:
            pr=fit(A,y,tr,te,smooth,ridge)
            base=np.broadcast_to(y[:,tr].mean(1)[:,None],pr.shape)
            es.append(np.mean((pr-t[:,te])**2,axis=1))
            bs.append(np.mean((base-t[:,te])**2,axis=1))
            # Fit ensemble itself, rather than average individually regularized models
            pe=fit(A,y.mean(0,keepdims=True),tr,te,smooth,ridge)[0]
            ee.append(np.mean((pe-t.mean(0)[te])**2))
            bb.append(np.mean((base.mean(0)-t.mean(0)[te])**2))
    e=np.mean(es,0);b=np.mean(bs,0)
    return dict(individual_rmse=float(np.median(np.sqrt(e))),baseline=float(np.median(np.sqrt(b))),fraction_better=float(np.mean(e<b)),ensemble_rmse=float(np.sqrt(np.mean(ee))),ensemble_baseline=float(np.sqrt(np.mean(bb))))
out=[]
for name in ["original","v1","two_pi_120"]:
    with np.load(ROOT/(name+".npz")) as z:
        E=z["G_even"]; O=z["G_odd"]; A27=z["A_27"]; A54=z["A_54"]; f=z["f_27"]
        models=[("27_default",A27,.03,0),("54_default",A54,.03,0),("27_smooth_3",A27,3,0),("27_ridge_1",A27,.03,1),("27_ridge_10",A27,.03,10),("54_ridge_1",A54,.03,1),("54_ridge_10",A54,.03,10),("near_larmor_only",A27[:,[int(np.argmin(abs(f-33400))) ]],0,0)]
        result=[]
        for label,A,s,r in models:
            a=compare(A,E,O,s,r)
            a.update(model=label,smooth=s,ridge=r)
            result.append(a);print(name,json.dumps(a),flush=True)
        out.append(dict(design=name,nv_count=len(E),models=result))
(ROOT/"estimator_cv.json").write_text(json.dumps(out,indent=2))
print("SAVED",ROOT/"estimator_cv.json",flush=True)

"""Secondary diagnostics using saved data; no hardware access."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
ROOT=Path(r"\\192.168.0.197\G\nvdata\pc_Purcell\branch_sc_analysis\rqs_multimask_correlation\sc_rqs_sample_noise_diagnostics\2026_12\2026_12_04-21_03_33")
rng=np.random.default_rng(42)
folds=[rng.permutation(128) for _ in range(10)]
def rms(x):return float(np.sqrt(np.mean(x*x)))
def model(A,y,tr,te,lam=.03,batch=False):
    B=np.eye(4)[np.arange(len(y))//32] if batch else np.ones((len(y),1))
    # Eliminate unconstrained offset(s) in training, then nonnegative smooth spectrum.
    b=B[tr]; a=A[tr]; Q=np.linalg.pinv(b)
    ac=a-b@(Q@a); yc=y[tr]-b@(Q@y[tr])
    L=np.diff(np.eye(A.shape[1]),n=2,axis=0)
    P=nnls(np.vstack([ac,np.sqrt(lam)*L]),np.r_[yc,np.zeros(len(L))],maxiter=1000)[0]
    off=Q@(y[tr]-a@P)
    return A[te]@P+B[te]@off, B[te]@(Q@y[tr])
out=[]
for label in ["original","v1","two_pi_120"]:
    z=np.load(ROOT/(label+".npz"))
    G=z["G"].mean(0); E=z["G_even"].mean(0); O=z["G_odd"].mean(0)
    noise=rms((E-O)/2); print(label,"ensemble noise",noise,"centered RMS",rms(G-G.mean()),flush=True)
    row={"label":label,"ensemble_noise_full":noise,"ensemble_centered_rms":rms(G-G.mean()),"results":[]}
    for n in [27,54]:
        for sign in [1,-1]:
            A=z[f"A_{n}"]*sign
            for batch in [False,True]:
                errs=[]; bases=[]; cross=[]
                for perm in folds:
                    te=perm[:16];tr=perm[16:]
                    pred,base=model(A,G,tr,te,batch=batch)
                    errs.append(rms(pred-G[te])); bases.append(rms(base-G[te]))
                    pe,_=model(A,E,tr,te,batch=batch)
                    po,_=model(A,O,tr,te,batch=batch)
                    cross.extend((pe-O[te])*(po-E[te]))
                r=dict(bins=n,sign=sign,batch_offsets=batch,heldout=float(np.median(errs)),baseline=float(np.median(bases)),cross_residual_product=float(np.mean(cross)))
                row["results"].append(r)
                print(r,flush=True)
    out.append(row)
(ROOT/"forward_model_diagnostics.json").write_text(json.dumps(out,indent=2))
print("SAVED",ROOT/"forward_model_diagnostics.json",flush=True)

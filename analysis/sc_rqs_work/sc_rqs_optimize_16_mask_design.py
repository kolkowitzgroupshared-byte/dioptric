"""Offline experimental design using previously acquired timing-valid masks."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import json,copy,itertools
from pathlib import Path
import numpy as np
from majorroutines.widefield.rqs_multimask_correlation import digest,split_design,build_design
from analysis.sc_rqs_work.sc_rqs_multimask_reconstruction import matrix,response
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path(r"\\192.168.0.197\G\nvdata\pc_Purcell\branch_master")
src=next((root/"rqs_multimask_correlation"/"2026_12").glob("*c7e12de1a0a6-manifest.json"))
man=json.loads(src.read_text())
raw=json.loads((src.parent/(man["files"][0]["file_stem"]+".txt")).read_text())
p=raw["rqs_multimask_batch"]["parent_protocol"]
assert digest(p)==p["sha256"]==man["parent_sha256"]
names=[k for k in p["masks"] if k.startswith("R")]
assert len(names)==64
lags=np.array(p["lags_ns"],int)
assert len(lags)==61
f54=np.arange(1,55)*8200.
f27=f54[1::2]
rows=[dict(r=k,s=k,lag_ns=int(l)) for k in names for l in lags]
K=matrix(p,rows,f54).reshape(64,61,54)
C=K[:,:,1::2]
def info(a):
    x=a-a.mean(0)
    return x.T@x
def score(m,l):
    a=C[m[:,None],l].reshape(128,27)
    I=info(a)
    # D-optimality: all 27 spectral powers, no assumed spectrum; extra
    # c-optimal weight on marginal uncertainty at the Larmor bin.
    L=np.linalg.cholesky(I+1e-8*np.eye(27))
    v=np.zeros(27);v[1]=1
    var=np.sum(np.linalg.solve(L,v)**2)
    return 2*np.log(np.diag(L)).sum()-2*np.log(var)
def evaluate(m,l):
    a=K[m[:,None],l].reshape(128,54)
    out={}
    for n,x in [(27,a[:,1::2]),(54,a)]:
        I=info(x);s=np.linalg.svd(x-x.mean(0),compute_uv=False)
        cov=np.linalg.inv(I)
        out[str(n)]=dict(condition=float(s[0]/s[-1]),min_singular=float(s[-1]),rank=int(np.linalg.matrix_rank(x-x.mean(0))),logdet=float(np.linalg.slogdet(I)[1]),mean_variance=float(np.trace(cov)/n),larmor_sd=float(.295335/2*np.sqrt(cov[1 if n==27 else 3,1 if n==27 else 3])),larmor_column_rms=float(np.std(x[:,1 if n==27 else 3])))
    out["objective"]=float(score(m,l))
    return out
def initial(seed):
    q=build_design(n_masks=16,n_samples=128,design_seed=seed)
    # Map by actual pulse centers rather than mask name.
    bycenters={tuple(p["masks"][k]["pulse_centers_ns"]):i for i,k in enumerate(names)}
    qnames=[k for k in q["masks"] if k.startswith("R")]
    m=np.array([bycenters[tuple(q["masks"][k]["pulse_centers_ns"])] for k in qnames])
    l=np.array([[int(np.where(lags==r["lag_ns"])[0][0]) for r in q["samples"] if r["r"]==k] for k in qnames])
    return m,l
rng=np.random.default_rng(20261205)
baseline=[]
starts=[]
for seed in [91,92,93]:
    m,l=initial(seed)
    baseline.append(dict(seed=seed,**evaluate(m,l)))
    starts.append((m,l))
    print("BASELINE",seed,json.dumps(baseline[-1]),flush=True)
best=None
for restart in range(4):
    m,l=[x.copy() for x in starts[restart%3]]
    if restart==3:m=rng.choice(64,16,replace=False)
    val=score(m,l);accept=0
    for step in range(10000):
        mm=m.copy();ll=l.copy()
        if rng.random()<.3:
            i=int(rng.integers(16));mm[i]=rng.choice(np.setdiff1d(np.arange(64),m))
        else:
            i,j=rng.choice(16,2,replace=False);a,b=rng.integers(8,size=2)
            u,v=l[i,a],l[j,b]
            if v in l[i] or u in l[j]:continue
            ll[i,a],ll[j,b]=v,u
        new=score(mm,ll)
        temp=.12*(1-step/10000)**2
        if new>val or rng.random()<np.exp(min(0,(new-val)/max(temp,1e-9))):
            m,l,val=mm,ll,new;accept+=1
        if best is None or val>best[0]:best=(val,m.copy(),l.copy())
    print("RESTART",restart,"score",val,"best",best[0],"accepted",accept,flush=True)
_,m,l=best
stats=evaluate(m,l)
# Make a standalone parent protocol, with aliases R1..R16 but original mask identity retained in separate metadata.
q=copy.deepcopy(p)
chosen=[names[i] for i in m]
q["masks"]={f"R{i+1}":copy.deepcopy(p["masks"][k]) for i,k in enumerate(chosen)}
q["masks"]["P"]=copy.deepcopy(p["masks"]["P"])
q["pairs"]=[[f"R{i+1}"]*2 for i in range(16)]
draws=[dict(r=f"R{i+1}",s=f"R{i+1}",lag_ns=int(lags[j])) for i in range(16) for j in l[i]]
# Balance each 32-setting batch: each mask occurs twice in each batch.
perm=np.array([rng.permutation(8) for _ in range(16)])
order=[]
for b in range(4):
    inds=[8*i+int(j) for i in range(16) for j in perm[i,2*b:2*b+2]]
    order.extend(rng.permutation(inds).tolist())
q["samples"]=[draws[i] for i in order]
q["steps"]=[dict(**r,a=a,b=b,weight=a*b,sample_id=j) for j,r in enumerate(q["samples"]) for a,b in itertools.product((1,-1),repeat=2)]
q["sampling"]="optimized_balanced_self_pairs"
q["design_seed"]=20261205
q["sha256"]=digest(q)
batches=split_design(q,32)
assert len(batches)==4 and all(len(b["steps"])==128 for b in batches)
assert all(len({r["r"] for r in b["samples"]})==16 for b in batches)
assert len(set((r["r"],r["lag_ns"]) for r in q["samples"]))==128
assert set(r["lag_ns"] for r in q["samples"])==set(lags)
mapping=[dict(mask=f"R{i+1}",original=k,centers_ns=p["masks"][k]["pulse_centers_ns"],delays_us=sorted((lags[l[i]]/1000).tolist()),F_larmor=float(abs(response(np.array([p["larmor_hz"]]),p["masks"][k]["pulse_centers_ns"],p["duration_us"]*1e-6)[0])**2)) for i,k in enumerate(chosen)]
out=root/"sc_rqs_optimized_16_masks"/"2026_12"/"2026_12_05_design_v1"
out.mkdir(parents=True,exist_ok=False)
(out/"protocol.json").write_text(json.dumps(q,indent=2))
report=dict(source=str(src),candidate_count=64,selected_masks=mapping,baseline=baseline,optimized=stats,objective="logdet(I27) - 2 log marginal variance at 32.8 kHz; iid errors",expected_noise=.295335/2,lag_counts=np.bincount(l.ravel(),minlength=61).tolist(),batch_size=32,protocol_sha256=q["sha256"])
(out/"design_summary.json").write_text(json.dumps(report,indent=2))
a=K[m[:,None],l].reshape(128,54)
np.savez_compressed(out/"design_arrays.npz",A27=a[:,1::2],A54=a,f27=f27,f54=f54,mask_names=chosen,lag_ns=lags[l])
fig,ax=plt.subplots(1,2,figsize=(11,5),layout="constrained")
for i,k in enumerate(chosen):ax[0].scatter(lags[l[i]]/1000,np.full(8,i+1),s=18)
ax[0].set(xlabel="Delay (us)",ylabel="Selected mask",yticks=np.arange(1,17),yticklabels=chosen,title="Optimized 128 settings")
for seed,(mm,ll) in zip([91,92,93],starts):
    x=C[mm[:,None],ll].reshape(128,27);ax[1].semilogy(np.linalg.svd(x-x.mean(0),compute_uv=False),label=f"Random {seed}",alpha=.65)
x=a[:,1::2];ax[1].semilogy(np.linalg.svd(x-x.mean(0),compute_uv=False),label="Optimized",lw=2)
ax[1].set(xlabel="Singular-value index",ylabel="Singular value",title="27-bin measurement matrix")
ax[1].legend()
fig.savefig(out/"design_comparison.png",dpi=180)
print("OPTIMIZED",json.dumps(stats),flush=True)
print("MASKS",json.dumps(mapping),flush=True)
print("SAVED",out,flush=True)

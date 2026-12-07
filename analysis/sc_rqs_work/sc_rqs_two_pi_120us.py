"""Offline 120-us design, exactly two X pi pulses per block."""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[k]="1"
from pathlib import Path
import json
import numpy as np
from analysis.sc_rqs_work import sc_rqs_two_pi_search as prev,sc_rqs_two_pi_compact as comp,sc_rqs_mask_search as s
F=np.arange(1,55)*8.2
L=.2+np.arange(121)
SC=s.SC
def tensor(m,sc):return s.tensor(m,sc,fs=F,ls=L)
def assess(m,p):
    return {sc["name"]:s.metrics(tensor(m,sc)[p[:,0],p[:,1]]) for sc in SC+[s.HOLD]}
def main():
    root=Path(r"\\192.168.0.197\G\nvdata\pc_Purcell\branch_master")
    out=root.parent / "branch_sc_analysis" / "rqs_multimask_correlation" / "sc_rqs_two_pi_search"/"2026_12"/"two_pi_120us";out.mkdir(parents=True,exist_ok=True)
    old=json.loads((root.parent / "branch_sc_analysis" / "rqs_multimask_correlation" / "sc_rqs_two_pi_search"/"2026_12"/"two_pi_fixed6"/"results.json").read_text())
    pool=prev.shortlist(comp.design_from_record(old["designs"]["original"])[0])
    # Enforce calibrated 4 ns tick gaps, >=4 ticks after corrections.
    pool=[m for m in pool if min(np.array([round(m[1][0]*1000)-46,round((m[1][1]-m[1][0])*1000)-92,6000-round(m[1][1]*1000)-46])//4-np.array([27,27,35]))>=4 and all((round(t*1000)-2)%4==0 for t in m[1])]
    X=np.array([tensor(pool,sc) for sc in SC])
    # Normalize each scenario using full-delay information from all legal candidates.
    w=[];j=int(np.argmin(abs(F-s.FL)))
    for x in X:
        B=np.einsum("kli,klj->ij",x,x)*(128/(x.shape[0]*x.shape[1]))
        v=np.diag(np.linalg.inv(B+.000001*np.eye(B.shape[0])))[1:]
        ww=np.ones(len(F))/(len(F)*v.mean());ww[j]+=.35/v[j];w.append(ww)
    w=np.array(w)
    banks=comp.select_banks(X,w,[2,4,6,8,16]);records={}
    for cap,bank in banks.items():
        ib,p=comp.allocate(X,bank,128,w)
        m=[pool[i] for i in ib];ev=assess(m,p)
        v=dict(metrics=ev,carbon_bin_khz=float(F[j]),carbon_sigma={k:q["sigma"][j] for k,q in ev.items()})
        comp.export(out,f"m{cap}_n128", (m,p),v);records[str(cap)]=v
        print("DESIGN",cap,"active",len(m),"counts",np.bincount(p[:,0]).tolist(),"lag",int(p[:,1].min()),int(p[:,1].max()),"metrics",[(k,round(q["cond"],3),round(q["rms"],3),round(q["sigma"][j],3)) for k,q in ev.items()],flush=True)
        (out/"designs.json").write_text(json.dumps(dict(frequencies_khz=F.tolist(),delay_grid_ns=(200+1000*np.arange(121)).tolist(),records=records),indent=2))
    print("SAVED",out,flush=True)
if __name__=="__main__":main()

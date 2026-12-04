"""Fixed-duration V2 design search adapted from the Dec 2 standalone optimizer.

Uses the frozen nominal V1 seed design; 128 distinct mask-delay rows; DC through
442.8 kHz. Run as a module. No OPX or hardware execution. This is the fixed-T
subset of the earlier full V1/V2/V3 research package, not a V3 implementation.
The report evaluates the actual frozen designs separately.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
from pathlib import Path
import json

F=np.arange(28)*16.4
L=.2+np.arange(61)
FL=33.3996
D=len(F)+1
SC=[dict(name="Ideal",t2=np.inf,tstar=np.inf,tau=np.inf,t1=np.inf,loss=0),
    dict(name="Moderate",t2=50,tstar=5,tau=300,t1=5000,loss=.01),
    dict(name="Harsh",t2=20,tstar=2,tau=100,t1=5000,loss=.02)]
HOLD=dict(name="Holdout",t2=35,tstar=3.5,tau=180,t1=3000,loss=.015)

def power(T,c,fs):
    c=np.asarray(c,float);fs=np.asarray(fs,float);n=c.shape[1]
    a=2j*np.pi*fs[fs!=0]/1000
    z=np.broadcast_to((-1)**n*np.exp(a*T)-1,(len(c),len(a))).copy()
    for i in range(n):z+=2*(-1)**i*np.exp(c[:,i,None]*a)
    h=np.empty((len(c),len(fs)));h[:,fs!=0]=abs(z/(a*T))**2
    h[:,fs==0]=(((-1)**n*T+2*np.sum(c*(-1.)**np.arange(n),axis=1))/T)[:,None]**2
    return h

def pool(T,n):
    if n==0:return np.empty((1,0))
    rng=np.random.default_rng(37+n);edge=.24;gap=.30;free=T-2*edge-(n-1)*gap
    if free<0:return np.empty((0,n))
    c=edge+np.sort(rng.random((2500,n)),axis=1)*free+gap*np.arange(n)
    special=[(np.arange(n)+.5)*T/n]
    for fk in np.r_[F[1:],FL]:
        space=500/fk
        if (n-1)*space<=T-2*edge and space>=gap:
            for q in np.linspace(0,1,7):special.append(edge+q*(T-2*edge-(n-1)*space)+np.arange(n)*space)
    c=np.round(np.r_[special,c]/.004)*.004
    valid=(c[:,0]>=edge-1e-9)&(c[:,-1]<=T-edge+1e-9)
    if n>1:valid &=np.min(np.diff(c,axis=1),axis=1)>=gap-1e-9
    c=c[valid];_,i=np.unique(c,axis=0,return_index=True)
    return c[np.sort(i)[:2500]]

def load_v1():
    from majorroutines.widefield.rqs_optimized_correlation import PRESETS
    masks=[];pairs=[]
    for i,(c,lags) in enumerate(PRESETS["v1"]):
        masks.append((6.,tuple(float(v)/1000 for v in c)))
        pairs.extend((i,j) for j in lags)
    return masks,np.array(pairs)

def tensor(masks,scenario,fs=F,ls=L):
    arr=[];fs=np.asarray(fs);ls=np.asarray(ls)
    for T,c in masks:
        h=power(T,np.array([c]),fs)[0]*(T/6)**2
        dc=power(T,np.array([c]),[0])[0,0]
        coh=np.exp(-2*T/scenario["t2"]-2*T*T*dc/scenario["tstar"]**2)*(1-scenario["loss"])**(2*len(c))
        a=h[None,:]*np.cos(2*np.pi*(T+ls[:,None]+.088)*fs/1000)*coh
        a*=np.exp(-ls[:,None]/scenario["t1"])
        a*=np.exp(-ls[:,None]/scenario["tau"]*(fs[None,:]!=0))
        arr.append(np.c_[np.ones(len(ls)),a])
    return np.array(arr)

def rows(masks,pairs,sc):
    a=tensor(masks,sc)
    return a[pairs[:,0],pairs[:,1]]

def metrics(a):
    x=a[:,1:]-a[:,1:].mean(0)
    _,s,vh=np.linalg.svd(x,full_matrices=False)
    if np.linalg.matrix_rank(x)<x.shape[1]:raise ValueError("Rank deficient design")
    sig=np.sqrt(np.sum((vh.T/s)**2,axis=1))
    return dict(cond=float(s[0]/s[-1]),rms=float(np.sqrt(np.mean(sig**2))),worst=float(sig.max()),sigma=sig.tolist())

def evaluate(d):return {sc["name"]:metrics(rows(*d,sc)) for sc in SC+[HOLD]}

def shortlist(old):
    selected=list(old);seen=set(selected);masks=[];hs=[];ns=[]
    T=6.
    for n in range(7):
        c=pool(T,n)
        if len(c)==0:continue
        masks.extend((T,tuple(row)) for row in c)
        hs.append(power(T,c,F));ns.extend([n]*len(c))
    h=np.concatenate(hs);ns=np.array(ns)
    for sc in SC:
        q=h*np.exp(-2*T/sc["t2"]-72*h[:,0,None]/sc["tstar"]**2)*(1-sc["loss"])**(2*ns[:,None])
        for j in range(len(F)):
            order=np.argsort(q[:,j])[-80:][::-1];keep=[]
            for k in order:
                if any(np.linalg.norm(q[k]-q[x])<.07*max(np.linalg.norm(q[k]),np.linalg.norm(q[x]),1e-12) for x in keep):continue
                keep.append(k)
                if len(keep)==2:break
            for k in keep:
                if masks[k] not in seen:seen.add(masks[k]);selected.append(masks[k])
    print("Candidate count",len(h),"shortlisted",len(selected),flush=True)
    return selected

def optimize(masks,cap,scale,seed=91):
    X=np.array([tensor(masks,s) for s in SC]);S,K,J,_=X.shape
    B=np.einsum("skli,sklj->skij",X,X)/J
    P=np.diag(np.r_[0.,np.ones(D-1)])
    weights=1/np.array(scale)**2;weights/=weights.sum()
    ridge=.003*np.eye(D);info=np.tile(ridge,(S,1,1));chosen=[]
    for k in range(cap):
        inv=np.linalg.inv(info);W=inv@P@inv
        score=np.einsum("s,skij,sji->k",weights,B,W);score[chosen]=-np.inf
        if chosen:
            q=X[0,:,:,1:].reshape(K,-1);norm=np.linalg.norm(q,axis=1)
            for i in chosen:
                diff=np.linalg.norm(q-q[i],axis=1)/np.maximum(norm,norm[i]);score[diff<.035]=-np.inf
        top=np.argsort(score)[-min(48,K):];top=top[np.isfinite(score[top])]
        if not len(top):break
        c=np.linalg.inv(info[:,None]+B[:,top])
        obj=np.einsum("s,sk->k",weights,np.trace(c[:,:,1:,1:],axis1=-2,axis2=-1))
        ix=top[obj.argmin()];chosen.append(int(ix));info+=B[:,ix]
    bank=[masks[i] for i in chosen];Z=X[:,chosen].reshape(S,-1,D);R=Z.shape[1]
    rng=np.random.default_rng(seed);info=np.tile(ridge,(S,1,1));used=np.zeros(R,bool);picks=[]
    def gain(info):
        inv=np.linalg.inv(info);u=np.einsum("sri,sij->srj",Z,inv)
        g=np.sum(u[:,:,1:]**2,axis=-1)/(1+np.sum(u*Z,axis=-1))
        return weights@g
    for step in range(128):
        g=gain(info);g[used]=-np.inf;i=int(np.argmax(g));picks.append(i);used[i]=True
        info+=np.einsum("si,sj->sij",Z[:,i],Z[:,i])
    for _ in range(6):
        changes=0
        for k in rng.permutation(128):
            old=picks[k];info-=np.einsum("si,sj->sij",Z[:,old],Z[:,old]);used[old]=False
            g=gain(info);g[used]=-np.inf;i=int(np.argmax(g));picks[k]=i;used[i]=True
            info+=np.einsum("si,sj->sij",Z[:,i],Z[:,i]);changes+=i!=old
        if changes==0:break
    p=np.array([(i//J,i%J) for i in picks]);active=np.unique(p[:,0]);remap={v:i for i,v in enumerate(active)}
    p[:,0]=[remap[i] for i in p[:,0]];p=p[np.lexsort((p[:,1],p[:,0]))]
    return [bank[i] for i in active],p

def main():
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--caps",nargs="+",type=int,default=[4,8,12,16,24])
    args=ap.parse_args()
    v1=load_v1();base=evaluate(v1);scale=[base[s["name"]]["rms"] for s in SC]
    masks=shortlist(v1[0]);sweep={}
    for cap in args.caps:
        d=optimize(masks,cap,scale);ev=evaluate(d);sweep[cap]=(d,ev)
        print(cap,"active",len(d[0]),"eta",[round(v["rms"],4) for v in ev.values()],flush=True)
    def score(ev):return np.mean([ev[s["name"]]["rms"]**2/v**2 for s,v in zip(SC,scale)])
    eligible=sorted(n for n in sweep if n<=16)
    best=min(score(sweep[n][1]) for n in eligible)
    n=next(n for n in eligible if score(sweep[n][1])<=1.05*best)
    b0,p0=sweep[n][0];compact=[m for i,m in enumerate(b0) if np.sum(p0[:,0]==i)>1]
    d=sweep[n][0]
    if len(compact)<len(b0):
        dc=optimize(compact,len(compact),scale);ec=evaluate(dc)
        if score(ec)<=1.05*score(evaluate(d)):d=dc
    result=dict(selected_cap=n,final_masks=len(d[0]),V1=base,V2=evaluate(d),
                sweep={str(n):dict(active=len(v[0][0]),metrics=v[1]) for n,v in sweep.items()},
                nominal_centers_ns=[[round(x*1000) for x in c] for T,c in d[0]],
                pairs=d[1].tolist())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2))
    print("Saved",args.output,flush=True)
if __name__=="__main__":main()

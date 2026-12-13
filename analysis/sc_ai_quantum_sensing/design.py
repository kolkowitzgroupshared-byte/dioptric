"""Candidate generation and robust design (simulation only, no executable QUA)."""
import numpy as np
from physics import Mask,Control,kernels

def bank(original,seed=20261207):
    rng=np.random.default_rng(seed);masks=list(dict.fromkeys(c.first for c in original))
    # Balanced sample of hypothetical varied durations and pulse positions, 4 ns clock.
    extra=[]
    for T in (3000,6000,12000):
        for n in (0,1,2,4):
            for _ in range(3):
                if n==0:extra.append(Mask(T,()));continue
                for attempt in range(200):
                    x=np.sort(rng.choice(np.arange(402,T-400,4),n,replace=False))
                    if np.all(np.diff(x)>=400):
                        extra.append(Mask(T,tuple(map(float,x)),(0,)*n));break
    masks2=list(dict.fromkeys(masks+extra))
    controls=list(original)
    families=['original']*len(controls)
    def add(cs,tag):
        controls.extend(cs);families.extend([tag]*len(cs))
    add([Control(m,m,float(t)) for m in masks for t in np.arange(200,120201,4000)],'long_self')
    # Explicit forward and reverse control pairs.
    cross=[]
    for _ in range(96):
        i,j=rng.choice(len(masks),2,replace=False);t=float(rng.choice(np.arange(200,60201,2000)))
        cross += [Control(masks[i],masks[j],t),Control(masks[j],masks[i],t)]
    add(cross,'cross')
    add([Control(m,m,float(t)) for m in masks2 if m not in masks for t in np.arange(200,120201,8000)],'variable')
    # Physically acquire both members of bath-rejection pair; use raw rows for inference.
    # Difference is a diagnostic only; never count it as independent of its components.
    pair=[]
    for m in masks:
        for t in (2200.,12200.,24200.,36200.,48200.,60200.):
            pair += [Control(m,m,t),Control(m,m,t+29940.)]
    add(pair,'bath_pair')
    unique={};u=[];tags=[]
    for c,tag in zip(controls,families):
        if c not in unique:unique[c]=len(u);u.append(c);tags.append(tag)
    # Keep original row order and identity; no collisions in saved design.
    assert u[:len(original)]==original
    return u,np.asarray(tags)
def doptimal(A,B,allowed,count,initial=(),ridge=1e-3,cost=None):
    """Greedy D-optimal design on physical rows with nuisance columns included."""
    X=np.column_stack([B,A]);norm=np.linalg.norm(X,axis=0);X/=np.maximum(norm,1e-10)
    C=np.eye(X.shape[1])/ridge;ok=np.asarray(allowed,bool).copy();ix=[]
    cost=np.ones(len(X)) if cost is None else np.asarray(cost)
    def add(j):
        u=C@X[j];C[:]-=np.outer(u,u)/(1+X[j]@u);ok[j]=False;ix.append(j)
    for j in initial:add(int(j))
    for _ in range(count):
        score=np.log1p(np.maximum(np.einsum('ij,jk,ik->i',X,C,X,optimize=True),0))/cost
        score[~ok]=-np.inf;j=int(score.argmax())
        if not ok[j]:raise ValueError("insufficient candidate rows")
        add(j)
    return np.array(ix)
def nuisance_orthogonal_design(A,B,allowed,count,cost=None,initial=()):
    # Schur complement Fisher proxy with regularized Gaussian nuisance block.
    # The determinant ratio equals conditional target-information determinant.
    X=np.column_stack([B,A]);nb=B.shape[1]
    C=np.eye(X.shape[1])/1e-3;Cb=np.eye(nb)/1e-3
    ok=np.asarray(allowed,bool).copy();ix=[]
    cost=np.ones(len(X)) if cost is None else np.asarray(cost)
    def add(j):
        v=C@X[j];C[:]-=np.outer(v,v)/(1+X[j]@v)
        w=Cb@B[j];Cb[:]-=np.outer(w,w)/(1+B[j]@w);ok[j]=False;ix.append(j)
    for j in initial:add(int(j))
    for _ in range(count):
        q=np.log1p(np.maximum(np.einsum('ij,jk,ik->i',X,C,X,optimize=True),0))
        b=np.log1p(np.maximum(np.einsum('ij,jk,ik->i',B,Cb,B,optimize=True),0))
        score=(q-b)/cost;score[~ok]=-np.inf;j=int(score.argmax())
        if not ok[j]:raise ValueError("insufficient candidates")
        add(j)
    return np.array(ix)
def maximin_pair(A,B,allowed,count,initial=()):
    # Superresolution proxy: prioritize derivative-like signatures for 4.1 kHz adjacent lines.
    # nuisance joint information evaluated in the chosen rows, not a post-hoc null filter.
    diff=np.diff(A,axis=1)
    return nuisance_orthogonal_design(diff,B,allowed,count,initial=initial)

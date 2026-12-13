"""Robust nonlinear pulse selection and local, quantized timing optimization.
Information proxy estimates variance in the predictive signal explained by
continuous line features, with nuisance variation in the denominator.
All proposals are simulation-only. No executable pulse compiler.
"""
import numpy as np
from scipy.optimize import minimize
from continuous import KernelTable,decode,posterior_draws
from physics import Mask,Control,kernels
SCENARIOS=((1.,1.,1.),(1.8,1.5,.85),(.55,.6,1.05))
class TargetFeatures:
    def __init__(self,result,sd,rng,n=112):
        self.draws=posterior_draws(result,rng,n);self.sd=sd
        # Continuous smooth frequency features, no discrete spectral hypothesis assumption.
        # Separate multiplicity and power features; smooth histogram describes uncertain location.
        self.features=[]
        nodes=np.linspace(12.3e3,450e3,20)
        for k,x,b in self.draws:
            f,p,v=decode(x,k)
            z=np.exp(-.5*((f[:,:,None]-nodes)/18000.)**2).sum(1)
            self.features.append(np.column_stack([np.ones(len(x))*(k>0),np.ones(len(x))*(k==2),z,np.sum(p,axis=1)]))
        F=np.concatenate(self.features,axis=0);F-=F.mean(0)
        C=F.T@F/max(n-1,1)
        # Ridge whitening reduces optimistic finite-particle regression, retains uncertainty.
        e,v=np.linalg.eigh(C);self.Q=F@(v/np.sqrt(np.maximum(e,0)+.05))
        self.n=n
    def score(self,tab,scenario):
        y=np.concatenate([tab.predict(x,k,scenario) for k,x,b in self.draws],axis=1)
        y-=y.mean(1,keepdims=True)
        total=np.mean(y*y,axis=1)
        cross=y@self.Q/self.n
        explained=np.minimum(np.sum(cross**2,axis=1),total)
        return .5*np.log1p(explained/(self.sd**2+np.maximum(total-explained,0)))
class RobustUtility:
    def __init__(self,results,sd,larmor,seed=814):
        rng=np.random.default_rng(seed);self.larmor=larmor
        self.features=[TargetFeatures(p,s,rng) for p,s in zip(results,sd)]
    def evaluate(self,controls,tab=None):
        if tab is None:tab=KernelTable(controls,self.larmor)
        # 3 stress scenarios, use worst population utility; equal weight and tail bonus.
        a=np.array([[f.score(tab,s) for f in self.features] for s in SCENARIOS])
        pop=.75*a.mean(1)+.25*np.quantile(a,.9,axis=1)
        cost=1+np.array([c.active_ns for c in controls])*1e-9/.45
        return (.7*pop.min(0)+.3*pop.mean(0))/cost,pop
def select(utility,controls,A,allowed,count):
    # Greedy diversity on normalized kernel rows, combined with robust information score.
    X=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
    C=np.eye(X.shape[1]);ok=np.asarray(allowed,bool).copy();ix=[]
    for j in range(count):
        d=np.maximum(np.einsum('ij,jk,ik->i',X,C,X,optimize=True),0)
        score=utility*np.sqrt(d)+.10*np.max(utility)*d
        score[~ok]=-np.inf;k=int(score.argmax())
        if not ok[k]:raise ValueError('insufficient candidates')
        ix.append(k);ok[k]=False;v=C@X[k];C-=np.outer(v,v)/(1+X[k]@v)
    return np.array(ix)
def refine(c,objective,max_evals=32):
    """Optimize pulse centers + lag continuously within local feasible windows.
    Fixed duration, fixed pulse count; reject collisions and quantize to OPX-like 4ns grid.
    Existing timing corrections are NOT applicable to new pulses.
    """
    n=len(c.first.centers_ns);m=len(c.second.centers_ns)
    # Respect pulse topology. Use bounds around original locations to avoid crossing.
    x=np.array([*c.first.centers_ns,*c.second.centers_ns,c.lag_ns],float)
    bounds=[]
    for mask in (c.first,c.second):
        a=np.array(mask.centers_ns);T=mask.duration_ns
        for i,t in enumerate(a):
            lo=max(202.,t-400.,(a[i-1]+t)/2+200 if i else 202.)
            hi=min(T-202.,t+400.,(a[i+1]+t)/2-200 if i+1<len(a) else T-202.)
            if lo>t or hi<t:lo=hi=t
            bounds.append((lo,hi))
    bounds.append((max(200.,c.lag_ns-12000),min(120200.,c.lag_ns+12000)))
    def build(v,quantize=False):
        v=np.asarray(v).copy()
        if quantize:
            v[:-1]=4*np.round((v[:-1]-2)/4)+2;v[-1]=4*np.round(v[-1]/4)
        if v[-1]<200 or v[-1]>120200:return None
        a=v[:n];b=v[n:n+m]
        for z,mask in [(a,c.first),(b,c.second)]:
            if len(z) and (z[0]<200 or z[-1]>mask.duration_ns-200 or np.any(np.diff(z)<400)):return None
        return Control(Mask(c.first.duration_ns,tuple(a),c.first.axes_deg),Mask(c.second.duration_ns,tuple(b),c.second.axes_deg),v[-1])
    before=float(objective(c));best=[before,c]
    def fn(v):
        q=build(v)
        if q is None:return 1.
        u=float(objective(q))
        # Keep best feasible quantized point, not just continuous optimum.
        q4=build(v,True)
        if q4 is not None:
            u4=float(objective(q4))
            if u4>best[0]:best[:]=[u4,q4]
        return -u
    # Normalize to unit cube for consistent search scales.
    lo=np.array([a for a,b in bounds]);hi=np.array([b for a,b in bounds]);span=hi-lo
    start=(x-lo)/np.where(span>0,span,1)
    minimize(lambda v:fn(lo+span*v),start,method='Powell',bounds=[(0.,1.)]*len(x),
             options={'maxfev':max_evals,'xtol':.06,'ftol':.01})
    return best[1],before,best[0]

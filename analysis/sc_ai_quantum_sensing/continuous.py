"""Continuous-frequency, variable-order sequential Monte Carlo (offline).
K=0,1,2 separate tempered SMC evidence estimates. Frequencies and powers are
continuous; interpolation of smooth forward kernels is numerical quadrature,
not a discrete frequency hypothesis prior. No lab APIs.
"""
import numpy as np
from scipy.special import logsumexp
from physics import kernels
PRIOR_K=np.array([.45,.4,.15])
FMIN,FMAX=12.3e3,450e3
# u coordinates: f1,p1,f2,p2 (as applicable), then bath power/width/center,
# smooth background power, inverse memory lifetime, inverse block lifetime, contrast.
NUIS=7
def decode(x,k):
    x=np.atleast_2d(x);v=x[:,2*k:]
    f=FMIN+(FMAX-FMIN)*x[:,:2*k:2]
    power=.012*(.65/.012)**x[:,1:2*k:2]
    return f,power,v
def reflect(x):
    x=np.mod(x,2.);return np.where(x>1,2-x,x)
def stable(s,d):
    return .5*(np.exp(np.minimum(s-d,0))-np.exp(np.minimum(-s-d,0)))
class KernelTable:
    """Tabulate only smooth forward functions; interpolate at arbitrary frequencies.
    For each row, covariance and average variance use the same spectral weights.
    """
    def __init__(self,cs,larmor,df=250.):
        self.cs=list(cs);self.f=np.arange(0,460000+df,df);self.df=df
        a,v1,v2=kernels(cs,self.f);self.A=a;self.D=.5*(v1+v2)
        self.width=np.linspace(7000,29000,7);self.center=np.linspace(-2400,2400,7)
        fbg=np.arange(8000.,461000.,1000.);a,v1,v2=kernels(cs,fbg);d=.5*(v1+v2)
        bg=np.array([np.exp(-4*np.log(2)*((fbg-larmor-c)/w)**2) for w in self.width for c in self.center])
        bg/=bg.sum(1,keepdims=True)
        self.ba=(a@bg.T).reshape(len(cs),7,7);self.bd=(d@bg.T).reshape(len(cs),7,7)
        self.bgA=a.mean(1);self.bgD=d.mean(1)
        self.lag=np.array([c.lag_ns/1000 for c in cs]);self.dur=np.array([(c.first.duration_ns+c.second.duration_ns)/1000 for c in cs])
    def subset(self,idx):
        q=object.__new__(KernelTable);q.cs=[self.cs[i] for i in idx]
        q.f=self.f;q.df=self.df;q.width=self.width;q.center=self.center
        for s in ('A','D','ba','bd','bgA','bgD','lag','dur'):setattr(q,s,getattr(self,s)[idx])
        return q
    def predict(self,x,k,scenario=(1.,1.,1.)):
        f,p,v=decode(x,k);n=len(v)
        # bilinear interpolator across continuous bath linewidth and center.
        u=np.clip(v[:,1]*6,0,6-1e-10);w=np.clip(v[:,2]*6,0,6-1e-10)
        i=u.astype(int);j=w.astype(int);du=u-i;dw=w-j
        def bath(tab):
            return ((1-du)*(1-dw)*tab[:,i,j]+du*(1-dw)*tab[:,i+1,j]+(1-du)*dw*tab[:,i,j+1]+du*dw*tab[:,i+1,j+1])
        p_b=.05+.70*v[:,0];p_bg=.16*v[:,3]
        s=bath(self.ba)*p_b+self.bgA[:,None]*p_bg
        d=bath(self.bd)*p_b+self.bgD[:,None]*p_bg
        for j in range(k):
            t=f[:,j]/self.df;i=t.astype(int);r=t-i
            s+=(self.A[:,i]*(1-r)+self.A[:,i+1]*r)*p[:,j]
            d+=(self.D[:,i]*(1-r)+self.D[:,i+1]*r)*p[:,j]
        # Explicit uncertainty in storage decay, block decay and contrast;
        # illustrative priors, not calibrated memory or pulse errors.
        a,b,c=scenario
        attenuation=np.exp(-a*self.lag[:,None]*v[:,4]/60-b*self.dur[:,None]*v[:,5]/45)
        return (0.8+.4*v[:,6])*c*attenuation*stable(s,d)
class Likelihood:
    """Independent Gaussian noise; analytic marginalization over common offset N(0,.3^2)."""
    def __init__(self,tab,y,sd):
        self.tab=tab;self.y=np.asarray(y);self.sd=np.broadcast_to(sd,self.y.shape).copy()
        self.w=1/self.sd**2;self.var=1/(self.w.sum()+1/.3**2)
    def evaluate(self,x,k):
        r=self.y[:,None]-self.tab.predict(x,k);b=self.var*(self.w@r)
        q=np.sum(self.w[:,None]*r*r,axis=0)-b*b/self.var
        return -.5*q,b
def smc(like,k,rng,n=192,move=2,ess_fraction=.78):
    """Adaptive tempering, systematic resampling, symmetric reflected RW and prior-refresh MH.
    Evidence is relative to model-independent Gaussian normalization constants.
    Final equally weighted particles. No importance weights silently discarded.
    """
    d=2*k+NUIS;x=rng.random((n,d));ll,_=like.evaluate(x,k)
    beta=0.;logz=0.;steps=0;accept=[];esslog=[]
    while beta<1-1e-10:
        def ess(b):
            lw=(b-beta)*ll;lw-=logsumexp(lw);return float(np.exp(-logsumexp(2*lw)))
        if ess(1.)>=ess_fraction*n:b=1.
        else:
            lo,hi=beta,1.
            for _ in range(26):
                mid=(lo+hi)/2
                if ess(mid)>=ess_fraction*n:lo=mid
                else:hi=mid
            b=lo
        lw=(b-beta)*ll;norm=logsumexp(lw);logz+=norm-np.log(n)
        w=np.exp(lw-norm);esslog.append(float(1/(w@w)))
        ix=np.searchsorted(np.cumsum(w),(rng.random()+np.arange(n))/n).clip(0,n-1)
        x=x[ix].copy();ll=ll[ix].copy();beta=b;steps+=1
        for j in range(move):
            # Every coordinate is uniform in the prior cube. Reflected random walk is symmetric.
            # Mix local and global proposals, and update line or nuisance coordinates separately.
            z=x.copy();coords=rng.integers(d,size=n);rr=np.arange(n)
            scale=np.where(coords<2*k,.035,.13)/max(np.sqrt(beta),.5)
            z[rr,coords]=reflect(z[rr,coords]+rng.normal(size=n)*scale)
            fresh=rng.random(n)<.16;z[fresh,coords[fresh]]=rng.random(fresh.sum())
            # Occasional full-line redraw helps move between separated frequency modes.
            if k and j==move-1:
                jump=rng.random(n)<.08;which=rng.integers(k,size=n);rows=np.flatnonzero(jump)
                z[rows,2*which[rows]]=rng.random(len(rows));z[rows,2*which[rows]+1]=rng.random(len(rows))
            ll2,_=like.evaluate(z,k);ok=np.log(rng.random(n))<beta*(ll2-ll)
            x[ok]=z[ok];ll[ok]=ll2[ok];accept.append(float(ok.mean()))
        if steps>100:raise RuntimeError('Tempering did not finish')
    ll,b=like.evaluate(x,k)
    return dict(k=k,x=x,logz=float(logz),offset=b,offset_var=like.var,steps=steps,accept=float(np.mean(accept)),min_ess=float(min(esslog)))
def infer(tab,y,sd,seed,n=192,move=3):
    rng=np.random.default_rng(seed);like=Likelihood(tab,y,sd)
    models=[smc(like,k,rng,n,move) for k in range(3)]
    logw=np.log(PRIOR_K)+np.array([m['logz'] for m in models]);pk=np.exp(logw-logsumexp(logw))
    return dict(models=models,pk=pk)
def log_predictive(tab,y,sd,result):
    y=np.asarray(y);sd=np.broadcast_to(sd,y.shape);w=1/sd**2;out=[]
    for m in result['models']:
        r=y[:,None]-(tab.predict(m['x'],m['k'])+m['offset'])
        q=np.sum(w[:,None]*r*r,axis=0)-(w@r)**2/(w.sum()+1/m['offset_var'])
        # determinant identical across model orders for same train observations.
        out.append(float(logsumexp(-.5*q)-np.log(len(q))))
    pk=result['pk'];return float(logsumexp(np.log(np.maximum(pk[1:],1e-300))+out[1:])-np.log(max(pk[1:].sum(),1e-300))-out[0])
def report(result):
    pk=result['pk'];k=1+int(np.argmax(pk[1:]))
    m=result['models'][k];f,p,_=decode(m['x'],k);ix=np.argsort(f,axis=1);f=np.take_along_axis(f,ix,axis=1)
    quant=np.quantile(f,[.05,.5,.95],axis=0)
    return dict(pk=pk.tolist(),signal_prob=float(pk[1:].sum()),conditional_k=k,
                frequencies_hz=quant[1].tolist(),conditional_90_intervals_hz=quant[[0,2]].T.tolist(),
                smc_steps=[m['steps'] for m in result['models']],acceptance=[m['accept'] for m in result['models']],
                min_ess=[m['min_ess'] for m in result['models']])
def posterior_draws(result,rng,n=96):
    ks=rng.choice(3,size=n,p=result['pk']);out=[]
    for k in range(3):
        m=result['models'][k];ix=rng.integers(len(m['x']),size=int((ks==k).sum()))
        out.append((k,m['x'][ix],m['offset'][ix]))
    return out

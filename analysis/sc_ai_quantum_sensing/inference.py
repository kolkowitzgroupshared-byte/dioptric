"""Offline Bayesian spectral model discovery and pulse selection.
Gaussian likelihood; positive line powers, finite hypothesis bank, Gaussian nuisance priors.
No hardware APIs. Adaptive design uses a Gaussian information proxy, not exact EIG.
"""
import numpy as np
from scipy.special import logsumexp
from physics import kernels

class Hypotheses:
    def __init__(self,seed=92):
        rng=np.random.default_rng(seed)
        self.f=np.arange(12.3,451,4.1)*1000
        # 3 powers per single line; randomly sampled two-line hypotheses including close pairs.
        pairs=[(i,-1,a,0.) for i in range(len(self.f)) for a in (.045,.14,.42)]
        for j in range(600):
            i=int(rng.integers(len(self.f)))
            k=int(np.clip(i+rng.choice([-3,-2,-1,1,2,3]),0,len(self.f)-1)) if j%2==0 else int(rng.integers(len(self.f)))
            if i==k:k=(i+1)%len(self.f)
            i,k=sorted((i,k))
            a,b=rng.choice([.045,.14,.42],2)
            pairs.append((i,k,float(a),float(b)))
        self.lines=np.array([[-1,-1,0.,0.]]+pairs,float);self.k=(self.lines[:,:2]>=0).sum(1)
        # Prior probability on K=0,1,2; independent of bank size.
        self.logprior=np.log(np.array([.45,.4,.15])[self.k]/np.bincount(self.k)[self.k])
        self.pow=np.zeros((len(self.f),len(self.k)))
        self.incidence=np.zeros_like(self.pow)
        for j,(i,k,a,b) in enumerate(self.lines):
            for ix,v in ((i,a),(k,b)):
                if ix>=0:self.pow[int(ix),j]+=v;self.incidence[int(ix),j]=1
    def predict(self,controls):return kernels(controls,self.f)[0]@self.pow
    def marginal_frequencies(self,weights):
        return weights@self.incidence.T
    def summary(self,weights):
        weights=np.atleast_2d(weights);pk=np.stack([weights[:,self.k==k].sum(1) for k in range(3)],axis=1)
        index=weights.argmax(1);return pk,self.lines[index],self.marginal_frequencies(weights)

def nuisance(controls,larmor=33399.6):
    # Broad smooth nuisance basis, including bath center/width alternatives. No hyperfine catalog.
    f=np.arange(8.,461.,2.)*1000;A=kernels(controls,f)[0]
    b=[]
    for center,width in [(larmor,10000.),(larmor,25000.)]:
        g=np.exp(-4*np.log(2)*((f-center)/width)**2);b.append(A@(g/g.sum()))
    t=(f-f.min())/np.ptp(f)
    b.extend([A@((1-t)/(1-t).sum()),A@(t/t.sum())])
    return np.column_stack([np.ones(len(controls)),*b])
class Posterior:
    def __init__(self,h,models,B,y,noise,prior_sd=(.3,.5,.3,.25,.25)):
        self.h=h;self.models=np.asarray(models);self.B=np.asarray(B);self.y=np.atleast_2d(y)
        n=len(B);self.noise=np.broadcast_to(noise,(len(self.y),n))
        assert self.models.shape==(n,len(h.k)) and self.y.shape[1]==n
        self.prior_sd=np.array(prior_sd);self.weights=[];self.beta=[];self.cov=[];self.logev=[];self.logpost=[]
        for obs,sig in zip(self.y,self.noise):
            if np.any(sig<=0):raise ValueError("positive noise required")
            w=1/sig**2;C=np.linalg.inv((B.T*w)@B+np.diag(1/self.prior_sd**2))
            R=obs[:,None]-models;beta=C@(B.T*w)@R;res=R-B@beta
            q=np.sum(w[:,None]*res**2,axis=0)+np.sum((beta/self.prior_sd[:,None])**2,axis=0)
            lp=h.logprior-.5*q;ev=logsumexp(lp);self.weights.append(np.exp(lp-ev));self.beta.append(beta);self.cov.append(C);self.logev.append(ev);self.logpost.append(lp-ev)
        self.weights=np.asarray(self.weights);self.beta=np.asarray(self.beta);self.cov=np.asarray(self.cov);self.logpost=np.asarray(self.logpost)
    def target_info(self,models,B,sigma):
        """Moment-based Gaussian MI proxy; marginalize nuisance uncertainty.
        Between-hypothesis prediction variance incorporates nuisance re-fitting.
        """
        sigma=np.broadcast_to(sigma,(len(self.y),len(B)));out=[]
        for w,b,C,s in zip(self.weights,self.beta,self.cov,sigma):
            pred=models+B@b;mu=pred@w
            var=np.maximum((pred**2)@w-mu**2,0)
            nvar=np.einsum('ij,jk,ik->i',B,C,B)
            out.append(.5*np.log1p(var/(s**2+nvar)))
        return np.asarray(out)
    def validation_bf(self,models,B,y,sigma):
        """Held-out joint posterior predictive log BF, K>0 vs K=0.
        Condition on training; nuisance posterior covariance included.
        """
        y=np.atleast_2d(y);sigma=np.broadcast_to(sigma,y.shape);out=[]
        for w,lp,b,C,obs,sig in zip(self.weights,self.logpost,self.beta,self.cov,y,sigma):
            R=obs[:,None]-(models+B@b)
            ww=1/sig**2
            U=(B.T*ww)@R
            K=np.linalg.inv(C)+(B.T*ww)@B
            q=np.maximum(np.sum(ww[:,None]*R**2,axis=0)-np.sum(U*np.linalg.solve(K,U),axis=0),0)
            a=self.h.k>0;logpred1=logsumexp(lp[a]-.5*q[a])-logsumexp(lp[a])
            logpred0=logsumexp(lp[~a]-.5*q[~a])-logsumexp(lp[~a])
            out.append(logpred1-logpred0)
        return np.asarray(out)
def choose(post,models,B,A,noise,allowed,count,relative_cost,rare_weight=.25):
    """Population-aware batch selection. Approximate EIG plus broadband diversity.
    Scores divided by timing cost; select with a D-opt-like diversity downweight.
    """
    mi=post.target_info(models,B,noise)
    # Equal weight per NV with tail bonus; avoid only optimizing high-SNR sensors.
    score=(1-rare_weight)*mi.mean(0)+rare_weight*np.quantile(mi,.9,axis=0)
    # Avoid nuisance-degenerate signatures using broad-band projection onto nuisance basis.
    Q=np.linalg.qr(B)[0];X=A-Q@(Q.T@A)
    X=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12)
    n=len(score);ok=np.asarray(allowed,bool).copy();chosen=[]
    score=score/np.asarray(relative_cost);explore=.15*max(float(score.max()),1e-8)
    cov=np.eye(X.shape[1])
    for _ in range(count):
        div=np.einsum('ij,jk,ik->i',X,cov,X,optimize=True)
        utility=score*np.sqrt(np.maximum(div,0))+explore*div
        utility[~ok]=-np.inf
        j=int(np.argmax(utility))
        if not ok[j]:raise ValueError("not enough candidates")
        ok[j]=False;chosen.append(j);v=cov@X[j];cov-=np.outer(v,v)/(1+X[j]@v)
    return np.array(chosen),mi

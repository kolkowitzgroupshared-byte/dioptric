"""Finite Gaussian-phase inference and grouped nuisance-marginal information.
Models combine unknown line spectra with six bath/background variants.
All predictions remain synthetic; no lab access.
"""
import numpy as np
from physics import kernels
from inference import Hypotheses,Posterior

class NonlinearBank:
    def __init__(self,controls,larmor,seed=92):
        h=Hypotheses(seed);self.base=h
        # bath amplitude, FWHM kHz, center shift kHz, background amplitude.
        variants=[(.12,8,-1,.02),(.18,18,1,.10),(.28,12,0,.06),
                  (.40,22,-1,.02),(.55,10,1,.12),(.70,28,0,.05)]
        self.variants=variants;self.nv=len(variants)
        self.k=np.repeat(h.k,self.nv);self.lines=np.repeat(h.lines,self.nv,axis=0)
        self.logprior=np.repeat(h.logprior-np.log(self.nv),self.nv)
        A,V1,V2=kernels(controls,h.f);S=A@h.pow;D=.5*(V1+V2)@h.pow
        f=np.arange(8.,461.,2.)*1000;P=[]
        for a,w,c,b in variants:
            g=np.exp(-4*np.log(2)*((f-larmor-c*1000)/(w*1000))**2)
            P.append(a*g/g.sum()+b/len(f))
        a,b,c=kernels(controls,f);P=np.array(P).T
        sb=a@P;db=.5*(b+c)@P
        # Stable calculation exp(-D)*sinh(S), physical covariance enforces |S|<=D.
        s=S[:,:,None]+sb[:,None,:];d=D[:,:,None]+db[:,None,:]
        self.models=(.5*(np.exp(np.minimum(s-d,0))-np.exp(np.minimum(-s-d,0)))).reshape(len(controls),-1)
        self.B=np.ones((len(controls),1))
    def aggregate(self,w):
        return np.atleast_2d(w).reshape(-1,len(self.base.k),self.nv).sum(2)

class GroupedPosterior(Posterior):
    def __init__(self,h,models,B,y,noise):
        super().__init__(h,models,B,y,noise,prior_sd=(.3,))
    def target_info(self,models,B,sigma):
        sigma=np.broadcast_to(sigma,(len(self.y),len(B)));out=[]
        nvar=self.h.nv;nh=len(self.h.base.k)
        for w,b,C,s in zip(self.weights,self.beta,self.cov,sigma):
            pred=models+B@b
            # Group by line hypothesis; only between-group variance earns reward.
            # Bath/background variants contribute within-group uncertainty.
            pg=w.reshape(nh,nvar).sum(1)
            group=(pred*w[None,:]).reshape(len(B),nh,nvar).sum(2)
            means=group/np.maximum(pg[None,:],1e-300)
            mu=pred@w;total=np.maximum((pred**2)@w-mu**2,0)
            between=np.maximum((means**2)@pg-mu**2,0)
            between=np.minimum(between,total)
            within=total-between
            nv=np.einsum('ij,jk,ik->i',B,C,B)
            out.append(.5*np.log1p(between/(s**2+nv+within)))
        return np.asarray(out)

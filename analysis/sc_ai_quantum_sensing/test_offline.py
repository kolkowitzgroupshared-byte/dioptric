"""Standalone deterministic verification, CPU-only, no hardware."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
import unittest
import numpy as np
from scipy.special import logsumexp
from physics import *
from inference import Hypotheses,Posterior,choose,nuisance
from design import doptimal,nuisance_orthogonal_design
from nonlinear import NonlinearBank,GroupedPosterior
class Checks(unittest.TestCase):
    def setUp(self):
        self.m=Mask(6000,(1374.,5358.),(0,0));self.n=Mask(6000,(2050.,4042.),(0,0))
        self.cs=[Control(self.m,self.n,t) for t in np.arange(200,60201,2000)]
        self.f=np.arange(16.4,442.81,16.4)*1000
    def test_weak_quantum_all_parities(self):
        masks=[Mask(6000,()),Mask(6000,(1502,)),self.m,Mask(12000,(802,2002,3602,5202))]
        q=CentralSpin(33399.6,[(0,10,0)])
        for m in masks:
            for n in masks:
                cs=[Control(m,n,t) for t in (200,12200,30200)]
                a=q.predict(cs);b=linear(cs,[33399.6],[(np.pi*10*TREF*1e-9)**2])
                np.testing.assert_allclose(a,b,atol=2e-13,rtol=1e-5)
        self.assertLess(np.max(abs(CentralSpin(33399.6,[(0.,0.,0.)]).predict(self.cs))),1e-12)
    def test_gaussian_weak_and_bound(self):
        p=np.ones(len(self.f))*1e-6;np.testing.assert_allclose(gaussian(self.cs,self.f,p),linear(self.cs,self.f,p),atol=1e-9)
        self.assertLessEqual(abs(gaussian(self.cs,self.f,p*1e8)).max(),.5+1e-12)
    def test_cross_and_bath(self):
        c=self.cs[7];rev=Control(c.second,c.first,c.lag_ns)
        a=kernels([c,rev],self.f)[0];d=(c.first.duration_ns+c.lag_ns+2*PI2)*1e-9
        y=response(c.first,self.f).conj()*response(c.second,self.f)
        np.testing.assert_allclose((a[0]+a[1])/2,y.real*np.cos(2*np.pi*self.f*d),atol=1e-14)
        np.testing.assert_allclose((a[1]-a[0])/2,y.imag*np.sin(2*np.pi*self.f*d),atol=1e-14)
        fL=33399.6;a=Control(self.m,self.m,200);b=Control(self.m,self.m,200+1e9/fL)
        self.assertAlmostEqual(kernels([a,b],[fL])[0][0,0],kernels([a,b],[fL])[0][1,0],12)
    def test_marginal_likelihood_and_predictive(self):
        h=Hypotheses();M=h.predict(self.cs);B=nuisance(self.cs);rng=np.random.default_rng(1);y=rng.normal(0,.13,len(self.cs))
        tr=np.arange(20);te=np.arange(20,len(self.cs));p=Posterior(h,M[tr],B[tr],y[tr],.13)
        V=.13**2*np.eye(len(tr))+(B[tr]*p.prior_sd**2)@B[tr].T
        R=y[tr,None]-M[tr];q=np.sum(R*np.linalg.solve(V,R),axis=0);lp=h.logprior-.5*q
        np.testing.assert_allclose(p.logpost[0],lp-logsumexp(lp),atol=1e-10)
        R=y[te,None]-(M[te]+B[te]@p.beta[0]);V=.13**2*np.eye(len(te))+B[te]@p.cov[0]@B[te].T
        q=np.sum(R*np.linalg.solve(V,R),axis=0);a=h.k>0;lp=p.logpost[0]
        bf=logsumexp(lp[a]-.5*q[a])-logsumexp(lp[a])-logsumexp(lp[~a]-.5*q[~a])+logsumexp(lp[~a])
        self.assertAlmostEqual(p.validation_bf(M[te],B[te],y[te],.13)[0],bf,10)
    def test_grouped_posterior_and_selection(self):
        h=NonlinearBank(self.cs,33399.6);tr=np.arange(15);A=kernels(self.cs,self.f)[0]
        p=GroupedPosterior(h,h.models[tr],h.B[tr],np.zeros(15),.13)
        self.assertAlmostEqual(h.aggregate(p.weights).sum(),1.,12)
        self.assertTrue(np.isfinite(p.target_info(h.models,h.B,.13)).all())
        ix,_=choose(p,h.models,h.B,A,.13,np.arange(len(A))>=15,5,np.ones(len(A)))
        self.assertEqual(len(set(ix)),5);self.assertTrue((ix>=15).all())
    def test_design_and_cluster(self):
        A=kernels(self.cs,self.f)[0];B=nuisance(self.cs);allow=np.arange(len(A))>=5
        for func in (doptimal,nuisance_orthogonal_design):
            ix=func(A,B,allow,8,initial=np.arange(5));self.assertEqual(len(set(ix)),13);np.testing.assert_array_equal(ix[:5],np.arange(5))
        spins=[(10000,15000,0),(40000,20000,0)]
        q=CentralSpin(33399.6,spins,[(0,1,2000)]).predict(self.cs[:4])
        self.assertTrue(np.isfinite(q).all());self.assertLessEqual(abs(q).max(),1+1e-12)
if __name__=='__main__':unittest.main(verbosity=2)

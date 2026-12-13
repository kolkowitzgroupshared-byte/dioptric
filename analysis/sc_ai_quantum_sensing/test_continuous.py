"""Small reproducible tests for continuous posterior and robust pulse optimization."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
import unittest
import numpy as np
from scipy.integrate import quad
from physics import Mask,Control,kernels
from continuous import KernelTable,decode,smc,infer,log_predictive,report
from robust_design import RobustUtility,refine
class Checks(unittest.TestCase):
    def setUp(self):
        m=Mask(6000,(1374.,5358.),(0,0))
        self.cs=[Control(m,m,t) for t in np.arange(200,60201,4000)]
    def test_continuous_forward(self):
        rng=np.random.default_rng(1);q=KernelTable(self.cs,33399.6);x=rng.random((128,11))
        f,p,v=decode(x,2)
        for j in range(4):
            # Compare interpolated line contributions to exact response at non-grid frequencies.
            a,b,c=kernels(self.cs,f[j]);i=(f[j]/q.df).astype(int);w=f[j]/q.df-i
            np.testing.assert_allclose(q.A[:,i]*(1-w)+q.A[:,i+1]*w,a,atol=.004)
            np.testing.assert_allclose(q.D[:,i]*(1-w)+q.D[:,i+1]*w,.5*(b+c),atol=.004)
        self.assertTrue(np.isfinite(q.predict(x,2)).all())
        self.assertLessEqual(np.max(abs(q.predict(x,2))),.6+1e-12)
    def test_evidence_quadrature(self):
        class One:
            var=0.
            def evaluate(self,x,k):
                ll=-.5*((x[:,0]-.36)/.085)**2
                return ll,np.zeros(len(ll))
        true=quad(lambda x:np.exp(-.5*((x-.36)/.085)**2),0,1)[0]
        values=[];means=[]
        for seed in (13,57,91):
            a=smc(One(),0,np.random.default_rng(seed),n=1500,move=4)
            values.append(np.exp(a['logz']));means.append(a['x'][:,0].mean())
        self.assertLess(abs(np.mean(values)-true),.025)
        self.assertLess(abs(np.mean(means)-.36),.025)
    def test_posterior_normalization(self):
        tab=KernelTable(self.cs,33399.6);q=infer(tab,np.zeros(len(self.cs)),.13,321,n=128)
        self.assertAlmostEqual(q['pk'].sum(),1,12)
        for m in q['models']:
            self.assertTrue(np.isfinite(m['x']).all());self.assertTrue(((m['x']>=0)&(m['x']<=1)).all())
        self.assertTrue(np.isfinite(log_predictive(tab,np.zeros(len(self.cs)),.13,q)))
        self.assertTrue(np.isfinite(report(q)['signal_prob']))
        obj=RobustUtility([q],[.13],33399.6);u,pop=obj.evaluate(self.cs,tab)
        self.assertTrue(np.isfinite(u).all());self.assertTrue((u>=0).all())
    def test_quantized_refinement(self):
        c=self.cs[0]
        obj=lambda c:1/(1+((c.lag_ns-7200)/10000)**2)
        new,before,after=refine(c,obj,max_evals=60)
        self.assertGreaterEqual(after,before)
        self.assertEqual(new.lag_ns%4,0)
        for m in (new.first,new.second):
            self.assertTrue(np.all(np.diff(m.centers_ns)>=400))
            self.assertTrue(all((x-2)%4==0 for x in m.centers_ns))
if __name__=='__main__':unittest.main(verbosity=2)

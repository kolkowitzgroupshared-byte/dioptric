"""Offline regression tests for fixed-design multi-mask batching."""
import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from majorroutines.widefield import rqs_multimask_correlation as mm
from majorroutines.widefield import rqs_c13_correlation as base
from analysis.sc_rqs_work import sc_rqs_higher_moments as hm
from analysis.sc_rqs_work import sc_rqs_multimask_reconstruction as re

class TestBatching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=mm.build_design(n_masks=64,n_samples=128)
        cls.parts=mm.split_design(cls.p,32)
        cls.rng=np.random.default_rng(123)
        cls.nvs=[dict(name=f"nv{i}",coords=dict(pixel=[i,0])) for i in range(3)]
        n=len(cls.p["steps"])
        cls.c=cls.rng.poisson(25,size=(2,3,4,n,2)).astype(float)
        cls.c[1,:,:,:,1]+=4
        cls.c[0,:,3]=np.nan
        cls.c[1,:,3]=np.nan
    def raw(self,p,c,completed=3):
        n=len(p["steps"])
        return dict(rqs_correlation_protocol=p,nv_list=self.nvs,
            counts=c,step_ind_master_list=[list(range(n)) if i<completed else None for i in range(c.shape[2])])
    def batch(self,i,completed=3):
        q=self.parts[i]
        r=self.raw(q,np.take(self.c,q["global_step_indices"],axis=3),completed)
        r["rqs_multimask_batch"]=dict(group_id="synthetic",batch_index=i,num_batches=4,batch_size=32,parent_protocol=self.p)
        return r
    def test_design(self):
        self.assertEqual(len(self.parts),4)
        self.assertEqual([len(q["steps"]) for q in self.parts],[128]*4)
        self.assertEqual(sum((q["global_step_indices"] for q in self.parts),[]),list(range(512)))
        self.assertEqual(len(set(k for q in self.parts for k in q["masks"])),64)
        self.assertEqual([len(q["steps"])*4 for q in self.parts],[512]*4)
        # Decode flattened QUA timing arrays to verify exact per-step equivalence,
        # independent of the local mask table index.
        def decode(p,order):
            w,ax,off,c,r,s,lag,a,b=base.sequence_args(p,order)
            def m(i):return (w[off[i]:off[i]+c[i]+1],ax[off[i]:off[i]+c[i]],c[i])
            return [(m(i),m(j),l,x,y) for i,j,l,x,y in zip(r,s,lag,a,b)]
        full=decode(self.p,range(512))
        for q in self.parts:
            order=list(reversed(range(len(q["steps"]))))
            self.assertEqual(decode(q,order),[full[q["global_step_indices"][i]] for i in order])
        f=np.arange(16.4,451,16.4)*1000
        self.assertTrue(np.array_equal(re.matrix(self.p,self.p["samples"],f),np.vstack([re.matrix(q,q["samples"],f) for q in self.parts])))
    def test_reassembly(self):
        a=hm.extract(self.raw(self.p,self.c))
        b=hm.extract([self.batch(i) for i in (3,1,0,2)])
        for k in ("G","contrast","selected_mean","weighted_mean","all_mean","shots_by_setting"):
            np.testing.assert_allclose(a[k],b[k],atol=1e-13)
        self.assertEqual(b["completed_runs"],3)
        self.assertEqual(b["shots_per_setting"],6)
        self.assertEqual(len(b["batch_records"]),4)
    def test_missing_duplicate_bad(self):
        with self.assertRaisesRegex(ValueError,"Missing"):hm.extract([self.batch(i) for i in range(3)])
        with self.assertRaisesRegex(ValueError,"Duplicate"):hm.extract([self.batch(0),self.batch(0)])
        x=self.batch(0);x["rqs_correlation_protocol"]=copy.deepcopy(x["rqs_correlation_protocol"])
        x["rqs_correlation_protocol"]["steps"][0]["weight"]*=-1
        x["rqs_correlation_protocol"]["sha256"]=mm.digest(x["rqs_correlation_protocol"])
        with self.assertRaisesRegex(ValueError,"exact saved parent"):hm.extract([x])
    def test_uneven(self):
        r=hm.extract([self.batch(i,2 if i==1 else 3) for i in range(4)])
        self.assertEqual(r["completed_runs"],2)
        self.assertEqual(r["shots_by_setting"].min(),4)
        self.assertEqual(r["shots_by_setting"].max(),6)
    def test_manifest(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp);files=[]
            for i in range(4):
                r=self.batch(i);c=r.pop("counts")
                path=folder/f"b{i}.txt";path.write_text(json.dumps(r),encoding="utf-8")
                np.savez(path.with_suffix(".npz"),counts=c)
                files.append(dict(path=str(path),file_stem=path.stem,batch_index=i,protocol_sha256=self.parts[i]["sha256"]))
            m=dict(schema="rqs_multimask_batch_manifest_v1",group_id="synthetic",parent_sha256=self.p["sha256"],complete=True,files=files)
            path=folder/"manifest.json";path.write_text(json.dumps(m),encoding="utf-8")
            a=hm.extract(path);b=hm.extract(self.raw(self.p,self.c))
            np.testing.assert_allclose(a["G"],b["G"],atol=1e-13)

if __name__=="__main__":unittest.main()

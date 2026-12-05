"""Hardware-free regression tests for optimized saved RQS acquisition."""
import ast,copy,json,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from majorroutines.widefield import rqs_multimask_correlation as mm
from majorroutines.widefield import rqs_c13_correlation as base
from analysis.sc_rqs_work.sc_rqs_multimask_reconstruction import matrix
from analysis.sc_rqs_work.sc_rqs_higher_moments import extract
from servers.timing.sequencelibrary.QM_opx.camera.rqs_c13_correlation import get_seq

PATH=Path(r"\\192.168.0.197\G\nvdata\pc_Purcell\branch_master\sc_rqs_optimized_16_masks\2026_12\2026_12_05_design_v1\protocol.json")
def decode(p,order):
    w,ax,off,c,r,s,lag,a,b=base.sequence_args(p,order)
    def m(i):return (w[off[i]:off[i]+c[i]+1],ax[off[i]:off[i]+c[i]],c[i])
    return [(m(i),m(j),l,x,y) for i,j,l,x,y in zip(r,s,lag,a,b)]
class SavedDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=json.loads(PATH.read_text())
        cls.p=mm.load_saved_design(PATH)
        cls.parts=mm.split_design(cls.p,32)
    def test_saved_identity(self):
        p=self.p
        self.assertEqual(p["saved_design_sha256"],self.source["sha256"])
        self.assertEqual(p["sha256"],mm.digest(p))
        self.assertEqual(len(p["samples"]),128)
        self.assertEqual(p["samples"],self.source["samples"])
        self.assertEqual(p["steps"],self.source["steps"])
        self.assertEqual(decode(p,range(512)),decode(self.source,range(512)))
        for k,m in p["masks"].items():
            self.assertEqual(m["name"],k)
            self.assertEqual(m["pulse_centers_ns"],self.source["masks"][k]["pulse_centers_ns"])
        self.assertEqual(len(self.parts),4)
        for q in self.parts:
            self.assertEqual(len(q["masks"]),16)
            self.assertEqual(len(q["steps"]),128)
            self.assertEqual(set(np.unique([s["r"] for s in q["samples"]],return_counts=True)[1]),{2})
        self.assertEqual(set(np.unique([r["lag_ns"] for r in p["samples"]],return_counts=True)[1]),{2,3})
        f=np.arange(1,28)*16400.
        a=matrix(p,p["samples"],f)
        self.assertTrue(np.allclose(a,matrix(self.source,self.source["samples"],f)))
        self.assertAlmostEqual(np.linalg.cond(a-a.mean(0)),6.245708386769479,places=8)
    def test_qua_construction_and_shuffle(self):
        full=decode(self.p,range(512))
        bargs=[[[107.72,107.70]],[164],[1.0],[[72.44,73.22]],[88],[1.0],[False],[1]]
        rng=np.random.default_rng(93)
        for i,q in enumerate(self.parts):
            order=rng.permutation(128).tolist()
            self.assertEqual(decode(q,order),[full[q["global_step_indices"][j]] for j in order])
            args=base.sequence_args(q,order)
            self.assertGreaterEqual(min(args[0]),4)
            self.assertGreaterEqual(min(args[6]),4)
            self.assertIsNotNone(get_seq(bargs,*args,2)[0])
            self.assertIsNotNone(get_seq(bargs,*args,2,simulation_mw_only=True)[0])
            print("PASS batch",i+1,"full SCC and MW-only QUA construction",flush=True)
    def test_tampering(self):
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/"test.json"
            for edit in [
                lambda p:p["steps"][0].update(weight=0),
                lambda p:p["masks"]["R1"]["corrected_gaps_cc"].__setitem__(0,0),
                lambda p:p["samples"][0].update(lag_ns=123),
            ]:
                p=copy.deepcopy(self.source);edit(p)
                f.write_text(json.dumps(p))
                with self.assertRaisesRegex(ValueError,"hash"):mm.load_saved_design(f)
                p["sha256"]=mm.digest(p);f.write_text(json.dumps(p))
                with self.assertRaises(ValueError):mm.load_saved_design(f)
        with self.assertRaises(RuntimeError):mm.acquire([object()],protocol_path=PATH)
        with self.assertRaises(ValueError):mm.acquire([object()],protocol_path=PATH,n_masks=16,timing_verified=True)
    def test_reassembly(self):
        p=self.p
        rng=np.random.default_rng(19)
        c=rng.poisson(25,size=(2,3,4,512,2)).astype(float)
        c[1,:,:,:,1]+=4
        nv=[dict(name=f"nv{i}",coords=dict(pixel=[i,0])) for i in range(3)]
        def raw(q,x):return dict(rqs_correlation_protocol=q,nv_list=nv,counts=x,step_ind_master_list=[list(range(x.shape[3]))]*4)
        full=extract(raw(p,c))
        bat=[]
        for i,q in enumerate(self.parts):
            r=raw(q,np.take(c,q["global_step_indices"],axis=3))
            r["rqs_multimask_batch"]=dict(group_id="test",batch_index=i,num_batches=4,batch_size=32,parent_protocol=p)
            bat.append(r)
        combined=extract(bat[::-1])
        np.testing.assert_allclose(full["G"],combined["G"],atol=1e-13)
        self.assertEqual(combined["shots_per_setting"],8)
if __name__=="__main__":unittest.main(verbosity=2)

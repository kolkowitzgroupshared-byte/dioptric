"""No hardware. Tests exact optimized protocol, scheduling and reducer."""
import json,tempfile,unittest
from pathlib import Path
import numpy as np
from majorroutines.widefield import rqs_adaptive_two_pulse as ad
from majorroutines.widefield.rqs_c13_correlation import sequence_args
from analysis.sc_rqs_work.sc_rqs_adaptive_reduce import reduce_chunks
class TestAdaptive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q=ad.load_design()
    def test_budget(self):
        q=self.q;p=ad.make_plan(q)
        self.assertEqual(len(q["masks"]),15)
        self.assertEqual(len(q["steps"]),128)
        self.assertEqual(len(p),16)
        self.assertEqual(sum(len(c["phase_indices"])*c["num_runs"]*c["num_reps"] for c in p),102400)
        self.assertEqual(sum(c["num_runs"] for c in p),800)
        for c in p:
            self.assertEqual(len(c["phase_indices"]),4*len(c["sample_ids"]))
    def test_exact_waits(self):
        for m in self.q["masks"].values():
            self.assertEqual(4*(sum(m["gaps_cc"])+46),m["duration_ns"])
            self.assertEqual(m["pulse_centers_ns"],[4*m["gaps_cc"][0]+46,4*(m["gaps_cc"][0]+23+m["gaps_cc"][1])+46])
            self.assertGreaterEqual(min(m["corrected_gaps_cc"]),4)
            self.assertGreaterEqual(min(m["corrected_gaps_s_cc"]),4)
    def test_shuffled_sequence(self):
        for c in ad.make_plan(self.q):
            q=ad.chunk_protocol(self.q,c);order=list(reversed(range(len(q["steps"]))))
            wait,axis,off,cnt,r,s,lag,a,b=sequence_args(q,order)
            for i,j in enumerate(order):
                row=q["steps"][j];m=q["masks"][row["r"]]
                self.assertEqual(wait[off[r[i]]:off[r[i]]+3],m["corrected_gaps_cc"])
                self.assertEqual(wait[off[s[i]]:off[s[i]]+3],m["corrected_gaps_s_cc"])
                self.assertEqual(4*(lag[i]+10),row["lag_ns"])
                self.assertEqual(a[i],0 if row["a"]==1 else 180)
                self.assertEqual(b[i],0 if row["b"]==1 else 180)
    def test_reject_modified_source(self):
        d=json.loads(ad.DEFAULT_PROTOCOL.read_text());d["settings"][0]["lag_ns"]+=4
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"p.json";f.write_text(json.dumps(d))
            with self.assertRaises(ValueError):ad.load_design(f)
    def test_no_live_without_optin(self):
        with self.assertRaises(RuntimeError):ad.acquire([])
    def test_manual_calibration_override(self):
        from unittest.mock import patch
        with patch.object(ad,"require_certificate",side_effect=FileNotFoundError("no certificate")) as check:
            with self.assertRaises(RuntimeError):
                ad.timing_validation(self.q,"missing.json",{},skip_simulator_validation=True)
            check.assert_not_called()
            with self.assertRaises(FileNotFoundError):
                ad.timing_validation(self.q,"missing.json",{},timing_verified=True)
            check.assert_called_once()
            check.reset_mock()
            cert,record=ad.timing_validation(self.q,"missing.json",{},timing_verified=True,skip_simulator_validation=True)
            check.assert_not_called()
            self.assertIsNone(cert)
            self.assertIs(record["simulator_verified"],False)
            self.assertIs(record["operator_asserted_calibration"],True)
            self.assertEqual(record["compiled_sha256"],self.q["sha256"])
    def test_variable_shots_reducer(self):
        q=self.q;plan=ad.make_plan(q);raws=[];files=[]
        for c in plan:
            local=ad.chunk_protocol(q,c);n=len(local["steps"]);r=c["num_runs"]
            x=np.empty((2,2,r,n,2))
            for i,z in enumerate(local["steps"]):
                x[0,:,:,i,:]=20+2*z["weight"]
            x[1,:,:,:,0]=10;x[1,:,:,:,1]=20
            raws.append(dict(rqs_adaptive_group_id="test",rqs_adaptive_chunk=c,rqs_correlation_protocol=local,nv_list=[dict(name="a",coords=dict(pixel=[1,2])),dict(name="b",coords=dict(pixel=[3,4]))],counts=x,step_ind_master_list=[list(range(n)) for _ in range(r)],rqs_valid_run_indices=list(range(r)),rqs_completed_runs=r))
            files.append(dict(chunk_index=c["chunk_index"],completed_runs=r))
        m=dict(compiled_protocol=q,group_id="test",plan=plan,files=files,actual_shots_per_phase=[z["shots_per_phase"] for z in q["samples"]])
        result=reduce_chunks(m,raws)
        np.testing.assert_allclose(result["G"],-.4)
        np.testing.assert_allclose(result["G_even"],-.4)
        np.testing.assert_allclose(result["G_odd"],-.4)
        np.testing.assert_allclose(result["G_local_reference"],-.4)
        np.testing.assert_array_equal(result["shots_by_sample"],m["actual_shots_per_phase"])
        self.assertTrue(result["selected"].all())
if __name__=="__main__":unittest.main()

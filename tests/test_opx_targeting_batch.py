"""Offline tests for targeting scans. No LabRAD connection or hardware access."""
import ast
from pathlib import Path
import unittest
from unittest.mock import Mock
from types import SimpleNamespace
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def get_function(path, name, env):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.decorator_list = []
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), env)
    return env[name]

class TargetingTests(unittest.TestCase):
    def make_scan(self, frames):
        events = []
        camera = SimpleNamespace(
            arm=lambda: events.append("arm"),
            disarm=lambda: events.append("disarm"),
            read=Mock(side_effect=frames),
        )
        pulse = SimpleNamespace(
            stream_load=Mock(side_effect=lambda *a: events.append("load")),
            stream_start=Mock(side_effect=lambda: events.append("start")),
            resume_checked=Mock(side_effect=lambda: events.append("resume")),
            halt=Mock(side_effect=lambda: events.append("halt")),
        )
        tb = SimpleNamespace(encode_seq_args=lambda x:x, safe_stop=lambda:False)
        widefield = SimpleNamespace(
            img_str_to_array=lambda x:(x,None),
            integrate_counts_from_adus=lambda frame,coords:frame[0,0],
        )
        f = get_function("majorroutines/targeting.py","_read_counts_camera_batched",
                         dict(np=np,time=time,tb=tb,widefield=widefield))
        return f,camera,pulse,tb,events

    def test_frames_and_repetitions(self):
        f,c,p,tb,events=self.make_scan([np.full((2,2),x) for x in [1,3,4,6,7,9]])
        counts,img=f(c,p,"seq.py",[],2,[0,0],[10,11,12])
        np.testing.assert_array_equal(counts,[2,5,8])
        np.testing.assert_array_equal(img,np.full((2,2),8))
        self.assertEqual(events,["load","arm","start","resume","resume","resume","halt","disarm"])
        self.assertEqual(c.read.call_count,6)

    def test_z_position_precedes_resume(self):
        f,c,p,tb,events=self.make_scan([np.ones((2,2))]*2)
        f(c,p,"seq.py",[],1,[0,0],[-.2,.3],lambda z:events.append(z))
        self.assertEqual(events,["load","arm","start",-.2,"resume",.3,"resume","halt","disarm"])

    def test_no_retry_after_bad_frame(self):
        f,c,p,tb,events=self.make_scan([RuntimeError("camera error")])
        with self.assertRaisesRegex(RuntimeError,"camera error"):
            f(c,p,"seq.py",[],1,[0,0],[1,2])
        self.assertEqual(events,["load","arm","start","resume","halt","disarm"])
        self.assertEqual(p.stream_start.call_count,1)

    def test_safe_stop_cleanup(self):
        f,c,p,tb,events=self.make_scan([])
        tb.safe_stop=lambda:True
        with self.assertRaisesRegex(RuntimeError,"stopped"):
            f(c,p,"seq.py",[],1,[0,0],[1,2])
        self.assertEqual(events,["load","arm","start","halt","disarm"])
        self.assertEqual(c.read.call_count,0)

    def test_disarm_even_if_halt_fails(self):
        f,c,p,tb,events=self.make_scan([np.ones((2,2))])
        p.halt.side_effect=RuntimeError("halt uncertain")
        with self.assertRaisesRegex(RuntimeError,"halt uncertain"):
            f(c,p,"seq.py",[],1,[0,0],[1])
        self.assertEqual(events[-1],"disarm")

class DispatchTests(unittest.TestCase):
    def test_all_scan_axes(self):
        L=SimpleNamespace(IMAGING="imaging",ION="ion",CHARGE_POL="pol")
        C=SimpleNamespace(PIXEL="pixel")
        pulse=SimpleNamespace(resume_checked=Mock())
        pos=SimpleNamespace(
            get_nv_coords=lambda nv,k:{"pixel":[30,40],"imaging":[110,105],"pol":[111,106],"ion":[75,77]}[k],
            get_laser_positioner=lambda k:k,
            get_positioner_write_fn=lambda p,a:lambda v:None,
        )
        tb=SimpleNamespace(get_server_camera=lambda:object(),get_server_pulse_gen=lambda:pulse,
            get_virtual_laser_dict=lambda k:{"duration":2000},get_physical_laser_name=lambda k:k)
        cfg={"opx_targeting_batch_axes":["green","red","z"],
            "Positioning":{"Positioners":{"z":{"delay":1e6}}}}
        cb=Mock(return_value="batched")
        env=dict(NVSig=object,VirtualLaserKey=L,CoordsKey=C,np=np,time=time,tb=tb,pos=pos,
            common=SimpleNamespace(get_config_dict=lambda:cfg),
            _get_opti_virtual_laser_key=lambda p:"ion" if p=="red" else "imaging",
            _read_counts_camera_batched=cb)
        f=get_function("majorroutines/targeting.py","_read_counts_camera_sequence",env)
        for position,axis,values,expected in [
            ("green",0,[109,110,111],[2000,"imaging",[109,110,111],[105]*3]),
            ("green",1,[104,105,106],[2000,"imaging",[110]*3,[104,105,106]]),
            ("red",0,[74,75,76],[[111,106],[74,75,76],[77]*3]),
            ("red",1,[76,77,78],[[111,106],[75]*3,[76,77,78]]),
            ("z",2,[-.2,0,.2],[2000,"imaging",[110]*3,[105]*3]),
        ]:
            with self.subTest(position=position,axis=axis):
                self.assertEqual(f(object(),position,axis,values),"batched")
                args=cb.call_args.args
                self.assertEqual(args[3],expected)
                self.assertEqual(args[4],50 if position=="red" else 1)
                if axis==2:
                    self.assertTrue(callable(args[7]))
                    self.assertAlmostEqual(args[8],.001)
                else:self.assertIsNone(args[7])

class ServerTests(unittest.TestCase):
    def test_cache_lru_and_default(self):
        path="servers/mixed/QM_opx.py"
        env=dict(time=time,CompilerOptionArguments=lambda **kw:kw)
        get_function(path,"get_compiled_program_key",env)
        f=get_function(path,"_stream_load",env)
        for capacity in (1,2):
            s=SimpleNamespace(compiled_programs={},compiled_cache_size=capacity,
                _halt=Mock(),_timing_logger=Mock(),
                get_seq=Mock(return_value=("sequence",[])),
                opx=SimpleNamespace(compile=Mock(side_effect=["p1","p2","p3","p4"])))
            for arg in ("a","b","a"):
                f(s,"test.py",arg,1)
            self.assertEqual(s.opx.compile.call_count,3 if capacity==1 else 2)
            self.assertLessEqual(len(s.compiled_programs),capacity)
            self.assertEqual(s._timing_logger.info.call_count,3)

    def test_compile_failure_clears_previous_program(self):
        path="servers/mixed/QM_opx.py"
        env=dict(time=time,CompilerOptionArguments=lambda **kw:kw)
        get_function(path,"get_compiled_program_key",env)
        f=get_function(path,"_stream_load",env)
        s=SimpleNamespace(compiled_programs={},compiled_cache_size=1,
            _halt=Mock(),_timing_logger=Mock(),program_id="old",_loaded_sequence="old.py",
            get_seq=Mock(return_value=("sequence",[])),
            opx=SimpleNamespace(compile=Mock(side_effect=RuntimeError("compile failed"))))
        with self.assertRaisesRegex(RuntimeError,"compile failed"):f(s,"test.py","new",1)
        self.assertIsNone(s.program_id)

    def test_checked_resume_success_and_timeout(self):
        # Separate synthetic clocks keep deadline testing instant and deterministic.
        t=SimpleNamespace(monotonic=lambda:0.,perf_counter=lambda:0.,sleep=Mock())
        env=dict(time=t)
        f=get_function("servers/mixed/QM_opx.py","resume_checked",env)
        job=SimpleNamespace(is_paused=Mock(return_value=True),resume=Mock())
        s=SimpleNamespace(running_job=job,_timing_logger=Mock(),_loaded_sequence="test")
        f(s,None);job.resume.assert_called_once()
        t.monotonic=Mock(side_effect=[0,11]);job.resume.reset_mock()
        with self.assertRaises(TimeoutError):f(s,None)
        job.resume.assert_not_called()

if __name__ == "__main__":
    unittest.main()

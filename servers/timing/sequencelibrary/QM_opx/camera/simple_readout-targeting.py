"""One frame per coordinate; pause before each point for host synchronization.
Uses the same optical pulses as simple_readout-scanning.py with one coordinate.
"""
from qm import qua
from servers.timing.sequencelibrary.QM_opx import seq_utils

def get_seq(readout_duration_ns, readout_laser, coords_1, coords_2, num_reps):
    if num_reps not in (None, 1) or len(coords_1) != len(coords_2) or not coords_1:
        raise ValueError("Expected one frame per nonempty coordinate pair")
    laser = f"do_{readout_laser}_dm"
    camera = "do_camera_trigger"
    x_el, y_el = f"ao_{readout_laser}_x", f"ao_{readout_laser}_y"
    access = seq_utils.get_aod_access_time()
    duration = seq_utils.convert_ns_to_cc(readout_duration_ns)
    xs = [round(x*1e6) for x in coords_1]
    ys = [round(y*1e6) for y in coords_2]
    with qua.program() as seq:
        seq_utils.init()
        x, y = qua.declare(int), qua.declare(int)
        seq_utils.macro_run_aods([readout_laser], aod_suffices=["opti"])
        with qua.for_each_((x, y), (xs, ys)):
            qua.align()
            qua.pause()
            qua.play("on", camera)
            qua.update_frequency(x_el, x)
            qua.update_frequency(y_el, y)
            qua.play("continue", x_el)
            qua.play("continue", y_el)
            qua.align()
            qua.wait(2*access)
            qua.align()
            qua.play("on", laser, duration=duration)
            qua.align()
            qua.ramp_to_zero(camera)
            qua.align()
    return seq, []

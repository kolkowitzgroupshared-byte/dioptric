"""Host-synchronized ionization coordinate sweep; original charge preparation/readout."""
from qm import qua
from servers.timing.sequencelibrary.QM_opx import seq_utils
from utils import tool_belt as tb
from utils.constants import VirtualLaserKey

def get_seq(pol_coords, ion_x, ion_y, num_reps):
    if not ion_x or len(ion_x) != len(ion_y) or num_reps is None or num_reps < 1:
        raise ValueError("Invalid ionization targeting sweep")
    green = tb.get_physical_laser_name(VirtualLaserKey.CHARGE_POL)
    red = tb.get_physical_laser_name(VirtualLaserKey.ION)
    xs = [int(x*1e6) for x in ion_x]
    ys = [int(y*1e6) for y in ion_y]
    with qua.program() as seq:
        seq_utils.init()
        x, y = qua.declare(int), qua.declare(int)
        seq_utils.macro_run_aods([green, red], aod_suffices=["charge_pol", "opti"])
        with qua.for_each_((x, y), (xs, ys)):
            qua.align()
            qua.pause()
            def one_rep(rep_ind=None):
                seq_utils.macro_polarize([pol_coords], spin_pol=False)
                # Same operations as macro_ionize for a single always-targeted NV,
                # with the coordinates supplied by the outer QUA loop in Hz.
                seq_utils.macro_run_aods([red], aod_suffices=["ion"])
                seq_utils.macro_single_pulse(red, (x, y), "ion", convert_to_Hz=False)
                seq_utils.macro_charge_state_readout()
                seq_utils.macro_wait_for_trigger()
            seq_utils.handle_reps(one_rep, num_reps, wait_for_trigger=False)
            qua.align()
    return seq, []

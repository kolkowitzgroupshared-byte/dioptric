"""Single-final-SCC phase-cycled contacts. No live runs on import.
Between contacts: Rx(+/-pi/2), longitudinal gap, Ry(+/-pi/2).
All branches measured independently; offline weight is product of signs.
Ideal classical result: product of sin(Phi_j), for even two-X-pulse masks.
"""
from qm import qua
from servers.timing.sequencelibrary.QM_opx import seq_utils
from servers.timing.sequencelibrary.QM_opx.camera import base_scc_sequence

def get_seq(base_scc_seq_args, order, waits_cc, lag_arrays, sign_arrays,
            num_reps=1, simulation_mw_only=False):
    if order not in (2,3,4) or len(waits_cc)!=order or any(len(w)!=3 or min(w)<4 for w in waits_cc):
        raise ValueError("Invalid contact waits")
    if len(lag_arrays)!=order-1 or len(sign_arrays)!=2*(order-1):raise ValueError("Invalid arrays")
    arrays=list(lag_arrays)+list(sign_arrays)
    if not arrays[0] or any(len(a)!=len(arrays[0]) for a in arrays):raise ValueError("Inconsistent steps")
    if any(min(a)<4 for a in lag_arrays) or any(v not in (0,1) for a in sign_arrays for v in a):raise ValueError("Bad wait or phase bit")
    buffer=seq_utils.get_widefield_operation_buffer()
    with qua.program() as seq:
        seq_utils.init()
        if not simulation_mw_only:seq_utils.macro_run_aods()
        variables=tuple(qua.declare(int) for _ in arrays)
        def signed_pi2(inds,bit,phase):
            with qua.if_(bit==0):
                seq_utils.macro_pi_on_2_pulse(inds,phase=phase)
            with qua.else_():
                seq_utils.macro_pi_on_2_pulse(inds,phase=(phase+180)%360)
        def contact(inds,w):
            qua.wait(w[0])
            seq_utils.macro_pi_pulse(inds,phase=0)
            qua.wait(w[1])
            seq_utils.macro_pi_pulse(inds,phase=0)
            qua.wait(w[2])
        def signal(inds,step):
            lags=step[:order-1];bits=step[order-1:]
            qua.align()
            seq_utils.macro_pi_on_2_pulse(inds,phase=90)
            for j in range(order):
                contact(inds,waits_cc[j])
                if j<order-1:
                    signed_pi2(inds,bits[2*j],0)
                    qua.wait(lags[j])
                    signed_pi2(inds,bits[2*j+1],90)
            seq_utils.macro_pi_on_2_pulse(inds,phase=0)
            qua.align()
            qua.wait(buffer)
        with qua.for_each_(variables,tuple(arrays)):
            if simulation_mw_only:
                for _ in range(num_reps):signal(base_scc_seq_args[-1],variables)
            else:
                base_scc_sequence.macro(base_scc_seq_args,[signal],variables,num_reps,reference=True)
    return seq,[]

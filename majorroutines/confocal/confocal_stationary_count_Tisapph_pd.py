# -*- coding: utf-8 -*-
"""
Sit on the current position with ONLY the Ti:Sapph on and record the photodiode.

Photodiode version of confocal_stationary_count_Tisapph.py. Instead of gating the
photon counter, it turns on only the Ti:Sapph (the IMAGING virtual laser) as CW
light and reads a voltage-output (amplified) photodetector on a Keithley
DAQ6510. The trace is in volts, or in photocurrent if you pass the detector's
gain.

Before running:
- Detector output -> DAQ6510 front HI/LO with the FRONT/REAR switch on FRONT, or
  to a card channel (pass daq_channel, e.g. 101, with the switch on REAR).
- No 50 ohm terminator: detector gain tables usually assume a high-impedance
  load like the DAQ, and many detectors' output halves into 50 ohm.
- DAQ6510 command set must be SCPI (MENU > System > Settings > Command Set).
- pip install pyvisa (plus NI-VISA, or pyvisa-py as the backend). List addresses
  with pyvisa.ResourceManager().list_resources().
- Like the counter version, this doesn't move the stage: park on the NV first.
"""

import time

import matplotlib.pyplot as plt
import numpy as np

import utils.kplotlib as kpl
import utils.tool_belt as tool_belt
from utils import common
from utils.constants import VirtualLaserKey

DAQ_OVERFLOW_V = 1e30  # Keithley reports an overflow as 9.9e37
REDRAW_INTERVAL_S = 0.25


class DAQ6510:
    """Minimal SCPI driver: DC volts on the front terminals or on one card channel."""

    def __init__(self, visa_address, channel=None, volt_range=10.0, nplc=1.0):
        import pyvisa

        self.chan = None if channel is None else f"(@{channel})"
        self._rm = pyvisa.ResourceManager()
        self.inst = self._rm.open_resource(visa_address)
        self.inst.timeout = 10000  # ms
        self.inst.read_termination = "\n"
        self.inst.write_termination = "\n"
        sfx = "" if self.chan is None else f", {self.chan}"
        try:
            self.inst.write("*CLS")
            self.inst.write(f':SENS:FUNC "VOLT:DC"{sfx}')
            self.inst.write(f":SENS:VOLT:RANG {volt_range}{sfx}")
            self.inst.write(f":SENS:VOLT:NPLC {nplc}{sfx}")
            self.inst.write(f":SENS:VOLT:AZER ON{sfx}")
            if self.chan is not None:
                self.inst.write(f":ROUT:CLOS {self.chan}")
            err = self.inst.query(":SYST:ERR?").strip()
        except Exception as exc:
            self.close()
            raise RuntimeError(
                "Couldn't configure the DAQ6510. Check the VISA address and that "
                "its command set is SCPI, not TSP."
            ) from exc
        if not err.startswith("0"):
            self.close()
            raise RuntimeError(f"DAQ6510 reported a setup error: {err}")

    def read_volts(self):
        """Trigger one reading and return it in volts."""
        return float(self.inst.query(":READ?"))

    def close(self):
        try:
            if self.chan is not None:
                self.inst.write(f":ROUT:OPEN {self.chan}")
            self.inst.close()
        except Exception:
            pass


def ti_sapph_on(pulsegen_server, laser_name, laser_power, gate_ns, mode="auto"):
    """Turn on ONLY the Ti:Sapph and return a description of how it was done.

    mode="constant": static pulse-generator state with only the Ti:Sapph line
        set, using the do_<laser>_dm or ao_<laser>_am entry in Wiring/PulseGen.
        True CW; every other output stays low.
    mode="sequence": loop simple_readout_Tisapph.py, the way the counter version
        lights the laser. gate_ns is its readout length.
    mode="auto": try "constant", fall back to "sequence".
    """
    if mode not in ("auto", "constant", "sequence"):
        raise ValueError(f"Unknown laser_mode {mode!r}")

    if mode != "sequence":
        wiring = common.get_config_dict().get("Wiring", {}).get("PulseGen", {})
        ao_key, do_key = f"ao_{laser_name}_am", f"do_{laser_name}_dm"
        try:
            if ao_key in wiring and laser_power is not None:  # analog AOM control
                analog = [0.0, 0.0]
                analog[int(wiring[ao_key])] = float(laser_power)
                pulsegen_server.constant([], analog[0], analog[1])
                return f"CW, analog output {wiring[ao_key]} set to {laser_power}"
            if do_key in wiring:  # digital gate
                pulsegen_server.constant([int(wiring[do_key])])
                return f"CW, digital output {wiring[do_key]} high"
            problem = f"no {do_key} or {ao_key} entry in Wiring/PulseGen"
        except Exception as exc:
            problem = repr(exc)
        if mode == "constant":
            raise RuntimeError(f"Couldn't set a CW state: {problem}")
        print(f"CW state unavailable ({problem}); looping the sequence instead.")

    seq_args = [0, int(gate_ns), laser_name, laser_power]
    pulsegen_server.stream_load(
        "simple_readout_Tisapph.py", tool_belt.encode_seq_args(seq_args)
    )
    pulsegen_server.stream_start(-1)
    return "looping simple_readout_Tisapph.py"


def main(
    nv_sig,
    run_time,
    pd_gain_V_per_A=None,
    pd_saturation_V=10.0,
    daq_visa_address=None,
    daq_channel=None,
    nplc=1.0,
    volt_range=10.0,
    measure_dark=True,
    num_dark_readings=20,
    settle_s=1.0,
    laser_mode="auto",
    disable_opt=None,
):
    """Record the photodiode signal with only the Ti:Sapph on, until stopped.

    run_time: width of the rolling plot window in ns (same convention as the
        counter version). Acquisition runs until you stop it.
    pd_gain_V_per_A: the detector's transimpedance gain at its current gain
        setting, from its datasheet (use the high-impedance value). With it the
        trace is photocurrent in nA; with None it stays in volts. For an SR570
        instead, use 1 / sensitivity (100 nA/V -> 1e7).
    pd_saturation_V: the detector's maximum output (10 V into high impedance for
        many amplified photodetectors; check yours). A warning prints when
        readings come within 5% of it. None disables the check.
    daq_visa_address: e.g. "USB0::0x05E6::0x6510::<serial>::INSTR". If None, it's
        read from config["DeviceIDs"]["daq_KEIT_6510_visa"].
    daq_channel: None for the front HI/LO terminals, or a card channel like 101.
    measure_dark: record the level with every laser off first and subtract it
        (removes the detector's output offset and dark signal).
    laser_mode: "auto", "constant" or "sequence" (see ti_sapph_on).

    Returns (average, standard deviation) over the whole run, in nA (or V).
    """
    # -------------------- Setup --------------------
    if disable_opt is not None:
        nv_sig.disable_opt = disable_opt

    tool_belt.reset_cfm()  # everything off, streams stopped

    cfg = common.get_config_dict()
    if daq_visa_address is None:
        daq_visa_address = cfg.get("DeviceIDs", {}).get("daq_KEIT_6510_visa")
    if daq_visa_address is None:
        raise ValueError(
            "Pass daq_visa_address, e.g. 'USB0::0x05E6::0x6510::<serial>::INSTR'"
        )

    # The Ti:Sapph is the IMAGING virtual laser, as in the counter version
    vld_img = tool_belt.get_virtual_laser_dict(VirtualLaserKey.IMAGING)
    laser_name = vld_img["physical_name"]
    readout = int(
        nv_sig.pulse_durations.get(VirtualLaserKey.IMAGING, int(vld_img["duration"]))
    )
    tool_belt.set_filter(nv_sig, VirtualLaserKey.IMAGING)
    laser_power = tool_belt.set_laser_power(nv_sig, VirtualLaserKey.IMAGING)
    pulsegen_server = tool_belt.get_server_pulse_streamer()

    if pd_gain_V_per_A is None:
        scale, unit, ylabel = 1.0, "V", "PD voltage (V)"
    else:
        scale, unit, ylabel = 1e9 / pd_gain_V_per_A, "nA", "Photocurrent (nA)"

    window_s = run_time * 1e-9
    times, values = [], []
    daq = DAQ6510(daq_visa_address, daq_channel, volt_range, nplc)
    try:
        # -------------------- Dark level (all lasers off) --------------------
        dark_v = 0.0
        if measure_dark:
            time.sleep(settle_s)
            dark = np.array([daq.read_volts() for _ in range(num_dark_readings)])
            dark_v = float(np.mean(dark))
            in_unit = "" if unit == "V" else f" = {dark_v * scale:.4g} nA"
            print(f"Dark level: {dark_v:.6g} V{in_unit} (std {np.std(dark):.3g} V)")

        # -------------------- Ti:Sapph only --------------------
        # A long gate keeps the duty cycle ~100% if the sequence fallback is used
        how = ti_sapph_on(
            pulsegen_server, laser_name, laser_power, max(readout, 1_000_000), laser_mode
        )
        print(f"Ti:Sapph ({laser_name}) on: {how}")
        time.sleep(settle_s)

        # -------------------- Figure --------------------
        kpl.init_kplotlib()
        fig, ax = plt.subplots()
        kpl.plot_line(ax, np.array([0.0]), np.array([np.nan]))
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(ylabel)
        try:
            plt.get_current_fig_manager().window.showMaximized()
        except Exception:
            pass

        # -------------------- Acquisition --------------------
        tool_belt.init_safe_stop()
        t0 = time.perf_counter()
        last_draw = -np.inf
        warned = False
        while not tool_belt.safe_stop():
            v = daq.read_volts()
            t = time.perf_counter() - t0
            if abs(v) > DAQ_OVERFLOW_V:
                v = np.nan
            saturated = np.isnan(v) or (
                pd_saturation_V is not None and abs(v) >= 0.95 * pd_saturation_V
            )
            if saturated and not warned:
                print(
                    "WARNING: detector output is saturated or over the DAQ range. "
                    "Lower the detector's gain setting or the light level."
                )
                warned = True
            times.append(t)
            values.append((v - dark_v) * scale)

            if t - last_draw >= REDRAW_INTERVAL_S:
                last_draw = t
                t_arr, y_arr = np.array(times), np.array(values)
                shown = t_arr >= t - window_s
                kpl.plot_line_update(ax, x=t_arr[shown], y=y_arr[shown], relim_x=True)
    finally:
        try:
            tool_belt.reset_cfm()  # Ti:Sapph off, stream stopped
        finally:
            daq.close()

    # -------------------- Stats --------------------
    y = np.array(values, dtype=float)
    good = y[np.isfinite(y)]  # drop overflow readings
    if good.size == 0:
        print("No valid readings (stopped immediately, or everything overloaded).")
    avg = float(np.mean(good)) if good.size else float("nan")
    std = float(np.std(good)) if good.size else float("nan")
    print(f"Average: {avg:.6g} {unit}")
    print(f"Standard deviation: {std:.3g} {unit}")
    if len(times) > 1:
        print(f"{y.size} readings, ~{y.size / times[-1]:.1f} per second")
    return avg, std

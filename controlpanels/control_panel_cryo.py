# -*- coding: utf-8 -*-
"""This file contains functions to control the CFM. Just change the function call
in the main section at the bottom of this file and run the file. Shared or
frequently changed parameters are in the __main__ body and relatively static
parameters are in the function definitions.

Created on Oct 7th, 2025

@author: chemistatcode
@author: Saroj B Chand
@author: ericvin
@author: mccambrias
"""


# region Imports and constants

import copy
import os
import sys
import time

import labrad
import numpy as np


import majorroutines.confocal.confocal_tisapph_counts_vs_power as tisapph_counts_power
import majorroutines.confocal.confocal_tisapph_PLE_pd_dig as tisapph_PLE
import majorroutines.confocal.confocal_pulsed_odmr_pd as pulsed_odmr_pd
import majorroutines.confocal.confocal_resonance_singlet_scan_pd_powerlock as tisapph_singlet_scan_pd_powerlock
import majorroutines.calibration.calibrate_z_axis as calibrate_z_axis
import majorroutines.calibration.optimize_xy as optimize_xy
import majorroutines.calibration.optimize_z_PI as optimize_z_PI
import majorroutines.calibration.optimize_z_PI_pd as optimize_z_PI_pd
# import majorroutines.confocal.determine_standard_readout_params as determine_standard_readout_params
# import majorroutines.confocal.g2_measurement as g2_measurement
import majorroutines.confocal.confocal_image_sample as image_sample
import majorroutines.confocal.confocal_t1 as t1
# import majorroutines.confocal.image_sample as image_sample
# import majorroutines.confocal.optimize_magnet_angle as optimize_magnet_angle
# import majorroutines.confocal.pulsed_resonance as pulsed_resonance
import majorroutines.confocal.confocal_rabi as rabi
import majorroutines.confocal.confocal_rabi_pd as rabi_pd
import majorroutines.confocal.confocal_tisapph_pol_readout_scan as tisapph_pol_readout_scan
# import majorroutines.confocal.confocal_test_simple_spin_contrast as test_simple_spin_contrastimport majorroutines.confocal.confocal_tisapph_delay_cal as confocal_tisapph_delay_cal
# import majorroutines.confocal.confocal_resonance as resonance
import majorroutines.confocal.confocal_tisapph_readout_delay as tisapph_readout_delay
# import majorroutines.confocal.ramsey as ramsey
import majorroutines.confocal.confocal_pulsed_resonance as pulsed_resonance
import majorroutines.confocal.confocal_resonance as resonance
import majorroutines.confocal.confocal_resonance_pd_dig as resonance_pd
import majorroutines.confocal.confocal_resonance_pd_scope as resonance_pd_scope
import majorroutines.confocal.Measure_contrast_SNR_pd as scpd
import majorroutines.confocal.confocal_optimize_green_readout as optimize_green_readout_time
import majorroutines.confocal.confocal_optimize_apd_gate_width as optimize_apd_gate_width
import majorroutines.confocal.confocal_optimize_transient as optimize_transient
import majorroutines.confocal.optimize_green_power as optimize_green_power
import majorroutines.confocal.optimize_tisapph_power as optimize_tisapph_power
import majorroutines.confocal.confocal_resonance_singlet_scan as resonance_tisapph_singlet_scan
import majorroutines.confocal.confocal_resonance_singlet_scan_pd as resonance_tisapph_singlet_scan_pd
import majorroutines.confocal.confocal_odmr_tisapph_short as odmr_tisapph_short
import majorroutines.confocal.confocal_apd_gate_overlap_scan as find_apd_gate_overlap
import majorroutines.confocal.confocal_tisapph_pol_readout_wavelength_power_scan as tisapph_pol_readout_wl_power
# import majorroutines.confocal.spin_echo as spin_echo
import majorroutines.confocal.confocal_drift_loop_monitor as confocal_drift_loop_monitor
import majorroutines.confocal.confocal_tisapph_duration_scan as tisapph_duration_scan
import majorroutines.confocal.confocal_stationary_count as stationary_count
import majorroutines.confocal.confocal_stationary_count_Tisapph as stationary_count_Tisapph
import majorroutines.confocal.z_scan_1d as z_scan_1d
import majorroutines.confocal.z_scan_2d as z_scan_2d
import majorroutines.confocal.confocal_resonance_singlet_probe_sweep_pd as resonance_tisapph_singlet_probe_sweep_pd
# import majorroutines.confocal.t1_dq_main as t1_dq_main
import majorroutines.targeting as targeting
import utils.tool_belt as tool_belt
from majorroutines.calibration import approach_surface, diagnose_z_direction
from majorroutines.confocal.confocal_2D_scan import confocal_scan_2D_xz
from majorroutines.confocal.z_scan_1d import main as scan_1D
from utils import common, kplotlib as kpl
from utils import data_manager as dm
from utils import positioning as pos
from utils.constants import Axes, CoordsKey, NVSig, VirtualLaserKey
from majorroutines.confocal import confocal_stationary_count_Tisapph_pd

# from utils.tool_belt import States

# endregion
# region Routines


def do_image_sample(nv_sig):
    """
    A 2D galvo scan while the piezo holds a fixed z position. The output figure shows
    photon counts at defined x,y galvo positions. Photon count is displayed as a color map.
    """

    scan_range = 0.07 #0.1  # voltage
    num_steps = 60 #90

    # For now we only support square scans so pass scan_range twice
    image_sample.confocal_scan(
        nv_sig,
        scan_range,
        scan_range,
        num_steps,
    )


def do_image_sample_zoom(nv_sig):
    scan_range = 0.05 #0.05 0.08  #0.05 cryo iimage conversion: 37um/V; step size: x,y,z=30,30,40V
    num_steps = 40 #40 35

    image_sample.confocal_scan(
        nv_sig,
        scan_range,
        scan_range,
        num_steps,
    )


# def do_image_sample_Hahn( # From Hahn control panel, should not work with current version of image_sample
#     nv_sig,
#     nv_minus_initialization=False,
#     cbarmin=None,
#     cbarmax=None,
# ):
#     # scan_range = 0.2
#     # num_steps = 60

#     scan_range = 0.5
#     num_steps = 90

#     # For now we only support square scans so pass scan_range twice
#     image_sample.main(
#         nv_sig,
#         scan_range,
#         scan_range,
#         num_steps,
#         nv_minus_initialization=nv_minus_initialization,
#         cmin=cbarmin,
#         cmax=cbarmax,
#     )


def do_2D_xz_scan(nv_sig):
    """
    A 2D z-scan of the piezo that sweeps the x-axis of the galvo.
    This is a modified version of the 1D scan designed for when NVs location
    are not known. Plots a line plot.

    This routine:
    1. Starts at the defined Galvo position
    2. Sweeps the galvo in X over the defined range (scan_range)
    3. Reads out photon counts at that position
    4. Plots the data in real-time for a position z set by the piezo
    5. When the plot is complete, the piezo will move down a defined step z and
       repeat the scan until the final defined z step is reached.

    """
    scan_range = 0.4  # voltage range for X axis
    num_steps = 60  # number of points along X

    # 1D scan function
    counts, x_positions = confocal_scan_2D_xz(
        nv_sig,
        scan_range,
        num_steps,
    )

    return counts, x_positions


def do_optimize_z_atto(nv_sig, num_steps=20, step_size=1, scan_direction="down"):
    """
    Optimize Z position by scanning and fitting a Gaussian to find the focus peak.

    # Uses the step-based scanning pattern from calibrate_z_axis.optimize_z which
    is compatible with the Attocube piezo (unlike targeting.optimize which requires
    streaming support).

    Parameters
    ----------
    nv_sig : NVSig
        NV center parameters (pulse durations, laser settings)
    num_steps : int, optional
        Total number of Z positions to scan. Default: 40
    step_size : int, optional
        Step size in piezo units between positions. Default: 1
    scan_direction : str, optional
        Direction to scan: "up" starts low and scans upward (away from sample),
        "down" starts high and scans downward (toward sample). Default: "down"

    Returns
    -------
    float or None
        Optimal Z position (piezo steps), or None if optimization failed
    """
    results = calibrate_z_axis.optimize_z(
        nv_sig,
        num_steps=num_steps,
        step_size=step_size,
        num_averages=5,
        move_to_optimal=True,
        save_data=True,
        scan_direction=scan_direction,
    )

    opti_z = results.get("opti_z")  # Actual final position
    opti_z_fit = results.get("opti_z_fit")  # Gaussian fit estimate
    opti_counts = results.get("opti_counts")

    print(f"Z optimization complete: Final Z={opti_z}, Counts={opti_counts}")
    if opti_z_fit is not None:
        print(f"  (Gaussian fit estimated Z={opti_z_fit:.1f})")

    return opti_z


# -*- coding: utf-8 -*-
"""
Control-panel wrapper for the PD/DAQ z-scan.

Paste this into the same control panel that holds do_optimize_z_PI, next to it
rather than over it -- keeping both means you can run the APD version on the
same sample and check the two agree on where the layer is.

Needs, at the top of the control panel:

    from majorroutines import optimize_z_PI_pd
"""


def do_optimize_z_PI_pd(
    nv_sig, voltage_start, voltage_end, step_size=0.01, num_averages=3,
    vrange=10.0, srate=20_000, readout_ns=None, baseline_mode="pre",
):
    """Optimize Z for the PI E-709 piezo using the PD + DAQ6510 readout.

    Drop-in replacement for do_optimize_z_PI. Same arguments, same return
    (the optimal voltage), but the brightness it maximises is VOLTS ABOVE THE
    DARK LEVEL rather than photon counts, so the printed numbers are not
    comparable to the APD version's -- only the fitted position is.

    Parameters
    ----------
    nv_sig : NVSig
        NV center parameters (pulse durations, laser settings)
    voltage_start, voltage_end : float
        Scan range (V), each within [1.0, 9.0].
    step_size : float, optional
        Voltage step size (V). Default 0.01 V (10 mV).
    num_averages : int, optional
        Readouts averaged per position. Default 3. Each is its own trigger and
        its own burst, so their scatter is a real error bar and the Gaussian
        fit is weighted by it -- with num_averages=1 there is none and the fit
        runs unweighted.
    vrange : float or "auto", optional
        DAQ digitize range. "auto" (default) picks it from one priming
        capture. There is NO autorange in digitize mode, so a hardcoded value
        that is too small clips silently.
    srate : int, optional
        DAQ sample rate. 20 kS/s is plenty for a millisecond readout; the
        1 MS/s the singlet scan uses would only cost transfer time here.
    baseline_mode : str, optional
        'pre' (default), 'tail', 'both' or 'none'. See the routine docstring.

    Returns
    -------
    float or None
        Optimal voltage (V), or None if optimization failed.

    Examples
    --------
    do_optimize_z_PI_pd(nv_sig, 3.90, 4.10)                    # 20 x 10 mV
    do_optimize_z_PI_pd(nv_sig, 3.90, 4.02, step_size=0.005)   # fine
    do_optimize_z_PI_pd(nv_sig, 1.0, 9.0, step_size=0.1)       # full range
    """
    results = optimize_z_PI_pd.optimize_z_PI_pd(
        nv_sig,
        voltage_start=voltage_start,
        voltage_end=voltage_end,
        step_size=step_size,
        num_averages=num_averages,
        move_to_optimal=False,
        save_data=True,
        use_position_feedback=False,   # qPOS() times out in external control mode
        vrange=vrange,
        srate=srate,
        readout_ns=readout_ns,
        baseline_mode=baseline_mode,
    )

    opti_voltage = results.get("opti_voltage")
    opti_counts = results.get("opti_counts")

    if opti_voltage is None:
        print("Z optimization FAILED -- no usable data")
        return None

    print(f"Z optimization complete: V={opti_voltage:.4f}")
    if opti_counts is not None:
        print(f"  Brightness at optimal: {opti_counts:+.6f} V above dark")
    if results.get("fwhm_um") is not None:
        print(f"  Layer FWHM: {results['fwhm_um']:.2f} µm")
    if results.get("n_points_failed"):
        print(f"  {results['n_points_failed']} point(s) failed to capture")

    return opti_voltage


def do_check_pd_readout(nv_sig, **kwargs):
    """One capture, plotted, before committing to a scan.

    Run this the first time you use the PD path on a new alignment. It says
    whether the trigger arrives, which way up the diode is, whether the windows
    sit on the laser pulse, and what the per-repetition SNR is.
    """
    return optimize_z_PI_pd.check_pd_readout(nv_sig, **kwargs)






def do_tisapph_duration_scan_singlet_pd(
    nv_sig, wavelength_nm=855.0, probe_list_ns=None,num_reps=4096, num_cycles=12,
        ):
        resonance_tisapph_singlet_probe_sweep_pd.main(
            nv_sig, 
            wavelength_nm=wavelength_nm, 
            probe_list_ns=probe_list_ns,
            num_reps=num_reps, 
            num_cycles=num_cycles,
        )


def do_optimize_z_PI(
    nv_sig, voltage_start, voltage_end, step_size=0.01, num_averages=3
):
    """
    Optimize Z position for PI E-709 piezo using voltage scan + Gaussian fit.

    Scans through the specified voltage range, collects photon counts,
    fits a Gaussian to find the optimal Z voltage, and moves to the peak.

    Parameters
    ----------
    nv_sig : NVSig
        NV center parameters (pulse durations, laser settings)
    voltage_start : float
        Starting voltage (V). Required. Must be in range [1.0, 9.0].
    voltage_end : float
        Ending voltage (V). Required. Must be in range [1.0, 9.0].
    step_size : float, optional
        Voltage step size (V). Default: 0.01V (10mV)
    num_averages : int, optional
        Photon count samples per position. Default: 3

    Returns
    -------
    float or None
        Optimal voltage (V), or None if optimization failed

    Examples
    --------
    do_optimize_z_PI(nv_sig, 3.90, 4.10)  # 20 steps at 10mV each
    do_optimize_z_PI(nv_sig, 3.90, 4.02, step_size=0.005)  # Fine: 24 steps at 5mV
    do_optimize_z_PI(nv_sig, 1.0, 9.0, step_size=0.1)  # Full range: 80 steps
    """
    results = optimize_z_PI.optimize_z_PI(
        nv_sig,
        voltage_start=voltage_start,
        voltage_end=voltage_end,
        step_size=step_size,
        num_averages=num_averages,
        move_to_optimal=True,
        save_data=True,
        fit_method="max",
        use_position_feedback=False,  # qPOS() times out in external control mode
    )

    opti_voltage = results.get("opti_voltage")
    opti_counts = results.get("opti_counts")

    print(f"Z optimization complete: V={opti_voltage:.4f}")
    if opti_counts is not None:
        print(f"  Counts at optimal: {opti_counts}")

    return opti_voltage


def do_optimize_xy_loop(
    nv_sig, num_iterations=3, num_steps=16, scan_range=0.008, fit_method="gaussian"
):
    for i in range(num_iterations):
        if tool_belt.safe_stop():
            break

        results = optimize_xy.main(
            nv_sig,
            num_steps=num_steps,
            scan_range=scan_range,
            fit_method=fit_method,
            move_to_optimal=True,
            save_data=True,
        )

        opti_x = results.get("opti_x")
        opti_y = results.get("opti_y")
        opti_counts = results.get("opti_counts")

        if opti_x is not None and opti_y is not None:
            # Update nv_sig so next iteration re-centers on optimal position
            nv_sig.coords[CoordsKey.PIXEL] = [opti_x, opti_y]

        optimize_xy.plt.close("all")  # Close figure to prevent accumulation

        print(
            f"Iteration {i+1}/{num_iterations}: X={opti_x:.4f}, Y={opti_y:.4f}, Counts={opti_counts}"
        )


def do_green_optimize_loop(nv_sig, num_iterations=3): # Not actually moving to new position
    for i in range(num_iterations):
        if tool_belt.safe_stop():
            break

        piezo = pos.get_positioner_server(CoordsKey.Z)
        galvo = pos.get_positioner_server(CoordsKey.PIXEL)

        print(f"Starting position: Z={piezo.read_z()}, XY={galvo.read_xy()}")
        do_optimize_z(nv_sig)  # Optimize Z using piezo
        piezo.read_z()
        piezo.write_z(piezo.read_z())
        # pos.get_positioner_server(CoordsKey.Z).read_z()
        # positioner = CoordsKey.Z
        # pos._set_xyz(nv_sig)  # Update nv_sig coords with current position

        print(
            f"Z position: {piezo.read_z(), nv_sig.coords[CoordsKey.Z]}"
        )  # Write current Z back to trigger any necessary updates
        
        do_optimize_galvo(nv_sig)
        galvo.read_xy()
        galvo.write_xy(galvo.read_xy())
        print(
            f"Galvo position: {galvo.read_xy()}"
        )  # Write current XY back to trigger any necessary updates
        

        print(f"Optimized position: Z={piezo.read_z()}, XY={galvo.read_xy()}")


# def do_optimize_z_PI(nv_sig, num_steps=20, step_size=1, scan_direction="down"):  # Old placeholder


def do_optimize_galvo(nv_sig):
    # Use whatever coords key the imaging laser uses (PIXEL in cryo, AOD in widefield)
    coords_key = pos.get_laser_positioner(VirtualLaserKey.IMAGING)
    opti_coords, final_counts = targeting.optimize(nv_sig, coords_key=coords_key)

    if getattr(nv_sig, "expected_counts", None) is None:
        nv_sig.expected_counts = final_counts

    return opti_coords


def do_optimize_z(nv_sig):
    ret_vals = targeting.optimize(nv_sig, coords_key=CoordsKey.Z)
    opti_coords = ret_vals[0]
    return opti_coords


def do_optimize_xy(nv_sig, num_steps=15, scan_range=None, fit_method="gaussian"):
    """
    Optimize XY position using a grid/raster scan pattern.

    Uses the galvo to scan a small grid around the current position,
    collects photon counts, and finds the optimal XY position using either
    2D Gaussian fitting or maximum counts.

    Parameters
    ----------
    nv_sig : NVSig
        NV center parameters (pulse durations, laser settings)
    num_steps : int, optional
        Number of steps per axis (creates num_steps x num_steps grid). Default: 15
    scan_range : float, optional
        Total scan range in volts. If None, uses config's optimize_range.
        Step size = scan_range / (num_steps - 1). Default: None
    fit_method : str, optional
        Method to find optimal position: "gaussian" or "max_counts". Default: "gaussian"

    Returns
    -------
    tuple
        (opti_x, opti_y) - Optimal XY coordinates in volts
    """
    results = optimize_xy.main(
        nv_sig,
        num_steps=num_steps,
        scan_range=scan_range,
        fit_method=fit_method,
        move_to_optimal=True,
        save_data=True,
    )

    opti_x = results.get("opti_x")
    opti_y = results.get("opti_y")
    opti_counts = results.get("opti_counts")

    print(f"XY optimization complete: X={opti_x:.4f}, Y={opti_y:.4f}")
    if opti_counts is not None:
        print(f"  Counts at optimal position: {opti_counts}")

    return opti_x, opti_y


def do_optimize_xy_loop(
    nv_sig, num_iterations=3, num_steps=16, scan_range=0.008, fit_method="gaussian"
):
    for i in range(num_iterations):
        if tool_belt.safe_stop():
            break

        results = optimize_xy.main(
            nv_sig,
            num_steps=num_steps,
            scan_range=scan_range,
            fit_method=fit_method,
            move_to_optimal=True,
            save_data=True,
        )

        opti_x = results.get("opti_x")
        opti_y = results.get("opti_y")
        opti_counts = results.get("opti_counts")

        if opti_x is not None and opti_y is not None:
            # Update nv_sig so next iteration re-centers on optimal position
            nv_sig.coords[CoordsKey.PIXEL] = [opti_x, opti_y]

        optimize_xy.plt.close("all")  # Close figure to prevent accumulation

        print(
            f"Iteration {i+1}/{num_iterations}: X={opti_x:.4f}, Y={opti_y:.4f}, Counts={opti_counts}"
        )


# def do_optimize_pixel(nv_sig):
#     ret_vals = targeting.optimize(nv_sig, coords_key=CoordsKey.PIXEL)
#     opti_coords = ret_vals[0]
#     return opti_coords


def _get_drift_journal_path():
    """Return the fixed path to the single growing drift journal."""
    ts = dm.get_time_stamp()
    ref_path = dm.get_file_path(__file__, ts, "drift_journal")
    journal_path = ref_path.parent.parent / "drift_journal.tsv"
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    return journal_path


def _format_drift(drift):
    """Format a 1D drift vector as comma-separated floats."""
    return ",".join(f"{float(v):.6f}" for v in np.asarray(drift).ravel())


def do_compensate_for_drift(nv_sig):
    sample_xy = nv_sig.coords[CoordsKey.SAMPLE]
    coord_z = nv_sig.coords[CoordsKey.Z]
    pixel_xy = nv_sig.coords[CoordsKey.PIXEL]

    drift_before_raw = pos.get_drift()
    drift_before_sample = pos.get_drift(coords_key=CoordsKey.SAMPLE)
    drift_before_pixel = pos.get_drift(coords_key=CoordsKey.PIXEL)

    targeting.compensate_for_drift(nv_sig, no_crash=True)

    drift_after_raw = pos.get_drift()
    drift_after_sample = pos.get_drift(coords_key=CoordsKey.SAMPLE)
    drift_after_pixel = pos.get_drift(coords_key=CoordsKey.PIXEL)

    timestamp = dm.get_time_stamp()
    nv_name = getattr(nv_sig, "name", "nv")

    print(f"[compensate_for_drift] {timestamp} nv={nv_name}")
    print(f"  sample_xy={sample_xy}  coord_z={coord_z}  pixel_xy={pixel_xy}")
    print(f"  drift_raw    before={drift_before_raw}    after={drift_after_raw}")
    print(f"  drift_sample before={drift_before_sample} after={drift_after_sample}")
    print(f"  drift_pixel  before={drift_before_pixel}  after={drift_after_pixel}")

    journal_path = _get_drift_journal_path()
    write_header = not journal_path.exists()
    with open(journal_path, "a", encoding="utf-8", buffering=1) as fh:
        if write_header:
            fh.write(
                "# Drift compensation journal (append-only)\n"
                "# columns: timestamp\tnv_name\tsample_xy\tcoord_z\tpixel_xy"
                "\tdrift_raw_before\tdrift_raw_after"
                "\tdrift_sample_before\tdrift_sample_after"
                "\tdrift_pixel_before\tdrift_pixel_after\n"
            )
        row = "\t".join([
            timestamp,
            str(nv_name),
            _format_drift(sample_xy),
            f"{float(coord_z):.6f}",
            _format_drift(pixel_xy),
            _format_drift(drift_before_raw),
            _format_drift(drift_after_raw),
            _format_drift(drift_before_sample),
            _format_drift(drift_after_sample),
            _format_drift(drift_before_pixel),
            _format_drift(drift_after_pixel),
        ])
        fh.write(row + "\n")
        fh.flush()
        os.fsync(fh.fileno())

    print(f"  appended to {journal_path}")


# def do_optimize(nv_sig):
#     targeting.main(
#         nv_sig,
#         set_to_opti_coords=False,
#         save_data=True,
#         plot_data=True,
#     )


# def do_stationary_count(
#     nv_sig,
#     disable_opt=None,
# ):
#     """
#     A 1D scan which holds the galvo and piezo at a fixed position while collecting photon counts.

#     Movement can be done during this scan using cryo_position_control.py file and running in
#     a dedicated terminal.

#     """
#     run_time = 3 * 60 * 10**9  # ns

#     stationary_count.main(
#         nv_sig,
#         run_time,
#         disable_opt=disable_opt,
#         # nv_minus_initialization=nv_minus_initialization,
#         # nv_zero_initialization=nv_zero_initialization,
#     )
def do_check_gate_timing_pd(nv_sig, uwave_ind=0, num_reps=20000):
    resonance_tisapph_singlet_scan_pd.check_gate_timing(
        nv_sig=nv_sig,
        uwave_ind=uwave_ind,
        num_reps=num_reps,
    )

def do_stationary_count(nv_sig, disable_opt=None, save_data=False, save_file_path=None):
    """
    A 1D scan which holds the galvo and piezo at a fixed position while collecting photon counts.

    Movement can be done during this scan using cryo_position_control.py file and running in
    a dedicated terminal.

    Parameters
    ----------
    save_data : bool, default True
        If True, every sample (counts + elapsed time) is streamed to a text file as it
        arrives. The file is flushed every batch so data survives ring-buffer overwrites
        on the live plot and routine cancellations (Ctrl+C, process kill).
    save_file_path : pathlib.Path | None
        Optional override for the save location. Default uses the standard nvdata path
        from utils.data_manager.get_file_path().
    """
    run_time = 3 * 60 * 10**9  # ns

    stationary_count.main(
        nv_sig,
        run_time,
        disable_opt=disable_opt,
        save_data=save_data,
        save_file_path=save_file_path,
        # nv_minus_initialization=nv_minus_initialization,
        # nv_zero_initialization=nv_zero_initialization,
    )

def do_stationary_count_Tisapph(
    nv_sig,
    disable_opt=None,
):
    run_time = 3 * 60 * 10**9  # ns
    stationary_count_Tisapph.main(nv_sig, run_time, disable_opt=disable_opt)

def do_calibrate_z_axis(nv_sig):
    """
    Calibrate the Z-axis to find the sample surface.

    This routine:
    1. Moves the piezo to the top of the Z range
    2. Scans downward while monitoring photon counts
    3. Finds the peak photon count position (surface)
    4. Sets that position as Z=0 reference

    Returns the calibration results dictionary.
    """
    # Go down to find approx. surface (target count=stopping point)
    # results = approach_surface.main(
    #     nv_sig,
    #     target_counts=500,  # Stop at surface counts (needs to be updated)
    #     direction="down"      # Move down toward surface
    # )
    # Continously go up for x amount of steps, stops after max steps (limited to 0.5mm, sample size)
    results = diagnose_z_direction.main(
        nv_sig,
        step_size=10,  # 10 steps at a time
        max_steps=500,  # Stop after 100k steps max
    )
    # Under construction, will combine above (and account for hysteresis)
    # results = calibrate_z_axis.main(
    #     nv_sig,
    #     scan_range=600,  # Can be overridden by config
    #     step_size=5,
    #     num_averages=100,
    #     safety_threshold=150,
    # )
    return results


# region 1D Scan
def do_z_scan_1d(nv_sig, num_steps=60, step_size=1, num_averages=1, min_threshold=1):
    """
    Perform a 1D Z-axis scan without calibration.

    Scans along Z-axis, collecting photon counts at each position.
    Does NOT move X or Y coordinates.
    Displays real-time line plot of counts vs Z position.

    Parameters
    ----------
    nv_sig : dict
        NV center parameters
    z_start : int
        Starting Z position in steps
    z_end : int
        Ending Z position in steps
    num_steps : int
        Number of Z positions to scan
    num_averages : int
        Number of photon count samples to average at each Z position

    Returns
    -------
    tuple
        (counts, z_positions) - counts in kcps or raw depending on config
    """

    results = z_scan_1d.main(
        nv_sig,
        num_steps=num_steps,
        step_size=step_size,
        num_averages=num_averages,
        min_threshold=min_threshold,
    )
    return results


def do_z_scan_3d(nv_sig):
    """
    Perform a 3D scan: 2D XY confocal images at multiple Z depths.

    At each Z position, performs a complete 2D XY confocal scan using galvo mirrors.
    Generates one image per Z slice, displayed as subplots in a single figure.

    This routine:
    1. Starts at the current Z position
    2. Moves Z relatively by z_step_size using piezo controls
    3. Performs complete 2D XY galvo scan (like do_image_sample)
    4. Generates and displays 2D image for this Z position
    5. Checks safety threshold (pauses if mean counts drop too low)
    6. Repeats for all Z steps

    Z Direction Convention (absolute positioning):
    - Negative z_step_size: moves TOWARD sample (closer)
    - Positive z_step_size: moves AWAY FROM sample (farther)

    Returns the 3D image array and Z positions.
    """
    # XY scan parameters (matching do_image_sample defaults)
    scan_range = 0.2  # XY range in volts
    num_steps = 90  # XY resolution

    # Z scan parameters
    num_z_steps = 42  # Number of Z slices
    z_step_size = 3  # Each step ~100nm RT (+/- or up/down for direction)

    # Safety and acquisition
    num_averages = 1  # Samples per pixel
    min_threshold = 0  # Pause if counts per image drops below this

    return z_scan_2d.main(
        nv_sig,
        x_range=scan_range,
        y_range=scan_range,
        num_steps=num_steps,
        num_z_steps=num_z_steps,
        z_step_size=z_step_size,
        num_averages=num_averages,
        min_threshold=min_threshold,
    )


# end region

# def do_z_scan_calibrated(nv_sig, z_start=50, z_end=-350, num_steps=61, num_averages=1):
#     """
#     Perform a 1D Z-axis scan with automatic calibration.

#     This function:
#     1. Calibrates the Z-axis to find surface (Z=0)
#     2. Performs a 1D scan along Z-axis collecting photon counts
#     3. Displays real-time plot of counts vs Z position
#     4. Saves data and plot

#     Parameters
#     ----------
#     nv_sig : dict
#         NV center parameters
#     z_start : int
#         Starting Z position in steps (positive = above surface)
#     z_end : int
#         Ending Z position in steps (negative = below surface)
#     num_steps : int
#         Number of Z positions to scan
#     num_averages : int
#         Number of photon count samples to average at each Z position

#     Returns
#     -------
#     tuple
#         (counts, z_positions) - counts in kcps or raw depending on config
#     """
#     # First calibrate to find surface
#     print("=== Starting Z-axis calibration ===")
#     cal_results = do_calibrate_z_axis(nv_sig)

#     if cal_results is None:
#         print("ERROR: Calibration failed, aborting Z scan")
#         return None, None

#     print(f"Calibration complete. Surface set at Z=0")
#     print()

#     # Now perform 1D Z scan using the dedicated routine
#     counts, z_positions = z_scan_1d.main(
#         nv_sig,
#         z_start=z_start,
#         z_end=z_end,
#         num_steps=num_steps,
#         num_averages=num_averages,
#         save_data=True,
#     )

#     return counts, z_positions

# end of construction

# def do_g2_measurement(nv_sig, apd_a_index, apd_b_index):
#     run_time = 60 * 10  # s
#     diff_window = 200  # ns

#     g2_measurement.main(nv_sig, run_time, diff_window, apd_a_index, apd_b_index)


# def do_determine_standard_readout_params(nv_sig):
#     num_reps = 1e5
#     max_readouts = [1e6]
#     filters = ["nd_0"]
#     state = States.LOW

#     determine_standard_readout_params.main(
#         nv_sig,
#         num_reps,
#         max_readouts,
#         filters=filters,
#         state=state,
#     )


# def do_pulsed_resonance(nv_sig, freq_center=2.87, freq_range=0.2):
#     num_steps = 51

#     num_reps = 2e4
#     num_runs = 16

#     # num_reps = 1e3
#     # num_runs = 8

#     uwave_power = 16.5
#     uwave_pulse_dur = 400

#     pulsed_resonance.main(
#         nv_sig,
#         freq_center,
#         freq_range,
#         num_steps,
#         num_reps,
#         num_runs,
#         uwave_power,
#         uwave_pulse_dur,
#     )


# def do_pulsed_resonance_state(nv_sig, state):
#     freq_range = 0.020
#     num_steps = 51
#     num_reps = 2e4
#     num_runs = 16

#     # Zoom
#     # freq_range = 0.035
#     # # freq_range = 0.120
#     # num_steps = 51
#     # num_reps = 8000
#     # num_runs = 3

#     composite = False

#     res, _ = pulsed_resonance.state(
#         nv_sig,
#         state,
#         freq_range,
#         num_steps,
#         num_reps,
#         num_runs,
#         composite,
#     )
#     nv_sig["resonance_{}".format(state.name)] = res
#     return res


# def do_scc_pulsed_resonance(nv_sig, state):
#     opti_nv_sig = nv_sig
#     freq_center = nv_sig["resonance_{}".format(state)]
#     uwave_power = nv_sig["uwave_power_{}".format(state)]
#     uwave_pulse_dur = tool_belt.get_pi_pulse_dur(nv_sig["rabi_{}".format(state)])
#     freq_range = 0.020
#     num_steps = 25
#     num_reps = int(1e3)
#     num_runs = 5

#     scc_pulsed_resonance.main(
#         nv_sig,
#         opti_nv_sig,
#         freq_center,
#         freq_range,
#         num_steps,
#         num_reps,
#         num_runs,
#         uwave_power,
#         uwave_pulse_dur,
#     )


# def do_determine_charge_readout_params(nv_sig):
#     readout_durs = [10e6]
#     readout_durs = [int(el) for el in readout_durs]
#     max_readout_dur = max(readout_durs)

#     readout_powers = [1.0]
#     readout_powers = [round(val, 3) for val in readout_powers]

#     num_reps = 1000

#     determine_charge_readout_params.main(
#         nv_sig,
#         num_reps,
#         readout_powers,
#         max_readout_dur,
#         plot_readout_durs=readout_durs,
#     )


# def do_optimize_magnet_angle(nv_sig):
#     angle_range = [0, 150]
#     num_angle_steps = 6
#     freq_center = 2.87
#     freq_range = 0.200
#     num_freq_steps = 51
#     num_freq_runs = 15

#     # Pulsed
#     uwave_power = 16.5
#     uwave_pulse_dur = 85
#     num_freq_reps = 5000

#     # CW
#     # uwave_power = -5.0
#     # uwave_pulse_dur = None
#     # num_freq_reps = None

#     optimize_magnet_angle.main(
#         nv_sig,
#         angle_range,
#         num_angle_steps,
#         freq_center,
#         freq_range,
#         num_freq_steps,
#         num_freq_reps,
#         num_freq_runs,
#         uwave_power,
#         uwave_pulse_dur,
#     )


def do_pulsed_odmr_pd(nv_sig, freq_center_ghz=2.9098,freq_range_ghz=0.04,num_steps=51,num_reps=2000,num_runs=6,pi_pulse_ns=161.6):
    pulsed_odmr_pd.main(
        nv_sig,
        freq_center_ghz=freq_center_ghz,   # was uwave_freq_ghz; now the CENTER of the sweep
        freq_range_ghz=freq_range_ghz,      # full width: 2.8898 to 2.9298 GHz
        num_steps=num_steps,             # frequency points
        num_reps=num_reps,
        num_runs=num_runs,
        uwave_ind=0,
        uwave_power_dbm=7,        # must be the power your Rabi used
        pi_pulse_ns=pi_pulse_ns,         # put your Rabi pi pulse (ns) here; None = config value
        polarization_ns=2000,
        readout_ns=1000,
        gap_ns=2000,
        trig_trim_ns=0,
        vrange=10.0,
        pd_sign=1.0,
        offset_v=-0.077,
        optimize_between_runs=False,
        do_plot=True,
        do_save=True,
    )

def do_pulsed_odmr_pd_check(nv_sig, uwave_freq_ghz=2.9098,num_reps=2000,pi_pulse_ns=161.6):
    pulsed_odmr_pd.check_readout_windows(
        nv_sig,
        uwave_freq_ghz=uwave_freq_ghz,    # on resonance
        num_reps=num_reps,
        uwave_ind=0,
        uwave_power_dbm=7,
        pi_pulse_ns=pi_pulse_ns,         # same pi pulse as above
        polarization_ns=50000,
        readout_ns=1000,
        gap_ns=0,
        vrange=1.0,
        pd_sign=1.0,
        offset_v=-0.077,
    )





def do_rabi(nv_sig):
    rabi.main(
        nv_sig=nv_sig,
        num_reps=5000,
        num_runs=20, #testing
        min_tau=20,  # ns
        max_tau=500,  # ns (480+min_tau)
        num_steps=25,  # 1 step every ~5-10ns
        uwave_ind=0,
        uwave_freq_ghz=2.9095,#2.8218, #2.820, #2.8513,  # Change to target ms=+1 or ms=-1 transition
        optimize_between_runs=False,  # Set to false to turn off optimize between runs
    )

def do_rabi_pd(nv_sig):
    rabi_pd.main(
        nv_sig,
        num_reps=1000,
        num_runs=5,
        min_tau=0,
        max_tau=500,
        num_steps=51,
        uwave_ind=0,
        uwave_freq_ghz= 2.9098,#2.9090,#2.7613,
        uwave_power_dbm=7,
        polarization_ns=None,
        readout_ns=1000,
        #   readout_ns=300,
        gap_ns=2000,
        tail_ns=2000,
        vrange=10.0,
        pd_sign=1.0,
        offset_v=-0.077,
        uwave_delay_ns=151,
        laser_delay_ns=0,
        optimize_between_runs=False,
        do_plot=True,
        do_save=True,
        align_ns=340,
    )


def do_tisapph_pol_readout_scan(
        nv_sig,
        num_reps=int(1e4),  # per grid point per run
        num_runs=10,
        pol_durations_ns=[500, 1000, 2000, 5000, 10000],  # None -> SPIN_POL from pulse_durations
        readout_durations_ns=[100, 200, 300, 500, 750, 1000, 2000]):
    """Spin contrast vs Ti:Sapph polarization x readout duration, fixed pi pulse.
 
    Like do_rabi, but the roles are swapped: tau is FIXED (pi pulse from
    cryo.py) and pol / readout are SCANNED, so they are given as lists here
    instead of being read from nv_sig.pulse_durations. Set a list to None to
    not scan that axis: it then uses your SPIN_POL / SPIN_READOUT value from
    pulse_durations below, exactly like do_rabi. The dark gaps around the MW
    pulse are fixed at 200 ns, same as rabi.py.
 
    Statistics: ~1% contrast precision needs ~2e4 photons per arm per grid
    point; check the printed ref counts and raise num_reps / num_runs if needed.
    """
    tisapph_pol_readout_scan.main(
        nv_sig,
        num_reps=num_reps,  # per grid point per run
        num_runs=num_runs,
        pol_durations_ns=pol_durations_ns,  # None -> SPIN_POL from pulse_durations
        readout_durations_ns=readout_durations_ns,  # None -> SPIN_READOUT from pulse_durations
        uwave_ind=0,
        uwave_freq_ghz=None,  # None -> cryo.py "frequency" (2.9095 GHz)
        pi_pulse_ns=None,  # None -> cryo.py "pi_pulse" (142.3 -> 142 ns)
        uwave_power_dbm=None,  # None -> cryo.py "uwave_power" (7 dBm). NOTE: do_rabi runs at 10 dBm (confocal_rabi default); use the power the pi pulse was measured at
        pol_laser="laser_TISAPPH",  # e.g. "laser_COBO_520" for green init + Ti:Sapph readout
        readout_laser="laser_TISAPPH",
        tisapph_wavelength_nm=None,  # e.g. 720.0 to set it first; None = leave as is
        shuffle_steps=True,
        optimize_between_runs=False,
    )




def do_tisapph_pol_readout_wl_power_scan(
    nv_sig,
    wavelengths_nm=[720.0, 710.0, 700.0],      # put the one with the least power LAST (plate is calibrated there)
    target_powers_w=[0.5e-3, 1.0e-3, 1.5e-3],  # W, CW toward the dichroic; same list at every wavelength
    num_reps=int(8000),
    num_runs=10,
    pol_durations_ns=[1000, 10000, 100000, 1000000],
    readout_durations_ns=[250, 583, 1150, 2000]):
    tisapph_pol_readout_wl_power.main(
        nv_sig,
        wavelengths_nm=wavelengths_nm,
        target_powers_w=target_powers_w,
        num_reps=num_reps,
        num_runs=num_runs,
        pol_durations_ns=pol_durations_ns,
        readout_durations_ns=readout_durations_ns,
        uwave_ind=0,
        uwave_power_dbm=None,  # None -> cryo.py (7 dBm); use the power your pi pulse was measured at
        pol_laser="laser_TISAPPH",
        readout_laser="laser_TISAPPH",
        relock_every_run=True,
        skip_unreachable=True,
        aom_warmup_s=300,
        # pd_calibration=r"G:\nvdata\pc_cryo\...\<your new PD calibration>.txt",
    )

def do_pulsed_resonance(nv_sig):
    pulsed_resonance.main(
        nv_sig,
        freq_center_ghz=2.869332,#2.869332,#2.8165,#2.83,#2.869332,#2.85,#2.8215,#2.8215,#2.8206,#2.869332, #2.869332,#2.82,#2.8316,#2.8333,
        freq_span_mhz=200,
        num_steps=51,
        num_reps=2000,#20e4,
        num_runs=20,
        uwave_ind=0,
        optimize_between_runs=False,
    )


def do_resonance(nv_sig):
    resonance.main(
        nv_sig,
        freq_center_ghz=2.869332,#2.869332,#2.8165,#2.83,#2.869332,#2.85,#2.8215,#2.8215,#2.8206,#2.869332, #2.869332,#2.82,#2.8316,#2.8333,
        freq_span_mhz=200,
        num_steps=101,
        num_reps=1,#20e4,
        num_runs=50,
        uwave_ind=0,
        optimize_between_runs=False,
    )

def do_resonance_pd(nv_sig):
    resonance_pd.main(
        nv_sig,
        freq_center_ghz=2.9098,#2.9111,#2.869332,#2.9110,#2.869332,#2.832,#2.869332,#2.8165,#2.83,#2.869332,#2.85,#2.8215,#2.8215,#2.8206,#2.869332, #2.869332,#2.82,#2.8316,#2.8333,
        freq_span_mhz=20,
        num_steps=51,
        num_reps=1,#20e4,
        num_runs=10,
        uwave_ind=0,
        optimize_between_runs=False,
    )

    
def do_resonance_pd_scope(nv_sig):
    resonance_pd_scope.main(
        nv_sig,
        freq_center_ghz=2.869332,#2.9110,#2.869332,#2.832,#2.869332,#2.8165,#2.83,#2.869332,#2.85,#2.8215,#2.8215,#2.8206,#2.869332, #2.869332,#2.82,#2.8316,#2.8333,
        freq_span_mhz=600,
        num_steps=101,
        num_reps=1,#20e4,
        num_runs=10,
        uwave_ind=0,
        optimize_between_runs=False,
    )


def do_check_scope_readout(freq):
    resonance_pd_scope.check_readout_windows(
        freq,            # MW frequency to sit at, GHz
        num_reps=200,    # periods to average
        uwave_ind=0,
    )


def do_optimize_green_readout_time(nv_sig):
    """Sweep green readout duration and pick the one that gives the best
    ODMR contrast. Set `freq_center_ghz` / `freq_span_mhz` below so the
    scan window contains exactly one peak.
    """
    optimize_green_readout_time.main(
        nv_sig,
        readout_times_ns=[500,550,600,650,700,750,800,850,900,950,1000,1050,1100],
        # readout_times_ns=[400],
        freq_center_ghz= 2.8197,#2.8316,#2.8513,   # park on peak
        num_reps=int(2e4),
        num_runs=80, #per readout time
        uwave_ind=0,
        optimize_between_runs=False,
    )

def do_SNR_pd(nv_sig):
    scpd.main(
    nv_sig,
    freq_center_ghz=2.9098,   # from your ODMR — must be ON resonance
    num_reps=20000,           # per run
    num_runs=40,
    uwave_ind=0,
    readout_ns=1000,
    window_pad=(0, 0),
)



def do_optimize_apd_gate_width(nv_sig):
    """Sweep APD gate width (holding green readout pulse duration and gate
    delay fixed) and pick the width that maximizes SNR per rep. Set
    laser_on_ns >= max(gate_widths_ns) + gate_delay_ns.
    """
    optimize_apd_gate_width.main(
        nv_sig,
        gate_widths_ns=[550,570,590,610,630,650],
        freq_center_ghz=2.869332,
        laser_on_ns=1000,
        gate_delay_ns=0,
        num_reps=int(20e4),
        num_runs=3,
        uwave_ind=0,
        uwave_power_dbm=10.0,
        pi_pulse_ns=146,
        optimize_between_runs=False,
    )


def do_optimize_transient(nv_sig):
    """Sweep the dark transient gap between the green polarization pulse
    and green readout pulse, and pick the value that maximizes SNR per rep.
    Too short → laser/MW leakage contaminates the measurement.
    Too long  → T1 relaxation decays the spin state before readout.
    """
    optimize_transient.main(
        nv_sig,
        transient_times_ns=[100, 200, 500, 750, 1000, 1500, 2000, 3000, 5000],
        freq_center_ghz=2.869332,
        num_reps=int(20e4),
        num_runs=3,
        uwave_ind=0,
        uwave_power_dbm=10.0,
        pi_pulse_ns=146,
        optimize_between_runs=False,
    )

#region TiSapph Singlet

# def do_tisapph_singlet_scan(nv_sig,wavelength_start_nm=852,wavelength_stop_nm=882):
#     resonance_tisapph_singlet_scan.main(
#         nv_sig,
#         wavelength_start_nm=wavelength_start_nm,
#         wavelength_stop_nm=wavelength_stop_nm,
#         num_steps=60, #100step=0.495nm
#         num_reps=20e4,
#         num_runs=10, 
#         uwave_ind=0,
#         uwave_power_dbm=10.0,
#         probe_ns=1e6,
#         do_plot=True,
#         shuffle=True,
#         settle_s=0.3,#0.3
#         optimize_between_runs=True,
#     )

def do_tisapph_singlet_scan(
    nv_sig,
    wavelength_start_nm=840,
    wavelength_stop_nm=850,
    num_steps=11,
    probe_ns=1e6,
):
    resonance_tisapph_singlet_scan.main(
        nv_sig,
        wavelength_start_nm=wavelength_start_nm,
        wavelength_stop_nm=wavelength_stop_nm,
        num_steps=num_steps,            # 51 = 0.2 nm steps, 105 = 0.1 nm steps
        num_reps=30e4,
        num_runs=5,
        uwave_ind=0,
        uwave_power_dbm=7.0,
        probe_ns=probe_ns,              # 1 ms Ti:sapph probe by default
        do_plot=True,
        shuffle=True,
        settle_s=0.3,
        optimize_between_runs=True,
        track_every_n_steps=1,          # re-track every n steps within a run
        do_offset_control=False,          # NEW
        control_offset=(0.0,0.0), #(-0.026,0.012), #(0.005, 0.012),      # NEW — (dx, dy) in the positioner's native units
        control_coords_key=None,          # NEW — defaults to CoordsKey.PIXEL if None
    )

def do_tisapph_singlet_scan_pd_powerlock(
    nv_sig,
    wavelength_start_nm=850,
    wavelength_stop_nm=880,
    num_steps=16,
    probe_ns=5e3,
    target_power_w=20e-3,          # NEW: power between PBS and dichroic, W
):
    tisapph_singlet_scan_pd_powerlock.main(
        nv_sig,
        wavelength_start_nm=wavelength_start_nm,
        wavelength_stop_nm=wavelength_stop_nm,
        num_steps=num_steps,
        num_reps=25000,
        num_runs=20,
        uwave_ind=0,
        uwave_freq_ghz=2.9098,
        uwave_power_dbm=7,
        probe_ns=probe_ns,
        readout_ns=1000,
        pol_ns=None,
        pre_ns=5000,
        post_ns=10000,
        trig_trim_ns=0,
        gap_ns=5000,
        do_plot=True,
        shuffle=True,
        settle_s=1.0,              # CHANGED from 0.3
        # ---- PD / DAQ ----
        vrange=0.1,
        srate=1_000_000,
        offset_v=0.0,
        pd_sign=None,
        digitizer=None,
        reps_per_arm=None,
        max_samples_per_arm=12_000,
        baseline_mode="tail",
        window_override=None,
        prime_reps=32,
        check_edges="first",
        metric_mode="pooled",
        alt_mode=4,
        # ---- power lock ----
        target_power_w=target_power_w,     # NEW, required
        lock_tolerance=0.01,               # optional: 1 % of target
        lock_readings=5,                   # optional: readings per plate angle
        pm_average_count=50,               # optional: samples per meter reading
        check_power_after=True,            # optional: re-read power after each point
    )


def do_tisapph_counts_power(
        nv_sig,
        wavelength_nm=720,
        target_powers_w=10.0,
        count_time_s=120,
        aom_warmup_s=300,
):
    tisapph_counts_power.main(
        nv_sig,
        wavelength_nm=wavelength_nm,
        target_powers_w=target_powers_w,
        count_time_s=count_time_s,
        aom_warmup_s=aom_warmup_s,
    )


def do_tisapph_PLE(
    nv_sig,
    wavelengths_nm=850,
    num_reps=16,
    num_runs=1,
    target_power_w=20e-3,          # NEW: power between PBS and dichroic, W
):
    tisapph_PLE.main(
            nv_sig,
            wavelengths_nm=wavelengths_nm,
            target_power_w=target_power_w,
            num_reps=num_reps,
            num_runs=num_runs,                   # everything below is keyword-only
            readout_ns=tisapph_PLE.DEFAULT_READOUT_NS,
            dark_ns=None,
            post_ns=tisapph_PLE.DEFAULT_POST_NS,
            skip_ns=tisapph_PLE.DEFAULT_SKIP_NS,
            srate=None,
            vrange=0.1,
            pd_sign=1.0,
            mains_hz=60.0,
            scan_order="shuffle",
            meter_after_aom=True,
            tisapph_channel=None,
            settle_s=1.0,
            dark_wait_s=tisapph_PLE.DARK_WAIT_S,
            tolerance=0.01,
            readings_per_step=5,
            num_power_readings=5,
            average_count=20,
            recalibrate_every=None,
            min_power_w=10e-9,
            leak_calibration=(tisapph_PLE.tpl.LEAK_CAL_INPUT, tisapph_PLE.tpl.LEAK_CAL_LEAK),
            leak_smooth_nm=tisapph_PLE.tpl.LEAK_SMOOTH_NM,
            check_power_after=True,
            optimize_between_runs=False,
            verify_triggers=True,
            do_plot=True,
    )







def do_tisapph_singlet_scan_pd(
    nv_sig,
    wavelength_start_nm=850,
    wavelength_stop_nm=880,
    num_steps=16,
    probe_ns=5e3,
):
    resonance_tisapph_singlet_scan_pd.main(
        nv_sig,
        wavelength_start_nm = wavelength_start_nm,
        wavelength_stop_nm = wavelength_stop_nm,
        num_steps=num_steps,
        num_reps=100_000,
        num_runs=16,
        uwave_ind=0,
        uwave_freq_ghz=2.8311,
        uwave_power_dbm=7,
        probe_ns=probe_ns,
        readout_ns=1000,
        pol_ns=None,
        pre_ns=5000,
        post_ns=10000,
        trig_trim_ns=0,
        gap_ns=0,
        do_plot=True,
        shuffle=True,
        settle_s=0.3,
        # ---- PD / DAQ ----
        vrange=1.0,
        srate=1_000_000,
        offset_v=0.0,
        pd_sign=None,
        digitizer=None,
        reps_per_arm=None,
        max_samples_per_arm=12_000,
        baseline_mode="tail",
        window_override=None,
        prime_reps=32,
        check_edges="first",
        metric_mode="pooled",  
        alt_mode=4,     
    )
def do_stationary_count_pd(nv_sig, disable_opt=None):
    run_time = 60 * 10**9  # ns, width of the rolling plot window
    confocal_stationary_count_Tisapph_pd.main(
        nv_sig,
        run_time,
        daq_visa_address="TCPIP0::192.168.0.131::inst0::INSTR",
        pd_saturation_V=10.0,  # your detector's maximum output
        disable_opt=disable_opt,
    )

def do_tisapph_singlet_probe_sweep_check(nv_sig):
    """30 s. Run ONCE before the sweep.

    Confirms the DAQ trigger model re-arms at probe_ns = 0, where gate spacing
    bottoms out near 18 us instead of the 1 ms the wavelength scans ran at.
    If edges are dropped, floor the probe list above the shortest value that works.
    """
    resonance_tisapph_singlet_scan_pd.check_gate_timing(
        nv_sig,
        uwave_ind=0,
        num_reps=20,
        probe_ns=0,
        readout_ns=1000,
        pol_ns=None,
        pre_ns=5000,
        post_ns=10000,
        trig_trim_ns=0,
        gap_ns=1000,
        vrange=1.0,
        srate=1_000_000,
        uwave_freq_ghz=2.8311,
        uwave_power_dbm=7.0,
        do_plot=True,
    )


def do_tisapph_singlet_probe_sweep(
    nv_sig,
    wavelength_nm=858.0,
    num_cycles=30,
    num_reps=10_000,
    probe_ns_list=(0, 50_000, 100_000, 200_000, 350_000, 500_000,
               1_000_000, 2_000_000, 3_000_000, 5_000_000, 8_000_000),
    frozen=None,
):
    """Ti:sapph probe-duration sweep at one fixed wavelength.

    Points are placed for T1 ~ 3.4 ms: the null at 0, then 0.5-8 ms to
    bracket the predicted ~3.8 ms peak. Sub-300 us points are omitted --
    the model predicts <0.03 pp there against ~0.3 pp noise.
    """
    sweep = resonance_tisapph_singlet_probe_sweep_pd

    probes = sweep.build_probe_list_ns(probe_ns_list=list(probe_ns_list))

    if frozen is None:
        frozen = sweep.freeze_windows(
            nv_sig,
            wavelength_nm=wavelength_nm,
            probe_ns=int(probes.max()),
            uwave_ind=0,
            readout_ns=1000,
            pol_ns=None,
            pre_ns=5000,
            post_ns=10000,
            gap_ns=1000,
            trig_trim_ns=0,
            vrange=1.0,
            srate=1_000_000,
            pd_sign=None,
            digitizer=None,
            prime_reps=32,
            baseline_mode="tail",
        )

    raw = sweep.sweep_probe_ns(
        nv_sig,
        wavelength_nm=wavelength_nm,
        probe_list_ns=probes,
        num_reps=num_reps,
        num_cycles=num_cycles,
        uwave_ind=0,
        uwave_freq_ghz=2.8311,
        uwave_power_dbm=7.0,
        readout_ns=1000,
        pol_ns=None,
        pre_ns=5000,
        post_ns=10000,
        gap_ns=1000,
        trig_trim_ns=0,
        vrange=1.0,
        srate=1_000_000,
        pd_sign=None,
        digitizer=None,
        baseline_mode="tail",
        frozen=frozen,
        settle_s=0.3,
        do_plot=True,
        do_save=True,
        metric_mode="per_run",
    )
    return raw, frozen

def do_tisapph_duration_scan(nv_sig):
    tisapph_duration_scan.main(
        nv_sig,
        wavelength_nm=850.0,  # fixed candidate wavelength -- edit as needed
        probe_durations_ns=np.logspace(3, 6, 5).astype(np.int64),  # 100 ns .. 1 ms, log-spaced
        num_reps=30e4,
        num_runs=5,
        uwave_ind=0,
        uwave_power_dbm=7.0,
        do_plot=True,
        shuffle=False,
        settle_s=0.3,
        optimize_between_runs=True,
    )

 


def do_tisapph_singlet_scan_loop(
        nv_sig, wavelength_start_nm=852, wavelength_stop_nm=882, step_nm=10):
    tool_belt.init_safe_stop()
    seg_start = wavelength_start_nm
    seg_idx=1
    while seg_start<wavelength_stop_nm:
        if tool_belt.safe_stop():
            break
        seg_stop=min(seg_start+step_nm,wavelength_stop_nm)
        print(f"TiSapph singlet scan segment {seg_idx}: {seg_start}-{seg_stop} nm")
        Delta=seg_stop-seg_start
        for i in range(seg_idx):
            do_tisapph_singlet_scan(nv_sig, wavelength_start_nm=seg_start,wavelength_stop_nm=seg_stop)
        seg_start=seg_stop
        seg_idx+=1




def do_drift_loop_monitor(nv_sig, total_duration_s=8 * 3600, pause_between_s=5*60):
       nv_sig_loop = copy.deepcopy(nv_sig)
       nv_sig_loop.expected_counts = None
       confocal_drift_loop_monitor.main(
           nv_sig_loop,
           total_duration_s=total_duration_s,
           pause_between_s=pause_between_s,
       )

# def do_odmr_tisapph_short(nv_sig):
#     odmr_tisapph_short.main(
#         nv_sig,
#         freq_center_ghz=2.87,
#         freq_span_mhz=200.0,
#         num_steps=30,
#         num_reps=int(20e4),
#         num_runs=10,
#         uwave_ind=0,
#         probe_ns=100e3,
#         optimize_between_runs=True,
#     )

# def do_test_simple_spin_contrast(nv_sig):
#     test_simple_spin_contrast.main(
#     nv_sig,
#     uwave_freq_ghz=2.8214,
#     num_reps=200000,
#     num_runs=10,
#     uwave_ind=0,
#     optimize_between_runs=True,
#     do_plot=True,
# )


def do_optimize_green_power(nv_sig):
    """Sweep green-laser power (and optionally readout duration) and measure
    spin-readout SNR at each point. The optimal power is where SNR per rep
    peaks; change the sweep range to find it, then fine-tune.

    Microwave settings (freq, power, pi_pulse) override the VirtualSigGens
    config for this run only; laser power is restored on exit.
    """
    optimize_green_power.main(
        nv_sig,
        # powers_mW=np.linspace(0.05, 5.0, 10),
        powers_mW=[1, 2, 3, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8, 9, 10, 15, 20, 25],
        readout_times_ns=[610],
        num_reps=int(1e6),
        num_runs=5, #test
        uwave_ind=0,
        uwave_freq_ghz=2.8200,
        uwave_power_dbm=10.0,
        pi_pulse_ns=96.4,
        laser_name="laser_COBO_520",
        settle_time=5,
        optimize_between_runs=True,
        optimize_every_n_powers=16,
        randomize_power_order=True,
        do_plot=True,
    )

def do_optimize_tisapph_power(nv_sig):
    """Sweep Ti:Sapph power at one wavelength (and optionally readout duration)
    and measure spin-readout SNR at each point. Power is set with
    HwpPowerLock.set_power after one plate calibration at the start, which
    briefly passes full transmission. Targets the plate can't reach are
    skipped; the plot uses the power the lock actually reached.

    Microwave settings (freq, power, pi_pulse) override the VirtualSigGens
    config for this run only; the plate is left at the last power on exit.
    """
    optimize_tisapph_power.main(
        nv_sig,
        wavelength_nm=722.0,
        # Targets between the PBS and the dichroic, in mW. The reachable
        # range is printed after the plate calibration.
        powers_mW=[1, 2, 3, 4, 5, 6, 7, 8, 9],
        readout_times_ns=[610],
        num_reps=int(1e6),
        num_runs=5,
        uwave_ind=0,
        uwave_freq_ghz=2.8200,
        uwave_power_dbm=10.0,
        pi_pulse_ns=96.4,
        lock_tolerance=0.01,
        wavelength_settle_s=5,
        optimize_between_runs=True,
        optimize_every_n_powers=16,
        randomize_power_order=True,
        do_plot=True,
    )


def do_tisapph_readout_delay(nv_sig):
    """Sweep the dark gap between Ti:sapph turn-OFF and the readout window
    opening, with no microwaves. Two gates per rep:

        gate 0 = reference: green readout only (TiSapph OFF)
        gate 1 = signal:    TiSapph ON for tisapph_ns, then dark gap of
                            delay_ns, then readout

    Use this to characterize how long after the Ti:sapph turns off the NV
    is still emitting extra fluorescence — i.e. the decay time of the
    Ti:sapph-induced response. Expect counts to start high at delay=0 and
    settle to the green-only baseline at long delays.
    """
    tisapph_readout_delay.main(
        nv_sig,
        tisapph_ns=2e3, 
        delay_ns=2e3,       # fixed TiSapph pulse duration (ns)
        min_sweep_ns=0,
        max_sweep_ns=5e3,       # zoom into the sub-µs decay first
        num_steps=50,
        num_reps=5000,
        num_runs=10,
        log_spaced=False,         # try True for ns -> µs range
        optimize_between_runs=False,
    )

def do_optimize_spin_readout(
    nv_sig,
    # --- Which routines to run ---
    do_green_power=False,
    do_readout_time=True,
    do_apd_gate_width=False,
    do_transient=False,
    # --- Shared microwave params ---
    freq_center_ghz=2.869332,
    uwave_power_dbm=10.0,
    pi_pulse_ns=146,
    uwave_ind=0,
    # --- Shared acquisition ---
    num_reps=int(20e4),
    num_runs=3,
    optimize_between_runs=False,
    # --- Green power routine ---
    powers_mW=None,
    power_readout_times_ns=None,
    laser_name="laser_COBO_520",
    settle_time=0.2,
    # --- Readout time routine ---
    readout_times_ns=None,
    # --- APD gate width routine ---
    gate_widths_ns=None,
    laser_on_ns=1000,
    gate_delay_ns=0,
    # --- Transient routine ---
    transient_times_ns=None,
):
    """Unified entry point for the four SNR-based spin-readout optimization
    routines. Toggle each on/off with the do_* flags; shared microwave and
    acquisition parameters are set once. Routine-specific sweep ranges use
    sensible defaults when left as None.

    Routines run in order: green power -> readout time -> APD gate -> transient.
    """
    if powers_mW is None:
        powers_mW = np.linspace(0.1, 5.0, 10)
    if power_readout_times_ns is None:
        power_readout_times_ns = [300, 500, 1000]
    if readout_times_ns is None:
        readout_times_ns = [200, 250, 300, 350, 400, 450, 500, 550]
    if gate_widths_ns is None:
        gate_widths_ns = [50, 100, 150, 200, 300, 400, 500, 700, 1000]
    if transient_times_ns is None:
        transient_times_ns = [100, 200, 500, 750, 1000, 1500, 2000, 3000, 5000]

    selected = any([do_green_power, do_readout_time, do_apd_gate_width, do_transient])
    if not selected:
        print("No optimization routines selected. Set at least one do_* flag to True.")
        return

    # 1. Green power
    if do_green_power:
        print("\n" + "#" * 72)
        print("# OPTIMIZE GREEN POWER")
        print("#" * 72)
        optimize_green_power.main(
            nv_sig,
            powers_mW=powers_mW,
            readout_times_ns=power_readout_times_ns,
            num_reps=num_reps,
            uwave_ind=uwave_ind,
            uwave_freq_ghz=freq_center_ghz,
            uwave_power_dbm=uwave_power_dbm,
            pi_pulse_ns=pi_pulse_ns,
            laser_name=laser_name,
            settle_time=settle_time,
            do_plot=True,
        )

    # 2. Readout time
    if do_readout_time:
        print("\n" + "#" * 72)
        print("# OPTIMIZE GREEN READOUT TIME")
        print("#" * 72)
        optimize_green_readout_time.main(
            nv_sig,
            readout_times_ns=readout_times_ns,
            freq_center_ghz=freq_center_ghz,
            num_reps=num_reps,
            num_runs=num_runs,
            uwave_ind=uwave_ind,
            uwave_power_dbm=uwave_power_dbm,
            pi_pulse_ns=pi_pulse_ns,
            optimize_between_runs=optimize_between_runs,
        )

    # 3. APD gate width
    if do_apd_gate_width:
        print("\n" + "#" * 72)
        print("# OPTIMIZE APD GATE WIDTH")
        print("#" * 72)
        optimize_apd_gate_width.main(
            nv_sig,
            gate_widths_ns=gate_widths_ns,
            freq_center_ghz=freq_center_ghz,
            laser_on_ns=laser_on_ns,
            gate_delay_ns=gate_delay_ns,
            num_reps=num_reps,
            num_runs=num_runs,
            uwave_ind=uwave_ind,
            uwave_power_dbm=uwave_power_dbm,
            pi_pulse_ns=pi_pulse_ns,
            optimize_between_runs=optimize_between_runs,
        )

    # 4. Transient dark gap
    if do_transient:
        print("\n" + "#" * 72)
        print("# OPTIMIZE TRANSIENT DARK GAP")
        print("#" * 72)
        optimize_transient.main(
            nv_sig,
            transient_times_ns=transient_times_ns,
            freq_center_ghz=freq_center_ghz,
            num_reps=num_reps,
            num_runs=num_runs,
            uwave_ind=uwave_ind,
            uwave_power_dbm=uwave_power_dbm,
            pi_pulse_ns=pi_pulse_ns,
            optimize_between_runs=optimize_between_runs,
        )

    print("\n" + "#" * 72)
    print("# SPIN READOUT OPTIMIZATION COMPLETE")
    print("#" * 72)


#  def do_determine_standard_readout_params(nv_sig)
    
def do_t1(nv_sig):
    """
    Measure the longitudinal spin-relaxation time T1 of a single NV.
 
    Sequence (t1.py):
        gate 0 = reference  — polarize → readout immediately (ms=0 fluorescence)
        gate 1 = signal     — polarize → dark wait τ → readout
 
    norm(τ) = sig/ref decays as  A·exp(−τ/T1) + C
    T1 is fit at the end and printed + stored in proc_data['t1_fit'].
 
    Key parameters to tune
    ----------------------
    tau_min_ns  : shortest dark wait — keep ≥ 100 ns to stay outside laser transients
    tau_max_ns  : longest dark wait — set to ≥ 3×T1 (NV T1 at cryo ≈ 1–6 ms)
    num_steps   : 30 log-spaced points gives a clean decay curve
    num_reps    : 50 000–200 000 for decent SNR per step
    num_runs    : 3–10 for averaging; drift-compensation runs between each
    log_scale   : True  (strongly recommended — T1 dynamics span decades)
    """
    t1.main(
        nv_sig=nv_sig,
        num_reps=int(5e4),          # repetitions per tau per run
        num_runs=3,                  # averaged runs (drift-compensated between)
        tau_min_ns=100,              # ns  — shortest dark wait
        tau_max_ns=5_000_000,        # ns  — 5 ms, well past cryo NV T1
        num_steps=30,                # log-spaced tau points
        log_scale=True,              # log sweep (set False for linear)
        optimize_between_runs=True,  # compensate drift between runs
    )


# def do_t1_dq(nv_sig):
#     # T1 experiment parameters, formatted:
#     [[init state, read state], relaxation_time_range, num_steps, num_reps]
#     num_runs = 500
#     num_reps = 1000
#     num_steps = 12
#     min_tau = 10e3
#     max_tau_omega = int(18e6)
#     max_tau_gamma = int(8.5e6)
#     # fmt: off
#     t1_exp_array = np.array(
#         [[[States.ZERO, States.HIGH], [min_tau, max_tau_omega], num_steps, num_reps, num_runs],
#         [[States.ZERO, States.ZERO], [min_tau, max_tau_omega], num_steps, num_reps, num_runs],
#         [[States.ZERO, States.HIGH], [min_tau, max_tau_omega // 3], num_steps, num_reps, num_runs],
#         [[States.ZERO, States.ZERO], [min_tau, max_tau_omega // 3], num_steps, num_reps, num_runs],
#         [[States.LOW, States.HIGH], [min_tau, max_tau_gamma], num_steps, num_reps, num_runs],
#         [[States.LOW, States.LOW], [min_tau, max_tau_gamma], num_steps, num_reps, num_runs],
#         [[States.LOW, States.HIGH], [min_tau, max_tau_gamma // 3], num_steps, num_reps, num_runs],
#         [[States.LOW, States.LOW], [min_tau, max_tau_gamma // 3], num_steps, num_reps, num_runs]],
#         dtype=object,
#     )
#     # fmt: on

#     t1_dq_main.main(nv_sig, t1_exp_array, num_runs)


# def do_ramsey(nv_sig):
#     detuning = 2.5  # MHz
#     precession_time_range = [0, 4 * 10**3]
#     num_steps = 151
#     num_reps = 3 * 10**5
#     num_runs = 1

#     ramsey.main(
#         nv_sig,
#         detuning,
#         precession_time_range,
#         num_steps,
#         num_reps,
#         num_runs,
#     )


# def do_spin_echo(nv_sig):
#     # T2* in nanodiamond NVs is just a couple us at 300 K
#     # In bulk it"s more like 100 us at 300 K
#     max_time = 120  # us
#     num_steps = max_time  # 1 point per us
#     precession_time_range = [1e3, max_time * 10**3]
#     num_reps = 4e3
#     num_runs = 20

#     state = States.LOW

#     angle = spin_echo.main(
#         nv_sig,
#         precession_time_range,
#         num_steps,
#         num_reps,
#         num_runs,
#         state,
#     )
#     return angle

def do_pulse_gen_constant(digital_channels=(3,), analog0=None, analog1=None):
    pulse_gen = tool_belt.get_server_pulse_streamer()
    # Build args for the LabRAD setting
    digital_channels = [int(ch) for ch in digital_channels]

    analog_channels = []
    analog_voltages = []
    if analog0 is not None:
        analog_channels.append(0)
        analog_voltages.append(float(analog0))
    if analog1 is not None:
        analog_channels.append(1)
        analog_voltages.append(float(analog1))

    # Turn on constant outputs
    pulse_gen.constant(digital_channels, analog_channels, analog_voltages)

    try:
        input("Constant state applied. Press Enter to stop...")
    finally:
        # Safest cleanup: forces final + sets everything off
        pulse_gen.reset()

def do_pulse_gen_square_wave(period, digital_channels=(3,), analog0=None, analog1=None):
    pulse_gen = tool_belt.get_server_pulse_streamer()

    # Digital channels
    digital_channels = [int(ch) for ch in digital_channels]

    # Analog channels
    analog_channels = []
    analog_voltages = []
    if analog0 is not None:
        analog_channels.append(0)
        analog_voltages.append(float(analog0))
    if analog1 is not None:
        analog_channels.append(1)
        analog_voltages.append(float(analog1))

    # Start square wave
    pulse_gen.square_wave(digital_channels, analog_channels, analog_voltages, period)

    try:
        input("Square wave running. Press Enter to stop...")
    finally:
        pulse_gen.reset()
        
def piezo_pest():
    cxn = labrad.connect()
    s = cxn.pos_z_PI_pifoc
    voltages_to_write = np.linspace(1, 4, 5)
    for v in voltages_to_write:
        s.write_z(v)
        time.sleep(2)


def get_sample_name() -> str:
    sample ="DenseNV"# "DenseNV" #"Wu"  # lovelace
    return sample


def do_constant_ac(digital_channels=(4,), analog0=None, analog1=None):
    cxn = common.labrad_connect()
    sig_gen = cxn.sig_gen_STAN_sg394_3
    pulse_gen = tool_belt.get_server_pulse_streamer()
    # Build args for the LabRAD setting
    digital_channels = [int(ch) for ch in digital_channels]

    analog_channels = []
    analog_voltages = []
    if analog0 is not None:
        analog_channels.append(0)
        analog_voltages.append(float(analog0))
    if analog1 is not None:
        analog_channels.append(1)
        analog_voltages.append(float(analog1))

    # Microwave test
    amp = 1.0
    sig_gen.set_amp(amp)  # 12
    sig_gen.set_freq(1.0)  # Ghz
    sig_gen.uwave_on()
    # Turn on constant outputs
    pulse_gen.constant(digital_channels, analog_channels, analog_voltages)
    try:
        input("Constant state applied. Press Enter to stop...")
    finally:
        # Safest cleanup: forces final + sets everything off
        pulse_gen.reset()
    # input("Press enter to stop...")
    # pulse_gen.reset()


def do_tisapph_constant_wavelength(wavelength_nm=780.0):
    cxn = common.labrad_connect()
    tisapph = cxn.tisapph_m2_solstis

    try:
        current_wavelength = tisapph.get_wavelength_nm()
        print(f"Current wavelength: {current_wavelength:.6f} nm")

        print(f"Setting wavelength to {wavelength_nm:.6f} nm...")
        tisapph.set_wavelength_nm(wavelength_nm)

        time.sleep(1.0)

        new_wavelength = tisapph.get_wavelength_nm()
        print(f"Updated wavelength: {new_wavelength:.6f} nm")

        input("Ti:Sapph wavelength set. Press Enter to finish...")

    finally:
        # No hard reset here unless you really want it
        pass

# def do_find_apd_gate_overlap(nv_sig):
#     """Sweep APD gate delay; find where counts match nv_sig.expected_counts."""
#     TOLERANCE = 0.10       # +/- band around expected_counts
#     ALLOW_OVERLAP = True  # True to probe negative delays (APD inside laser pulse)

#     # Stay just inside the pre-laser dark region: gate_delay < -(laser_on + gate_width)
#     # is entirely before the laser turns on and contributes no signal.
#     delay_min_ns = -(LASER_ON_NS + 100) if ALLOW_OVERLAP else 0
#     num_steps = 45 if ALLOW_OVERLAP else 21

#     find_apd_gate_overlap.main(
#         nv_sig,
#         num_reps=int(2e5),
#         num_runs=3,
#         delay_min_ns=delay_min_ns,
#         delay_max_ns=500,
#         num_steps=num_steps,
#         laser_on_ns=LASER_ON_NS,
#         gate_width_ns=300,
#         laser_vkey=VirtualLaserKey.SPIN_READOUT,
#         tolerance=TOLERANCE,
#         allow_overlap=ALLOW_OVERLAP,
#     )


if __name__ == "__main__":
    ### Shared parameters

    green_laser = "laser_COBO_520"
    # yellow_laser = "laserglow_589"
    # red_laser = "cobolt_638"

    # fmt: off
    # lovelace"
    # nv_sig = {
    #     "coords": [0.240, -0.426, 1], "name": "{}-nv8_2022_11_14".format(sample_name),
    #     "disable_opt": False, "disable_z_opt": True, "expected_count_rate": 13,

    #     "imaging_laser": green_laser, "imaging_laser_filter": "nd_0", "imaging_readout_dur": 1e7,
    #     "spin_laser": green_laser, "spin_laser_filter": "nd_0", "spin_pol_dur": 2e3, "spin_readout_dur": 440,

    #     "nv-_reionization_laser": green_laser, "nv-_reionization_dur": 1e6, "nv-_reionization_laser_filter": "nd_1.0",
    #     "nv-_prep_laser": green_laser, "nv-_prep_laser_dur": 1e6, "nv-_prep_laser_filter": "nd_0",
    #     "nv0_ionization_laser": red_laser, "nv0_ionization_dur": 75, "nv0_prep_laser": red_laser, "nv0_prep_laser_dur": 75,
    #     "spin_shelf_laser": yellow_laser, "spin_shelf_dur": 0, "spin_shelf_laser_power": 1.0,
    #     "initialize_laser": green_laser, "initialize_dur": 1e4,
    #     "charge_readout_laser": yellow_laser, "charge_readout_dur": 100e6, "charge_readout_laser_power": 1.0,

    #     "collection_filter": None, "magnet_angle": None,
    #     "resonance_LOW": 2.878, "rabi_LOW": 400, "uwave_power_LOW": 16.5,
    #     "resonance_HIGH": 2.882, "rabi_HIGH": 400, "uwave_power_HIGH": 16.5,
    #     }
    # fmt: on
    #region Position
    # coords: SAMPLE (piezo) xyz
    # current step rate: 30.0V XY
    # current step rate: 40.0V Z (atto)
    sample_xy = [0, 0]  # piezo XY voltage input (1.0=1V) (coordinates)
    # coord_z = 5.9856
    coord_z = 6.1 #3.3#.0 #5.0#6.6 #5.335# the layer of the measured NV# 5.2683+1.5 # 5.16+1.25#6.0151 #4.5291+1.25 #4.8925+1.25  # atto=rel (set to 0 between measurements) PI=absolute, start at 4.00V for lovelace, minimum step size = 0.005
    # coord_z = 5.3232  #a New peak after realigning the coleection path
    # pixel_xy = [0.014,0.019]  
    pixel_xy = [0.00, 0.00] #NV1 Deep layer

    #BACKGROUND CORDINATE[-0.005, -0.023] 
    #BACKGROUND CORDINATE[0.005, 0.012] deeper layer
    # return
    nv_sig = NVSig(
        name=f"({get_sample_name()})",
        coords={
            CoordsKey.SAMPLE: sample_xy,
            CoordsKey.Z: coord_z,
            CoordsKey.PIXEL: pixel_xy,  # galvo
        },
        disable_opt=False,
        disable_z_opt=True,
        # expected_counts=13,
        pulse_durations={
            VirtualLaserKey.IMAGING: int(10e6),  # readout is in ns (5e6 = 5ms)
            VirtualLaserKey.SPIN_READOUT: int(2000), #Pulsed: int(610) #CW=int(10e6),10ms # readout is in ns (5e6 = 5ms)
            VirtualLaserKey.SPIN_POL: 1000000,
            VirtualLaserKey.SINGLET_DRIVE: 1e6,  # placeholder
        },
    )
    nv_sig.expected_counts = None
    # nv_sig.expected_counts = 120 
    # nv_sig.expected_counts = 385 #8mW

    # cxn = labrad.connect()
    # s = cxn.pos_z_PI_pifocss
    # print(sorted(s.settings.keys()))
    # sys.exit()
    # endregion
    ### Routines to execute

    try:
        tool_belt.init_safe_stop()
        # pos.set_drift([0.0, 0.0, 0.0])  # Reset drift to clean state
        # drift = tool_belt.get_drift()
        # tool_belt.set_drift([0.0, 0.0, drift[2]])  # Keep z
        # tool_belt.set_drifts([drift[0], drift[1], 0.0])  # Keep xy

        # print("PIXEL coords going to galvo:", nv_sig.coords[CoordsKey.PIXEL])
        # print("SAMPLE coords going to piezo:", nv_sig.coords[CoordsKey.SAMPLE])
        # pos.set_xyz_on_nv(nv_sig)  # Leave this line out when calibrating z
        pos.set_xyz_on_nv(nv_sig)  # Leave this line out when calibrating z

        # region Pulse Gen
        # do_pulse_gen_constant()
        # do_pulse_gen_constant(digital_channels=(3,))
        # do_pulse_gen_constant(digital_channels=(5,))
        # do_tisapph_constant_wavelength(wavelength_nm=780.0)
        # do_pulse_gen_square_wave(10000, digital_channels=(3,))
        # do_constant_ac()
        # do_pulse_gen_constant(digital_channels=(4,), analog0=None, analog1=None)
        # do_pulse_gen_constant(digital_channels=(5,))


        # # # Manually set Z reference to current position
        # piezo = pos.get_positioner_server(CoordsKey.Z)
        # # print(piezo.get_z_position())
        # piezo.set_z_reference()

        # region 1D scan + Calibrate
        # do_calibrate_z_axis(nv_sig)
        # do_z_scan_1d(nv_sig)
        # endregion 1D scan + Calibrate
        # do_image_sample_zoom(nv_sig)
        # region 2D scan (x galvo, z piezo)
        # # do_2D_xz_scan(nv_sig)
        # z_range = np.linspace(4.8,5.7,30)
        # for z in z_range:
            # nv_sig.coords[CoordsKey.Z] = z
            # pos.set_xyz_on_nv(nv_sig)
            # do_image_sample(nv_sig)
        # do_image_sample(nv_sig)
        # do_2D_xz_scan(nv_sig)

        # endregion 2D scan

        # region Image / 3D scan
    
        # do_z_scan_3d(nv_sig) # (xy gavo, z piezo)
        # do_image_sample_zoom(nv_sig)
        # do_image_sample(nv_sig)
        # do_image_sample(nv_sig, nv_minus_initialization=True)
        # do_image_sample_zoom(nv_sig, nv_minus_initialization=True)
        # end region Image sample
        #
        # region Optimize
        # do_optimize_z_PI(nv_sig, voltage_start=1.0, voltage_end=6.5, step_size=0.020) #must be between 1-9V
        # do_optimize_z_PI_pd(nv_sig, voltage_start=2.5, voltage_end= 5.5, step_size=0.02)   
        # do_optimize_z_atto(nv_sig) # z position optimize atto
        # do_optimize_xy(nv_sig, num_steps=8, scan_range=0.008) #xy galvo optimize but it works :)
        # do_optimize_xy_loop(nv_sig, num_iterations=3, num_steps=16, scan_range=0.008)

        ## test: timing drift compensation
        # t0 = time.time()
        # targeting.compensate_for_drift(nv_sig, no_crash=True)
        # print(f"compensate_for_drift took {time.time()-t0:.2f} s")

        # do_compensate_for_drift(nv_sig)
        # do_optimize_galvo(nv_sig) # optimize xy for drift
        # do_optimize_z(nv_sig) # optimize z for drift
        # do_green_optimize_loop(nv_sig, num_iterations=3)  # Optimize before resonance scans to ensure we're on target

        #Optimize seq. parameters 
        # do_optimize_green_power(nv_sig)
        # do_optimize_green_readout_time(nv_sig)
        # do_optimize_tisapph_power(nv_sig)
        # do_find_apd_gate_overlap(nv_sig)
        # endregion Optimize

        # region Stationary count
        # do_stationary_count(nv_sig, disable_opt=True) #Note there is a slow response time w/ the APD
        # do_stationary_count_Tisapph(nv_sig, disable_opt=True)
        # do_stationary_count(nv_sig, disable_opt=True, nv_minus_initialization=True)
        # do_stationary_count(nv_sig, disable_opt=True, nv_zero_initialization=True)
        # do_stationary_count_pd(nv_sig)
        # endregion Stationary 
        # do_resonance(nv_sig)
        do_rabi(nv_sig)
        # do_rabi_pd(nv_sig)
        # do_SNR_pd(nv_sig)
        # do_drift_loop_monitor(nv_sig, total_duration_s=8 * 3600)
        # do_rabi(nv_sig)
        # try:
        #     tool_belt.init_safe_stop()
        #     pos.set_xyz_on_nv(nv_sig)

            # do_rabi(nv_sig)

        # except Exception as exc:
        #     tool_belt.traceback.print_exc()
        #     raise exc
        # finally:
        #     tool_belt.reset_cfm()
        #     tool_belt.reset_safe_stop()
        #     kpl.show(block=True)
        
        
        # for i in range(3):
        # do_resonance(nv_sig)
        #     do_green_optimize_loop(nv_sig, num_iterations=1)
        #     print(f"Completed resonance scan {i+1}/3, optimizing Z and galvo before next scan")
        #     do_green_optimize_loop(nv_sig, num_iterations=2)  # Optimsize after each resonance scan to keep on target

        # do_resonance_state(nv_sig , States.LOW)
        # do_resonance_state(nv_sig, States.HIGH)
        # do_pulsed_resonance(nv_sig, 2.87, 0.200)
        # do_pulsed_re2.sonance_state(nv_sig, States.LOW)
        # do_pulsed_resonance_state(nv_sig, States.HIGH)
        
        #TiSapph Scans
        # do_tisapph_pol_readout_scan(nv_sig, num_reps=int(8000),num_runs=35, pol_durations_ns=np.geomspace(1,2000000,12),readout_durations_ns=[150,250,583,867,1150,1433,1717,2000])
        # do_tisapph_pol_readout_scan(nv_sig, num_reps=int(8000),num_runs=25, pol_durations_ns=np.geomspace(1,2000000,12),readout_durations_ns=[583,867,1150,1433,1717,2000])        
        # do_tisapph_counts_power(nv_sig, wavelength_nm=np.arange(696.0,697.0,0.02), target_powers_w=np.linspace(0.05e-3, 1.2e-3,13), count_time_s=5, aom_warmup_s=60)
        # do_tisapph_PLE(nv_sig, wavelengths_nm=[715,720,730], num_reps=1000, num_runs=10, target_power_w=5e-3)
        # do_tisapph_singlet_scan_loop(nv_sig, wavelength_start_nm=852, wavelength_stop_nm=882, step_nm=10)
        # do_tisapph_singlet_scan(nv_sig)
        # do_tisapph_duration_scan_singlet_pd(nv_sig, wavelength_nm=720.0, probe_list_ns=np.geomspace(1, 1e6, num=31),num_reps=25000, num_cycles=20)
        # do_tisapph_singlet_scan_pd_powerlock(nv_sig,wavelength_start_nm=720.0,wavelength_stop_nm=760.0,num_steps=5,probe_ns=1e5,target_power_w=10e-3)
        # do_tisapph_singlet_scan_pd(nv_sig, wavelength_start_nm=720.0, wavelength_stop_nm=780.0, num_steps=20)
        # do_tisapph_singlet_scan_pd(nv_sig, wavelength_start_nm=862.0, wavelength_stop_nm=862.0, num_steps=1)
        # do_check_gate_timing_pd(nv_sig, uwave_ind=0, num_reps=50000) 
        
        
        # do_tisapph_readout_delay(nv_sig)
        # do_test_simple_spin_contrast(nv_sig)

        # probe_ns = [2e3, 5e3, 10e3, 20e3, 50e3, 100e3]
        # for probe in probe_ns:
            # do_tisapph_singlet_scan(nv_sig, probe_ns=probe)
          
        # do_rabi(nv_sig, uwave_time_range=[0, 400])
        # do_spin_echo(nv_sig)
        # do_g2_measurement(nv_sig, 0, 1)
        # do_determine_standard_readout_params(nv_sig)
        
        # region SCC
        # do_determine_charge_readout_params(nv_sig,nbins=200,nreps=100)
        # do_scc_pulsed_resonance(nv_sig)


    ### Error handling and wrap-up
    except Exception as exc:
        recipient = "cmreiter@berkeley.edu"
        # tool_belt.send_exception_email(email_to=recipient)
        tool_belt.traceback.print_exc()
        raise exc
    finally:
        tool_belt.reset_cfm()
        tool_belt.reset_safe_stop()
        kpl.show(block=True)

# endregion

"""
LabRAD server for a Rigol DS1054Z oscilloscope (DS1000Z series), over LAN.

Laid out like triggered_KEIT_daq6510: the VISA address comes from the config
file, logging goes through tool_belt, and the LabRAD node starts it from the
NODE INFO block below.

Settings
--------
Front-panel basics (unchanged from the first version):
  read_waveform    : one channel as (times in s, voltages in V). The 1200
                     points on screen by default, or the full acquisition
                     memory with full_memory=True.
  single           : arm one acquisition; the scope stops after the next
                     trigger.
  wait_for_trigger : block until that acquisition has happened.
  trigger_status   : TD (triggered), WAIT, RUN, AUTO or STOP.
  run / stop       : same as the RUN/STOP key.
  force_trigger    : trigger now, without waiting for the trigger condition.
  write / query    : send any other SCPI command (timebase, V/div, ...).

Triggered readout, used by utils/pd_scope_reader.py for CW-ODMR:
  setup_acquisition  : which channels are on, memory depth, acquire type.
  setup_timebase     : Y-T mode, s/div, and where the trigger sits on screen.
  setup_channel      : on, probe ratio, coupling, 20 MHz limit, V/div, offset.
  setup_edge_trigger : edge trigger on one channel, level, slope, single
                       sweep.
  acquisition_info   : memory depth, sample rate, s/div, horizontal offset.
  arm                : :SINGle, then return only once the scope is really
                       waiting for a trigger. Start the pulse streamer after
                       this returns, never before.
  read_memory        : one channel's whole acquisition memory as
                       (t0, dt, volts per ADC step, rail_lo, rail_hi, volts).
  get_errors         : empty the SCPI error queue.

The setup_* settings read back what the scope actually took and return it.
The DS1000Z rounds V/div and s/div to its 1-2-5 steps and clamps offsets to
its limits without an error, so trust the return values, not the arguments.

Typical use from an experiment:
    scope = cxn.scope_RIGO_ds1054z
    scope.arm()                       # returns once it waits for a trigger
    ...  start the sequence that triggers the scope  ...
    scope.wait_for_trigger(10)
    t0, dt, _, _, _, v1 = scope.read_memory(1)
    t0, dt, _, _, _, v2 = scope.read_memory(2)   # same acquisition

Voltages use the probe ratio set on the scope. setup_channel sets it (1X by
default, for a plain BNC cable).

Unlike the Keithley server, startup does NOT send *RST. On a scope that would
wipe the timebase, channel and trigger setup made on the front panel.

Config: the scope's address under DeviceIDs, next to
triggered_KEIT_daq6510_visa:
    "scope_RIGO_ds1054z_visa": "TCPIP::192.168.0.162::INSTR",
A bare IP ("192.168.0.162") also works.

### BEGIN NODE INFO
[info]
name = scope_RIGO_ds1054z
version = 1.1
description = Rigol DS1054Z oscilloscope

[startup]
cmdline = %PYTHON% %FILE%
timeout = 20

[shutdown]
message = 987654321
timeout = 5
### END NODE INFO
"""

import logging
import socket
import time

import numpy as np
import pyvisa as visa
from labrad.server import LabradServer, setting

from utils import common
from utils import tool_belt as tb

# Most points one :WAV:DATA? may return in BYTE format on the DS1000Z.
# Full-memory reads are split into windows of this size.
MAX_POINTS_PER_READ = 250_000
VISA_TIMEOUT_MS = 10_000

# Memory depths the DS1000Z offers, by the number of analog channels that are
# on. The largest of each needs the memory-depth option.
MDEPTHS = {
    1: (12_000, 120_000, 1_200_000, 12_000_000, 24_000_000),
    2: (6_000, 60_000, 600_000, 6_000_000, 12_000_000),
    3: (3_000, 30_000, 300_000, 3_000_000, 6_000_000),
    4: (3_000, 30_000, 300_000, 3_000_000, 6_000_000),
}
ACQ_TYPES = ("NORM", "AVER", "PEAK", "HRES")

# The screen is 12 divisions wide, so its centre is 6 divisions from the left.
H_DIVS = 12

# After :SINGle the scope records the pre-trigger part of the record before
# it accepts a trigger. arm() waits that long, plus this.
ARM_MARGIN_S = 0.05
POLL_S = 0.01

# The DS1054Z can go quiet for a while after commands that make it rework its
# acquisition (timebase, horizontal position, memory depth). Pause this long
# after those, and give a query that times out one retry after RETRY_WAIT_S.
SETTLE_S = 0.2
RETRY_WAIT_S = 1.0


class ScopeRigoDs1054z(LabradServer):

    name = "scope_RIGO_ds1054z"
    pc_name = socket.gethostname()

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    def initServer(self):
        tb.configure_logging(self)
        config = common.get_config_dict()

        address = config["DeviceIDs"][f"{self.name}_visa"]
        if "::" not in address:  # a bare IP
            address = f"TCPIP::{address}::INSTR"

        rm = visa.ResourceManager()
        logging.info(f"Connecting to DS1054Z at {address}...")
        self.scope = rm.open_resource(address, open_timeout=5000)
        self.scope.read_termination = "\n"
        self.scope.write_termination = "\n"
        self.scope.timeout = VISA_TIMEOUT_MS

        logging.info(f"Connected: {self.scope.query('*IDN?').strip()}")
        logging.info("Init complete")

    def stopServer(self):
        # Without this the VISA handle leaks and the next server start
        # can fail on a busy resource.
        scope = getattr(self, "scope", None)
        if scope is not None:
            try:
                scope.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _read_block(self, cmd):
        """Send a query and return the bytes of its IEEE 488.2 block reply.

        The DS1000Z sends a sized block: '#', one digit N, then N digits
        giving the byte count, then the bytes. As in the Keithley server, we
        read the raw reply and slice it ourselves; the data can contain '\\n'.
        A large block can come back in more than one read, so keep reading
        until the byte count is reached.
        """
        scope = self.scope
        old_term = scope.read_termination
        try:
            scope.read_termination = None
            scope.write(cmd)
            raw = scope.read_raw()
            start = raw.find(b"#")
            if start < 0:
                raise RuntimeError(
                    f"No data block in reply to {cmd}: {raw[:40]!r}")
            while len(raw) < start + 2:
                raw += self._read_more(cmd)
            n_digits = int(raw[start + 1:start + 2])
            while len(raw) < start + 2 + n_digits:
                raw += self._read_more(cmd)
            length = int(raw[start + 2:start + 2 + n_digits])
            first = start + 2 + n_digits
            while len(raw) < first + length:
                raw += self._read_more(cmd)
        finally:
            scope.read_termination = old_term
        return raw[first:first + length]

    def _read_more(self, cmd):
        chunk = self.scope.read_raw()
        if not chunk:
            raise RuntimeError(f"Short read in reply to {cmd}.")
        return chunk

    def _q(self, cmd):
        """query() that survives one timeout.

        The DS1054Z sometimes does not answer while it is busy. After a
        timeout its reply can still arrive late and be read as the answer to
        the NEXT query, so the session is cleared (a VISA device clear
        empties the scope's output queue) before asking again.
        """
        try:
            return self.scope.query(cmd)
        except visa.errors.VisaIOError as exc:
            if exc.error_code != visa.constants.StatusCode.error_timeout:
                raise
            logging.warning(f"{cmd} timed out; clearing the session and "
                            "asking again")
            try:
                self.scope.clear()
            except Exception:
                pass
            time.sleep(RETRY_WAIT_S)
            return self.scope.query(cmd)

    def _trigger_status(self):
        return self._q(":TRIG:STAT?").strip().upper()

    def _drain_errors(self):
        """Pop the whole SCPI error queue; one entry comes back per query.
        Returns the error strings (empty if clean)."""
        errors = []
        for _ in range(20):
            try:
                err = self._q(":SYST:ERR?").strip()
            except visa.errors.VisaIOError as exc:
                # Only a safety check: the setup_* settings read their values
                # back anyway. Skip it rather than abort the whole setup.
                logging.warning(f"error queue not read ({exc}); skipped")
                break
            if err.startswith("0,") or err.startswith("+0,"):
                break
            errors.append(err)
        return errors

    def _setup_errors(self, what):
        errors = self._drain_errors()
        if errors:
            raise RuntimeError(f"The scope rejected the {what}: {errors}")

    @staticmethod
    def _check_channel(channel):
        channel = int(channel)
        if channel not in (1, 2, 3, 4):
            raise ValueError(f"channel must be 1-4, got {channel}.")
        return channel

    def _read_channel(self, channel, raw):
        """(preamble as floats, uint8 ADC codes) for one channel.

        raw=False: the 1200 points on screen; works while running.
        raw=True: the whole acquisition memory; stops the scope first.
        """
        channel = self._check_channel(channel)
        scope = self.scope
        if self._q(f":CHAN{channel}:DISP?").strip() != "1":
            raise RuntimeError(f"Channel {channel} is off on the scope.")

        if raw:
            scope.write(":STOP")  # memory reads need a stopped scope
            self._q("*OPC?")  # wait until it has actually stopped
        scope.write(f":WAV:SOUR CHAN{channel}")
        scope.write(f":WAV:MODE {'RAW' if raw else 'NORM'}")
        scope.write(":WAV:FORM BYTE")

        # format, type, points, count, x_inc, x_orig, x_ref, y_inc, y_orig,
        # y_ref
        pre = [float(x) for x in self._q(":WAV:PRE?").split(",")]
        points = int(pre[2])

        data = bytearray()
        for start in range(1, points + 1, MAX_POINTS_PER_READ):
            stop = min(start + MAX_POINTS_PER_READ - 1, points)
            # STARt must never exceed STOP. Setting STARt to 1 first keeps the
            # window valid whatever the previous read left behind.
            scope.write(":WAV:STAR 1")
            scope.write(f":WAV:STOP {stop}")
            scope.write(f":WAV:STAR {start}")
            data += self._read_block(":WAV:DATA?")

        counts = np.frombuffer(bytes(data), dtype=np.uint8)
        if counts.size != points:
            raise RuntimeError(
                f"Channel {channel}: read {counts.size} points, the preamble "
                f"said {points}.")
        return pre, counts

    # ------------------------------------------------------------------
    # settings: front-panel basics
    # ------------------------------------------------------------------

    @setting(2, channel="i", full_memory="b", returns="(*v, *v)")
    def read_waveform(self, c, channel, full_memory=False):
        """Read one channel. Returns (times in s, voltages in V).

        full_memory=False: the 1200 points on screen; works while running.
        full_memory=True: every point in acquisition memory. Stops the scope
        first. This can be millions of points, so set the memory depth on the
        scope to what you need.
        """
        pre, counts = self._read_channel(channel, raw=bool(full_memory))
        x_inc, x_orig, x_ref, y_inc, y_orig, y_ref = pre[4:10]
        volts = (counts.astype(float) - y_orig - y_ref) * y_inc
        times = x_orig + (np.arange(counts.size) - x_ref) * x_inc
        return times, volts

    @setting(3, returns="")
    def single(self, c):
        """Arm one acquisition. The scope stops after the next trigger.

        arm() is the stricter version: it also waits until the scope is
        ready to accept a trigger, and raises if it never gets there.
        """
        self.scope.write(":SING")
        # The status can still read STOP for a moment before the scope arms.
        # Wait for it to change, so wait_for_trigger() can't return on the
        # old state. (If the trigger comes instantly, this just ends at 1 s.)
        deadline = time.monotonic() + 1.0
        while self._trigger_status() == "STOP" and time.monotonic() < deadline:
            time.sleep(0.02)

    @setting(4, timeout_s="v", returns="")
    def wait_for_trigger(self, c, timeout_s=10.0):
        """Block until the acquisition armed by single()/arm() has happened."""
        deadline = time.monotonic() + float(timeout_s)
        while self._trigger_status() != "STOP":
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"The scope did not trigger within {timeout_s} s."
                )
            time.sleep(0.02)

    @setting(5, returns="s")
    def trigger_status(self, c):
        """TD (triggered), WAIT, RUN, AUTO or STOP."""
        return self._trigger_status()

    @setting(6, returns="")
    def run(self, c):
        """Start continuous acquisition, like pressing RUN."""
        self.scope.write(":RUN")

    @setting(7, returns="")
    def stop(self, c):
        """Stop acquisition and freeze the waveforms, like pressing STOP."""
        self.scope.write(":STOP")

    @setting(8, returns="")
    def force_trigger(self, c):
        """Trigger now, without waiting for the trigger condition."""
        self.scope.write(":TFOR")

    @setting(9, cmd="s", returns="")
    def write(self, c, cmd):
        """Send any SCPI command, e.g. ':TIM:MAIN:SCAL 0.001'."""
        self.scope.write(cmd)

    @setting(10, cmd="s", returns="s")
    def query(self, c, cmd):
        """Send any SCPI query and return the reply, e.g. ':TIM:MAIN:SCAL?'."""
        return self._q(cmd).strip()

    # ------------------------------------------------------------------
    # settings: triggered readout
    # ------------------------------------------------------------------

    @setting(11, channels_on="*i", mdepth="i", acq_type="s",
             returns="(i, v)")
    def setup_acquisition(self, c, channels_on, mdepth, acq_type="NORM"):
        """Switch on exactly `channels_on` (the rest off), then set the memory
        depth and acquire type. Returns (memory depth, sample rate in S/s).

        The memory depths on offer depend on how many channels are on, so the
        channels are switched first. With 2 on: 6_000, 60_000, 600_000,
        6_000_000 (12_000_000 with the memory option). The sample rate is
        memory depth / (12 divisions x s/div), so it changes with the
        timebase: read it again with acquisition_info() after
        setup_timebase().
        """
        on = sorted({self._check_channel(ch) for ch in channels_on})
        if not on:
            raise ValueError("channels_on is empty.")
        allowed = MDEPTHS[len(on)]
        if int(mdepth) not in allowed:
            raise ValueError(
                f"With {len(on)} channel(s) on, mdepth must be one of "
                f"{allowed}, got {mdepth}.")
        acq_type = str(acq_type).upper()[:4]
        if acq_type not in ACQ_TYPES:
            raise ValueError(f"acq_type must be one of {ACQ_TYPES}.")

        scope = self.scope
        self._drain_errors()  # stale entries are not ours
        for ch in (1, 2, 3, 4):
            scope.write(f":CHAN{ch}:DISP {1 if ch in on else 0}")
        scope.write(f":ACQ:TYPE {acq_type}")
        # The memory depth is only taken while the scope is running.
        scope.write(":RUN")
        scope.write(f":ACQ:MDEP {int(mdepth)}")
        time.sleep(SETTLE_S)
        self._q("*OPC?")
        got = self._q(":ACQ:MDEP?").strip()
        srate = float(self._q(":ACQ:SRAT?"))
        scope.write(":STOP")
        self._setup_errors("acquisition setup")

        try:
            got = int(float(got))
        except ValueError:
            got = -1
        if got != int(mdepth):
            raise RuntimeError(
                f"Asked for a memory depth of {mdepth}, the scope reports "
                f"{got}. (The largest depths need the memory option.)")
        return got, srate

    @setting(12, scale_s="v", trig_pos_div="v", returns="(v, v)")
    def setup_timebase(self, c, scale_s, trig_pos_div=0.1):
        """Y-T mode at `scale_s` s/div, with the trigger `trig_pos_div`
        divisions in from the left edge of the screen. Returns
        (s/div, horizontal offset in s) as the scope took them.

        The record covers the screen, 12 divisions: 0.5 s/div is a 6 s
        record. Everything right of the trigger is post-trigger, so a
        trigger near the left edge puts nearly the whole record after it.
        """
        scope = self.scope
        self._drain_errors()
        scope.write(":TIM:MODE MAIN")      # not ROLL, which ignores triggers
        scope.write(":TIM:DEL:ENAB 0")     # no delayed (zoom) sweep
        scope.write(f":TIM:MAIN:SCAL {float(scale_s):.6g}")
        time.sleep(SETTLE_S)
        scale = float(self._q(":TIM:MAIN:SCAL?"))
        # The offset is the time of the screen centre after the trigger
        # (positive = post-trigger delay). Set it after the scale: a scale
        # change can move it.
        want = (H_DIVS / 2 - float(trig_pos_div)) * scale
        scope.write(f":TIM:MAIN:OFFS {want:.9g}")
        time.sleep(SETTLE_S)
        offset = float(self._q(":TIM:MAIN:OFFS?"))
        self._setup_errors("timebase setup")
        if abs(offset - want) > 0.01 * scale:
            logging.warning(
                f"asked for a horizontal offset of {want:.6g} s, the scope "
                f"took {offset:.6g} s: the trigger is not where it was asked "
                "to be.")
        return scale, offset

    @setting(13, channel="i", scale_v="v", offset_v="v", coupling="s",
             bw_limit="b", probe="v", returns="(v, v)")
    def setup_channel(self, c, channel, scale_v, offset_v=0.0,
                      coupling="DC", bw_limit=True, probe=1.0):
        """Switch a channel on and set it up. Returns (V/div, offset in V) as
        the scope took them.

        offset_v follows the scope's convention: the level shown at the
        centre of the screen is -offset_v. With the probe ratio at 1X the
        DS1000Z allows +/-2 V of offset below 500 mV/div and +/-100 V from
        500 mV/div up; beyond that it clamps. bw_limit=True is the 20 MHz
        limit, which cuts noise on a slow signal.
        """
        ch = self._check_channel(channel)
        scope = self.scope
        self._drain_errors()
        scope.write(f":CHAN{ch}:DISP 1")
        # Probe ratio first: V/div and offset are in probe-corrected volts
        scope.write(f":CHAN{ch}:PROB {float(probe):g}")
        scope.write(f":CHAN{ch}:COUP {str(coupling).upper()}")
        scope.write(f":CHAN{ch}:BWL {'20M' if bw_limit else 'OFF'}")
        scope.write(f":CHAN{ch}:INV 0")
        scope.write(f":CHAN{ch}:VERN 0")   # coarse 1-2-5 steps
        # Scale before offset: the offset range depends on the scale
        scope.write(f":CHAN{ch}:SCAL {float(scale_v):.6g}")
        scope.write(f":CHAN{ch}:OFFS {float(offset_v):.6g}")
        scale = float(self._q(f":CHAN{ch}:SCAL?"))
        offset = float(self._q(f":CHAN{ch}:OFFS?"))
        self._setup_errors(f"CH{ch} setup")
        return scale, offset

    @setting(14, channel="i", level_v="v", slope="s", returns="v")
    def setup_edge_trigger(self, c, channel, level_v, slope="POS"):
        """Edge trigger on `channel` at `level_v`, single sweep. Returns the
        trigger level the scope took. Set the channel up first: the level
        must lie within 5 divisions of that channel's screen centre.

        slope: POS (rising), NEG (falling) or RFAL (either). Use POS: the
        sequence's gate pulses are rising edges.
        """
        ch = self._check_channel(channel)
        scope = self.scope
        self._drain_errors()
        scope.write(":TRIG:MODE EDGE")
        scope.write(f":TRIG:EDG:SOUR CHAN{ch}")
        scope.write(f":TRIG:EDG:SLOP {str(slope).upper()}")
        scope.write(":TRIG:COUP DC")
        scope.write(f":TRIG:EDG:LEV {float(level_v):.6g}")
        scope.write(":TRIG:SWE SING")
        level = float(self._q(":TRIG:EDG:LEV?"))
        self._setup_errors("trigger setup")
        return level

    @setting(15, timeout_s="v", returns="s")
    def arm(self, c, timeout_s=5.0):
        """Arm one acquisition (:SINGle) and return only once the scope is
        waiting for a trigger. Returns the trigger status ("WAIT").

        After :SINGle the scope first records the part of the record left
        of the trigger point, and an edge that arrives during that time is
        not a trigger. So this waits for WAIT AND for that pre-trigger time
        to pass, then returns: start the pulse streamer after that.

        Raises if the scope triggers before the caller has started anything
        (an edge on the trigger channel while idle), or never gets to WAIT.
        Either way it leaves the scope stopped.
        """
        scope = self.scope
        scale = float(self._q(":TIM:MAIN:SCAL?"))
        offset = float(self._q(":TIM:MAIN:OFFS?"))
        pre_s = max(0.0, (H_DIVS / 2) * scale - offset)

        t_arm = time.monotonic()
        scope.write(":SING")
        ready_at = t_arm + pre_s + ARM_MARGIN_S
        deadline = ready_at + float(timeout_s)
        state = "?"
        while True:
            state = self._trigger_status()
            now = time.monotonic()
            if state == "WAIT" and now >= ready_at:
                return state
            if state in ("TD", "AUTO"):
                scope.write(":STOP")
                raise RuntimeError(
                    f"The scope went to {state} before anything was started: "
                    "it triggered on its own (an edge on the trigger channel "
                    "while idle, or the sweep is not SINGLE).")
            if now > deadline:
                scope.write(":STOP")
                raise TimeoutError(
                    f"The scope did not get ready for a trigger within "
                    f"{pre_s + ARM_MARGIN_S + float(timeout_s):.1f} s (last "
                    f"status {state!r}).")
            time.sleep(POLL_S)

    @setting(16, channel="i", returns="(v, v, v, v, v, *v)")
    def read_memory(self, c, channel):
        """One channel's whole acquisition memory, from the last acquisition.
        Stops the scope first, like read_waveform(full_memory=True).

        Returns (t0, dt, step_v, rail_lo_v, rail_hi_v, volts):
          t0        time of the first point in s, from the trigger point
                    (negative: before it)
          dt        sample interval in s
          step_v    volts per ADC step
          rail_lo_v / rail_hi_v
                    the voltages ADC codes 0 and 255 stand for. A sample
                    sitting on either one was clipped.
        Point k is at t0 + k * dt. Read every channel you need before arming
        again: they all come from the same acquisition.
        """
        pre, counts = self._read_channel(channel, raw=True)
        x_inc, x_orig, x_ref, y_inc, y_orig, y_ref = pre[4:10]
        base = y_orig + y_ref
        volts = (counts.astype(float) - base) * y_inc
        t0 = x_orig - x_ref * x_inc
        return (float(t0), float(x_inc), float(y_inc),
                float((0.0 - base) * y_inc), float((255.0 - base) * y_inc),
                volts)

    @setting(17, returns="s")
    def get_errors(self, c):
        """Empty the SCPI error queue. Returns the errors joined by '; ', or
        an empty string if there were none."""
        return "; ".join(self._drain_errors())

    @setting(18, returns="(v, v, v, v)")
    def acquisition_info(self, c):
        """(memory depth, sample rate in S/s, s/div, horizontal offset in s).
        The memory depth is -1 if the scope is on AUTO."""
        try:
            mdepth = float(self._q(":ACQ:MDEP?"))
        except ValueError:
            mdepth = -1.0
        srate = float(self._q(":ACQ:SRAT?"))
        scale = float(self._q(":TIM:MAIN:SCAL?"))
        offset = float(self._q(":TIM:MAIN:OFFS?"))
        return mdepth, srate, scale, offset


__server__ = ScopeRigoDs1054z()


if __name__ == "__main__":
    from labrad import util

    util.runServer(__server__)
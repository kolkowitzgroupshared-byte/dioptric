# """
# LabRAD server for a Keithley DAQ6510 used as a photodiode readout.

# Measurement settings
# --------------------
#   front_pannel_voltage   : instrument-paced burst (SimpleLoop). Use for
#                            measuring the PD background/offset with the
#                            sequence stopped.
#   arm                    : configure + :INIT the external-trigger model and
#                            return as soon as the model is verifiably WAITING.
#   fetch                  : poll the buffer, then return (volts, rel_times).
#   ext_triggered_voltage  : legacy blocking arm+fetch, kept so old clients
#                            keep working. New code should use arm/fetch.

# Why arm/fetch instead of one blocking call
# ------------------------------------------
# The old adapter had to guess how long SCPI setup would take and sleep that
# long before starting the pulse streamer. Guess short and the first edges land
# while the model is still IDLE -- every reading shifts by one and ref/sig swap,
# which inverts your dips. `arm` polls :TRIG:STAT? until the model has actually
# left IDLE, so the caller can start the streamer on a real condition instead of
# a timer. It also removes ~0.4 s of dead time per frequency point.

# Ranging
# -------
# *RST turns DC autorange ON. In a triggered measurement that is bad twice over:
# an autorange event costs settling time (which can push you past the trigger
# spacing and drop an edge), and if REF and SIG land on different ranges the
# gain/offset difference goes straight into your contrast. So the range is
# pinned explicitly here. Pass vrange <= 0 only if you really want autorange.

# NPLC
# ----
# Normal-mode rejection of mains hum comes from integrating over an INTEGER
# number of line cycles. NPLC 1.0 = 16.67 ms at 60 Hz. Fractional NPLC (0.2,
# 0.6, ...) gives you essentially no line rejection. Use 1.0 if the trigger
# spacing allows it.

# ### BEGIN NODE INFO
# [info]
# name = triggered_KEIT_daq6510
# version = 2.0
# description =

# [startup]
# cmdline = %PYTHON% %FILE%
# timeout = 20

# [shutdown]
# message = 987654321
# timeout = 5
# ### END NODE INFO
# """

# import socket
# import logging
# import math
# import struct
# import time

# import pyvisa as visa
# from labrad.server import LabradServer, setting

# from utils import common
# from utils import tool_belt as tb

# # Binary transfer of the reading buffer. ASCII is fine for the few hundred
# # readings a CW-ODMR point produces, but digitize bursts are 1e4-1e6 samples
# # and ASCII transfer of those will dominate your cycle time.
# # USE_BINARY_TRANSFER = False
# USE_BINARY_TRANSFER = True
# BINARY_32_BIT = True
# # Aperture-to-overhead allowance used only for the warning in arm().
# PER_READING_OVERHEAD_S = 1.5e-3


# class TriggeredKeitDaq6510(LabradServer):

#     name = "triggered_KEIT_daq6510"
#     pc_name = socket.gethostname()

#     # ------------------------------------------------------------------
#     # lifecycle
#     # ------------------------------------------------------------------

#     def initServer(self):
#         tb.configure_logging(self)
#         config = common.get_config_dict()

#         rm = visa.ResourceManager()
#         visa_address = config["DeviceIDs"][f"{self.name}_visa"]

#         logging.info(f"Connecting to DAQ6510 at {visa_address}...")
#         self.daq = rm.open_resource(visa_address, open_timeout=5000)
#         self.daq.read_termination = "\n"
#         self.daq.write_termination = "\n"

#         self.daq.write("*RST")
#         self._drain_errors()

#         # Front/rear is selected by the physical button on the mainframe;
#         # ROUTe:TERMinals is query-only, so we check it rather than set it.
#         terminals = self.daq.query(":ROUT:TERM?").strip()
#         if not terminals.upper().startswith("FRON"):
#             logging.warning(
#                 f"DAQ6510 terminals are set to {terminals!r}, not FRONT. "
#                 "Press the FRONT/REAR button on the mainframe."
#             )

#         # State carried from arm() to fetch().
#         self._armed_count = 0
#         self._armed_at = None

#         logging.info("Init complete")

#     def stopServer(self):
#         # Without this the VISA handle leaks and the next server start
#         # fails or hangs on a busy resource.
#         daq = getattr(self, "daq", None)
#         if daq is not None:
#             try:
#                 daq.write(":ABOR")
#             except Exception:
#                 pass
#             daq.close()

#     # ------------------------------------------------------------------
#     # helpers
#     # ------------------------------------------------------------------

#     def _drain_errors(self):
#         """Pop the whole error queue. :SYST:ERR? returns one entry per call,
#         so a single query leaves you reading stale errors forever after.
#         Returns a list of error strings (empty if clean).
#         """
#         errors = []
#         for _ in range(20):
#             err = self.daq.query(":SYST:ERR?").strip()
#             if err.startswith("0,"):
#                 break
#             errors.append(err)
#         return errors

#     def _prepare_dc_volts(self, nplc, autozero, vrange):
#         """Full reset, then configure DC volts. Resetting is what keeps state
#         (leftover trigger blocks, branch counters, digitize mode, ranging)
#         from leaking between settings.
#         """
#         daq = self.daq
#         daq.clear()          # flush the I/O buffer
#         daq.write(":ABOR")   # stop any model that is still running
#         daq.write("*RST")    # deletes trigger blocks and resets branch counters
#         daq.write("*CLS")    # clear status + error queues

#         daq.write(":SENS:FUNC 'VOLT:DC'")
#         daq.write(f":SENS:VOLT:DC:NPLC {float(nplc)}")
#         daq.write(f":SENS:VOLT:DC:AZER {'ON' if autozero else 'OFF'}")

#         # Fixed range. See module docstring for why this matters.
#         if vrange is not None and float(vrange) > 0:
#             daq.write(":SENS:VOLT:DC:RANG:AUTO OFF")
#             daq.write(f":SENS:VOLT:DC:RANG {float(vrange)}")
#         else:
#             logging.warning(
#                 "DC autorange left ON. A range change between the REF and SIG "
#                 "readings will show up as fake contrast."
#             )

#         # The digital averaging filter would silently average across triggers.
#         daq.write(":SENS:VOLT:DC:AVER:STAT OFF")

#         # Line sync would improve hum rejection but adds up to one mains cycle
#         # of latency per reading, which drops triggers. Keep it off and get the
#         # rejection from integer NPLC instead.
#         daq.write(":SENS:VOLT:DC:LINE:SYNC OFF")

#         # Uncomment if your transimpedance amp is high-impedance and you care:
#         # daq.write(":SENS:VOLT:DC:INP AUTO")

#         # Less display work per reading.
#         daq.write(":DISP:SCR PROC")

#         # Drain HERE, not later. A command this firmware does not like leaves
#         # an entry in the error queue, and the next _drain_errors() -- the one
#         # guarding the trigger-model setup -- would blame the trigger model for
#         # it. These are all non-fatal niceties, so warn and move on.
#         errors = self._drain_errors()
#         if errors:
#             logging.warning(f"DC-volts config produced errors (non-fatal): {errors}")

#     def _stats(self, volts):
#         # Computed inline rather than via the stdlib `statistics` module:
#         # this repo has a utils/statistics.py that shadows it on sys.path.
#         mean = sum(volts) / len(volts)
#         if len(volts) > 1:
#             var = sum((v - mean) ** 2 for v in volts) / (len(volts) - 1)
#             std = math.sqrt(var)
#         else:
#             std = 0.0
#         return mean, std

#     def _read_buffer(self, n, fields='READ', buffer_name="defbuffer1"):
#         """Return a flat list of floats from the reading buffer."""
#         daq = self.daq
#         cmd = f':TRAC:DATA? 1, {n}, "{buffer_name}", {fields}'

#         if not USE_BINARY_TRANSFER:
#             raw = daq.query(cmd)
#             return [float(x) for x in raw.split(",")]

#         # The DAQ6510 answers :TRAC:DATA? with an INDEFINITE-length IEEE block
#         # -- '#0', then the data, then the terminator, with NO byte count.
#         # pyvisa's query_binary_values() reads that 0 as "zero bytes" and
#         # hands back an empty list, which is why binary silently returned
#         # nothing. Read the bytes and slice by the count we already know.
#         n_vals = int(n) * len(fields.split(","))
#         code = "f" if BINARY_32_BIT else "d"
#         width = 4 if BINARY_32_BIT else 8
#         fmt_cmd = ":FORM:DATA SRE" if BINARY_32_BIT else ":FORM:DATA REAL"

#         old_term = daq.read_termination
#         try:
#             daq.write(fmt_cmd)
#             daq.write(":FORM:BORD SWAP")      # little-endian
#             daq.read_termination = None       # payload can contain \n
#             daq.write(cmd)
#             raw = daq.read_raw()
#         except Exception as exc:
#             logging.warning(f"binary read failed ({exc}); clearing the "
#                             f"interface and falling back to ASCII")
#             try:
#                 daq.clear()
#             except Exception:
#                 pass
#             daq.read_termination = old_term
#             daq.write(":FORM:DATA ASC")
#             self._drain_errors()
#             return [float(x) for x in daq.query(cmd).split(",")]
#         finally:
#             daq.read_termination = old_term
#             try:
#                 daq.write(":FORM:DATA ASC")
#             except Exception:
#                 pass

#         if raw[:1] != b"#":
#             # It answered in ASCII after all -- decode it as such.
#             return [float(x) for x in raw.decode(errors="ignore").split(",")]

#         ndig = int(chr(raw[1]))
#         # '#0' = indefinite, data starts at byte 2.
#         # '#<k><len>' = definite, data starts after the k length digits.
#         start = 2 if ndig == 0 else 2 + ndig
#         need = n_vals * width
#         payload = raw[start:start + need]
#         if len(payload) != need:
#             raise ValueError(
#                 f"binary read short: {len(payload)}/{need} bytes for "
#                 f"{n_vals} values (raw was {len(raw)} bytes)")
#         return list(struct.unpack(f"<{n_vals}{code}", payload))

#     def _prepare_digitize(self, srate, aperture_us, vrange, buffer_points):
#         """Full reset, then configure DIGITIZE volts.

#         Digitize is a SEPARATE measure function from DC volts -- selecting one
#         deselects the other, so nothing carries over from _prepare_dc_volts and
#         this has to configure from scratch.

#         What you give up vs DMM mode: no autozero, no autorange, no NPLC, and
#         16-bit resolution instead of 6.5 digits. What you gain: apertures down
#         to 1 us and clock-paced sampling up to 1 MS/s.

#         srate       : samples/s, 1000 .. 1_000_000
#         aperture_us : integration per sample in microseconds; <= 0 means AUTO,
#                       which sets it to 1/srate (the maximum, so the lowest
#                       noise for that rate). Minimum is 1 us.
#         vrange      : 0.1 | 1 | 10 | 100 | 1000. There is no autorange in
#                       digitize mode, so this MUST be right or you clip.
#         """
#         daq = self.daq

#         srate = int(srate)
#         if not (1000 <= srate <= 1_000_000):
#             raise ValueError(f"srate must be 1e3..1e6 S/s, got {srate}")
#         if aperture_us is not None and float(aperture_us) > 0:
#             ap_s = float(aperture_us) * 1e-6
#             if ap_s < 1e-6:
#                 raise ValueError("aperture must be >= 1 us")
#             if ap_s > 1.0 / srate:
#                 raise ValueError(
#                     f"aperture {aperture_us} us exceeds the sample interval "
#                     f"{1e6 / srate:.3f} us at {srate} S/s"
#                 )
#         else:
#             ap_s = None

#         daq.clear()
#         daq.write(":ABOR")
#         daq.write("*RST")
#         daq.write("*CLS")

#         daq.write(':SENS:DIG:FUNC "VOLT"')
#         daq.write(f":SENS:DIG:VOLT:RANG {float(vrange)}")
#         daq.write(f":SENS:DIG:VOLT:SRAT {srate}")
#         if ap_s is None:
#             daq.write(":SENS:DIG:VOLT:APER AUTO")
#         else:
#             daq.write(f":SENS:DIG:VOLT:APER {ap_s:.9f}")

#         # defbuffer1 defaults to 100k readings. A pulsed sweep can easily want
#         # more, and a buffer that wraps silently overwrites your early samples.
#         daq.write(f':TRAC:POIN {int(buffer_points)}, "defbuffer1"')

#         errors = self._drain_errors()
#         if errors:
#             logging.warning(f"digitize config produced errors: {errors}")

#     def _await_armed(self, timeout_s=5.0):
#         """Block until the trigger model has actually left IDLE.

#         Shared by arm() and arm_digitize() so the two cannot drift apart. This
#         is what lets the caller start the pulse streamer on a real condition
#         rather than a guessed sleep.
#         """
#         daq = self.daq
#         state = "UNKNOWN"
#         deadline = time.monotonic() + float(timeout_s)
#         while time.monotonic() < deadline:
#             try:
#                 state = daq.query(":TRIG:STAT?").strip().split(";")[0].upper()
#             except Exception:
#                 state = "UNKNOWN"
#             if state and not state.startswith("IDLE"):
#                 return state
#             time.sleep(0.002)
#         daq.write(":ABOR")
#         raise Exception(
#             f"trigger model never left IDLE after :INIT (last state {state!r})."
#         )

#     def _fetch_legacy(self, n, buffer_name="defbuffer1"):
#         volts = self._read_buffer(n, "READ", buffer_name)
#         mean, std = self._stats(volts)
#         return volts, mean, std

#     # ------------------------------------------------------------------
#     # settings
#     # ------------------------------------------------------------------

#     @setting(
#         2,
#         count="i",
#         delay="v",
#         nplc="v",
#         autozero="b",
#         vrange="v",
#         returns="(*v, v, v)",
#     )
#     def front_pannel_voltage(
#         self, c, count=10, delay=0.05, nplc=1.0, autozero=True, vrange=0.0
#     ):
#         """Instrument-paced burst of `count` readings spaced by `delay` seconds.

#         Handy for measuring the PD background: block the collection path (or
#         park off the NV) with the laser running, take a few hundred readings,
#         and feed the mean back in as pd_offset_v.
#         """
#         daq = self.daq
#         daq.timeout = int((count * delay + 10) * 1000)

#         self._prepare_dc_volts(nplc, autozero, vrange)

#         daq.write(':TRAC:CLE "defbuffer1"')
#         daq.write(f':TRIG:LOAD "SimpleLoop", {count}, {delay}, "defbuffer1"')

#         errors = self._drain_errors()
#         if errors:
#             raise Exception(f"DAQ rejected setup: {errors}")

#         daq.write(":INIT")
#         daq.query("*OPC?")   # safe here: SimpleLoop is self-paced, always finishes

#         n = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
#         if n == 0:
#             raise Exception("No readings taken.")

#         return self._fetch_legacy(n)

#     @setting(
#         6,
#         count="i",
#         edge="s",
#         nplc="v",
#         autozero="b",
#         vrange="v",
#         spacing_s="v",
#         returns="s",
#     )
#     def arm(
#         self,
#         c,
#         count=10,
#         edge="RIS",
#         nplc=1.0,
#         autozero=False,
#         vrange=0.0,
#         spacing_s=0.0,
#     ):
#         """Configure and start the external-trigger model, then confirm it is
#         actually waiting for edges before returning.

#         The caller may start the pulse streamer as soon as this returns.

#         edge: RIS | FALL | EITH.  Use RIS. With a wide gate, EITH would give
#         two readings per window and ref/sig pairing would break.

#         spacing_s is advisory only -- pass the sequence's trigger spacing and
#         this will warn if the aperture cannot fit inside it.
#         """
#         daq = self.daq

#         if float(spacing_s) > 0:
#             try:
#                 line_hz = float(daq.query(":SYST:LFR?").strip())
#             except Exception:
#                 line_hz = 60.0
#             aperture_s = float(nplc) / line_hz
#             if aperture_s + PER_READING_OVERHEAD_S > float(spacing_s):
#                 logging.warning(
#                     f"aperture {aperture_s * 1e3:.2f} ms + overhead does not fit "
#                     f"in trigger spacing {float(spacing_s) * 1e3:.2f} ms. "
#                     f"Expect ~half the triggers to be dropped. Lower NPLC or "
#                     f"lengthen the sequence."
#                 )

#         self._prepare_dc_volts(nplc, autozero, vrange)
#         daq.write(f":TRIG:EXT:IN:EDGE {edge}")

#         # Load an empty model FIRST. Overwriting blocks 1-4 in place leaves
#         # any higher-numbered blocks from a previous model alive, and leaves
#         # the branch counter at its old value -- which is why a re-run
#         # returns 1 reading instead of `count`.
#         daq.write(':TRIG:LOAD "EMPTY"')
#         daq.write(':TRAC:CLE "defbuffer1"')
#         daq.write(':TRIG:BLOC:BUFF:CLEAR 1, "defbuffer1"')
#         daq.write(":TRIG:BLOC:WAIT 2, EXT")
#         daq.write(':TRIG:BLOC:MEAS 3, "defbuffer1"')
#         daq.write(f":TRIG:BLOC:BRAN:COUN 4, {count}, 2")

#         errors = self._drain_errors()
#         if errors:
#             raise Exception(f"DAQ rejected trigger-model setup: {errors}")

#         daq.timeout = 5000
#         daq.write(":INIT")

#         # This is the whole point of the arm/fetch split: block on the state
#         # machine actually being live, not on a guessed sleep.
#         state = self._await_armed(5.0)
#         self._armed_count = int(count)
#         self._armed_at = time.monotonic()
#         return state

#     @setting(7, count="i", timeout_s="v", want_rel="b", returns="(*v, *v)")
#     def fetch(self, c, count=0, timeout_s=60.0, want_rel=True):
#         """Wait for `count` triggered readings, then return (volts, rel_times).

#         rel_times are the buffer's relative timestamps in seconds. The caller
#         can difference them to spot a dropped edge -- a gap of ~2x the nominal
#         trigger spacing means one edge went missing, which misaligns every
#         ref/sig pair after it.

#         A short return is NOT an error here; the caller decides what to do
#         with a partial point.
#         """
#         daq = self.daq
#         want = int(count) if int(count) > 0 else int(self._armed_count)

#         daq.timeout = 5000
#         deadline = time.monotonic() + float(timeout_s)
#         n = 0
#         while time.monotonic() < deadline:
#             n = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
#             if n >= want:
#                 break
#             time.sleep(0.005)

#         if n < want:
#             daq.write(":ABOR")
#             logging.warning(
#                 f"only {n}/{want} readings arrived in {timeout_s:.1f} s. "
#                 "Either edges are missing, or the DAQ is too slow for the "
#                 "trigger spacing."
#             )

#         self._armed_count = 0
#         if n == 0:
#             return [0.0], [0.0]

#         # vals = self._read_buffer(n, "READ,REL")
        
#         # REL doubles the transfer. It exists only to spot a dropped edge from
#         # the timestamp spacing; once that is confirmed for a given sequence,
#         # READ alone halves the bytes for no loss.
#         if not want_rel:
#             # NOT an empty list: LabRAD cannot infer a type for [] and the
#             # declared return of (*v, *v) then fails to flatten. One dummy
#             # element is enough to type it, and the client treats any rel
#             # shorter than volts as "no timestamps".
#             return self._read_buffer(n, "READ"), [0.0]

#         vals = self._read_buffer(n, "READ,REL")

#         volts = vals[0::2]
#         rel = vals[1::2]
#         # Defensive: if REL was rejected we get one value per reading.
#         if len(rel) != len(volts):
#             volts = vals
#             rel = [0.0] * len(vals)
#         return volts, rel

#     @setting(
#         3,
#         count="i",
#         edge="s",
#         timeout_s="v",
#         nplc="v",
#         autozero="b",
#         vrange="v",
#         returns="(*v, v, v)",
#     )
#     def ext_triggered_voltage(
#         self,
#         c,
#         count=10,
#         edge="RIS",
#         timeout_s=60.0,
#         nplc=1.0,
#         autozero=False,
#         vrange=0.0,
#     ):
#         """Legacy blocking arm+fetch. Kept for old clients.

#         This cannot be used safely by a caller that starts the pulse streamer
#         after calling it, because the arming happens inside. New code should
#         call arm() then fetch().
#         """
#         self.arm(c, count, edge, nplc, autozero, vrange, 0.0)
#         volts, _rel = self.fetch(c, count, timeout_s)
#         if not volts:
#             raise Exception(
#                 "No readings taken -- no trigger edges arrived within timeout."
#             )
#         mean, std = self._stats(volts)
#         return volts, mean, std

#     @setting(
#         10,
#         num_triggers="i",
#         samples_per_trigger="i",
#         srate="i",
#         aperture_us="v",
#         vrange="v",
#         edge="s",
#         returns="s",
#     )
#     def arm_digitize(
#         self,
#         c,
#         num_triggers=1,
#         samples_per_trigger=1000,
#         srate=1_000_000,
#         aperture_us=0.0,
#         vrange=1.0,
#         edge="RIS",
#     ):
#         """Arm for `num_triggers` edges, each capturing a CONTIGUOUS BURST of
#         `samples_per_trigger` samples on the instrument's own clock.

#         This is the right shape for pulsed work, and it is deliberately NOT
#         the one-trigger-per-window pattern that arm() uses. Re-arming between
#         triggers costs far more than a microsecond, so asking for one edge per
#         1 us window would drop nearly every edge. Here, one edge starts a burst
#         and the DAQ free-runs through it at `srate`: only the FIRST sample
#         carries trigger latency, every sample after it is clock-accurate
#         relative to that first one.

#         So: put one rising edge at a fixed point in your sequence, make the
#         burst long enough to span polarization + signal readout + reference,
#         and slice the windows out by array index afterwards. That also means
#         you can re-window the same raw data later if you decide the gate was
#         in the wrong place -- which, the first few times, it will be.

#         Total samples land in defbuffer1 in acquisition order:
#             [trig0_s0 ... trig0_sN-1, trig1_s0 ... trig1_sN-1, ...]
#         so the client reshapes to (num_triggers, samples_per_trigger).

#         Returns the trigger-model state once it is confirmed live; the caller
#         may start the pulse streamer immediately after this returns.
#         """
#         daq = self.daq

#         total = int(num_triggers) * int(samples_per_trigger)
#         if total <= 0:
#             raise ValueError("num_triggers * samples_per_trigger must be > 0")

#         # Headroom so a stray extra edge does not wrap the buffer and quietly
#         # overwrite the start of the capture.
#         buffer_points = max(int(total * 1.1), 10_000)
#         self._prepare_digitize(srate, aperture_us, vrange, buffer_points)

#         daq.write(f":TRIG:EXT:IN:EDGE {edge}")

#         # Load empty FIRST: overwriting blocks in place leaves higher-numbered
#         # blocks from a previous model alive and leaves the branch counter at
#         # its old value.
#         daq.write(':TRIG:LOAD "EMPTY"')
#         daq.write(':TRAC:CLE "defbuffer1"')
#         daq.write(':TRIG:BLOC:BUFF:CLEAR 1, "defbuffer1"')
#         daq.write(":TRIG:BLOC:WAIT 2, EXT")
#         # MDIG = measure/digitize N samples back-to-back, one block execution.
#         daq.write(
#             f':TRIG:BLOC:MDIG 3, "defbuffer1", {int(samples_per_trigger)}'
#         )
#         daq.write(f":TRIG:BLOC:BRAN:COUN 4, {int(num_triggers)}, 2")

#         errors = self._drain_errors()
#         if errors:
#             raise Exception(f"DAQ rejected digitize trigger model: {errors}")

#         daq.timeout = 5000
#         daq.write(":INIT")

#         state = self._await_armed(5.0)
#         self._armed_count = total
#         self._armed_at = time.monotonic()

#         burst_s = int(samples_per_trigger) / float(srate)
#         logging.info(
#             f"digitize armed: {num_triggers} x {samples_per_trigger} samples "
#             f"@ {srate} S/s ({burst_s * 1e6:.1f} us per burst, {total} total)"
#         )
#         return state

#     @setting(
#         11,
#         num_samples="i",
#         srate="i",
#         aperture_us="v",
#         vrange="v",
#         timeout_s="v",
#         returns="(*v, *v)",
#     )
#     def digitize_burst(
#         self,
#         c,
#         num_samples=10_000,
#         srate=1_000_000,
#         aperture_us=0.0,
#         vrange=1.0,
#         timeout_s=30.0,
#     ):
#         """Free-running digitize burst -- NO external trigger, starts at once.

#         Returns (volts, rel_times) where rel_times are seconds from the first
#         sample.

#         This is the diagnostic to run FIRST, before building any pulsed
#         sequence, because it needs no sequence changes at all: chop the laser
#         with the pulse streamer at a few kHz, capture at 1 MS/s, and look at
#         the edge. The 10-90% rise time you measure is your photodiode +
#         transimpedance amp bandwidth, and it is the hard ceiling on your time
#         resolution no matter what the DAQ is capable of. A high-gain TIA built
#         for NV photoluminescence is often 1-10 kHz, in which case the DAQ will
#         cheerfully hand you 1 us samples of a signal already smoothed over 100
#         us, and nothing downstream can undo that.
#         """
#         daq = self.daq

#         n = int(num_samples)
#         if n <= 0:
#             raise ValueError("num_samples must be > 0")

#         buffer_points = max(int(n * 1.1), 10_000)
#         self._prepare_digitize(srate, aperture_us, vrange, buffer_points)

#         daq.write(':TRIG:LOAD "EMPTY"')
#         daq.write(':TRAC:CLE "defbuffer1"')
#         daq.write(':TRIG:BLOC:BUFF:CLEAR 1, "defbuffer1"')
#         daq.write(f':TRIG:BLOC:MDIG 2, "defbuffer1", {n}')

#         errors = self._drain_errors()
#         if errors:
#             raise Exception(f"DAQ rejected digitize burst model: {errors}")

#         expected_s = n / float(srate)
#         daq.timeout = int(max(expected_s * 2.0, 5.0) * 1000)
#         daq.write(":INIT")

#         deadline = time.monotonic() + max(float(timeout_s), expected_s * 2 + 5)
#         got = 0
#         while time.monotonic() < deadline:
#             got = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
#             if got >= n:
#                 break
#             time.sleep(0.002)

#         if got < n:
#             daq.write(":ABOR")
#             logging.warning(f"digitize burst: only {got}/{n} samples arrived")
#         if got == 0:
#             return [0.0], [0.0]

#         vals = self._read_buffer(got, "READ,REL")
#         volts = vals[0::2]
#         rel = vals[1::2]
#         if len(rel) != len(volts):
#             volts, rel = vals, [0.0] * len(vals)
#         return volts, rel

#     @setting(12, returns="s")
#     def digitize_capabilities(self, c):
#         """Report the digitize limits this instrument actually enforces.

#         Worth querying once rather than trusting the manual: aperture and rate
#         limits differ between firmware revisions.
#         """
#         daq = self.daq
#         out = []
#         for q in (
#             ":SENS:DIG:VOLT:SRAT? MIN",
#             ":SENS:DIG:VOLT:SRAT? MAX",
#             ":SENS:DIG:VOLT:APER? MIN",
#             ":SENS:DIG:VOLT:APER? MAX",
#             ":SENS:DIG:VOLT:RANG? MIN",
#             ":SENS:DIG:VOLT:RANG? MAX",
#         ):
#             try:
#                 out.append(f"{q.split('?')[0].split(':')[-1]}"
#                            f"{'MIN' if 'MIN' in q else 'MAX'}="
#                            f"{daq.query(q).strip()}")
#             except Exception as exc:
#                 out.append(f"{q} -> error {exc}")
#         self._drain_errors()
#         return "; ".join(out)

#     @setting(4, returns="i")
#     def get_buffer_fill(self, c):
#         """Live progress / trigger-link diagnostic."""
#         return int(float(self.daq.query(':TRAC:ACT? "defbuffer1"')))

#     @setting(5, returns="")
#     def abort(self, c):
#         """Stop a trigger model that is stuck waiting for edges."""
#         self.daq.write(":ABOR")
#         self._armed_count = 0

#     @setting(8, returns="v")
#     def line_frequency(self, c):
#         """Mains frequency the instrument thinks it is on. Use this to pick
#         an integer-NPLC aperture and a line-synchronous trigger spacing."""
#         return float(self.daq.query(":SYST:LFR?").strip())

#     @setting(21, num_samples="i", vrange="v", returns="s")
#     def probe_binary2(self, c, num_samples=200, vrange=1.0):
#         """Round 2: check the buffer, then look at the raw bytes.

#         Round 1 showed every format accepted but every read empty. Either the
#         buffer is empty when we read it, or the DAQ will not serve buffer
#         reads in binary. This tells them apart.
#         """
#         daq = self.daq
#         n = int(num_samples)
#         out = []

#         def say(s):
#             out.append(s)
#             logging.info(f"probe_binary2: {s}")

#         say(f"resource : {daq.resource_name}")
#         say(f"timeout  : {daq.timeout} ms")
#         say(f"read_term: {daq.read_termination!r}")
#         say("")

#         # ---- fill the buffer ----
#         self._prepare_digitize(1_000_000, 0.0, float(vrange),
#                                max(n * 2, 10_000))
#         daq.write(':TRIG:LOAD "EMPTY"')
#         daq.write(':TRAC:CLE "defbuffer1"')
#         daq.write(f':TRIG:BLOC:MDIG 1, "defbuffer1", {n}')
#         daq.write(":INIT")
#         deadline = time.monotonic() + 10.0
#         got = 0
#         while time.monotonic() < deadline:
#             got = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
#             if got >= n:
#                 break
#             time.sleep(0.005)
#         say(f"buffer filled: {got}/{n} readings")
#         if got < n:
#             return "\n".join(out + ["could not fill the buffer -- aborted"])

#         query = f':TRAC:DATA? 1, {n}, "defbuffer1", READ'

#         # ---- ASCII reference, and confirm the read is non-destructive ----
#         daq.write(":FORM:DATA ASC")
#         self._drain_errors()
#         ref = [float(x) for x in daq.query(query).split(",")]
#         after = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
#         say(f"ASCII read: {len(ref)} values, buffer still holds {after}")
#         say(f"   first={ref[0]:+.6f}  last={ref[-1]:+.6f}")
#         say("")

#         # ---- raw bytes, one format at a time ----
#         for cmd, dtype in ((":FORM:DATA REAL", "d"),
#                            (":FORM:DATA SRE", "f")):
#             say(f"--- {cmd} ---")
#             daq.write("*CLS")
#             self._drain_errors()
#             daq.write(cmd)
#             errs = self._drain_errors()
#             say(f"   format set, errors: {errs or 'none'}")

#             # THE KEY CHECK: is the data still there right now?
#             live = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
#             say(f"   buffer holds {live} readings immediately before the read")
#             if live < n:
#                 say("   *** the buffer emptied -- this is NOT a binary "
#                     "problem, something is clearing it ***")
#                 continue

#             # what does the instrument ACTUALLY send?
#             old_term = daq.read_termination
#             try:
#                 daq.read_termination = None
#                 daq.write(query)
#                 raw = daq.read_raw()
#             except Exception as exc:
#                 say(f"   read_raw raised: {type(exc).__name__}: {exc}")
#                 try:
#                     daq.clear()
#                 except Exception:
#                     pass
#                 continue
#             finally:
#                 daq.read_termination = old_term

#             say(f"   read_raw returned {len(raw)} bytes")
#             say(f"   first 32 bytes: {raw[:32]!r}")
#             expect = n * (8 if dtype == "d" else 4)
#             if len(raw) < 2:
#                 say("   -> the DAQ sent essentially nothing")
#             elif raw[:1] != b"#":
#                 say("   -> not an IEEE block; it answered in ASCII, so this "
#                     "firmware ignores FORM:DATA for buffer reads")
#             else:
#                 ndig = int(chr(raw[1]))
#                 length = int(raw[2:2 + ndig]) if ndig else 0
#                 say(f"   -> IEEE header #{ndig}{length}, payload {length} "
#                     f"bytes (expected {expect} for {n} x {dtype})")
#                 if length == 0:
#                     say("   -> DECLARED EMPTY: the DAQ will not serve this "
#                         "buffer read in binary")
#             say("")

#         daq.write(":FORM:DATA ASC")
#         self._drain_errors()
#         return "\n".join(out)

# __server__ = TriggeredKeitDaq6510()


# if __name__ == "__main__":
#     from labrad import util

#     util.runServer(__server__)







# ### New version
# """
# LabRAD server for a Keithley DAQ6510 used as a photodiode readout.

# Measurement settings
# --------------------
#   front_pannel_voltage   : instrument-paced burst (SimpleLoop). Use for
#                            measuring the PD background/offset with the
#                            sequence stopped.
#   arm                    : configure + :INIT the external-trigger model and
#                            return as soon as the model is verifiably WAITING.
#   fetch                  : poll the buffer, then return (volts, rel_times).
#   ext_triggered_voltage  : legacy blocking arm+fetch, kept so old clients
#                            keep working. New code should use arm/fetch.

# Why arm/fetch instead of one blocking call
# ------------------------------------------
# The old adapter had to guess how long SCPI setup would take and sleep that
# long before starting the pulse streamer. Guess short and the first edges land
# while the model is still IDLE -- every reading shifts by one and ref/sig swap,
# which inverts your dips. `arm` polls :TRIG:STAT? until the model has actually
# left IDLE, so the caller can start the streamer on a real condition instead of
# a timer. It also removes ~0.4 s of dead time per frequency point.

# Ranging
# -------
# *RST turns DC autorange ON. In a triggered measurement that is bad twice over:
# an autorange event costs settling time (which can push you past the trigger
# spacing and drop an edge), and if REF and SIG land on different ranges the
# gain/offset difference goes straight into your contrast. So the range is
# pinned explicitly here. Pass vrange <= 0 only if you really want autorange.

# NPLC
# ----
# Normal-mode rejection of mains hum comes from integrating over an INTEGER
# number of line cycles. NPLC 1.0 = 16.67 ms at 60 Hz. Fractional NPLC (0.2,
# 0.6, ...) gives you essentially no line rejection. Use 1.0 if the trigger
# spacing allows it.

# ### BEGIN NODE INFO
# [info]
# name = triggered_KEIT_daq6510
# version = 2.0
# description =

# [startup]
# cmdline = %PYTHON% %FILE%
# timeout = 20

# [shutdown]
# message = 987654321
# timeout = 5
# ### END NODE INFO
# """

# import socket
# import logging
# import math
# import struct
# import time

# import pyvisa as visa
# from labrad.server import LabradServer, setting

# from utils import common
# from utils import tool_belt as tb

# # Binary transfer of the reading buffer. ASCII is fine for the few hundred
# # readings a CW-ODMR point produces, but digitize bursts are 1e4-1e6 samples
# # and ASCII transfer of those will dominate your cycle time.
# # USE_BINARY_TRANSFER = False
# USE_BINARY_TRANSFER = True
# BINARY_32_BIT = True
# # Aperture-to-overhead allowance used only for the warning in arm().
# PER_READING_OVERHEAD_S = 1.5e-3

# # [PATCH] Fast re-arm. arm_digitize() used to run _prepare_digitize() -- a VISA
# # device clear, *RST, *CLS, digitize function/range/rate/aperture and a buffer
# # resize -- on EVERY arm. A probe sweep arms ~3,000 times with identical
# # settings, so that was pure dead time. Now, when the rate, aperture and range
# # match the last clean setup and the buffer is already big enough, only the
# # trigger model is rebuilt (still from EMPTY, which is what prevents leftover
# # blocks and stale branch counters). Any error, any stale error in the queue,
# # any DC-volts use, or force_full_reset() sends the next arm through the full
# # reset again. Set False to get the old always-reset behaviour back.
# FAST_REARM = True


# class TriggeredKeitDaq6510(LabradServer):

#     name = "triggered_KEIT_daq6510"
#     pc_name = socket.gethostname()

#     # ------------------------------------------------------------------
#     # lifecycle
#     # ------------------------------------------------------------------

#     def initServer(self):
#         tb.configure_logging(self)
#         config = common.get_config_dict()

#         rm = visa.ResourceManager()
#         visa_address = config["DeviceIDs"][f"{self.name}_visa"]

#         logging.info(f"Connecting to DAQ6510 at {visa_address}...")
#         self.daq = rm.open_resource(visa_address, open_timeout=5000)
#         self.daq.read_termination = "\n"
#         self.daq.write_termination = "\n"

#         self.daq.write("*RST")
#         self._drain_errors()

#         # Front/rear is selected by the physical button on the mainframe;
#         # ROUTe:TERMinals is query-only, so we check it rather than set it.
#         terminals = self.daq.query(":ROUT:TERM?").strip()
#         if not terminals.upper().startswith("FRON"):
#             logging.warning(
#                 f"DAQ6510 terminals are set to {terminals!r}, not FRONT. "
#                 "Press the FRONT/REAR button on the mainframe."
#             )

#         # State carried from arm() to fetch().
#         self._armed_count = 0
#         self._armed_at = None

#         # [PATCH] The digitize setup the instrument is known to be in, so
#         # arm_digitize() can skip the full reset when nothing has changed.
#         self._dig_cfg = None
#         self._dig_buffer_points = 0

#         logging.info("Init complete")

#     def stopServer(self):
#         # Without this the VISA handle leaks and the next server start
#         # fails or hangs on a busy resource.
#         daq = getattr(self, "daq", None)
#         if daq is not None:
#             try:
#                 daq.write(":ABOR")
#             except Exception:
#                 pass
#             daq.close()

#     # ------------------------------------------------------------------
#     # helpers
#     # ------------------------------------------------------------------

#     def _drain_errors(self):
#         """Pop the whole error queue. :SYST:ERR? returns one entry per call,
#         so a single query leaves you reading stale errors forever after.
#         Returns a list of error strings (empty if clean).
#         """
#         errors = []
#         for _ in range(20):
#             err = self.daq.query(":SYST:ERR?").strip()
#             if err.startswith("0,"):
#                 break
#             errors.append(err)
#         return errors

#     def _prepare_dc_volts(self, nplc, autozero, vrange):
#         """Full reset, then configure DC volts. Resetting is what keeps state
#         (leftover trigger blocks, branch counters, digitize mode, ranging)
#         from leaking between settings.
#         """
#         daq = self.daq
#         self._dig_cfg = None  # [PATCH] DC volts replaces the digitize setup
#         daq.clear()          # flush the I/O buffer
#         daq.write(":ABOR")   # stop any model that is still running
#         daq.write("*RST")    # deletes trigger blocks and resets branch counters
#         daq.write("*CLS")    # clear status + error queues

#         daq.write(":SENS:FUNC 'VOLT:DC'")
#         daq.write(f":SENS:VOLT:DC:NPLC {float(nplc)}")
#         daq.write(f":SENS:VOLT:DC:AZER {'ON' if autozero else 'OFF'}")

#         # Fixed range. See module docstring for why this matters.
#         if vrange is not None and float(vrange) > 0:
#             daq.write(":SENS:VOLT:DC:RANG:AUTO OFF")
#             daq.write(f":SENS:VOLT:DC:RANG {float(vrange)}")
#         else:
#             logging.warning(
#                 "DC autorange left ON. A range change between the REF and SIG "
#                 "readings will show up as fake contrast."
#             )

#         # The digital averaging filter would silently average across triggers.
#         daq.write(":SENS:VOLT:DC:AVER:STAT OFF")

#         # Line sync would improve hum rejection but adds up to one mains cycle
#         # of latency per reading, which drops triggers. Keep it off and get the
#         # rejection from integer NPLC instead.
#         daq.write(":SENS:VOLT:DC:LINE:SYNC OFF")

#         # Uncomment if your transimpedance amp is high-impedance and you care:
#         # daq.write(":SENS:VOLT:DC:INP AUTO")

#         # Less display work per reading.
#         daq.write(":DISP:SCR PROC")

#         # Drain HERE, not later. A command this firmware does not like leaves
#         # an entry in the error queue, and the next _drain_errors() -- the one
#         # guarding the trigger-model setup -- would blame the trigger model for
#         # it. These are all non-fatal niceties, so warn and move on.
#         errors = self._drain_errors()
#         if errors:
#             logging.warning(f"DC-volts config produced errors (non-fatal): {errors}")

#     def _stats(self, volts):
#         # Computed inline rather than via the stdlib `statistics` module:
#         # this repo has a utils/statistics.py that shadows it on sys.path.
#         mean = sum(volts) / len(volts)
#         if len(volts) > 1:
#             var = sum((v - mean) ** 2 for v in volts) / (len(volts) - 1)
#             std = math.sqrt(var)
#         else:
#             std = 0.0
#         return mean, std

#     def _read_buffer(self, n, fields='READ', buffer_name="defbuffer1"):
#         """Return a flat list of floats from the reading buffer."""
#         daq = self.daq
#         cmd = f':TRAC:DATA? 1, {n}, "{buffer_name}", {fields}'

#         if not USE_BINARY_TRANSFER:
#             raw = daq.query(cmd)
#             return [float(x) for x in raw.split(",")]

#         # The DAQ6510 answers :TRAC:DATA? with an INDEFINITE-length IEEE block
#         # -- '#0', then the data, then the terminator, with NO byte count.
#         # pyvisa's query_binary_values() reads that 0 as "zero bytes" and
#         # hands back an empty list, which is why binary silently returned
#         # nothing. Read the bytes and slice by the count we already know.
#         n_vals = int(n) * len(fields.split(","))
#         code = "f" if BINARY_32_BIT else "d"
#         width = 4 if BINARY_32_BIT else 8
#         fmt_cmd = ":FORM:DATA SRE" if BINARY_32_BIT else ":FORM:DATA REAL"

#         old_term = daq.read_termination
#         try:
#             daq.write(fmt_cmd)
#             daq.write(":FORM:BORD SWAP")      # little-endian
#             daq.read_termination = None       # payload can contain \n
#             daq.write(cmd)
#             raw = daq.read_raw()
#         except Exception as exc:
#             self._dig_cfg = None   # [PATCH] full reset on the next arm
#             logging.warning(f"binary read failed ({exc}); clearing the "
#                             f"interface and falling back to ASCII")
#             try:
#                 daq.clear()
#             except Exception:
#                 pass
#             daq.read_termination = old_term
#             daq.write(":FORM:DATA ASC")
#             self._drain_errors()
#             return [float(x) for x in daq.query(cmd).split(",")]
#         finally:
#             daq.read_termination = old_term
#             try:
#                 daq.write(":FORM:DATA ASC")
#             except Exception:
#                 pass

#         if raw[:1] != b"#":
#             # It answered in ASCII after all -- decode it as such.
#             return [float(x) for x in raw.decode(errors="ignore").split(",")]

#         ndig = int(chr(raw[1]))
#         # '#0' = indefinite, data starts at byte 2.
#         # '#<k><len>' = definite, data starts after the k length digits.
#         start = 2 if ndig == 0 else 2 + ndig
#         need = n_vals * width
#         payload = raw[start:start + need]
#         if len(payload) != need:
#             self._dig_cfg = None   # [PATCH] full reset on the next arm
#             raise ValueError(
#                 f"binary read short: {len(payload)}/{need} bytes for "
#                 f"{n_vals} values (raw was {len(raw)} bytes)")
#         return list(struct.unpack(f"<{n_vals}{code}", payload))

#     def _prepare_digitize(self, srate, aperture_us, vrange, buffer_points):
#         """Full reset, then configure DIGITIZE volts.

#         Digitize is a SEPARATE measure function from DC volts -- selecting one
#         deselects the other, so nothing carries over from _prepare_dc_volts and
#         this has to configure from scratch.

#         What you give up vs DMM mode: no autozero, no autorange, no NPLC, and
#         16-bit resolution instead of 6.5 digits. What you gain: apertures down
#         to 1 us and clock-paced sampling up to 1 MS/s.

#         srate       : samples/s, 1000 .. 1_000_000
#         aperture_us : integration per sample in microseconds; <= 0 means AUTO,
#                       which sets it to 1/srate (the maximum, so the lowest
#                       noise for that rate). Minimum is 1 us.
#         vrange      : 0.1 | 1 | 10 | 100 | 1000. There is no autorange in
#                       digitize mode, so this MUST be right or you clip.
#         """
#         daq = self.daq
#         self._dig_cfg = None  # [PATCH] unknown until this finishes cleanly

#         srate = int(srate)
#         if not (1000 <= srate <= 1_000_000):
#             raise ValueError(f"srate must be 1e3..1e6 S/s, got {srate}")
#         if aperture_us is not None and float(aperture_us) > 0:
#             ap_s = float(aperture_us) * 1e-6
#             if ap_s < 1e-6:
#                 raise ValueError("aperture must be >= 1 us")
#             if ap_s > 1.0 / srate:
#                 raise ValueError(
#                     f"aperture {aperture_us} us exceeds the sample interval "
#                     f"{1e6 / srate:.3f} us at {srate} S/s"
#                 )
#         else:
#             ap_s = None

#         daq.clear()
#         daq.write(":ABOR")
#         daq.write("*RST")
#         daq.write("*CLS")

#         daq.write(':SENS:DIG:FUNC "VOLT"')
#         daq.write(f":SENS:DIG:VOLT:RANG {float(vrange)}")
#         daq.write(f":SENS:DIG:VOLT:SRAT {srate}")
#         if ap_s is None:
#             daq.write(":SENS:DIG:VOLT:APER AUTO")
#         else:
#             daq.write(f":SENS:DIG:VOLT:APER {ap_s:.9f}")

#         # defbuffer1 defaults to 100k readings. A pulsed sweep can easily want
#         # more, and a buffer that wraps silently overwrites your early samples.
#         daq.write(f':TRAC:POIN {int(buffer_points)}, "defbuffer1"')

#         errors = self._drain_errors()
#         if errors:
#             logging.warning(f"digitize config produced errors: {errors}")
#         else:
#             # [PATCH] only a setup that configured cleanly is reused
#             self._dig_cfg = self._digitize_key(srate, aperture_us, vrange)
#             self._dig_buffer_points = int(buffer_points)

#     @staticmethod
#     def _digitize_key(srate, aperture_us, vrange):
#         """[PATCH] What has to match for arm_digitize() to skip the reset."""
#         ap = (float(aperture_us)
#               if aperture_us is not None and float(aperture_us) > 0 else 0.0)
#         return (int(srate), ap, float(vrange))

#     def _await_armed(self, timeout_s=5.0):
#         """Block until the trigger model has actually left IDLE.

#         Shared by arm() and arm_digitize() so the two cannot drift apart. This
#         is what lets the caller start the pulse streamer on a real condition
#         rather than a guessed sleep.
#         """
#         daq = self.daq
#         state = "UNKNOWN"
#         deadline = time.monotonic() + float(timeout_s)
#         while time.monotonic() < deadline:
#             try:
#                 state = daq.query(":TRIG:STAT?").strip().split(";")[0].upper()
#             except Exception:
#                 state = "UNKNOWN"
#             if state and not state.startswith("IDLE"):
#                 return state
#             time.sleep(0.002)
#         daq.write(":ABOR")
#         raise Exception(
#             f"trigger model never left IDLE after :INIT (last state {state!r})."
#         )

#     def _fetch_legacy(self, n, buffer_name="defbuffer1"):
#         volts = self._read_buffer(n, "READ", buffer_name)
#         mean, std = self._stats(volts)
#         return volts, mean, std

#     # ------------------------------------------------------------------
#     # settings
#     # ------------------------------------------------------------------

#     @setting(
#         2,
#         count="i",
#         delay="v",
#         nplc="v",
#         autozero="b",
#         vrange="v",
#         returns="(*v, v, v)",
#     )
#     def front_pannel_voltage(
#         self, c, count=10, delay=0.05, nplc=1.0, autozero=True, vrange=0.0
#     ):
#         """Instrument-paced burst of `count` readings spaced by `delay` seconds.

#         Handy for measuring the PD background: block the collection path (or
#         park off the NV) with the laser running, take a few hundred readings,
#         and feed the mean back in as pd_offset_v.
#         """
#         daq = self.daq
#         daq.timeout = int((count * delay + 10) * 1000)

#         self._prepare_dc_volts(nplc, autozero, vrange)

#         daq.write(':TRAC:CLE "defbuffer1"')
#         daq.write(f':TRIG:LOAD "SimpleLoop", {count}, {delay}, "defbuffer1"')

#         errors = self._drain_errors()
#         if errors:
#             raise Exception(f"DAQ rejected setup: {errors}")

#         daq.write(":INIT")
#         daq.query("*OPC?")   # safe here: SimpleLoop is self-paced, always finishes

#         n = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
#         if n == 0:
#             raise Exception("No readings taken.")

#         return self._fetch_legacy(n)

#     @setting(
#         6,
#         count="i",
#         edge="s",
#         nplc="v",
#         autozero="b",
#         vrange="v",
#         spacing_s="v",
#         returns="s",
#     )
#     def arm(
#         self,
#         c,
#         count=10,
#         edge="RIS",
#         nplc=1.0,
#         autozero=False,
#         vrange=0.0,
#         spacing_s=0.0,
#     ):
#         """Configure and start the external-trigger model, then confirm it is
#         actually waiting for edges before returning.

#         The caller may start the pulse streamer as soon as this returns.

#         edge: RIS | FALL | EITH.  Use RIS. With a wide gate, EITH would give
#         two readings per window and ref/sig pairing would break.

#         spacing_s is advisory only -- pass the sequence's trigger spacing and
#         this will warn if the aperture cannot fit inside it.
#         """
#         daq = self.daq

#         if float(spacing_s) > 0:
#             try:
#                 line_hz = float(daq.query(":SYST:LFR?").strip())
#             except Exception:
#                 line_hz = 60.0
#             aperture_s = float(nplc) / line_hz
#             if aperture_s + PER_READING_OVERHEAD_S > float(spacing_s):
#                 logging.warning(
#                     f"aperture {aperture_s * 1e3:.2f} ms + overhead does not fit "
#                     f"in trigger spacing {float(spacing_s) * 1e3:.2f} ms. "
#                     f"Expect ~half the triggers to be dropped. Lower NPLC or "
#                     f"lengthen the sequence."
#                 )

#         self._prepare_dc_volts(nplc, autozero, vrange)
#         daq.write(f":TRIG:EXT:IN:EDGE {edge}")

#         # Load an empty model FIRST. Overwriting blocks 1-4 in place leaves
#         # any higher-numbered blocks from a previous model alive, and leaves
#         # the branch counter at its old value -- which is why a re-run
#         # returns 1 reading instead of `count`.
#         daq.write(':TRIG:LOAD "EMPTY"')
#         daq.write(':TRAC:CLE "defbuffer1"')
#         daq.write(':TRIG:BLOC:BUFF:CLEAR 1, "defbuffer1"')
#         daq.write(":TRIG:BLOC:WAIT 2, EXT")
#         daq.write(':TRIG:BLOC:MEAS 3, "defbuffer1"')
#         daq.write(f":TRIG:BLOC:BRAN:COUN 4, {count}, 2")

#         errors = self._drain_errors()
#         if errors:
#             raise Exception(f"DAQ rejected trigger-model setup: {errors}")

#         daq.timeout = 5000
#         daq.write(":INIT")

#         # This is the whole point of the arm/fetch split: block on the state
#         # machine actually being live, not on a guessed sleep.
#         state = self._await_armed(5.0)
#         self._armed_count = int(count)
#         self._armed_at = time.monotonic()
#         return state

#     @setting(7, count="i", timeout_s="v", want_rel="b", returns="(*v, *v)")
#     def fetch(self, c, count=0, timeout_s=60.0, want_rel=True):
#         """Wait for `count` triggered readings, then return (volts, rel_times).

#         rel_times are the buffer's relative timestamps in seconds. The caller
#         can difference them to spot a dropped edge -- a gap of ~2x the nominal
#         trigger spacing means one edge went missing, which misaligns every
#         ref/sig pair after it.

#         A short return is NOT an error here; the caller decides what to do
#         with a partial point.
#         """
#         daq = self.daq
#         want = int(count) if int(count) > 0 else int(self._armed_count)

#         daq.timeout = 5000
#         deadline = time.monotonic() + float(timeout_s)
#         n = 0
#         while time.monotonic() < deadline:
#             n = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
#             if n >= want:
#                 break
#             time.sleep(0.005)

#         if n < want:
#             daq.write(":ABOR")
#             logging.warning(
#                 f"only {n}/{want} readings arrived in {timeout_s:.1f} s. "
#                 "Either edges are missing, or the DAQ is too slow for the "
#                 "trigger spacing."
#             )

#         self._armed_count = 0
#         if n == 0:
#             return [0.0], [0.0]

#         # vals = self._read_buffer(n, "READ,REL")
        
#         # REL doubles the transfer. It exists only to spot a dropped edge from
#         # the timestamp spacing; once that is confirmed for a given sequence,
#         # READ alone halves the bytes for no loss.
#         if not want_rel:
#             # NOT an empty list: LabRAD cannot infer a type for [] and the
#             # declared return of (*v, *v) then fails to flatten. One dummy
#             # element is enough to type it, and the client treats any rel
#             # shorter than volts as "no timestamps".
#             return self._read_buffer(n, "READ"), [0.0]

#         vals = self._read_buffer(n, "READ,REL")

#         volts = vals[0::2]
#         rel = vals[1::2]
#         # Defensive: if REL was rejected we get one value per reading.
#         if len(rel) != len(volts):
#             volts = vals
#             rel = [0.0] * len(vals)
#         return volts, rel

#     @setting(
#         3,
#         count="i",
#         edge="s",
#         timeout_s="v",
#         nplc="v",
#         autozero="b",
#         vrange="v",
#         returns="(*v, v, v)",
#     )
#     def ext_triggered_voltage(
#         self,
#         c,
#         count=10,
#         edge="RIS",
#         timeout_s=60.0,
#         nplc=1.0,
#         autozero=False,
#         vrange=0.0,
#     ):
#         """Legacy blocking arm+fetch. Kept for old clients.

#         This cannot be used safely by a caller that starts the pulse streamer
#         after calling it, because the arming happens inside. New code should
#         call arm() then fetch().
#         """
#         self.arm(c, count, edge, nplc, autozero, vrange, 0.0)
#         volts, _rel = self.fetch(c, count, timeout_s)
#         if not volts:
#             raise Exception(
#                 "No readings taken -- no trigger edges arrived within timeout."
#             )
#         mean, std = self._stats(volts)
#         return volts, mean, std

#     @setting(
#         10,
#         num_triggers="i",
#         samples_per_trigger="i",
#         srate="i",
#         aperture_us="v",
#         vrange="v",
#         edge="s",
#         returns="s",
#     )
#     def arm_digitize(
#         self,
#         c,
#         num_triggers=1,
#         samples_per_trigger=1000,
#         srate=1_000_000,
#         aperture_us=0.0,
#         vrange=1.0,
#         edge="RIS",
#     ):
#         """Arm for `num_triggers` edges, each capturing a CONTIGUOUS BURST of
#         `samples_per_trigger` samples on the instrument's own clock.

#         This is the right shape for pulsed work, and it is deliberately NOT
#         the one-trigger-per-window pattern that arm() uses. Re-arming between
#         triggers costs far more than a microsecond, so asking for one edge per
#         1 us window would drop nearly every edge. Here, one edge starts a burst
#         and the DAQ free-runs through it at `srate`: only the FIRST sample
#         carries trigger latency, every sample after it is clock-accurate
#         relative to that first one.

#         So: put one rising edge at a fixed point in your sequence, make the
#         burst long enough to span polarization + signal readout + reference,
#         and slice the windows out by array index afterwards. That also means
#         you can re-window the same raw data later if you decide the gate was
#         in the wrong place -- which, the first few times, it will be.

#         Total samples land in defbuffer1 in acquisition order:
#             [trig0_s0 ... trig0_sN-1, trig1_s0 ... trig1_sN-1, ...]
#         so the client reshapes to (num_triggers, samples_per_trigger).

#         Returns the trigger-model state once it is confirmed live; the caller
#         may start the pulse streamer immediately after this returns.
#         """
#         daq = self.daq

#         total = int(num_triggers) * int(samples_per_trigger)
#         if total <= 0:
#             raise ValueError("num_triggers * samples_per_trigger must be > 0")

#         # Headroom so a stray extra edge does not wrap the buffer and quietly
#         # overwrite the start of the capture.
#         buffer_points = max(int(total * 1.1), 10_000)

#         # [PATCH] Skip the full reset + reconfiguration when the instrument is
#         # already in exactly this digitize setup with a big enough buffer.
#         fast = (FAST_REARM
#                 and self._dig_cfg == self._digitize_key(srate, aperture_us,
#                                                         vrange)
#                 and self._dig_buffer_points >= buffer_points)
#         if fast:
#             daq.write(":ABOR")   # normally IDLE already; harmless if so
#             stale = self._drain_errors()
#             if stale:
#                 # Something happened since the last arm. Do not build on it.
#                 logging.warning(f"errors queued before re-arm ({stale}); "
#                                 f"doing a full reset instead")
#                 fast = False
#         if not fast:
#             self._prepare_digitize(srate, aperture_us, vrange, buffer_points)

#         try:
#             daq.write(f":TRIG:EXT:IN:EDGE {edge}")

#             # Load empty FIRST: overwriting blocks in place leaves
#             # higher-numbered blocks from a previous model alive and leaves
#             # the branch counter at its old value.
#             daq.write(':TRIG:LOAD "EMPTY"')
#             daq.write(':TRAC:CLE "defbuffer1"')
#             daq.write(':TRIG:BLOC:BUFF:CLEAR 1, "defbuffer1"')
#             daq.write(":TRIG:BLOC:WAIT 2, EXT")
#             # MDIG = measure/digitize N samples back-to-back, one block
#             # execution.
#             daq.write(
#                 f':TRIG:BLOC:MDIG 3, "defbuffer1", {int(samples_per_trigger)}'
#             )
#             daq.write(f":TRIG:BLOC:BRAN:COUN 4, {int(num_triggers)}, 2")

#             errors = self._drain_errors()
#             if errors:
#                 raise Exception(
#                     f"DAQ rejected digitize trigger model: {errors}")

#             daq.timeout = 5000
#             daq.write(":INIT")

#             state = self._await_armed(5.0)
#         except Exception:
#             self._dig_cfg = None   # [PATCH] never re-arm fast on a failed setup
#             raise
#         self._armed_count = total
#         self._armed_at = time.monotonic()

#         burst_s = int(samples_per_trigger) / float(srate)
#         logging.info(
#             f"digitize armed ({'fast re-arm' if fast else 'full reset'}): "
#             f"{num_triggers} x {samples_per_trigger} samples "
#             f"@ {srate} S/s ({burst_s * 1e6:.1f} us per burst, {total} total)"
#         )
#         return state

#     @setting(
#         11,
#         num_samples="i",
#         srate="i",
#         aperture_us="v",
#         vrange="v",
#         timeout_s="v",
#         returns="(*v, *v)",
#     )
#     def digitize_burst(
#         self,
#         c,
#         num_samples=10_000,
#         srate=1_000_000,
#         aperture_us=0.0,
#         vrange=1.0,
#         timeout_s=30.0,
#     ):
#         """Free-running digitize burst -- NO external trigger, starts at once.

#         Returns (volts, rel_times) where rel_times are seconds from the first
#         sample.

#         This is the diagnostic to run FIRST, before building any pulsed
#         sequence, because it needs no sequence changes at all: chop the laser
#         with the pulse streamer at a few kHz, capture at 1 MS/s, and look at
#         the edge. The 10-90% rise time you measure is your photodiode +
#         transimpedance amp bandwidth, and it is the hard ceiling on your time
#         resolution no matter what the DAQ is capable of. A high-gain TIA built
#         for NV photoluminescence is often 1-10 kHz, in which case the DAQ will
#         cheerfully hand you 1 us samples of a signal already smoothed over 100
#         us, and nothing downstream can undo that.
#         """
#         daq = self.daq

#         n = int(num_samples)
#         if n <= 0:
#             raise ValueError("num_samples must be > 0")

#         buffer_points = max(int(n * 1.1), 10_000)
#         self._prepare_digitize(srate, aperture_us, vrange, buffer_points)

#         daq.write(':TRIG:LOAD "EMPTY"')
#         daq.write(':TRAC:CLE "defbuffer1"')
#         daq.write(':TRIG:BLOC:BUFF:CLEAR 1, "defbuffer1"')
#         daq.write(f':TRIG:BLOC:MDIG 2, "defbuffer1", {n}')

#         errors = self._drain_errors()
#         if errors:
#             raise Exception(f"DAQ rejected digitize burst model: {errors}")

#         expected_s = n / float(srate)
#         daq.timeout = int(max(expected_s * 2.0, 5.0) * 1000)
#         daq.write(":INIT")

#         deadline = time.monotonic() + max(float(timeout_s), expected_s * 2 + 5)
#         got = 0
#         while time.monotonic() < deadline:
#             got = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
#             if got >= n:
#                 break
#             time.sleep(0.002)

#         if got < n:
#             daq.write(":ABOR")
#             logging.warning(f"digitize burst: only {got}/{n} samples arrived")
#         if got == 0:
#             return [0.0], [0.0]

#         vals = self._read_buffer(got, "READ,REL")
#         volts = vals[0::2]
#         rel = vals[1::2]
#         if len(rel) != len(volts):
#             volts, rel = vals, [0.0] * len(vals)
#         return volts, rel

#     @setting(12, returns="s")
#     def digitize_capabilities(self, c):
#         """Report the digitize limits this instrument actually enforces.

#         Worth querying once rather than trusting the manual: aperture and rate
#         limits differ between firmware revisions.
#         """
#         daq = self.daq
#         out = []
#         for q in (
#             ":SENS:DIG:VOLT:SRAT? MIN",
#             ":SENS:DIG:VOLT:SRAT? MAX",
#             ":SENS:DIG:VOLT:APER? MIN",
#             ":SENS:DIG:VOLT:APER? MAX",
#             ":SENS:DIG:VOLT:RANG? MIN",
#             ":SENS:DIG:VOLT:RANG? MAX",
#         ):
#             try:
#                 out.append(f"{q.split('?')[0].split(':')[-1]}"
#                            f"{'MIN' if 'MIN' in q else 'MAX'}="
#                            f"{daq.query(q).strip()}")
#             except Exception as exc:
#                 out.append(f"{q} -> error {exc}")
#         self._drain_errors()
#         return "; ".join(out)

#     @setting(4, returns="i")
#     def get_buffer_fill(self, c):
#         """Live progress / trigger-link diagnostic."""
#         return int(float(self.daq.query(':TRAC:ACT? "defbuffer1"')))

#     @setting(5, returns="")
#     def abort(self, c):
#         """Stop a trigger model that is stuck waiting for edges."""
#         self.daq.write(":ABOR")
#         self._armed_count = 0

#     @setting(13, returns="")
#     def force_full_reset(self, c):
#         """[PATCH] Make the next arm_digitize() do the full *RST + setup.

#         Only needed after the instrument was touched outside this server
#         (front panel, another program), which the fast re-arm cannot see.
#         """
#         self._dig_cfg = None

#     @setting(8, returns="v")
#     def line_frequency(self, c):
#         """Mains frequency the instrument thinks it is on. Use this to pick
#         an integer-NPLC aperture and a line-synchronous trigger spacing."""
#         return float(self.daq.query(":SYST:LFR?").strip())

#     @setting(21, num_samples="i", vrange="v", returns="s")
#     def probe_binary2(self, c, num_samples=200, vrange=1.0):
#         """Round 2: check the buffer, then look at the raw bytes.

#         Round 1 showed every format accepted but every read empty. Either the
#         buffer is empty when we read it, or the DAQ will not serve buffer
#         reads in binary. This tells them apart.
#         """
#         daq = self.daq
#         n = int(num_samples)
#         out = []

#         def say(s):
#             out.append(s)
#             logging.info(f"probe_binary2: {s}")

#         say(f"resource : {daq.resource_name}")
#         say(f"timeout  : {daq.timeout} ms")
#         say(f"read_term: {daq.read_termination!r}")
#         say("")

#         # ---- fill the buffer ----
#         self._prepare_digitize(1_000_000, 0.0, float(vrange),
#                                max(n * 2, 10_000))
#         daq.write(':TRIG:LOAD "EMPTY"')
#         daq.write(':TRAC:CLE "defbuffer1"')
#         daq.write(f':TRIG:BLOC:MDIG 1, "defbuffer1", {n}')
#         daq.write(":INIT")
#         deadline = time.monotonic() + 10.0
#         got = 0
#         while time.monotonic() < deadline:
#             got = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
#             if got >= n:
#                 break
#             time.sleep(0.005)
#         say(f"buffer filled: {got}/{n} readings")
#         if got < n:
#             return "\n".join(out + ["could not fill the buffer -- aborted"])

#         query = f':TRAC:DATA? 1, {n}, "defbuffer1", READ'

#         # ---- ASCII reference, and confirm the read is non-destructive ----
#         daq.write(":FORM:DATA ASC")
#         self._drain_errors()
#         ref = [float(x) for x in daq.query(query).split(",")]
#         after = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
#         say(f"ASCII read: {len(ref)} values, buffer still holds {after}")
#         say(f"   first={ref[0]:+.6f}  last={ref[-1]:+.6f}")
#         say("")

#         # ---- raw bytes, one format at a time ----
#         for cmd, dtype in ((":FORM:DATA REAL", "d"),
#                            (":FORM:DATA SRE", "f")):
#             say(f"--- {cmd} ---")
#             daq.write("*CLS")
#             self._drain_errors()
#             daq.write(cmd)
#             errs = self._drain_errors()
#             say(f"   format set, errors: {errs or 'none'}")

#             # THE KEY CHECK: is the data still there right now?
#             live = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
#             say(f"   buffer holds {live} readings immediately before the read")
#             if live < n:
#                 say("   *** the buffer emptied -- this is NOT a binary "
#                     "problem, something is clearing it ***")
#                 continue

#             # what does the instrument ACTUALLY send?
#             old_term = daq.read_termination
#             try:
#                 daq.read_termination = None
#                 daq.write(query)
#                 raw = daq.read_raw()
#             except Exception as exc:
#                 say(f"   read_raw raised: {type(exc).__name__}: {exc}")
#                 try:
#                     daq.clear()
#                 except Exception:
#                     pass
#                 continue
#             finally:
#                 daq.read_termination = old_term

#             say(f"   read_raw returned {len(raw)} bytes")
#             say(f"   first 32 bytes: {raw[:32]!r}")
#             expect = n * (8 if dtype == "d" else 4)
#             if len(raw) < 2:
#                 say("   -> the DAQ sent essentially nothing")
#             elif raw[:1] != b"#":
#                 say("   -> not an IEEE block; it answered in ASCII, so this "
#                     "firmware ignores FORM:DATA for buffer reads")
#             else:
#                 ndig = int(chr(raw[1]))
#                 length = int(raw[2:2 + ndig]) if ndig else 0
#                 say(f"   -> IEEE header #{ndig}{length}, payload {length} "
#                     f"bytes (expected {expect} for {n} x {dtype})")
#                 if length == 0:
#                     say("   -> DECLARED EMPTY: the DAQ will not serve this "
#                         "buffer read in binary")
#             say("")

#         daq.write(":FORM:DATA ASC")
#         self._drain_errors()
#         return "\n".join(out)

# __server__ = TriggeredKeitDaq6510()


# if __name__ == "__main__":
#     from labrad import util

#     util.runServer(__server__)














#### New version with PID feedback to the motor
"""
LabRAD server for a Keithley DAQ6510 used as a photodiode readout.

Measurement settings
--------------------
  front_pannel_voltage   : instrument-paced burst (SimpleLoop). Use for
                           measuring the PD background/offset with the
                           sequence stopped.
  arm                    : configure + :INIT the external-trigger model and
                           return as soon as the model is verifiably WAITING.
  fetch                  : poll the buffer, then return (volts, rel_times).
  ext_triggered_voltage  : legacy blocking arm+fetch, kept so old clients
                           keep working. New code should use arm/fetch.
  monitor_start          : free-running DC volts for a power monitor: set up
                           once, then the DAQ measures back to back into its
                           buffer until monitor_stop (or any other setting,
                           which reconfigures the DAQ and so ends it).
  monitor_read           : the readings taken since the last monitor_read,
                           with their relative timestamps. Cheap: no reset,
                           no reconfiguration, just the new part of the
                           buffer.
  monitor_stop           : stop the monitor's trigger model.

Why arm/fetch instead of one blocking call
------------------------------------------
The old adapter had to guess how long SCPI setup would take and sleep that
long before starting the pulse streamer. Guess short and the first edges land
while the model is still IDLE -- every reading shifts by one and ref/sig swap,
which inverts your dips. `arm` polls :TRIG:STAT? until the model has actually
left IDLE, so the caller can start the streamer on a real condition instead of
a timer. It also removes ~0.4 s of dead time per frequency point.

Ranging
-------
*RST turns DC autorange ON. In a triggered measurement that is bad twice over:
an autorange event costs settling time (which can push you past the trigger
spacing and drop an edge), and if REF and SIG land on different ranges the
gain/offset difference goes straight into your contrast. So the range is
pinned explicitly here. Pass vrange <= 0 only if you really want autorange.

NPLC
----
Normal-mode rejection of mains hum comes from integrating over an INTEGER
number of line cycles. NPLC 1.0 = 16.67 ms at 60 Hz. Fractional NPLC (0.2,
0.6, ...) gives you essentially no line rejection. Use 1.0 if the trigger
spacing allows it.

### BEGIN NODE INFO
[info]
name = triggered_KEIT_daq6510
version = 2.0
description =

[startup]
cmdline = %PYTHON% %FILE%
timeout = 20

[shutdown]
message = 987654321
timeout = 5
### END NODE INFO
"""

import socket
import logging
import math
import struct
import time

import pyvisa as visa
from labrad.server import LabradServer, setting

from utils import common
from utils import tool_belt as tb

# Binary transfer of the reading buffer. ASCII is fine for the few hundred
# readings a CW-ODMR point produces, but digitize bursts are 1e4-1e6 samples
# and ASCII transfer of those will dominate your cycle time.
# USE_BINARY_TRANSFER = False
USE_BINARY_TRANSFER = True
BINARY_32_BIT = True
# Aperture-to-overhead allowance used only for the warning in arm().
PER_READING_OVERHEAD_S = 1.5e-3


class TriggeredKeitDaq6510(LabradServer):

    name = "triggered_KEIT_daq6510"
    pc_name = socket.gethostname()

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    def initServer(self):
        tb.configure_logging(self)
        config = common.get_config_dict()

        rm = visa.ResourceManager()
        visa_address = config["DeviceIDs"][f"{self.name}_visa"]

        logging.info(f"Connecting to DAQ6510 at {visa_address}...")
        self.daq = rm.open_resource(visa_address, open_timeout=5000)
        self.daq.read_termination = "\n"
        self.daq.write_termination = "\n"

        self.daq.write("*RST")
        self._drain_errors()

        # Front/rear is selected by the physical button on the mainframe;
        # ROUTe:TERMinals is query-only, so we check it rather than set it.
        terminals = self.daq.query(":ROUT:TERM?").strip()
        if not terminals.upper().startswith("FRON"):
            logging.warning(
                f"DAQ6510 terminals are set to {terminals!r}, not FRONT. "
                "Press the FRONT/REAR button on the mainframe."
            )

        # State carried from arm() to fetch().
        self._armed_count = 0
        self._armed_at = None

        # State of the free-running monitor (monitor_start/read/stop).
        self._mon_active = False
        self._mon_next = 1        # buffer index of the next unread reading
        self._mon_capacity = 0    # buffer size the monitor got

        logging.info("Init complete")

    def stopServer(self):
        # Without this the VISA handle leaks and the next server start
        # fails or hangs on a busy resource.
        daq = getattr(self, "daq", None)
        if daq is not None:
            try:
                daq.write(":ABOR")
            except Exception:
                pass
            daq.close()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _drain_errors(self):
        """Pop the whole error queue. :SYST:ERR? returns one entry per call,
        so a single query leaves you reading stale errors forever after.
        Returns a list of error strings (empty if clean).
        """
        errors = []
        for _ in range(20):
            err = self.daq.query(":SYST:ERR?").strip()
            if err.startswith("0,"):
                break
            errors.append(err)
        return errors

    def _prepare_dc_volts(self, nplc, autozero, vrange):
        """Full reset, then configure DC volts. Resetting is what keeps state
        (leftover trigger blocks, branch counters, digitize mode, ranging)
        from leaking between settings.
        """
        daq = self.daq
        # Any reconfiguration ends a running monitor; monitor_start sets
        # this back once its own setup is done.
        self._mon_active = False
        daq.clear()          # flush the I/O buffer
        daq.write(":ABOR")   # stop any model that is still running
        daq.write("*RST")    # deletes trigger blocks and resets branch counters
        daq.write("*CLS")    # clear status + error queues

        daq.write(":SENS:FUNC 'VOLT:DC'")
        daq.write(f":SENS:VOLT:DC:NPLC {float(nplc)}")
        daq.write(f":SENS:VOLT:DC:AZER {'ON' if autozero else 'OFF'}")

        # Fixed range. See module docstring for why this matters.
        if vrange is not None and float(vrange) > 0:
            daq.write(":SENS:VOLT:DC:RANG:AUTO OFF")
            daq.write(f":SENS:VOLT:DC:RANG {float(vrange)}")
        else:
            logging.warning(
                "DC autorange left ON. A range change between the REF and SIG "
                "readings will show up as fake contrast."
            )

        # The digital averaging filter would silently average across triggers.
        daq.write(":SENS:VOLT:DC:AVER:STAT OFF")

        # Line sync would improve hum rejection but adds up to one mains cycle
        # of latency per reading, which drops triggers. Keep it off and get the
        # rejection from integer NPLC instead.
        daq.write(":SENS:VOLT:DC:LINE:SYNC OFF")

        # Uncomment if your transimpedance amp is high-impedance and you care:
        # daq.write(":SENS:VOLT:DC:INP AUTO")

        # Less display work per reading.
        daq.write(":DISP:SCR PROC")

        # Drain HERE, not later. A command this firmware does not like leaves
        # an entry in the error queue, and the next _drain_errors() -- the one
        # guarding the trigger-model setup -- would blame the trigger model for
        # it. These are all non-fatal niceties, so warn and move on.
        errors = self._drain_errors()
        if errors:
            logging.warning(f"DC-volts config produced errors (non-fatal): {errors}")

    def _stats(self, volts):
        # Computed inline rather than via the stdlib `statistics` module:
        # this repo has a utils/statistics.py that shadows it on sys.path.
        mean = sum(volts) / len(volts)
        if len(volts) > 1:
            var = sum((v - mean) ** 2 for v in volts) / (len(volts) - 1)
            std = math.sqrt(var)
        else:
            std = 0.0
        return mean, std

    def _read_buffer(self, n, fields='READ', buffer_name="defbuffer1",
                     start=1):
        """Return a flat list of floats from the reading buffer: n readings
        from buffer index `start` (1-based) on."""
        daq = self.daq
        start = int(start)
        cmd = (f':TRAC:DATA? {start}, {start + int(n) - 1}, '
               f'"{buffer_name}", {fields}')

        if not USE_BINARY_TRANSFER:
            raw = daq.query(cmd)
            return [float(x) for x in raw.split(",")]

        # The DAQ6510 answers :TRAC:DATA? with an INDEFINITE-length IEEE block
        # -- '#0', then the data, then the terminator, with NO byte count.
        # pyvisa's query_binary_values() reads that 0 as "zero bytes" and
        # hands back an empty list, which is why binary silently returned
        # nothing. Read the bytes and slice by the count we already know.
        n_vals = int(n) * len(fields.split(","))
        code = "f" if BINARY_32_BIT else "d"
        width = 4 if BINARY_32_BIT else 8
        fmt_cmd = ":FORM:DATA SRE" if BINARY_32_BIT else ":FORM:DATA REAL"

        old_term = daq.read_termination
        try:
            daq.write(fmt_cmd)
            daq.write(":FORM:BORD SWAP")      # little-endian
            daq.read_termination = None       # payload can contain \n
            daq.write(cmd)
            raw = daq.read_raw()
        except Exception as exc:
            logging.warning(f"binary read failed ({exc}); clearing the "
                            f"interface and falling back to ASCII")
            try:
                daq.clear()
            except Exception:
                pass
            daq.read_termination = old_term
            daq.write(":FORM:DATA ASC")
            self._drain_errors()
            return [float(x) for x in daq.query(cmd).split(",")]
        finally:
            daq.read_termination = old_term
            try:
                daq.write(":FORM:DATA ASC")
            except Exception:
                pass

        if raw[:1] != b"#":
            # It answered in ASCII after all -- decode it as such.
            return [float(x) for x in raw.decode(errors="ignore").split(",")]

        ndig = int(chr(raw[1]))
        # '#0' = indefinite, data starts at byte 2.
        # '#<k><len>' = definite, data starts after the k length digits.
        start = 2 if ndig == 0 else 2 + ndig
        need = n_vals * width
        payload = raw[start:start + need]
        if len(payload) != need:
            raise ValueError(
                f"binary read short: {len(payload)}/{need} bytes for "
                f"{n_vals} values (raw was {len(raw)} bytes)")
        return list(struct.unpack(f"<{n_vals}{code}", payload))

    def _prepare_digitize(self, srate, aperture_us, vrange, buffer_points):
        """Full reset, then configure DIGITIZE volts.

        Digitize is a SEPARATE measure function from DC volts -- selecting one
        deselects the other, so nothing carries over from _prepare_dc_volts and
        this has to configure from scratch.

        What you give up vs DMM mode: no autozero, no autorange, no NPLC, and
        16-bit resolution instead of 6.5 digits. What you gain: apertures down
        to 1 us and clock-paced sampling up to 1 MS/s.

        srate       : samples/s, 1000 .. 1_000_000
        aperture_us : integration per sample in microseconds; <= 0 means AUTO,
                      which sets it to 1/srate (the maximum, so the lowest
                      noise for that rate). Minimum is 1 us.
        vrange      : 0.1 | 1 | 10 | 100 | 1000. There is no autorange in
                      digitize mode, so this MUST be right or you clip.
        """
        daq = self.daq

        srate = int(srate)
        if not (1000 <= srate <= 1_000_000):
            raise ValueError(f"srate must be 1e3..1e6 S/s, got {srate}")
        if aperture_us is not None and float(aperture_us) > 0:
            ap_s = float(aperture_us) * 1e-6
            if ap_s < 1e-6:
                raise ValueError("aperture must be >= 1 us")
            if ap_s > 1.0 / srate:
                raise ValueError(
                    f"aperture {aperture_us} us exceeds the sample interval "
                    f"{1e6 / srate:.3f} us at {srate} S/s"
                )
        else:
            ap_s = None

        self._mon_active = False   # reconfiguring ends a running monitor
        daq.clear()
        daq.write(":ABOR")
        daq.write("*RST")
        daq.write("*CLS")

        daq.write(':SENS:DIG:FUNC "VOLT"')
        daq.write(f":SENS:DIG:VOLT:RANG {float(vrange)}")
        daq.write(f":SENS:DIG:VOLT:SRAT {srate}")
        if ap_s is None:
            daq.write(":SENS:DIG:VOLT:APER AUTO")
        else:
            daq.write(f":SENS:DIG:VOLT:APER {ap_s:.9f}")

        # defbuffer1 defaults to 100k readings. A pulsed sweep can easily want
        # more, and a buffer that wraps silently overwrites your early samples.
        daq.write(f':TRAC:POIN {int(buffer_points)}, "defbuffer1"')

        errors = self._drain_errors()
        if errors:
            logging.warning(f"digitize config produced errors: {errors}")

    def _await_armed(self, timeout_s=5.0):
        """Block until the trigger model has actually left IDLE.

        Shared by arm() and arm_digitize() so the two cannot drift apart. This
        is what lets the caller start the pulse streamer on a real condition
        rather than a guessed sleep.
        """
        daq = self.daq
        state = "UNKNOWN"
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            try:
                state = daq.query(":TRIG:STAT?").strip().split(";")[0].upper()
            except Exception:
                state = "UNKNOWN"
            if state and not state.startswith("IDLE"):
                return state
            time.sleep(0.002)
        daq.write(":ABOR")
        raise Exception(
            f"trigger model never left IDLE after :INIT (last state {state!r})."
        )

    def _fetch_legacy(self, n, buffer_name="defbuffer1"):
        volts = self._read_buffer(n, "READ", buffer_name)
        mean, std = self._stats(volts)
        return volts, mean, std

    # ------------------------------------------------------------------
    # settings
    # ------------------------------------------------------------------

    @setting(
        2,
        count="i",
        delay="v",
        nplc="v",
        autozero="b",
        vrange="v",
        returns="(*v, v, v)",
    )
    def front_pannel_voltage(
        self, c, count=10, delay=0.05, nplc=1.0, autozero=True, vrange=0.0
    ):
        """Instrument-paced burst of `count` readings spaced by `delay` seconds.

        Handy for measuring the PD background: block the collection path (or
        park off the NV) with the laser running, take a few hundred readings,
        and feed the mean back in as pd_offset_v.
        """
        daq = self.daq
        daq.timeout = int((count * delay + 10) * 1000)

        self._prepare_dc_volts(nplc, autozero, vrange)

        daq.write(':TRAC:CLE "defbuffer1"')
        daq.write(f':TRIG:LOAD "SimpleLoop", {count}, {delay}, "defbuffer1"')

        errors = self._drain_errors()
        if errors:
            raise Exception(f"DAQ rejected setup: {errors}")

        daq.write(":INIT")
        daq.query("*OPC?")   # safe here: SimpleLoop is self-paced, always finishes

        n = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
        if n == 0:
            raise Exception("No readings taken.")

        return self._fetch_legacy(n)

    @setting(
        6,
        count="i",
        edge="s",
        nplc="v",
        autozero="b",
        vrange="v",
        spacing_s="v",
        returns="s",
    )
    def arm(
        self,
        c,
        count=10,
        edge="RIS",
        nplc=1.0,
        autozero=False,
        vrange=0.0,
        spacing_s=0.0,
    ):
        """Configure and start the external-trigger model, then confirm it is
        actually waiting for edges before returning.

        The caller may start the pulse streamer as soon as this returns.

        edge: RIS | FALL | EITH.  Use RIS. With a wide gate, EITH would give
        two readings per window and ref/sig pairing would break.

        spacing_s is advisory only -- pass the sequence's trigger spacing and
        this will warn if the aperture cannot fit inside it.
        """
        daq = self.daq

        if float(spacing_s) > 0:
            try:
                line_hz = float(daq.query(":SYST:LFR?").strip())
            except Exception:
                line_hz = 60.0
            aperture_s = float(nplc) / line_hz
            if aperture_s + PER_READING_OVERHEAD_S > float(spacing_s):
                logging.warning(
                    f"aperture {aperture_s * 1e3:.2f} ms + overhead does not fit "
                    f"in trigger spacing {float(spacing_s) * 1e3:.2f} ms. "
                    f"Expect ~half the triggers to be dropped. Lower NPLC or "
                    f"lengthen the sequence."
                )

        self._prepare_dc_volts(nplc, autozero, vrange)
        daq.write(f":TRIG:EXT:IN:EDGE {edge}")

        # Load an empty model FIRST. Overwriting blocks 1-4 in place leaves
        # any higher-numbered blocks from a previous model alive, and leaves
        # the branch counter at its old value -- which is why a re-run
        # returns 1 reading instead of `count`.
        daq.write(':TRIG:LOAD "EMPTY"')
        daq.write(':TRAC:CLE "defbuffer1"')
        daq.write(':TRIG:BLOC:BUFF:CLEAR 1, "defbuffer1"')
        daq.write(":TRIG:BLOC:WAIT 2, EXT")
        daq.write(':TRIG:BLOC:MEAS 3, "defbuffer1"')
        daq.write(f":TRIG:BLOC:BRAN:COUN 4, {count}, 2")

        errors = self._drain_errors()
        if errors:
            raise Exception(f"DAQ rejected trigger-model setup: {errors}")

        daq.timeout = 5000
        daq.write(":INIT")

        # This is the whole point of the arm/fetch split: block on the state
        # machine actually being live, not on a guessed sleep.
        state = self._await_armed(5.0)
        self._armed_count = int(count)
        self._armed_at = time.monotonic()
        return state

    @setting(7, count="i", timeout_s="v", want_rel="b", returns="(*v, *v)")
    def fetch(self, c, count=0, timeout_s=60.0, want_rel=True):
        """Wait for `count` triggered readings, then return (volts, rel_times).

        rel_times are the buffer's relative timestamps in seconds. The caller
        can difference them to spot a dropped edge -- a gap of ~2x the nominal
        trigger spacing means one edge went missing, which misaligns every
        ref/sig pair after it.

        A short return is NOT an error here; the caller decides what to do
        with a partial point.
        """
        daq = self.daq
        want = int(count) if int(count) > 0 else int(self._armed_count)

        daq.timeout = 5000
        deadline = time.monotonic() + float(timeout_s)
        n = 0
        while time.monotonic() < deadline:
            n = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
            if n >= want:
                break
            time.sleep(0.005)

        if n < want:
            daq.write(":ABOR")
            logging.warning(
                f"only {n}/{want} readings arrived in {timeout_s:.1f} s. "
                "Either edges are missing, or the DAQ is too slow for the "
                "trigger spacing."
            )

        self._armed_count = 0
        if n == 0:
            return [0.0], [0.0]

        # vals = self._read_buffer(n, "READ,REL")
        
        # REL doubles the transfer. It exists only to spot a dropped edge from
        # the timestamp spacing; once that is confirmed for a given sequence,
        # READ alone halves the bytes for no loss.
        if not want_rel:
            # NOT an empty list: LabRAD cannot infer a type for [] and the
            # declared return of (*v, *v) then fails to flatten. One dummy
            # element is enough to type it, and the client treats any rel
            # shorter than volts as "no timestamps".
            return self._read_buffer(n, "READ"), [0.0]

        vals = self._read_buffer(n, "READ,REL")

        volts = vals[0::2]
        rel = vals[1::2]
        # Defensive: if REL was rejected we get one value per reading.
        if len(rel) != len(volts):
            volts = vals
            rel = [0.0] * len(vals)
        return volts, rel

    @setting(
        3,
        count="i",
        edge="s",
        timeout_s="v",
        nplc="v",
        autozero="b",
        vrange="v",
        returns="(*v, v, v)",
    )
    def ext_triggered_voltage(
        self,
        c,
        count=10,
        edge="RIS",
        timeout_s=60.0,
        nplc=1.0,
        autozero=False,
        vrange=0.0,
    ):
        """Legacy blocking arm+fetch. Kept for old clients.

        This cannot be used safely by a caller that starts the pulse streamer
        after calling it, because the arming happens inside. New code should
        call arm() then fetch().
        """
        self.arm(c, count, edge, nplc, autozero, vrange, 0.0)
        volts, _rel = self.fetch(c, count, timeout_s)
        if not volts:
            raise Exception(
                "No readings taken -- no trigger edges arrived within timeout."
            )
        mean, std = self._stats(volts)
        return volts, mean, std

    @setting(
        10,
        num_triggers="i",
        samples_per_trigger="i",
        srate="i",
        aperture_us="v",
        vrange="v",
        edge="s",
        returns="s",
    )
    def arm_digitize(
        self,
        c,
        num_triggers=1,
        samples_per_trigger=1000,
        srate=1_000_000,
        aperture_us=0.0,
        vrange=1.0,
        edge="RIS",
    ):
        """Arm for `num_triggers` edges, each capturing a CONTIGUOUS BURST of
        `samples_per_trigger` samples on the instrument's own clock.

        This is the right shape for pulsed work, and it is deliberately NOT
        the one-trigger-per-window pattern that arm() uses. Re-arming between
        triggers costs far more than a microsecond, so asking for one edge per
        1 us window would drop nearly every edge. Here, one edge starts a burst
        and the DAQ free-runs through it at `srate`: only the FIRST sample
        carries trigger latency, every sample after it is clock-accurate
        relative to that first one.

        So: put one rising edge at a fixed point in your sequence, make the
        burst long enough to span polarization + signal readout + reference,
        and slice the windows out by array index afterwards. That also means
        you can re-window the same raw data later if you decide the gate was
        in the wrong place -- which, the first few times, it will be.

        Total samples land in defbuffer1 in acquisition order:
            [trig0_s0 ... trig0_sN-1, trig1_s0 ... trig1_sN-1, ...]
        so the client reshapes to (num_triggers, samples_per_trigger).

        Returns the trigger-model state once it is confirmed live; the caller
        may start the pulse streamer immediately after this returns.
        """
        daq = self.daq

        total = int(num_triggers) * int(samples_per_trigger)
        if total <= 0:
            raise ValueError("num_triggers * samples_per_trigger must be > 0")

        # Headroom so a stray extra edge does not wrap the buffer and quietly
        # overwrite the start of the capture.
        buffer_points = max(int(total * 1.1), 10_000)
        self._prepare_digitize(srate, aperture_us, vrange, buffer_points)

        daq.write(f":TRIG:EXT:IN:EDGE {edge}")

        # Load empty FIRST: overwriting blocks in place leaves higher-numbered
        # blocks from a previous model alive and leaves the branch counter at
        # its old value.
        daq.write(':TRIG:LOAD "EMPTY"')
        daq.write(':TRAC:CLE "defbuffer1"')
        daq.write(':TRIG:BLOC:BUFF:CLEAR 1, "defbuffer1"')
        daq.write(":TRIG:BLOC:WAIT 2, EXT")
        # MDIG = measure/digitize N samples back-to-back, one block execution.
        daq.write(
            f':TRIG:BLOC:MDIG 3, "defbuffer1", {int(samples_per_trigger)}'
        )
        daq.write(f":TRIG:BLOC:BRAN:COUN 4, {int(num_triggers)}, 2")

        errors = self._drain_errors()
        if errors:
            raise Exception(f"DAQ rejected digitize trigger model: {errors}")

        daq.timeout = 5000
        daq.write(":INIT")

        state = self._await_armed(5.0)
        self._armed_count = total
        self._armed_at = time.monotonic()

        burst_s = int(samples_per_trigger) / float(srate)
        logging.info(
            f"digitize armed: {num_triggers} x {samples_per_trigger} samples "
            f"@ {srate} S/s ({burst_s * 1e6:.1f} us per burst, {total} total)"
        )
        return state

    @setting(
        11,
        num_samples="i",
        srate="i",
        aperture_us="v",
        vrange="v",
        timeout_s="v",
        returns="(*v, *v)",
    )
    def digitize_burst(
        self,
        c,
        num_samples=10_000,
        srate=1_000_000,
        aperture_us=0.0,
        vrange=1.0,
        timeout_s=30.0,
    ):
        """Free-running digitize burst -- NO external trigger, starts at once.

        Returns (volts, rel_times) where rel_times are seconds from the first
        sample.

        This is the diagnostic to run FIRST, before building any pulsed
        sequence, because it needs no sequence changes at all: chop the laser
        with the pulse streamer at a few kHz, capture at 1 MS/s, and look at
        the edge. The 10-90% rise time you measure is your photodiode +
        transimpedance amp bandwidth, and it is the hard ceiling on your time
        resolution no matter what the DAQ is capable of. A high-gain TIA built
        for NV photoluminescence is often 1-10 kHz, in which case the DAQ will
        cheerfully hand you 1 us samples of a signal already smoothed over 100
        us, and nothing downstream can undo that.
        """
        daq = self.daq

        n = int(num_samples)
        if n <= 0:
            raise ValueError("num_samples must be > 0")

        buffer_points = max(int(n * 1.1), 10_000)
        self._prepare_digitize(srate, aperture_us, vrange, buffer_points)

        daq.write(':TRIG:LOAD "EMPTY"')
        daq.write(':TRAC:CLE "defbuffer1"')
        daq.write(':TRIG:BLOC:BUFF:CLEAR 1, "defbuffer1"')
        daq.write(f':TRIG:BLOC:MDIG 2, "defbuffer1", {n}')

        errors = self._drain_errors()
        if errors:
            raise Exception(f"DAQ rejected digitize burst model: {errors}")

        expected_s = n / float(srate)
        daq.timeout = int(max(expected_s * 2.0, 5.0) * 1000)
        daq.write(":INIT")

        deadline = time.monotonic() + max(float(timeout_s), expected_s * 2 + 5)
        got = 0
        while time.monotonic() < deadline:
            got = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
            if got >= n:
                break
            time.sleep(0.002)

        if got < n:
            daq.write(":ABOR")
            logging.warning(f"digitize burst: only {got}/{n} samples arrived")
        if got == 0:
            return [0.0], [0.0]

        vals = self._read_buffer(got, "READ,REL")
        volts = vals[0::2]
        rel = vals[1::2]
        if len(rel) != len(volts):
            volts, rel = vals, [0.0] * len(vals)
        return volts, rel

    @setting(12, returns="s")
    def digitize_capabilities(self, c):
        """Report the digitize limits this instrument actually enforces.

        Worth querying once rather than trusting the manual: aperture and rate
        limits differ between firmware revisions.
        """
        daq = self.daq
        out = []
        for q in (
            ":SENS:DIG:VOLT:SRAT? MIN",
            ":SENS:DIG:VOLT:SRAT? MAX",
            ":SENS:DIG:VOLT:APER? MIN",
            ":SENS:DIG:VOLT:APER? MAX",
            ":SENS:DIG:VOLT:RANG? MIN",
            ":SENS:DIG:VOLT:RANG? MAX",
        ):
            try:
                out.append(f"{q.split('?')[0].split(':')[-1]}"
                           f"{'MIN' if 'MIN' in q else 'MAX'}="
                           f"{daq.query(q).strip()}")
            except Exception as exc:
                out.append(f"{q} -> error {exc}")
        self._drain_errors()
        return "; ".join(out)

    @setting(4, returns="i")
    def get_buffer_fill(self, c):
        """Live progress / trigger-link diagnostic."""
        return int(float(self.daq.query(':TRAC:ACT? "defbuffer1"')))

    @setting(5, returns="")
    def abort(self, c):
        """Stop a trigger model that is stuck waiting for edges."""
        self.daq.write(":ABOR")
        self._armed_count = 0
        self._mon_active = False

    @setting(8, returns="v")
    def line_frequency(self, c):
        """Mains frequency the instrument thinks it is on. Use this to pick
        an integer-NPLC aperture and a line-synchronous trigger spacing."""
        return float(self.daq.query(":SYST:LFR?").strip())

    # ------------------------------------------------------------------
    # free-running monitor: a photodiode read continuously as a power
    # monitor, e.g. for the Ti:sapph power lock
    # ------------------------------------------------------------------

    @setting(
        30,
        nplc="v",
        autozero="b",
        vrange="v",
        buffer_points="i",
        returns="(v, i)",
    )
    def monitor_start(self, c, nplc=1.0, autozero=False, vrange=10.0,
                      buffer_points=1_000_000):
        """Start measuring DC volts back to back into defbuffer1, until
        monitor_stop(). Returns (aperture_s, buffer_capacity).

        The trigger model is just: clear the buffer, measure, branch back to
        the measure. No trigger edges are involved, so nothing in the pulse
        sequence has to change. The DAQ paces itself at its aperture plus
        overhead, about 50 readings/s at 1 PLC with autozero off. Read what
        has come in with monitor_read(); each call returns only the readings
        since the previous one.

        vrange must be fixed (> 0): a monitor that autoranges jumps by a
        settling time and a gain step whenever the power crosses a range
        boundary. 10 V covers a PDA-series amplified photodiode into the
        DAQ's high-impedance input.

        autozero: off by default, which about doubles the reading rate. The
        zero is refreshed once here at the start instead; a monitor run
        normally lasts minutes. Pass True for a long unattended log.

        buffer_points: the client restarts the monitor long before this
        fills (at ~50 readings/s, 1e6 is ~5 h). If the DAQ refuses the
        size, the default size is kept and returned as the capacity.
        Any other setting reconfigures the DAQ and so ends the monitor.
        """
        daq = self.daq
        if float(vrange) <= 0:
            raise ValueError("monitor_start needs a fixed range: vrange > 0")
        self._prepare_dc_volts(nplc, autozero, vrange)
        daq.timeout = 5000

        capacity = int(buffer_points)
        daq.write(f':TRAC:POIN {capacity}, "defbuffer1"')
        errors = self._drain_errors()
        if errors:
            logging.warning(f"monitor: buffer size {capacity} refused "
                            f"({errors}); keeping the instrument's size")
        try:
            capacity = int(float(daq.query(':TRAC:POIN? "defbuffer1"')))
        except Exception:
            pass

        # Empty model first, as in arm(): overwriting blocks in place leaves
        # higher-numbered blocks from an earlier model alive. The loop back
        # is a branch-always; if this firmware won't take that, a branch
        # counter with a count no run gets near (as arm() uses) does the
        # same.
        for loop_back in (":TRIG:BLOC:BRAN:ALW 3, 2",
                          ":TRIG:BLOC:BRAN:COUN 3, 100000000, 2"):
            daq.write(':TRIG:LOAD "EMPTY"')
            daq.write(':TRAC:CLE "defbuffer1"')
            daq.write(':TRIG:BLOC:BUFF:CLEAR 1, "defbuffer1"')
            daq.write(':TRIG:BLOC:MEAS 2, "defbuffer1"')
            daq.write(loop_back)
            errors = self._drain_errors()
            if not errors:
                break
            logging.warning(f"monitor: {loop_back!r} rejected ({errors})")
        else:
            raise Exception(f"DAQ rejected the monitor trigger model: {errors}")

        if not autozero:
            # One fresh zero now, since autozero is off from here on. A
            # firmware that doesn't know the command only loses that.
            daq.write(":SENS:AZER:ONCE")
            errors = self._drain_errors()
            if errors:
                logging.warning(f"monitor: AZER:ONCE not accepted ({errors})")

        daq.write(":INIT")
        state = self._await_armed(5.0)
        deadline = time.monotonic() + 1.0
        while (not state.startswith(("RUNN", "WAIT"))
               and time.monotonic() < deadline):
            time.sleep(0.01)  # e.g. still BUILDING
            state = daq.query(":TRIG:STAT?").strip().split(";")[0].upper()
        if not state.startswith(("RUNN", "WAIT")):
            daq.write(":ABOR")
            raise Exception(f"monitor trigger model is {state!r}, not running")

        self._mon_next = 1
        self._mon_capacity = capacity
        self._mon_active = True
        try:
            line_hz = float(daq.query(":SYST:LFR?").strip())
        except Exception:
            line_hz = 60.0
        logging.info(f"monitor started: {nplc} PLC, {vrange} V range, "
                     f"autozero {'on' if autozero else 'off'}, buffer "
                     f"{capacity}")
        return float(nplc) / line_hz, int(capacity)

    @setting(31, max_count="i", want_rel="b", returns="(i, i, *v, *v)")
    def monitor_read(self, c, max_count=0, want_rel=True):
        """The readings the monitor took since the last monitor_read.

        Returns (first_index, count, volts, rel_s): first_index is the
        1-based buffer index of volts[0], and rel_s the buffer's relative
        timestamps, in s from the monitor's first reading. count == 0 means
        nothing new; volts and rel_s then hold a single dummy 0.0 each,
        because LabRAD can't type an empty list here (as in fetch()).
        max_count > 0 caps how many come back in one call.
        """
        if not self._mon_active:
            raise Exception(
                "No monitor is running: call monitor_start. (Any other "
                "setting reconfigures the DAQ and ends the monitor.)")
        daq = self.daq
        daq.timeout = 5000
        n = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
        if self._mon_capacity and n >= self._mon_capacity:
            # A full circular buffer overwrites its oldest readings, so the
            # indices handed out so far no longer mean anything.
            self._mon_active = False
            daq.write(":ABOR")
            raise Exception(
                f"monitor buffer full ({n} readings): the client has to "
                "restart the monitor before that")
        start = int(self._mon_next)
        end = n if int(max_count) <= 0 else min(n, start + int(max_count) - 1)
        count = end - start + 1
        if count <= 0:
            return start, 0, [0.0], [0.0]
        if want_rel:
            vals = self._read_buffer(count, "READ,REL", start=start)
            volts, rel = vals[0::2], vals[1::2]
            if len(rel) != len(volts):   # REL rejected: one value each
                volts, rel = vals, [0.0] * len(vals)
        else:
            volts, rel = self._read_buffer(count, "READ", start=start), [0.0]
        self._mon_next = end + 1
        return start, int(count), volts, rel

    @setting(32, returns="i")
    def monitor_stop(self, c):
        """Stop the monitor. Returns how many readings it took (-1 if the
        DAQ didn't say)."""
        daq = self.daq
        daq.write(":ABOR")
        self._mon_active = False
        try:
            return int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
        except Exception:
            return -1

    @setting(33, returns="(b, i, i, s)")
    def monitor_status(self, c):
        """(running, readings in the buffer, next index monitor_read will
        return, trigger-model state), for diagnosing a monitor that stalls."""
        daq = self.daq
        n = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
        state = daq.query(":TRIG:STAT?").strip()
        return bool(self._mon_active), n, int(self._mon_next), state

    @setting(21, num_samples="i", vrange="v", returns="s")
    def probe_binary2(self, c, num_samples=200, vrange=1.0):
        """Round 2: check the buffer, then look at the raw bytes.

        Round 1 showed every format accepted but every read empty. Either the
        buffer is empty when we read it, or the DAQ will not serve buffer
        reads in binary. This tells them apart.
        """
        daq = self.daq
        n = int(num_samples)
        out = []

        def say(s):
            out.append(s)
            logging.info(f"probe_binary2: {s}")

        say(f"resource : {daq.resource_name}")
        say(f"timeout  : {daq.timeout} ms")
        say(f"read_term: {daq.read_termination!r}")
        say("")

        # ---- fill the buffer ----
        self._prepare_digitize(1_000_000, 0.0, float(vrange),
                               max(n * 2, 10_000))
        daq.write(':TRIG:LOAD "EMPTY"')
        daq.write(':TRAC:CLE "defbuffer1"')
        daq.write(f':TRIG:BLOC:MDIG 1, "defbuffer1", {n}')
        daq.write(":INIT")
        deadline = time.monotonic() + 10.0
        got = 0
        while time.monotonic() < deadline:
            got = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
            if got >= n:
                break
            time.sleep(0.005)
        say(f"buffer filled: {got}/{n} readings")
        if got < n:
            return "\n".join(out + ["could not fill the buffer -- aborted"])

        query = f':TRAC:DATA? 1, {n}, "defbuffer1", READ'

        # ---- ASCII reference, and confirm the read is non-destructive ----
        daq.write(":FORM:DATA ASC")
        self._drain_errors()
        ref = [float(x) for x in daq.query(query).split(",")]
        after = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
        say(f"ASCII read: {len(ref)} values, buffer still holds {after}")
        say(f"   first={ref[0]:+.6f}  last={ref[-1]:+.6f}")
        say("")

        # ---- raw bytes, one format at a time ----
        for cmd, dtype in ((":FORM:DATA REAL", "d"),
                           (":FORM:DATA SRE", "f")):
            say(f"--- {cmd} ---")
            daq.write("*CLS")
            self._drain_errors()
            daq.write(cmd)
            errs = self._drain_errors()
            say(f"   format set, errors: {errs or 'none'}")

            # THE KEY CHECK: is the data still there right now?
            live = int(float(daq.query(':TRAC:ACT? "defbuffer1"')))
            say(f"   buffer holds {live} readings immediately before the read")
            if live < n:
                say("   *** the buffer emptied -- this is NOT a binary "
                    "problem, something is clearing it ***")
                continue

            # what does the instrument ACTUALLY send?
            old_term = daq.read_termination
            try:
                daq.read_termination = None
                daq.write(query)
                raw = daq.read_raw()
            except Exception as exc:
                say(f"   read_raw raised: {type(exc).__name__}: {exc}")
                try:
                    daq.clear()
                except Exception:
                    pass
                continue
            finally:
                daq.read_termination = old_term

            say(f"   read_raw returned {len(raw)} bytes")
            say(f"   first 32 bytes: {raw[:32]!r}")
            expect = n * (8 if dtype == "d" else 4)
            if len(raw) < 2:
                say("   -> the DAQ sent essentially nothing")
            elif raw[:1] != b"#":
                say("   -> not an IEEE block; it answered in ASCII, so this "
                    "firmware ignores FORM:DATA for buffer reads")
            else:
                ndig = int(chr(raw[1]))
                length = int(raw[2:2 + ndig]) if ndig else 0
                say(f"   -> IEEE header #{ndig}{length}, payload {length} "
                    f"bytes (expected {expect} for {n} x {dtype})")
                if length == 0:
                    say("   -> DECLARED EMPTY: the DAQ will not serve this "
                        "buffer read in binary")
            say("")

        daq.write(":FORM:DATA ASC")
        self._drain_errors()
        return "\n".join(out)

__server__ = TriggeredKeitDaq6510()


if __name__ == "__main__":
    from labrad import util

    util.runServer(__server__)






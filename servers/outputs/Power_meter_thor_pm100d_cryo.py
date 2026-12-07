# """
# LabRAD server for the PM100D power meter on the cryo setup, through the TLPM
# driver that the Thorlabs Optical Power Monitor (OPM) software installs. The
# same kind of setup as the motor, which goes through the driver Kinesis
# installs.

# Not the labmates' power_meter_THOR_pm100d, which runs the PM100D on the other
# PC through NI-VISA. This one's name ends in _cryo so the two can't be mixed
# up, and both can live in the repo.

# Laid out like motor_THOR_kdc101: the serial number comes from the config
# file, logging goes through tool_belt, and the LabRAD node starts it from the
# NODE INFO block below.

# Settings
# --------
#   get_power         : one reading, in W. Blocks while the meter averages, so
#                       the server answers nothing else meanwhile.
#   set_wavelength    : set the correction wavelength, in nm, and return the
#                       value set. The sensor's response depends on wavelength,
#                       so readings are only right with this set to the laser's.
#   get_wavelength    : the correction wavelength, in nm.
#   set_average_count : how many samples the meter averages into a reading.
#   zero              : zero the meter (dark adjustment), with the beam blocked.

# Startup sets the units to W and turns autoranging on, so readings are in
# watts and don't clip as the power changes, whatever was set on the console.
# Wavelength and averaging stay as the meter has them; startup logs both.

# Setup on the PC the meter is plugged into
# -----------------------------------------
#   * Thorlabs Optical Power Monitor installed. It puts the TLPM driver at
#     TLPM_DLL below. The driver is a plain C library, which Python's built-in
#     ctypes calls directly: unlike Kinesis, nothing to pip install.
#   * The OPM app closed while the server runs. It holds the USB connection.
#   * The meter's serial number under DeviceIDs in the config file, next to
#     motor_THOR_kdc101_serial:
#         "power_meter_THOR_pm100d_cryo_serial": "P0034612",
#     Without it, the server opens the meter if it's the only one plugged in.
#     find_power_meter.py prints the serial without LabRAD.

# ### BEGIN NODE INFO
# [info]
# name = power_meter_THOR_pm100d_cryo
# version = 1.0
# description = Thorlabs PM100D power meter on the cryo setup, through the TLPM driver

# [startup]
# cmdline = %PYTHON% %FILE%
# timeout = 20

# [shutdown]
# message = 987654321
# timeout = 5
# ### END NODE INFO
# """

# import logging
# import os
# import socket
# import time
# from ctypes import (
#     CDLL,
#     POINTER,
#     byref,
#     c_char_p,
#     c_double,
#     c_int16,
#     c_int32,
#     c_uint16,
#     c_uint32,
#     create_string_buffer,
# )

# from labrad.server import LabradServer, setting

# from utils import common
# from utils import tool_belt as tb

# # TLPM driver, as installed by Optical Power Monitor (64-bit, to match 64-bit
# # Python).
# TLPM_DLL = r"C:\Program Files\IVI Foundation\VISA\Win64\Bin\TLPM_64.dll"

# # Bytes for each text the driver writes back (it needs at most 512).
# BUF_SIZE = 1024

# # Constants from the driver's header, TLPM.h.
# ATTR_SET_VAL, ATTR_MIN_VAL, ATTR_MAX_VAL = 0, 1, 2  # which wavelength to read
# POWER_UNIT_WATT = 0
# DARK_ADJUST_RUNNING = 1

# # Driver timeout, in ms: a base, plus a margin for each sample the meter
# # averages into a reading (a PM100D takes about 3 ms a sample).
# TIMEOUT_BASE_MS = 5_000
# TIMEOUT_PER_SAMPLE_MS = 10

# # Longest a zeroing may take, in s.
# ZERO_TIMEOUT_S = 60

# # The header's VISA types, as ctypes types.
# ViStatus = c_int32
# ViSession = c_uint32
# ViUInt32 = c_uint32
# ViBoolean = c_uint16
# ViInt16 = c_int16
# ViReal64 = c_double

# # C signatures of the driver functions used here. Declared so ctypes converts
# # arguments to the right C types: on its own it won't pass a Python float as
# # a C double.
# _PROTOTYPES = {
#     "TLPM_findRsrc": [ViSession, POINTER(ViUInt32)],
#     "TLPM_getRsrcInfo": [
#         ViSession, ViUInt32, c_char_p, c_char_p, c_char_p, POINTER(ViBoolean),
#     ],
#     "TLPM_getRsrcName": [ViSession, ViUInt32, c_char_p],
#     "TLPM_init": [c_char_p, ViBoolean, ViBoolean, POINTER(ViSession)],
#     "TLPM_close": [ViSession],
#     "TLPM_setTimeoutValue": [ViSession, ViUInt32],
#     "TLPM_getSensorInfo": [
#         ViSession, c_char_p, c_char_p, c_char_p,
#         POINTER(ViInt16), POINTER(ViInt16), POINTER(ViInt16),
#     ],
#     "TLPM_setPowerUnit": [ViSession, ViInt16],
#     "TLPM_setPowerAutoRange": [ViSession, ViBoolean],
#     "TLPM_setWavelength": [ViSession, ViReal64],
#     "TLPM_getWavelength": [ViSession, ViInt16, POINTER(ViReal64)],
#     "TLPM_setAvgCnt": [ViSession, ViInt16],
#     "TLPM_getAvgCnt": [ViSession, POINTER(ViInt16)],
#     "TLPM_measPower": [ViSession, POINTER(ViReal64)],
#     "TLPM_startDarkAdjust": [ViSession],
#     "TLPM_cancelDarkAdjust": [ViSession],
#     "TLPM_getDarkAdjustState": [ViSession, POINTER(ViInt16)],
# }


# def _load_tlpm():
#     """Load the driver, with every function in _PROTOTYPES declared and
#     raising RuntimeError, with the driver's own message, when it fails."""
#     if not os.path.isfile(TLPM_DLL):
#         raise RuntimeError(
#             f"{TLPM_DLL} not found. Install Thorlabs Optical Power Monitor, "
#             "or search the PC for TLPM_64.dll and update TLPM_DLL."
#         )
#     dll = CDLL(TLPM_DLL)
#     dll.TLPM_errorMessage.argtypes = [ViSession, ViStatus, c_char_p]
#     dll.TLPM_errorMessage.restype = ViStatus

#     def raise_on_error(status, func, args):
#         if status < 0:  # VISA convention: negative is an error
#             message = create_string_buffer(BUF_SIZE)
#             handle = args[0] if isinstance(args[0], int) else 0
#             dll.TLPM_errorMessage(handle, status, message)
#             raise RuntimeError(
#                 f"{func.__name__}: {_text(message)} "
#                 f"(status {status & 0xFFFFFFFF:#x})"
#             )
#         return status

#     for name, argtypes in _PROTOTYPES.items():
#         try:
#             func = getattr(dll, name)
#         except AttributeError:
#             # Missing from this driver version: only what calls it fails.
#             continue
#         func.argtypes = argtypes
#         func.restype = ViStatus
#         func.errcheck = raise_on_error
#     return dll


# def _text(buffer):
#     return buffer.value.decode(errors="replace").strip()


# """
# Power-range settings for the PM100D LabRAD server (power_meter_THOR_pm100d_cryo),
# which power_range_w in tisapph_power_vs_wavelength and power_meter_vs_wavelength
# calls.

# Copy the three methods into the server's class, next to its other settings.
# Renumber them if 10-12 are already taken there, rename self.inst if the server
# keeps its pyvisa resource under another name, then restart the server so
# LabRAD picks them up. The class below is only a holder so this file parses.

# The PM100D rounds a requested range up to the nearest one it has, so
# set_power_range returns the range it actually took.
# """


# class CopyTheseIntoTheServerClass:

#     @setting(10, upper_w="v[]", returns="v[]")
#     def set_power_range(self, c, upper_w):
#         """Stop autoranging and fix the range: the meter takes the smallest of
#         its ranges that covers upper_w (in W). Returns that range, in W."""
#         self.inst.write("SENS:POW:RANG:AUTO OFF")
#         self.inst.write(f"SENS:POW:RANG {upper_w:g}")
#         return float(self.inst.query("SENS:POW:RANG?"))

#     @setting(11, returns="b")
#     def get_auto_range(self, c):
#         """Whether the meter is autoranging."""
#         return self.inst.query("SENS:POW:RANG:AUTO?").strip() == "1"

#     @setting(12, on="b", returns="b")
#     def set_auto_range(self, c, on):
#         """Switch autoranging on or off. Returns the meter's new state."""
#         self.inst.write(f"SENS:POW:RANG:AUTO {'ON' if on else 'OFF'}")
#         return self.inst.query("SENS:POW:RANG:AUTO?").strip() == "1"

# class PowerMeterThorPm100dCryo(LabradServer):

#     name = "power_meter_THOR_pm100d_cryo"
#     pc_name = socket.gethostname()

#     # ------------------------------------------------------------------
#     # lifecycle
#     # ------------------------------------------------------------------

#     def initServer(self):
#         tb.configure_logging(self)
#         config = common.get_config_dict()

#         # Same lookup as the motor's f"{self.name}_serial", but optional:
#         # without it, the only meter plugged in is used.
#         serial = config["DeviceIDs"].get(f"{self.name}_serial")
#         self.serial = str(serial) if serial else None
#         self.dll = None
#         self.handle = None

#         logging.info("Connecting to the power meter...")
#         try:
#             self.dll = _load_tlpm()
#             self._connect()
#         except Exception:
#             logging.exception("Could not open the power meter.")
#             raise

#         logging.info("Init complete")

#     def stopServer(self):
#         # Release the meter so the next start, or the OPM app, can open it.
#         handle = getattr(self, "handle", None)
#         if handle:
#             try:
#                 self.dll.TLPM_close(handle)
#             except Exception:
#                 pass

#     # ------------------------------------------------------------------
#     # helpers
#     # ------------------------------------------------------------------

#     def _find(self):
#         """Resource name and model of our meter: the one with the serial in
#         the config, or with none there, the only one plugged in."""
#         count = ViUInt32()
#         self.dll.TLPM_findRsrc(0, byref(count))
#         meters = []  # (resource name, model, serial, available)
#         for i in range(count.value):
#             model, serial, maker, resource = (
#                 create_string_buffer(BUF_SIZE) for _ in range(4)
#             )
#             available = ViBoolean()
#             self.dll.TLPM_getRsrcInfo(
#                 0, i, model, serial, maker, byref(available)
#             )
#             self.dll.TLPM_getRsrcName(0, i, resource)
#             meters.append(
#                 (_text(resource), _text(model), _text(serial), available.value)
#             )

#         # A meter another program has open can come back with placeholders
#         # for its model and serial, so it can't be matched by serial.
#         seen = "; ".join(
#             f"{model} {serial}"
#             + ("" if available else ", flagged in use by another program")
#             for _, model, serial, available in meters
#         )
#         logging.info(f"The TLPM driver sees: {seen or 'no meter'}")
#         if not meters:
#             raise RuntimeError(
#                 "The TLPM driver sees no power meter. Check that the meter "
#                 "is on and plugged into USB."
#             )
#         if self.serial is None:
#             if len(meters) > 1:
#                 raise RuntimeError(
#                     f"No serial in the config, and the TLPM driver sees "
#                     f"several meters ({seen}). Add {self.name}_serial to the "
#                     "config."
#                 )
#             ours = meters[0]
#         else:
#             # By the serial the driver reports, or the one in the address,
#             # USB0::<vendor>::<product>::<serial>::INSTR.
#             matches = [
#                 m for m in meters
#                 if self.serial == m[2] or self.serial in m[0].split("::")
#             ]
#             if not matches:
#                 if all(m[3] for m in meters):
#                     hint = "Check the serial in the config."
#                 else:
#                     hint = (
#                         "If yours is the one in use, close whatever has it "
#                         "open, such as the Optical Power Monitor app: the "
#                         "driver can't read its serial meanwhile."
#                     )
#                 raise RuntimeError(
#                     f"Power meter {self.serial} is not among the meters the "
#                     f"TLPM driver sees ({seen}). {hint}"
#                 )
#             ours = matches[0]

#         resource, model, serial, available = ours
#         self.serial = self.serial or serial
#         return resource, model, available

#     def _connect(self):
#         resource, model, available = self._find()

#         handle = ViSession()
#         # ID query on, reset off, so the meter keeps its settings. Tried even
#         # when the driver flags the meter as in use: only failing to open it
#         # stops the server.
#         try:
#             self.dll.TLPM_init(resource.encode(), 1, 0, byref(handle))
#         except RuntimeError as err:
#             if available:
#                 raise
#             raise RuntimeError(
#                 f"The power meter is open in another program, so it can't be "
#                 f"opened here ({err}). Close the Optical Power Monitor app, "
#                 "and stop any other server or script using the meter."
#             ) from err
#         if not available:
#             logging.warning(
#                 "The driver flagged the meter as in use by another program, "
#                 "but it opened. If readings look odd, check that nothing else "
#                 "is using it."
#             )
#         self.handle = handle.value

#         # Readings in W whatever the console was set to, and autoranging so
#         # they don't clip.
#         self.dll.TLPM_setPowerUnit(self.handle, POWER_UNIT_WATT)
#         self.dll.TLPM_setPowerAutoRange(self.handle, 1)
#         count = self._average_count()
#         self._set_timeout(count)

#         sensor, sensor_serial, message = (
#             create_string_buffer(BUF_SIZE) for _ in range(3)
#         )
#         kind, subkind, flags = ViInt16(), ViInt16(), ViInt16()
#         self.dll.TLPM_getSensorInfo(
#             self.handle, sensor, sensor_serial, message,
#             byref(kind), byref(subkind), byref(flags),
#         )
#         logging.info(
#             f"Opened {model}, serial {self.serial}, sensor {_text(sensor)}: "
#             f"{self._wavelength():g} nm, averaging {count}, reading "
#             f"{self._power():.4g} W"
#         )

#     def _power(self):
#         power = ViReal64()
#         self.dll.TLPM_measPower(self.handle, byref(power))
#         return power.value

#     def _wavelength(self, which=ATTR_SET_VAL):
#         wavelength = ViReal64()
#         self.dll.TLPM_getWavelength(self.handle, which, byref(wavelength))
#         return wavelength.value

#     def _average_count(self):
#         count = ViInt16()
#         self.dll.TLPM_getAvgCnt(self.handle, byref(count))
#         return count.value

#     def _set_timeout(self, count):
#         """Give each reading time to finish, however many samples it
#         averages."""
#         try:
#             set_timeout = self.dll.TLPM_setTimeoutValue
#         except AttributeError:
#             return  # not in this driver version: keep the driver's default
#         set_timeout(self.handle, TIMEOUT_BASE_MS + TIMEOUT_PER_SAMPLE_MS * count)

#     # ------------------------------------------------------------------
#     # settings
#     # ------------------------------------------------------------------

#     @setting(2, returns="v")
#     def get_power(self, c):
#         """One power reading, in W."""
#         return self._power()

#     @setting(3, wavelength="v", returns="v")
#     def set_wavelength(self, c, wavelength):
#         """Set the correction wavelength, in nm, and return the value set."""
#         low = self._wavelength(ATTR_MIN_VAL)
#         high = self._wavelength(ATTR_MAX_VAL)
#         if not low <= wavelength <= high:
#             raise ValueError(
#                 f"{wavelength:g} nm is outside the sensor's "
#                 f"{low:g}-{high:g} nm range"
#             )
#         self.dll.TLPM_setWavelength(self.handle, wavelength)
#         return self._wavelength()

#     @setting(4, returns="v")
#     def get_wavelength(self, c):
#         """Correction wavelength, in nm."""
#         return self._wavelength()

#     @setting(5, count="i", returns="i")
#     def set_average_count(self, c, count):
#         """Average `count` samples into each reading and return the count
#         set. More is less noisy but slower: a PM100D takes about 3 ms a
#         sample."""
#         if not 1 <= count <= 32767:  # the driver takes a 16-bit count
#             raise ValueError(f"count must be 1 to 32767, not {count}")
#         self.dll.TLPM_setAvgCnt(self.handle, count)
#         count = self._average_count()
#         self._set_timeout(count)
#         logging.info(f"Averaging set to {count}")
#         return count

#     @setting(6, returns="v")
#     def zero(self, c):
#         """Zero the meter (dark adjustment) and return a reading, which
#         should now be near 0 W. Block the beam first."""
#         logging.info("Zeroing...")
#         self.dll.TLPM_startDarkAdjust(self.handle)
#         state = ViInt16(DARK_ADJUST_RUNNING)
#         deadline = time.monotonic() + ZERO_TIMEOUT_S
#         while state.value == DARK_ADJUST_RUNNING:
#             if time.monotonic() > deadline:
#                 self.dll.TLPM_cancelDarkAdjust(self.handle)
#                 raise RuntimeError(f"Zeroing took over {ZERO_TIMEOUT_S} s")
#             time.sleep(0.2)
#             self.dll.TLPM_getDarkAdjustState(self.handle, byref(state))
#         logging.info("Zeroed")
#         return self._power()


# __server__ = PowerMeterThorPm100dCryo()


# if __name__ == "__main__":
#     from labrad import util

#     util.runServer(__server__)







#### New version that can handle the hiccup

"""
LabRAD server for the PM100D power meter on the cryo setup, through the TLPM
driver that the Thorlabs Optical Power Monitor (OPM) software installs. The
same kind of setup as the motor, which goes through the driver Kinesis
installs.

Not the labmates' power_meter_THOR_pm100d, which runs the PM100D on the other
PC through NI-VISA. This one's name ends in _cryo so the two can't be mixed
up, and both can live in the repo.

Laid out like motor_THOR_kdc101: the serial number comes from the config
file, logging goes through tool_belt, and the LabRAD node starts it from the
NODE INFO block below.

Settings
--------
  get_power         : one reading, in W. Blocks while the meter averages, so
                      the server answers nothing else meanwhile.
  set_wavelength    : set the correction wavelength, in nm, and return the
                      value set. The sensor's response depends on wavelength,
                      so readings are only right with this set to the laser's.
  get_wavelength    : the correction wavelength, in nm.
  set_average_count : how many samples the meter averages into a reading.
  zero              : zero the meter (dark adjustment), with the beam blocked.

Startup sets the units to W and turns autoranging on, so readings are in
watts and don't clip as the power changes, whatever was set on the console.
Wavelength and averaging stay as the meter has them; startup logs both.

A glitch on the USB link (a stalled transfer, an I/O error) can leave the
connection unusable, so that every reading after it fails too. When a
reading fails, get_power reconnects, as at startup, puts back the wavelength
and averaging in case the meter lost them, and reads again. If the meter
can't be opened yet (USB still resetting), the reading fails and the next one
tries again.

Setup on the PC the meter is plugged into
-----------------------------------------
  * Thorlabs Optical Power Monitor installed. It puts the TLPM driver at
    TLPM_DLL below. The driver is a plain C library, which Python's built-in
    ctypes calls directly: unlike Kinesis, nothing to pip install.
  * The OPM app closed while the server runs. It holds the USB connection.
  * The meter's serial number under DeviceIDs in the config file, next to
    motor_THOR_kdc101_serial:
        "power_meter_THOR_pm100d_cryo_serial": "P0034612",
    Without it, the server opens the meter if it's the only one plugged in.
    find_power_meter.py prints the serial without LabRAD.

### BEGIN NODE INFO
[info]
name = power_meter_THOR_pm100d_cryo
version = 1.0
description = Thorlabs PM100D power meter on the cryo setup, through the TLPM driver

[startup]
cmdline = %PYTHON% %FILE%
timeout = 20

[shutdown]
message = 987654321
timeout = 5
### END NODE INFO
"""

import logging
import os
import socket
import time
from ctypes import (
    CDLL,
    POINTER,
    byref,
    c_char_p,
    c_double,
    c_int16,
    c_int32,
    c_uint16,
    c_uint32,
    create_string_buffer,
)

from labrad.server import LabradServer, setting

from utils import common
from utils import tool_belt as tb

# TLPM driver, as installed by Optical Power Monitor (64-bit, to match 64-bit
# Python).
TLPM_DLL = r"C:\Program Files\IVI Foundation\VISA\Win64\Bin\TLPM_64.dll"

# Bytes for each text the driver writes back (it needs at most 512).
BUF_SIZE = 1024

# Constants from the driver's header, TLPM.h.
ATTR_SET_VAL, ATTR_MIN_VAL, ATTR_MAX_VAL = 0, 1, 2  # which wavelength to read
POWER_UNIT_WATT = 0
DARK_ADJUST_RUNNING = 1

# Driver timeout, in ms: a base, plus a margin for each sample the meter
# averages into a reading (a PM100D takes about 3 ms a sample).
TIMEOUT_BASE_MS = 5_000
TIMEOUT_PER_SAMPLE_MS = 10

# Longest a zeroing may take, in s.
ZERO_TIMEOUT_S = 60

# The header's VISA types, as ctypes types.
ViStatus = c_int32
ViSession = c_uint32
ViUInt32 = c_uint32
ViBoolean = c_uint16
ViInt16 = c_int16
ViReal64 = c_double

# C signatures of the driver functions used here. Declared so ctypes converts
# arguments to the right C types: on its own it won't pass a Python float as
# a C double.
_PROTOTYPES = {
    "TLPM_findRsrc": [ViSession, POINTER(ViUInt32)],
    "TLPM_getRsrcInfo": [
        ViSession, ViUInt32, c_char_p, c_char_p, c_char_p, POINTER(ViBoolean),
    ],
    "TLPM_getRsrcName": [ViSession, ViUInt32, c_char_p],
    "TLPM_init": [c_char_p, ViBoolean, ViBoolean, POINTER(ViSession)],
    "TLPM_close": [ViSession],
    "TLPM_setTimeoutValue": [ViSession, ViUInt32],
    "TLPM_getSensorInfo": [
        ViSession, c_char_p, c_char_p, c_char_p,
        POINTER(ViInt16), POINTER(ViInt16), POINTER(ViInt16),
    ],
    "TLPM_setPowerUnit": [ViSession, ViInt16],
    "TLPM_setPowerAutoRange": [ViSession, ViBoolean],
    "TLPM_setWavelength": [ViSession, ViReal64],
    "TLPM_getWavelength": [ViSession, ViInt16, POINTER(ViReal64)],
    "TLPM_setAvgCnt": [ViSession, ViInt16],
    "TLPM_getAvgCnt": [ViSession, POINTER(ViInt16)],
    "TLPM_measPower": [ViSession, POINTER(ViReal64)],
    "TLPM_startDarkAdjust": [ViSession],
    "TLPM_cancelDarkAdjust": [ViSession],
    "TLPM_getDarkAdjustState": [ViSession, POINTER(ViInt16)],
}


def _load_tlpm():
    """Load the driver, with every function in _PROTOTYPES declared and
    raising RuntimeError, with the driver's own message, when it fails."""
    if not os.path.isfile(TLPM_DLL):
        raise RuntimeError(
            f"{TLPM_DLL} not found. Install Thorlabs Optical Power Monitor, "
            "or search the PC for TLPM_64.dll and update TLPM_DLL."
        )
    dll = CDLL(TLPM_DLL)
    dll.TLPM_errorMessage.argtypes = [ViSession, ViStatus, c_char_p]
    dll.TLPM_errorMessage.restype = ViStatus

    def raise_on_error(status, func, args):
        if status < 0:  # VISA convention: negative is an error
            message = create_string_buffer(BUF_SIZE)
            handle = args[0] if isinstance(args[0], int) else 0
            dll.TLPM_errorMessage(handle, status, message)
            raise RuntimeError(
                f"{func.__name__}: {_text(message)} "
                f"(status {status & 0xFFFFFFFF:#x})"
            )
        return status

    for name, argtypes in _PROTOTYPES.items():
        try:
            func = getattr(dll, name)
        except AttributeError:
            # Missing from this driver version: only what calls it fails.
            continue
        func.argtypes = argtypes
        func.restype = ViStatus
        func.errcheck = raise_on_error
    return dll


def _text(buffer):
    return buffer.value.decode(errors="replace").strip()


"""
Power-range settings for the PM100D LabRAD server (power_meter_THOR_pm100d_cryo),
which power_range_w in tisapph_power_vs_wavelength and power_meter_vs_wavelength
calls.

Copy the three methods into the server's class, next to its other settings.
Renumber them if 10-12 are already taken there, rename self.inst if the server
keeps its pyvisa resource under another name, then restart the server so
LabRAD picks them up. The class below is only a holder so this file parses.

The PM100D rounds a requested range up to the nearest one it has, so
set_power_range returns the range it actually took.
"""


class CopyTheseIntoTheServerClass:

    @setting(10, upper_w="v[]", returns="v[]")
    def set_power_range(self, c, upper_w):
        """Stop autoranging and fix the range: the meter takes the smallest of
        its ranges that covers upper_w (in W). Returns that range, in W."""
        self.inst.write("SENS:POW:RANG:AUTO OFF")
        self.inst.write(f"SENS:POW:RANG {upper_w:g}")
        return float(self.inst.query("SENS:POW:RANG?"))

    @setting(11, returns="b")
    def get_auto_range(self, c):
        """Whether the meter is autoranging."""
        return self.inst.query("SENS:POW:RANG:AUTO?").strip() == "1"

    @setting(12, on="b", returns="b")
    def set_auto_range(self, c, on):
        """Switch autoranging on or off. Returns the meter's new state."""
        self.inst.write(f"SENS:POW:RANG:AUTO {'ON' if on else 'OFF'}")
        return self.inst.query("SENS:POW:RANG:AUTO?").strip() == "1"

class PowerMeterThorPm100dCryo(LabradServer):

    name = "power_meter_THOR_pm100d_cryo"
    pc_name = socket.gethostname()

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    def initServer(self):
        tb.configure_logging(self)
        config = common.get_config_dict()

        # Same lookup as the motor's f"{self.name}_serial", but optional:
        # without it, the only meter plugged in is used.
        serial = config["DeviceIDs"].get(f"{self.name}_serial")
        self.serial = str(serial) if serial else None
        self.dll = None
        self.handle = None
        # The wavelength and averaging in use, to put back after a reconnect.
        self.wavelength_nm = self.avg_count = None

        logging.info("Connecting to the power meter...")
        try:
            self.dll = _load_tlpm()
            self._connect()
            self.wavelength_nm = self._wavelength()
            self.avg_count = self._average_count()
        except Exception:
            logging.exception("Could not open the power meter.")
            raise

        logging.info("Init complete")

    def stopServer(self):
        # Release the meter so the next start, or the OPM app, can open it.
        handle = getattr(self, "handle", None)
        if handle:
            try:
                self.dll.TLPM_close(handle)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _find(self):
        """Resource name and model of our meter: the one with the serial in
        the config, or with none there, the only one plugged in."""
        count = ViUInt32()
        self.dll.TLPM_findRsrc(0, byref(count))
        meters = []  # (resource name, model, serial, available)
        for i in range(count.value):
            model, serial, maker, resource = (
                create_string_buffer(BUF_SIZE) for _ in range(4)
            )
            available = ViBoolean()
            self.dll.TLPM_getRsrcInfo(
                0, i, model, serial, maker, byref(available)
            )
            self.dll.TLPM_getRsrcName(0, i, resource)
            meters.append(
                (_text(resource), _text(model), _text(serial), available.value)
            )

        # A meter another program has open can come back with placeholders
        # for its model and serial, so it can't be matched by serial.
        seen = "; ".join(
            f"{model} {serial}"
            + ("" if available else ", flagged in use by another program")
            for _, model, serial, available in meters
        )
        logging.info(f"The TLPM driver sees: {seen or 'no meter'}")
        if not meters:
            raise RuntimeError(
                "The TLPM driver sees no power meter. Check that the meter "
                "is on and plugged into USB."
            )
        if self.serial is None:
            if len(meters) > 1:
                raise RuntimeError(
                    f"No serial in the config, and the TLPM driver sees "
                    f"several meters ({seen}). Add {self.name}_serial to the "
                    "config."
                )
            ours = meters[0]
        else:
            # By the serial the driver reports, or the one in the address,
            # USB0::<vendor>::<product>::<serial>::INSTR.
            matches = [
                m for m in meters
                if self.serial == m[2] or self.serial in m[0].split("::")
            ]
            if not matches:
                if all(m[3] for m in meters):
                    hint = "Check the serial in the config."
                else:
                    hint = (
                        "If yours is the one in use, close whatever has it "
                        "open, such as the Optical Power Monitor app: the "
                        "driver can't read its serial meanwhile."
                    )
                raise RuntimeError(
                    f"Power meter {self.serial} is not among the meters the "
                    f"TLPM driver sees ({seen}). {hint}"
                )
            ours = matches[0]

        resource, model, serial, available = ours
        self.serial = self.serial or serial
        return resource, model, available

    def _connect(self):
        resource, model, available = self._find()

        handle = ViSession()
        # ID query on, reset off, so the meter keeps its settings. Tried even
        # when the driver flags the meter as in use: only failing to open it
        # stops the server.
        try:
            self.dll.TLPM_init(resource.encode(), 1, 0, byref(handle))
        except RuntimeError as err:
            if available:
                raise
            raise RuntimeError(
                f"The power meter is open in another program, so it can't be "
                f"opened here ({err}). Close the Optical Power Monitor app, "
                "and stop any other server or script using the meter."
            ) from err
        if not available:
            logging.warning(
                "The driver flagged the meter as in use by another program, "
                "but it opened. If readings look odd, check that nothing else "
                "is using it."
            )
        self.handle = handle.value

        # Readings in W whatever the console was set to, and autoranging so
        # they don't clip.
        self.dll.TLPM_setPowerUnit(self.handle, POWER_UNIT_WATT)
        self.dll.TLPM_setPowerAutoRange(self.handle, 1)
        count = self._average_count()
        self._set_timeout(count)

        sensor, sensor_serial, message = (
            create_string_buffer(BUF_SIZE) for _ in range(3)
        )
        kind, subkind, flags = ViInt16(), ViInt16(), ViInt16()
        self.dll.TLPM_getSensorInfo(
            self.handle, sensor, sensor_serial, message,
            byref(kind), byref(subkind), byref(flags),
        )
        logging.info(
            f"Opened {model}, serial {self.serial}, sensor {_text(sensor)}: "
            f"{self._wavelength():g} nm, averaging {count}, reading "
            f"{self._power(reconnect=False):.4g} W"
        )

    def _power(self, reconnect=True):
        power = ViReal64()
        try:
            self.dll.TLPM_measPower(self.handle, byref(power))
        except RuntimeError:
            if not reconnect:
                raise
            logging.warning("Reading failed; reconnecting to the meter",
                            exc_info=True)
            self._reconnect()
            self.dll.TLPM_measPower(self.handle, byref(power))
        return power.value

    def _reconnect(self):
        """Close the connection and open it again, as at startup, then put
        back the wavelength and averaging, in case the meter lost them.
        Raises if the meter can't be opened yet; self.handle then stays the
        old one, so the next reading fails and tries again."""
        try:
            self.dll.TLPM_close(self.handle)
        except Exception:
            pass
        self._connect()
        if self.wavelength_nm is not None:
            self.dll.TLPM_setWavelength(self.handle, self.wavelength_nm)
        if self.avg_count is not None:
            self.dll.TLPM_setAvgCnt(self.handle, self.avg_count)
            self._set_timeout(self.avg_count)
        logging.info(f"Reconnected: {self._wavelength():g} nm, averaging "
                     f"{self._average_count()}")

    def _wavelength(self, which=ATTR_SET_VAL):
        wavelength = ViReal64()
        self.dll.TLPM_getWavelength(self.handle, which, byref(wavelength))
        return wavelength.value

    def _average_count(self):
        count = ViInt16()
        self.dll.TLPM_getAvgCnt(self.handle, byref(count))
        return count.value

    def _set_timeout(self, count):
        """Give each reading time to finish, however many samples it
        averages."""
        try:
            set_timeout = self.dll.TLPM_setTimeoutValue
        except AttributeError:
            return  # not in this driver version: keep the driver's default
        set_timeout(self.handle, TIMEOUT_BASE_MS + TIMEOUT_PER_SAMPLE_MS * count)

    # ------------------------------------------------------------------
    # settings
    # ------------------------------------------------------------------

    @setting(2, returns="v")
    def get_power(self, c):
        """One power reading, in W."""
        return self._power()

    @setting(3, wavelength="v", returns="v")
    def set_wavelength(self, c, wavelength):
        """Set the correction wavelength, in nm, and return the value set."""
        low = self._wavelength(ATTR_MIN_VAL)
        high = self._wavelength(ATTR_MAX_VAL)
        if not low <= wavelength <= high:
            raise ValueError(
                f"{wavelength:g} nm is outside the sensor's "
                f"{low:g}-{high:g} nm range"
            )
        self.dll.TLPM_setWavelength(self.handle, wavelength)
        self.wavelength_nm = self._wavelength()
        return self.wavelength_nm

    @setting(4, returns="v")
    def get_wavelength(self, c):
        """Correction wavelength, in nm."""
        return self._wavelength()

    @setting(5, count="i", returns="i")
    def set_average_count(self, c, count):
        """Average `count` samples into each reading and return the count
        set. More is less noisy but slower: a PM100D takes about 3 ms a
        sample."""
        if not 1 <= count <= 32767:  # the driver takes a 16-bit count
            raise ValueError(f"count must be 1 to 32767, not {count}")
        self.dll.TLPM_setAvgCnt(self.handle, count)
        count = self._average_count()
        self.avg_count = count
        self._set_timeout(count)
        logging.info(f"Averaging set to {count}")
        return count

    @setting(6, returns="v")
    def zero(self, c):
        """Zero the meter (dark adjustment) and return a reading, which
        should now be near 0 W. Block the beam first."""
        logging.info("Zeroing...")
        self.dll.TLPM_startDarkAdjust(self.handle)
        state = ViInt16(DARK_ADJUST_RUNNING)
        deadline = time.monotonic() + ZERO_TIMEOUT_S
        while state.value == DARK_ADJUST_RUNNING:
            if time.monotonic() > deadline:
                self.dll.TLPM_cancelDarkAdjust(self.handle)
                raise RuntimeError(f"Zeroing took over {ZERO_TIMEOUT_S} s")
            time.sleep(0.2)
            self.dll.TLPM_getDarkAdjustState(self.handle, byref(state))
        logging.info("Zeroed")
        return self._power()


__server__ = PowerMeterThorPm100dCryo()


if __name__ == "__main__":
    from labrad import util

    util.runServer(__server__)
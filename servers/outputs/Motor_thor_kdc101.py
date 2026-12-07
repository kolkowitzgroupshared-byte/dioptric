# """
# LabRAD server for a Thorlabs KDC101 K-Cube DC servo motor controller.

# Laid out like triggered_KEIT_daq6510: the serial number comes from the config
# file, logging goes through tool_belt, and the LabRAD node starts it from the
# NODE INFO block below.

# Settings
# --------
#   move_to      : move to an absolute position and return the position
#                  reached. Blocks until the move ends, so the server answers
#                  nothing else meanwhile.
#   get_position : current position.
#   home         : re-home the stage. Also runs once at startup.

# Setup on the PC the cube is plugged into
# ----------------------------------------
#   * Thorlabs Kinesis (64-bit) installed at KINESIS_PATH below.
#   * pythonnet in the Python the LabRAD node runs: pip install pythonnet
#     (not "pip install clr", an unrelated package with the same import name).
#   * The Kinesis app closed while the server runs. It holds the USB
#     connection.
#   * The cube's serial number (on its label, starts with 27) under DeviceIDs
#     in the config file, next to triggered_KEIT_daq6510_visa:
#         "motor_THOR_kdc101_serial": "27xxxxxx",

# Startup homes the stage, which can take up to a minute. That's why the
# startup timeout below is 120 s; at the Keithley's 20 s the node would time
# out mid-homing.

# ### BEGIN NODE INFO
# [info]
# name = motor_THOR_kdc101
# version = 1.0
# description = Thorlabs KDC101 K-Cube DC servo

# [startup]
# cmdline = %PYTHON% %FILE%
# timeout = 120

# [shutdown]
# message = 987654321
# timeout = 5
# ### END NODE INFO
# """

# import logging
# import os
# import socket
# import sys
# import time

# import clr
# from labrad.server import LabradServer, setting

# from utils import common
# from utils import tool_belt as tb

# # Kinesis .NET libraries (64-bit Kinesis, to match 64-bit Python).
# KINESIS_PATH = r"C:\Program Files\Thorlabs\Kinesis"

# # The Kinesis app runs from its own folder; this server runs from
# # servers\outputs inside python.exe. Point both lookups Kinesis may use at
# # its folder: sys.path for .NET assemblies it loads by name (pythonnet
# # searches sys.path), PATH for its native DLLs.
# sys.path.append(KINESIS_PATH)
# os.environ["PATH"] = KINESIS_PATH + os.pathsep + os.environ.get("PATH", "")

# for _dll in (
#     "Thorlabs.MotionControl.DeviceManagerCLI.dll",
#     "Thorlabs.MotionControl.GenericMotorCLI.dll",
#     "Thorlabs.MotionControl.KCube.DCServoCLI.dll",
# ):
#     clr.AddReference(os.path.join(KINESIS_PATH, _dll))

# from Thorlabs.MotionControl.DeviceManagerCLI import *
# from Thorlabs.MotionControl.GenericMotorCLI import *
# from Thorlabs.MotionControl.KCube.DCServoCLI import *
# from System import Decimal

# # Timeouts for the blocking Kinesis calls, in ms.
# SETTINGS_TIMEOUT_MS = 10_000
# MOVE_TIMEOUT_MS = 60_000


# class MotorThorKdc101(LabradServer):

#     name = "motor_THOR_kdc101"
#     pc_name = socket.gethostname()

#     # ------------------------------------------------------------------
#     # lifecycle
#     # ------------------------------------------------------------------

#     def initServer(self):
#         tb.configure_logging(self)
#         config = common.get_config_dict()

#         # Same lookup as the Keithley's f"{self.name}_visa".
#         self.serial = str(config["DeviceIDs"][f"{self.name}_serial"])
#         self.device = None

#         logging.info(f"Connecting to KDC101 {self.serial}...")
#         try:
#             self._connect()
#         except Exception:
#             logging.exception(
#                 f"Could not open KDC101 {self.serial}. Check the serial in "
#                 "the config, that the cube is powered and on USB, and that "
#                 "the Kinesis app is closed."
#             )
#             raise

#         logging.info(f"Init complete, position {self._position():.3f}")

#     def stopServer(self):
#         # Release the USB connection so the next start, or the Kinesis app,
#         # can open the cube.
#         device = getattr(self, "device", None)
#         if device is not None:
#             try:
#                 device.StopPolling()
#                 device.Disconnect(True)
#             except Exception:
#                 pass

#     # ------------------------------------------------------------------
#     # helpers
#     # ------------------------------------------------------------------

#     def _connect(self):
#         """Kinesis start-up sequence, kept as-is from the working server.
#         The sleeps give the cube time to take each step; leave them in."""
#         # Work from the Kinesis folder, as the Kinesis app does. Done here,
#         # after the config and log file are set up, so those are unaffected.
#         os.chdir(KINESIS_PATH)

#         DeviceManagerCLI.BuildDeviceList()
#         # Kinesis only lists cubes no other program has open. Check first, so
#         # a missing cube gives a clear error instead of a crash inside Kinesis.
#         visible = [str(s) for s in DeviceManagerCLI.GetDeviceList()]
#         if self.serial not in visible:
#             raise RuntimeError(
#                 f"KDC101 {self.serial} is not visible to Kinesis (it sees: "
#                 f"{visible or 'nothing'}). Close the Kinesis app completely, "
#                 "check the cube is powered and on USB, and check the serial "
#                 "in the config."
#             )

#         self.device = KCubeDCServo.CreateKCubeDCServo(self.serial)
#         self.device.Connect(self.serial)
#         time.sleep(0.25)
#         self.device.StartPolling(250)
#         time.sleep(0.25)
#         self.device.EnableDevice()
#         time.sleep(0.25)

#         if not self.device.IsSettingsInitialized():
#             self.device.WaitForSettingsInitialized(SETTINGS_TIMEOUT_MS)
#             if not self.device.IsSettingsInitialized():
#                 raise RuntimeError("KDC101 settings did not initialize.")

#         # Kinesis needs the motor configuration loaded before homing or
#         # moving. UseDeviceSettings takes the stage type stored on the cube.
#         self.device.LoadMotorConfiguration(
#             self.serial,
#             DeviceConfiguration.DeviceSettingsUseOptionType.UseDeviceSettings,
#         )
#         time.sleep(1)

#         self._home()

#     def _home(self):
#         logging.info("Homing...")
#         self.device.Home(MOVE_TIMEOUT_MS)
#         logging.info("Homed")

#     def _position(self):
#         return float(Decimal.ToDouble(self.device.Position))

#     # ------------------------------------------------------------------
#     # settings
#     # ------------------------------------------------------------------

#     @setting(2, position="v", returns="v")
#     def move_to(self, c, position):
#         """Move to `position` and return the position reached."""
#         position = position % 360  # rotation stage: wrap into [0, 360)
#         self.device.MoveTo(Decimal(position), MOVE_TIMEOUT_MS)
#         return self._position()

#     @setting(3, returns="v")
#     def get_position(self, c):
#         """Current position."""
#         return self._position()

#     @setting(4, returns="v")
#     def home(self, c):
#         """Re-home the stage and return the position."""
#         self._home()
#         return self._position()


# __server__ = MotorThorKdc101()


# if __name__ == "__main__":
#     from labrad import util

#     util.runServer(__server__)






### New version with PID loop
"""
LabRAD server for a Thorlabs KDC101 K-Cube DC servo motor controller.

Laid out like triggered_KEIT_daq6510: the serial number comes from the config
file, logging goes through tool_belt, and the LabRAD node starts it from the
NODE INFO block below.

Settings
--------
  move_to      : move to an absolute position and return the position
                 reached. Blocks until the move ends, so the server answers
                 nothing else meanwhile.
  get_position : current position.
  home         : re-home the stage. Also runs once at startup.
  get_backlash : the backlash-correction distance Kinesis applies.
  set_backlash : change it (0 turns the correction off) until the server
                 restarts or it is set again; the cube's stored settings
                 are not changed.

Backlash correction: with a nonzero distance, every move in the negative
direction first overshoots the target by that distance, then comes back to
it moving positively, so the stage always arrives from the same side. That
makes positions repeatable, but during the overshoot the plate briefly sits
somewhere else. The Ti:sapph counts routine (confocal_tisapph_counts_vs_power
_pd) turns the correction off for its run and approaches every angle from
the other side itself, so its overshoots dip the power instead of flashing
it, and puts the setting back at the end.

Setup on the PC the cube is plugged into
----------------------------------------
  * Thorlabs Kinesis (64-bit) installed at KINESIS_PATH below.
  * pythonnet in the Python the LabRAD node runs: pip install pythonnet
    (not "pip install clr", an unrelated package with the same import name).
  * The Kinesis app closed while the server runs. It holds the USB
    connection.
  * The cube's serial number (on its label, starts with 27) under DeviceIDs
    in the config file, next to triggered_KEIT_daq6510_visa:
        "motor_THOR_kdc101_serial": "27xxxxxx",

Startup homes the stage, which can take up to a minute. That's why the
startup timeout below is 120 s; at the Keithley's 20 s the node would time
out mid-homing.

### BEGIN NODE INFO
[info]
name = motor_THOR_kdc101
version = 1.0
description = Thorlabs KDC101 K-Cube DC servo

[startup]
cmdline = %PYTHON% %FILE%
timeout = 120

[shutdown]
message = 987654321
timeout = 5
### END NODE INFO
"""

import logging
import os
import socket
import sys
import time

import clr
from labrad.server import LabradServer, setting

from utils import common
from utils import tool_belt as tb

# Kinesis .NET libraries (64-bit Kinesis, to match 64-bit Python).
KINESIS_PATH = r"C:\Program Files\Thorlabs\Kinesis"

# The Kinesis app runs from its own folder; this server runs from
# servers\outputs inside python.exe. Point both lookups Kinesis may use at
# its folder: sys.path for .NET assemblies it loads by name (pythonnet
# searches sys.path), PATH for its native DLLs.
sys.path.append(KINESIS_PATH)
os.environ["PATH"] = KINESIS_PATH + os.pathsep + os.environ.get("PATH", "")

for _dll in (
    "Thorlabs.MotionControl.DeviceManagerCLI.dll",
    "Thorlabs.MotionControl.GenericMotorCLI.dll",
    "Thorlabs.MotionControl.KCube.DCServoCLI.dll",
):
    clr.AddReference(os.path.join(KINESIS_PATH, _dll))

from Thorlabs.MotionControl.DeviceManagerCLI import *
from Thorlabs.MotionControl.GenericMotorCLI import *
from Thorlabs.MotionControl.KCube.DCServoCLI import *
from System import Decimal

# Timeouts for the blocking Kinesis calls, in ms.
SETTINGS_TIMEOUT_MS = 10_000
MOVE_TIMEOUT_MS = 60_000


class MotorThorKdc101(LabradServer):

    name = "motor_THOR_kdc101"
    pc_name = socket.gethostname()

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    def initServer(self):
        tb.configure_logging(self)
        config = common.get_config_dict()

        # Same lookup as the Keithley's f"{self.name}_visa".
        self.serial = str(config["DeviceIDs"][f"{self.name}_serial"])
        self.device = None

        logging.info(f"Connecting to KDC101 {self.serial}...")
        try:
            self._connect()
        except Exception:
            logging.exception(
                f"Could not open KDC101 {self.serial}. Check the serial in "
                "the config, that the cube is powered and on USB, and that "
                "the Kinesis app is closed."
            )
            raise

        logging.info(f"Init complete, position {self._position():.3f}")

    def stopServer(self):
        # Release the USB connection so the next start, or the Kinesis app,
        # can open the cube.
        device = getattr(self, "device", None)
        if device is not None:
            try:
                device.StopPolling()
                device.Disconnect(True)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _connect(self):
        """Kinesis start-up sequence, kept as-is from the working server.
        The sleeps give the cube time to take each step; leave them in."""
        # Work from the Kinesis folder, as the Kinesis app does. Done here,
        # after the config and log file are set up, so those are unaffected.
        os.chdir(KINESIS_PATH)

        DeviceManagerCLI.BuildDeviceList()
        # Kinesis only lists cubes no other program has open. Check first, so
        # a missing cube gives a clear error instead of a crash inside Kinesis.
        visible = [str(s) for s in DeviceManagerCLI.GetDeviceList()]
        if self.serial not in visible:
            raise RuntimeError(
                f"KDC101 {self.serial} is not visible to Kinesis (it sees: "
                f"{visible or 'nothing'}). Close the Kinesis app completely, "
                "check the cube is powered and on USB, and check the serial "
                "in the config."
            )

        self.device = KCubeDCServo.CreateKCubeDCServo(self.serial)
        self.device.Connect(self.serial)
        time.sleep(0.25)
        self.device.StartPolling(250)
        time.sleep(0.25)
        self.device.EnableDevice()
        time.sleep(0.25)

        if not self.device.IsSettingsInitialized():
            self.device.WaitForSettingsInitialized(SETTINGS_TIMEOUT_MS)
            if not self.device.IsSettingsInitialized():
                raise RuntimeError("KDC101 settings did not initialize.")

        # Kinesis needs the motor configuration loaded before homing or
        # moving. UseDeviceSettings takes the stage type stored on the cube.
        self.device.LoadMotorConfiguration(
            self.serial,
            DeviceConfiguration.DeviceSettingsUseOptionType.UseDeviceSettings,
        )
        time.sleep(1)

        self._home()

    def _home(self):
        logging.info("Homing...")
        self.device.Home(MOVE_TIMEOUT_MS)
        logging.info("Homed")

    def _position(self):
        return float(Decimal.ToDouble(self.device.Position))

    # ------------------------------------------------------------------
    # settings
    # ------------------------------------------------------------------

    @setting(2, position="v", returns="v")
    def move_to(self, c, position):
        """Move to `position` and return the position reached."""
        position = position % 360  # rotation stage: wrap into [0, 360)
        self.device.MoveTo(Decimal(position), MOVE_TIMEOUT_MS)
        return self._position()

    @setting(3, returns="v")
    def get_position(self, c):
        """Current position."""
        return self._position()

    @setting(4, returns="v")
    def home(self, c):
        """Re-home the stage and return the position."""
        self._home()
        return self._position()

    @setting(5, returns="v")
    def get_backlash(self, c):
        """Backlash-correction distance, in the stage's units (degrees)."""
        return float(Decimal.ToDouble(self.device.GetBacklash()))

    @setting(6, distance="v", returns="v")
    def set_backlash(self, c, distance):
        """Set the backlash-correction distance (0 = off) and return the
        value the cube now reports. Lasts until the server restarts or it is
        set again; the cube's stored settings are left alone."""
        distance = float(distance)
        if distance < 0:
            raise ValueError("backlash distance must be >= 0")
        self.device.SetBacklash(Decimal(distance))
        value = float(Decimal.ToDouble(self.device.GetBacklash()))
        logging.info(f"backlash correction set to {value:.4f}")
        return value


__server__ = MotorThorKdc101()


if __name__ == "__main__":
    from labrad import util

    util.runServer(__server__)
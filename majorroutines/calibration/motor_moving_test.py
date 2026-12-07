import time
import labrad
import utils.tool_belt as tb

cxn = labrad.connect()
motor, pm = cxn.motor_THOR_kdc101, cxn.power_meter_THOR_pm100d_cryo
# pulse = tb.get_server_pulse_streamer()
# pulse.constant([3], [], [])  # AOM open: the meter sits after it
# try:
for angle in (0, 15, 30, 45, 60, 75, 90):
    said = float(motor.move_to(angle))
    time.sleep(2)
    print(f"asked {angle:5.1f}  move_to {said:7.2f}  "
            f"get_position {float(motor.get_position()):7.2f}  "
            f"meter {1e3 * float(pm.get_power()):.4f} mW")
# finally:
#     pulse.reset()  # AOM closed
#     cxn.disconnect()
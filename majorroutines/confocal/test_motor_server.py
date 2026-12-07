import time

import labrad

cxn = labrad.connect()
motor = cxn.motor_THOR_kdc101
print("Position:", motor.get_position())
# print("Moved to:", motor.move_to(45))   # the stage should turn to 45 degrees

# ---- test: full turns ---------------------------------------------------------
# move_to() takes an absolute angle and wraps it into 0-360, so a full turn is
# made of steps. With steps under 180 degrees, the short way is always forward.
N_TURNS = 1
STEPS_PER_TURN = 4          # 4 steps of 90 degrees per turn

start = 82.0
step = 360 / STEPS_PER_TURN
for turn in range(1, N_TURNS + 1):
    t0 = time.monotonic()
    for k in range(1, STEPS_PER_TURN + 1):
        pos = motor.move_to(start + k * step)   # 135, 225, 315, 405 (= 45)
    print(f"Turn {turn}/{N_TURNS} done in {time.monotonic() - t0:.1f} s, "
          f"at {pos:.3f} deg")

print("Test finished at", motor.get_position(), "deg")
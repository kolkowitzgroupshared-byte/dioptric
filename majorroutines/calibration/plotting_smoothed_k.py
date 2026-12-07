import matplotlib.pyplot as plt
from utils import pd_power_meter as pdm

file = r"G:\nvdata\pc_cryo\branch_master\Tisapph_pd_leak_calibration\2026_12\2026_12_04-23_54_55-tisapph-pd-calibration.txt"
cal, fig = pdm.show_smoothing(file)                    # default: 3 nm
# cal, fig = pdm.show_smoothing(file, smooth_nm=1.0)   # try another width
plt.show()
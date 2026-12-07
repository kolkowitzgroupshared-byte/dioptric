import labrad
import matplotlib.pyplot as plt


cxn = labrad.connect()
scope = cxn.scope_RIGO_ds1054z
print(scope.query("*IDN?"))
t, v = scope.read_waveform(1)
print(len(t), "points from", t[0], "to", t[-1], "s, Vpp =", v.max() - v.min())

plt.plot(t * 1e9, v)
plt.xlabel("Time (ns)")
plt.ylabel("Voltage (V)")
plt.show()
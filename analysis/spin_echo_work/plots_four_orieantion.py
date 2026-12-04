import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# Inputs
# ----------------------------
B_vec_G = np.array([-10.12, -27.02, 11.82])
D_GHz = 2.870
gamma_e_MHz_per_G = 2.8025

# ----------------------------
# NV orientations in crystal frame
# ----------------------------
nv_axes = np.array([
    [ 1,  1,  1],
    [ 1, -1, -1],
    [-1,  1, -1],
    [-1, -1,  1],
], dtype=float)
nv_axes /= np.linalg.norm(nv_axes, axis=1)[:, None]

labels = ["O1", "O2", "O3", "O4"]

# B projections
Bpar = nv_axes @ B_vec_G  # signed projection in G

# Predicted ODMR branches
f_low_pred = D_GHz - (gamma_e_MHz_per_G * Bpar) / 1000.0
f_high_pred = D_GHz + (gamma_e_MHz_per_G * Bpar) / 1000.0

print("Predicted orientation table:")
for lab, axis, bp, fl, fh in zip(labels, nv_axes, Bpar, f_low_pred, f_high_pred):
    print(f"{lab}: axis={axis}, Bpar={bp:.2f} G, "
          f"f_low={fl:.6f} GHz, f_high={fh:.6f} GHz")

# ----------------------------
# Assign orientation from measured ODMR
# ----------------------------
# orientation_index = np.argmin(np.abs(f_low_GHz[:, None] - f_low_pred[None, :]), axis=1)

# ----------------------------
# Figure
# ----------------------------
fig = plt.figure(figsize=(14, 4.5))

# Panel 1: 2D projection of the four NV axes in (100) view
ax1 = fig.add_subplot(1, 3, 1)

# For a (100) surface, take y-z projection just for a simple schematic
for i, (axis, bp) in enumerate(zip(nv_axes, Bpar)):
    ax1.arrow(0, 0, axis[1], axis[2],
              head_width=0.05, length_includes_head=True)
    ax1.text(axis[1]*1.08, axis[2]*1.08,
             f"{labels[i]}\n{bp:.1f} G", ha="center", va="center", fontsize=9)

# Plot B direction in same projection
B_hat = B_vec_G / np.linalg.norm(B_vec_G)
ax1.arrow(0, 0, B_hat[1], B_hat[2],
          head_width=0.06, length_includes_head=True, linestyle="--")
ax1.text(B_hat[1]*1.1, B_hat[2]*1.1, "B", fontsize=10, fontweight="bold")

ax1.set_title("NV orientations and B\n(100 diamond, crystal frame)")
ax1.set_xlabel("crystal y")
ax1.set_ylabel("crystal z")
ax1.set_aspect("equal")
ax1.set_xlim(-1.1, 1.1)
ax1.set_ylim(-1.1, 1.1)

# Panel 2: predicted ODMR branches
ax2 = fig.add_subplot(1, 3, 2)
ypos = np.arange(4)

for i in range(4):
    ax2.plot([f_low_pred[i], f_high_pred[i]], [i, i], "o-")
    ax2.text(f_high_pred[i] + 0.003, i, labels[i], va="center")

ax2.set_title("Predicted ODMR branches")
ax2.set_xlabel("Frequency (GHz)")
ax2.set_yticks([])
ax2.grid(alpha=0.3)

# Optional: overlay histogram of fitted low branches
# ax2_hist = ax2.twinx()
# ax2_hist.hist(f_low_GHz, bins=40, orientation='horizontal', alpha=0.25)

# Panel 3: spatial map of NVs colored by orientation
ax3 = fig.add_subplot(1, 3, 3)

# Example if you have orientation assignments:
# colors = np.array(["tab:blue", "tab:orange", "tab:green", "tab:red"])
# for k in range(4):
#     mask = orientation_index == k
#     ax3.scatter(nv_x[mask], nv_y[mask], s=12, color=colors[k], label=labels[k], alpha=0.8)

# Highlight the 119 NV subset
# ax3.scatter(nv_x[selected_119_mask], nv_y[selected_119_mask],
#             s=40, facecolors="none", edgecolors="k", linewidths=0.8,
#             label="119-NV subset")

ax3.set_title("Spatial orientation map")
ax3.set_xlabel("x (pix)")
ax3.set_ylabel("y (pix)")
ax3.legend()

plt.tight_layout()
plt.show()
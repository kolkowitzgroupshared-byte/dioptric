# -*- coding: utf-8 -*-
"""
DMD ON/OFF mirror-state geometry at 589 nm.

This script draws two schematic panels:

1) All mirrors ON (+12°):
   the incident 589-nm beam is chosen perpendicular to the ON mirror facets,
   so each reflected ray retraces the incident path.

2) All mirrors OFF (-12°):
   the same incident beam is now not perpendicular to the OFF mirror facets,
   so the reflected beam is sent to a different direction.

Angles shown:
- DMD array/package normal
- mirror tilt angle (+12° or -12°)
- incident-beam angle relative to the array normal (here 12°)
- for the OFF panel, the incidence angle relative to the OFF-mirror normal

Author: generated for Saroj Chand
"""

import numpy as np
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# INPUT PARAMETERS
# ============================================================

wavelength_nm = 589.0
focal_length_cm = 2.0

# Beam size on lens/SLM
beam_diameter_mm = 5.0  # 1/e^2 intensity diameter

# Beam quality
M2 = 1.0  # ideal Gaussian = 1


# ============================================================
# CONVERT TO SI
# ============================================================

lam = wavelength_nm * 1e-9
f = focal_length_cm * 1e-2

w_in = (beam_diameter_mm / 2) * 1e-3  # 1/e^2 radius


# ============================================================
# FOCUSED GAUSSIAN BEAM
# ============================================================

# Beam waist radius
w0 = M2 * lam * f / (np.pi * w_in)

# 1/e^2 diameter
diameter_1e2 = 2 * w0

# Gaussian intensity FWHM
fwhm = w0 * np.sqrt(2 * np.log(2))

# Rayleigh range
z_R = np.pi * w0**2 / (M2 * lam)

# Full divergence angle
full_divergence = 2 * M2 * lam / (np.pi * w0)


# ============================================================
# PRINT
# ============================================================

print("===== Focused Gaussian beam =====")
print(f"Wavelength            = {wavelength_nm:.1f} nm")
print(f"Focal length          = {focal_length_cm:.1f} cm")
print(f"Input beam diameter   = {beam_diameter_mm:.2f} mm")
print(f"Input beam radius     = {w_in*1e3:.3f} mm")
print(f"M^2                   = {M2:.2f}")
print()

print(f"Waist radius w0       = {w0*1e6:.3f} um")
print(f"1/e^2 diameter 2w0    = {diameter_1e2*1e6:.3f} um")
print(f"Intensity FWHM        = {fwhm*1e6:.3f} um")
print(f"Rayleigh range z_R    = {z_R*1e3:.3f} mm")
print(f"Full divergence       = {np.rad2deg(full_divergence):.4f} deg")
# ============================================================
# USER SETTINGS
# ============================================================

wavelength_nm = 589.0
mirror_tilt_deg = 12.0
num_mirrors = 9
mirror_length = 0.72
mirror_spacing = 0.90
ray_length = 2.25
label_every = 4

# The beam is aligned normal to the ON-state facet.
# Therefore its angle relative to the DMD-array normal equals +12°.
incident_angle_vs_array_normal_deg = mirror_tilt_deg

# Output file
save_path = "dmd_on_off_retroreflection_589nm.png"


# ============================================================
# HELPERS
# ============================================================


def draw_angle_arc(ax, center, r, theta1_deg, theta2_deg, text, text_scale=1.12):
    """Draw a small angle arc from theta1 to theta2 (degrees)."""
    t1 = np.deg2rad(theta1_deg)
    t2 = np.deg2rad(theta2_deg)

    # Make arc direction consistent
    ts = np.linspace(t1, t2, 120)
    x = center[0] + r * np.cos(ts)
    y = center[1] + r * np.sin(ts)
    ax.plot(x, y, linewidth=1.2)

    tm = 0.5 * (t1 + t2)
    ax.text(
        center[0] + text_scale * r * np.cos(tm),
        center[1] + text_scale * r * np.sin(tm),
        text,
        ha="center",
        va="center",
        fontsize=10,
    )


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def reflect_vector(k_in_toward_surface, normal_outward):
    """
    Reflect a propagation direction vector from a plane surface.

    Parameters
    ----------
    k_in_toward_surface : vector pointing TOWARD the mirror.
    normal_outward      : surface normal used for reflection law.

    Returns
    -------
    reflected propagation direction, pointing AWAY from the surface.
    """
    k = unit(k_in_toward_surface)
    n = unit(normal_outward)
    return unit(k - 2 * np.dot(k, n) * n)


def draw_panel(
    ax, mirror_tilt_deg, title, same_incident_dir, show_return_retrace=False
):
    """
    Draw one panel of DMD mirrors and rays.
    """
    alpha = np.deg2rad(mirror_tilt_deg)

    # Mirror tangent and normal
    t_hat = np.array([np.cos(alpha), np.sin(alpha)])
    n_hat = np.array([-np.sin(alpha), np.cos(alpha)])  # "upward" normal

    centers_x = (np.arange(num_mirrors) - (num_mirrors - 1) / 2) * mirror_spacing
    centers = np.column_stack([centers_x, np.zeros(num_mirrors)])

    x_min = centers_x.min() - 1.0
    x_max = centers_x.max() + 1.0

    # DMD package / array plane
    ax.plot([x_min, x_max], [0, 0], linewidth=2.0)
    ax.text(0, -0.15, "DMD package / array plane", ha="center", va="top", fontsize=10)

    # Array normal
    ax.plot([0, 0], [0, 2.55], linestyle="--", linewidth=1.2)
    ax.text(0.06, 2.45, "array normal", rotation=90, va="top", fontsize=10)

    # Draw mirrors
    for i, c in enumerate(centers):
        p1 = c - 0.5 * mirror_length * t_hat
        p2 = c + 0.5 * mirror_length * t_hat
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], linewidth=4.0, solid_capstyle="round")

        # Incoming ray direction (toward surface)
        k_in = same_incident_dir
        start = c - ray_length * k_in
        ax.annotate(
            "",
            xy=(c[0], c[1]),
            xytext=(start[0], start[1]),
            arrowprops=dict(arrowstyle="->", linewidth=1.7),
        )

        # Reflected ray
        k_ref = reflect_vector(k_in, n_hat)

        # For ON-state retroreflection, show return slightly offset only for visibility
        if show_return_retrace:
            offset = 0.045 * t_hat
            end = c + (ray_length - 0.08) * k_ref + offset
            start2 = c + offset
        else:
            offset = np.zeros(2)
            end = c + (ray_length - 0.08) * k_ref
            start2 = c

        ax.annotate(
            "",
            xy=(end[0], end[1]),
            xytext=(start2[0], start2[1]),
            arrowprops=dict(arrowstyle="->", linewidth=1.7),
        )

        if i % label_every == 0:
            pos = c - 1.55 * k_in
            ax.text(
                pos[0], pos[1], "589 nm\nincident", ha="center", va="center", fontsize=8
            )

    # Center-mirror normal
    c0 = np.array([0.0, 0.0])
    ax.plot(
        [c0[0], c0[0] + 1.25 * n_hat[0]],
        [c0[1], c0[1] + 1.25 * n_hat[1]],
        linestyle=":",
        linewidth=1.8,
    )
    ax.text(
        c0[0] + 1.38 * n_hat[0],
        c0[1] + 1.38 * n_hat[1],
        "mirror normal",
        ha="center",
        va="bottom",
        fontsize=10,
    )

    # Angle between array plane and mirror
    draw_angle_arc(
        ax,
        center=(0.0, 0.0),
        r=0.92,
        theta1_deg=0.0,
        theta2_deg=mirror_tilt_deg,
        text=f"{mirror_tilt_deg:+.0f}°",
    )

    # Angle between incident beam and array normal
    # Convert the incoming propagation direction to a line angle from +x.
    # We want the ray that goes downward toward the surface.
    line_angle_deg = np.rad2deg(np.arctan2(same_incident_dir[1], same_incident_dir[0]))
    # The ray toward the mirror is downward, but we annotate the small angle to the array normal.
    # In this drawing the array normal is +90° from +x.
    draw_angle_arc(
        ax,
        center=(0.0, 1.28),
        r=0.35,
        theta1_deg=90.0,
        theta2_deg=line_angle_deg,
        text=f"{incident_angle_vs_array_normal_deg:.0f}°",
        text_scale=1.25,
    )
    ax.text(0.18, 1.74, r"$\theta_{\rm in}$", fontsize=10)

    if not show_return_retrace:
        # For OFF panel, show the incidence angle relative to OFF-mirror normal
        # Angle between incoming beam and mirror normal:
        cosang = np.clip(np.dot(unit(-same_incident_dir), unit(n_hat)), -1.0, 1.0)
        # because -same_incident_dir points away from mirror; use beam line equivalence
        # easier: take acute angle between same_incident_dir and n_hat
        cosang2 = np.clip(
            np.abs(np.dot(unit(same_incident_dir), unit(n_hat))), -1.0, 1.0
        )
        incidence_deg = np.rad2deg(np.arccos(cosang2))

        # Arc between mirror normal and incoming ray near center
        draw_angle_arc(
            ax,
            center=(0.0, 0.0),
            r=0.58,
            theta1_deg=np.rad2deg(np.arctan2(n_hat[1], n_hat[0])),
            theta2_deg=np.rad2deg(
                np.arctan2(same_incident_dir[1], same_incident_dir[0])
            ),
            text=f"{incidence_deg:.0f}°",
            text_scale=1.22,
        )
        ax.text(-0.15, 0.73, r"$\theta_{\rm inc,OFF}$", fontsize=10)

    ax.set_title(title, fontsize=13)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(x_min - 0.1, x_max + 0.1)
    ax.set_ylim(-1.05, 2.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(True, alpha=0.12)


# ============================================================
# BUILD COMMON INCIDENT DIRECTION
# ============================================================

# ON-state mirror tilt is +12°.
alpha_on = np.deg2rad(+mirror_tilt_deg)
n_on = np.array([-np.sin(alpha_on), np.cos(alpha_on)])

# Incident propagation direction toward the mirrors:
# choose it opposite to the ON-mirror outward normal,
# so the beam is perpendicular to the ON mirror.
k_in_common = -unit(n_on)

# ============================================================
# MAKE FIGURE
# ============================================================

fig, axes = plt.subplots(2, 1, figsize=(13, 10))

draw_panel(
    axes[0],
    mirror_tilt_deg=+mirror_tilt_deg,
    title="All mirrors ON (+12°): incident beam is normal to the ON mirror plane",
    same_incident_dir=k_in_common,
    show_return_retrace=True,
)

axes[0].text(
    -4.6,
    -0.62,
    "Result: the reflected beam retraces the incident optical path.",
    fontsize=11,
    weight="bold",
)

draw_panel(
    axes[1],
    mirror_tilt_deg=-mirror_tilt_deg,
    title="All mirrors OFF (-12°): same incident beam is no longer normal to the mirror plane",
    same_incident_dir=k_in_common,
    show_return_retrace=False,
)

axes[1].text(
    -4.6,
    -0.62,
    "Result: the reflected beam leaves in a different direction and does not retrace the input path.",
    fontsize=11,
    weight="bold",
)

fig.suptitle(
    f"DMD mirror-state geometry at {wavelength_nm:.0f} nm",
    fontsize=15,
    y=0.985,
)

fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(save_path, dpi=220, bbox_inches="tight")
plt.show()

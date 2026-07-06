"""Matplotlib rendering: potentials, 3D trajectories, shadow, composite image.

Style: Okabe-Ito colorblind-safe categorical palette in fixed order, with
line styles / direct labels as secondary encoding; recessive grids; one
y-axis per plot.  Rendered *images* (shadow, disk composite) use physical
color: blackbody hue for the disk, black for the shadow.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from . import metric

# Okabe-Ito, fixed assignment order.
COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
GRID = dict(color="0.85", linewidth=0.6)
DPI = 150


def _style_axes(ax):
    ax.grid(True, **GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_effective_potentials(path, L_values=(3.0, np.sqrt(12.0), 4.0, 4.5)):
    """V_eff for massive particles at several L, plus the photon potential.

    Marks the ISCO saddle (L = sqrt(12) M) and the photon sphere maximum.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    r = np.linspace(2.05, 25.0, 2000)
    for i, L in enumerate(L_values):
        V = metric.v_eff_timelike(r, L)
        label = f"L = {L:.2f}" + ("  (ISCO)" if np.isclose(L, np.sqrt(12)) else "")
        ax1.plot(r, V, color=COLORS[i % len(COLORS)], lw=2, label=label)
        if L >= np.sqrt(12.0):
            r_un, r_st = metric.circular_orbit_radii(L)
            ax1.plot([r_un], [metric.v_eff_timelike(r_un, L)], "o",
                     color=COLORS[i % len(COLORS)], mfc="white", ms=7)
            ax1.plot([r_st], [metric.v_eff_timelike(r_st, L)], "o",
                     color=COLORS[i % len(COLORS)], ms=7)
    ax1.axvline(metric.R_ISCO, color="0.4", lw=1, ls="--")
    ax1.text(metric.R_ISCO + 0.2, 0.72, "ISCO r = 6M", color="0.3", fontsize=9)
    ax1.axvline(metric.R_HORIZON, color="k", lw=1)
    ax1.text(metric.R_HORIZON + 0.2, 0.72, "horizon", color="0.3", fontsize=9)
    ax1.set_xlabel("r / M")
    ax1.set_ylabel(r"$V_{\rm eff}(r)$")
    ax1.set_title("Massive particles: open = unstable, filled = stable circular orbit")
    ax1.set_ylim(0.7, 1.15)
    ax1.legend(frameon=False, fontsize=9)
    _style_axes(ax1)

    W = metric.v_eff_null(r)
    ax2.plot(r, W, color=COLORS[0], lw=2)
    ax2.axvline(metric.R_PHOTON, color="0.4", lw=1, ls="--")
    ax2.axhline(1.0 / metric.B_CRIT**2, color="0.4", lw=1, ls=":")
    ax2.annotate("photon sphere r = 3M", (3.0, metric.v_eff_null(3.0)),
                 xytext=(7, 0.036), fontsize=9, color="0.3",
                 arrowprops=dict(arrowstyle="-", color="0.6", lw=0.8))
    ax2.text(15.0, 1 / metric.B_CRIT**2 + 0.001,
             r"$1/b_{\rm crit}^2 = 1/27M^2$", fontsize=9, color="0.3")
    ax2.set_xlabel("r / M")
    ax2.set_ylabel(r"$W(r) = f(r)/r^2$")
    ax2.set_title("Photons: unstable circular orbit at the potential peak")
    _style_axes(ax2)

    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def _sphere_wireframe(ax, radius, color, alpha=0.35):
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 20)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color=color, alpha=alpha, linewidth=0,
                    antialiased=False, shade=True)


def plot_orbits_3d(path, trajectories, labels=None, title="Geodesics",
                   elev=22.0, azim=-60.0, show_horizon=True):
    """3D spatial plot of one or more trajectories around the hole."""
    fig = plt.figure(figsize=(7.5, 7))
    ax = fig.add_subplot(projection="3d")
    if show_horizon:
        _sphere_wireframe(ax, metric.R_HORIZON, "black", alpha=0.9)
    lim = 0.0
    for i, traj in enumerate(trajectories):
        x, y, z = traj.cartesian()
        label = labels[i] if labels else None
        ax.plot(x, y, z, lw=0.9, color=COLORS[i % len(COLORS)], label=label)
        ax.plot([x[0]], [y[0]], [z[0]], "o", ms=5,
                color=COLORS[i % len(COLORS)])
        lim = max(lim, np.max(np.abs([x, y, z])))
    lim *= 1.05
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x / M")
    ax.set_ylabel("y / M")
    ax.set_zlabel("z / M")
    ax.set_title(title)
    if labels:
        ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.view_init(elev=elev, azim=azim)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path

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

from . import metric, raytrace
from .disk import blackbody_rgb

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


class Starfield:
    """Procedural, reproducible celestial sphere: stars splatted onto an
    equirectangular texture, sampled by asymptotic escape direction."""

    def __init__(self, n_stars=3500, seed=7, width=1600, height=800):
        self.width, self.height = width, height
        rng = np.random.default_rng(seed)
        tex = np.zeros((height, width, 3))
        # Uniform directions on the sphere.
        phi = rng.uniform(0.0, 2.0 * np.pi, n_stars)
        theta = np.arccos(rng.uniform(-1.0, 1.0, n_stars))
        mag = rng.power(3.0, n_stars)          # few bright, many faint
        temp = rng.uniform(3000.0, 15000.0, n_stars)
        color = blackbody_rgb(temp)
        px = phi / (2.0 * np.pi) * width
        py = theta / np.pi * height
        sigma = rng.uniform(0.6, 1.3, n_stars)
        for k in range(n_stars):
            x0, y0, s = px[k], py[k], sigma[k]
            xs = (np.arange(int(x0) - 3, int(x0) + 4)) % width
            ys = np.arange(max(int(y0) - 3, 0), min(int(y0) + 4, height))
            if ys.size == 0:
                continue
            gx = np.exp(-0.5 * ((xs - x0 + 0.5) / s) ** 2)
            gy = np.exp(-0.5 * ((ys - y0 + 0.5) / s) ** 2)
            splat = mag[k] ** 2 * np.outer(gy, gx)
            tex[np.ix_(ys, xs)] += splat[..., None] * color[k]
        # Faint diffuse band ("milky way") along the equator for orientation.
        yy = (np.arange(height) + 0.5) / height * np.pi
        band = 0.05 * np.exp(-0.5 * ((yy - np.pi / 2) / 0.22) ** 2)
        tex += band[:, None, None] * np.array([0.75, 0.8, 1.0])
        self.tex = np.clip(tex, 0.0, 1.5)

    def sample(self, theta, phi):
        """Bilinear lookup (arrays ok); phi wraps, theta clamps."""
        theta = np.asarray(theta, dtype=float)
        phi = np.asarray(phi, dtype=float) % (2.0 * np.pi)
        x = phi / (2.0 * np.pi) * self.width - 0.5
        y = np.clip(theta / np.pi * self.height - 0.5, 0, self.height - 1)
        x0 = np.floor(x).astype(int)
        y0 = np.floor(y).astype(int)
        fx = (x - x0)[..., None]
        fy = (y - y0)[..., None]
        x0 %= self.width
        x1 = (x0 + 1) % self.width
        y1 = np.clip(y0 + 1, 0, self.height - 1)
        t = self.tex
        out = (t[y0, x0] * (1 - fx) * (1 - fy) + t[y0, x1] * fx * (1 - fy)
               + t[y1, x0] * (1 - fx) * fy + t[y1, x1] * fx * fy)
        return np.clip(out, 0.0, 1.0)


def composite_rgb(image, disk, t_scale_kelvin=8000.0, exposure=2.2,
                  starfield=None):
    """Assemble the physical RGB image from ray-tracing output.

    Disk pixels: color = blackbody at T_obs = g T_emit (scaled to Kelvin by
    t_scale_kelvin / t_star), brightness ~ g^4 T_emit^4 (bolometric
    relativistic beaming), Reinhard tone-mapped.  Background pixels sample
    the starfield at the lensed asymptotic direction; shadow pixels black.
    """
    cam = image.camera
    H, W = image.kind.shape
    rgb = np.zeros((H, W, 3))

    bg = image.kind == raytrace.BACKGROUND
    if starfield is not None and np.any(bg):
        rgb[bg] = starfield.sample(image.bg_theta[bg], image.bg_phi[bg])

    hit = image.kind == raytrace.DISK
    if np.any(hit):
        r_hit = image.r_hit[hit]
        g = disk.redshift(r_hit, image.E[hit], image.Lz[hit], cam.r)
        T_emit = disk.temperature(r_hit)
        flux = (g * T_emit) ** 4              # ~ g^4 * emitted bolometric
        scale = np.percentile(flux, 99.5)
        v = exposure * flux / max(scale, 1e-30)
        v = (v / (1.0 + v)) ** (1.0 / 1.4)    # Reinhard + mild display gamma
        color = blackbody_rgb(g * T_emit * t_scale_kelvin / disk.t_star)
        rgb[hit] = color * v[:, None]
    return np.clip(rgb, 0.0, 1.0)


def composite_figure(path, image, disk, starfield=None, title=None,
                     t_scale_kelvin=8000.0, exposure=2.2, annotate=True):
    """Flagship render: lensed disk + shadow + warped starfield."""
    rgb = composite_rgb(image, disk, t_scale_kelvin=t_scale_kelvin,
                        exposure=exposure, starfield=starfield)
    H, W = rgb.shape[:2]
    fig, ax = plt.subplots(figsize=(10, 10 * H / W), facecolor="black")
    ax.imshow(rgb, origin="lower", interpolation="bilinear")
    ax.set_axis_off()
    if annotate:
        cam = image.camera
        ax.set_title(title or
                     f"Schwarzschild black hole, camera r = {cam.r:g}M, "
                     f"inclination {np.rad2deg(cam.theta):.0f}\N{DEGREE SIGN}"
                     f",  disk {disk.r_in:g}M–{disk.r_out:g}M",
                     color="white", fontsize=11)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=DPI, facecolor="black")
    plt.close(fig)
    return path


def shadow_figure(path, image, title=None):
    """Render an ImageResult without a disk: shadow vs. lensed background.

    Background pixels are shaded by their asymptotic celestial latitude so
    the gravitational lensing distortion is visible; the shadow is black.
    The analytic shadow radius is overlaid as a dashed circle.
    """
    cam = image.camera
    H, W = image.kind.shape
    rgb = np.zeros((H, W, 3))
    bg = image.kind == raytrace.BACKGROUND
    # Checker pattern on the celestial sphere makes lensing visible.
    n_bands = 18
    check = (np.floor(image.bg_theta / np.pi * n_bands)
             + np.floor(image.bg_phi / (2 * np.pi) * 2 * n_bands)) % 2
    shade = np.where(check == 0, 0.85, 0.45)
    for c, tint in enumerate((0.9, 0.95, 1.0)):
        rgb[..., c][bg] = (shade * tint)[bg]

    fig, ax = plt.subplots(figsize=(7, 7 * H / W))
    tan_half = np.tan(cam.fov / 2)
    extent = [-tan_half, tan_half, -tan_half * H / W, tan_half * H / W]
    ax.imshow(rgb, origin="lower", extent=extent)
    alpha_sh = raytrace.shadow_angular_radius(cam.r)
    circle = plt.Circle((0, 0), np.tan(alpha_sh), fill=False, ls="--",
                        lw=1.2, color=COLORS[3],
                        label=r"analytic $\sin\alpha = b_c\sqrt{f}/r$")
    ax.add_patch(circle)
    ax.set_xlabel("tan(angle), horizontal")
    ax.set_ylabel("tan(angle), vertical")
    ax.set_title(title or
                 f"Black hole shadow, camera at r = {cam.r:g}M, "
                 f"inclination {np.rad2deg(cam.theta):.0f}\N{DEGREE SIGN}")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path

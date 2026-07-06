"""Deliverable 6: shadow and disk appearance vs. camera inclination.

Sweeps the camera from face-on to nearly edge-on, tabulating (pandas) the
bare-shadow size/shape, disk occlusion, and Doppler statistics, and renders
a small composite per inclination into one comparison figure.

Produces:
  output/inclination_sweep.csv
  output/inclination_metrics.png
  output/inclination_montage.png
  output/deflection_sweep.csv, output/deflection.png
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from blackhole import analysis, render
from blackhole.disk import Disk
from blackhole.render import COLORS, _style_axes

OUT = Path(__file__).resolve().parents[1] / "output"
OUT.mkdir(exist_ok=True)

INCLINATIONS = (0, 30, 60, 80, 89)


def main():
    # --- deflection sweep -------------------------------------------------
    df_defl = analysis.deflection_sweep()
    df_defl.to_csv(OUT / "deflection_sweep.csv", index=False)
    print(df_defl.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.loglog(df_defl["b"], df_defl["deflection"], "o", color=COLORS[0],
              ms=6, label="ray-traced deflection")
    bb = np.geomspace(df_defl["b"].min(), df_defl["b"].max(), 200)
    ax.loglog(bb, 4.0 / bb, "-", color=COLORS[1], lw=1.5,
              label=r"weak field $4M/b$")
    ax.loglog(bb, 4.0 / bb + 15 * np.pi / (4 * bb**2), "--", color=COLORS[2],
              lw=1.5, label=r"$4M/b + 15\pi M^2/4b^2$")
    ax.set_xlabel("impact parameter b / M")
    ax.set_ylabel("deflection angle (rad)")
    ax.set_title("Light bending vs. impact parameter")
    ax.legend(frameon=False, fontsize=9)
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "deflection.png", dpi=150)
    plt.close(fig)
    print(f"wrote {OUT / 'deflection.png'}")

    # --- inclination sweep -------------------------------------------------
    disk = Disk(r_in=6.0, r_out=18.0)
    t0 = time.perf_counter()
    df, images = analysis.inclination_sweep(
        inclinations_deg=INCLINATIONS, r_cam=60.0, fov_deg=45.0, res=121,
        disk=disk, progress=True, keep_images=True)
    print(f"sweep took {time.perf_counter() - t0:.0f} s")
    df.to_csv(OUT / "inclination_sweep.csv", index=False)
    print(df.to_string(index=False))

    # metrics figure
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    x = df["inclination_deg"]

    ax = axes[0]
    ax.plot(x, df["shadow_radius"], "o-", color=COLORS[0], lw=2,
            label="measured (bare)")
    ax.axhline(df["analytic_radius"].iloc[0], color=COLORS[1], ls="--", lw=1.5,
               label="analytic")
    ax.set_ylim(0, 1.3 * df["analytic_radius"].iloc[0])
    ax.set_xlabel("camera inclination (deg)")
    ax.set_ylabel("shadow angular radius (rad)")
    ax.set_title("Shadow size: inclination-independent")
    ax.legend(frameon=False, fontsize=9)
    _style_axes(ax)

    ax = axes[1]
    ax.plot(x, df["axis_ratio"], "o-", color=COLORS[2], lw=2,
            label="axis ratio (bare shadow)")
    ax.plot(x, df["shadow_occluded_fraction"], "s--", color=COLORS[3], lw=2,
            label="fraction occluded by disk")
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xlabel("camera inclination (deg)")
    ax.set_title("Shadow stays circular; disk hides it edge-on")
    ax.legend(frameon=False, fontsize=9)
    _style_axes(ax)

    ax = axes[2]
    ax.plot(x, df["g_max"], "o-", color=COLORS[0], lw=2, label="max g")
    ax.plot(x, df["g_min"], "o-", color=COLORS[3], lw=2, label="min g")
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xlabel("camera inclination (deg)")
    ax.set_ylabel(r"$g = \nu_{\rm obs}/\nu_{\rm em}$")
    ax.set_title("Disk Doppler range grows toward edge-on")
    ax.legend(frameon=False, fontsize=9)
    _style_axes(ax)

    fig.tight_layout()
    fig.savefig(OUT / "inclination_metrics.png", dpi=150)
    plt.close(fig)
    print(f"wrote {OUT / 'inclination_metrics.png'}")

    # composite montage
    stars = render.Starfield(seed=7)
    n = len(INCLINATIONS)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.4), facecolor="black")
    for ax, inc, img in zip(axes, INCLINATIONS, images):
        rgb = render.composite_rgb(img, disk, t_scale_kelvin=16000.0,
                                   exposure=1.4, starfield=stars)
        ax.imshow(rgb, origin="lower", interpolation="bilinear")
        ax.set_axis_off()
        ax.set_title(f"{inc}\N{DEGREE SIGN}", color="white", fontsize=11)
    fig.suptitle("Disk + shadow appearance vs. camera inclination",
                 color="white", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "inclination_montage.png", dpi=150, facecolor="black")
    plt.close(fig)
    print(f"wrote {OUT / 'inclination_montage.png'}")


if __name__ == "__main__":
    main()

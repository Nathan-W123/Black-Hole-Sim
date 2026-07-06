"""Deliverable 4: Novikov-Thorne disk profile as a pandas sweep.

Produces output/disk_profile.csv and output/disk_profile.png:
temperature, orbital speed, and face-on redshift/observed flux vs radius.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from blackhole.disk import Disk, disk_dataframe
from blackhole.render import COLORS, _style_axes

OUT = Path(__file__).resolve().parents[1] / "output"
OUT.mkdir(exist_ok=True)


def main():
    disk = Disk(r_in=6.0, r_out=30.0)
    df = disk_dataframe(disk, n=400)
    csv = OUT / "disk_profile.csv"
    df.to_csv(csv, index=False)
    print(f"wrote {csv}")
    print(df.iloc[::80].to_string(index=False,
                                  float_format=lambda v: f"{v:.4f}"))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    r_peak = disk.peak_temperature_radius()

    ax = axes[0]
    ax.plot(df["r"], df["T_emit"], color=COLORS[0], lw=2, label="emitted T")
    ax.plot(df["r"], df["T_obs_faceon"], color=COLORS[1], lw=2, ls="--",
            label="observed T (face-on)")
    ax.axvline(r_peak, color="0.4", lw=1, ls=":")
    ax.text(r_peak + 0.3, 0.05, r"$r = \frac{49}{36} r_{\rm in}$",
            fontsize=9, color="0.3")
    ax.set_xlabel("r / M")
    ax.set_ylabel(r"T / $t_\ast$")
    ax.set_title("Novikov–Thorne temperature")
    ax.legend(frameon=False, fontsize=9)
    _style_axes(ax)

    ax = axes[1]
    ax.plot(df["r"], df["v_local"], color=COLORS[2], lw=2)
    ax.set_xlabel("r / M")
    ax.set_ylabel("orbital speed v/c (static frame)")
    ax.set_title("Disk rotation (v = 1/2 at the ISCO)")
    ax.set_ylim(0, 0.55)
    _style_axes(ax)

    ax = axes[2]
    ax.plot(df["r"], df["g_faceon"], color=COLORS[3], lw=2)
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xlabel("r / M")
    ax.set_ylabel(r"$g = \nu_{\rm obs}/\nu_{\rm em}$")
    ax.set_title(r"Face-on redshift $\sqrt{1 - 3M/r}$"
                 "\n(gravitational + transverse Doppler)")
    _style_axes(ax)

    fig.tight_layout()
    png = OUT / "disk_profile.png"
    fig.savefig(png, dpi=150)
    print(f"wrote {png}")


if __name__ == "__main__":
    main()

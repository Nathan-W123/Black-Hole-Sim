"""Deliverable 5 (flagship): the full lensed view of the black hole.

Near-edge-on camera; opaque Novikov-Thorne disk 6M..18M with combined
gravitational + Doppler shift and g^4 beaming; secondary (wrapped) disk
images over and under the shadow; background starfield warped by lensing.

    python examples/05_composite.py          # full render (~15 min)
    python examples/05_composite.py --draft  # fast low-res draft

Produces output/composite.png (and composite_draft.png in draft mode).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from blackhole import raytrace, render
from blackhole.disk import Disk
from blackhole.raytrace import Camera

OUT = Path(__file__).resolve().parents[1] / "output"
OUT.mkdir(exist_ok=True)


def main(draft=False):
    disk = Disk(r_in=6.0, r_out=18.0, t_star=1.0)
    W, H = (160, 100) if draft else (520, 325)
    cam = Camera(r=45.0, theta=np.deg2rad(80.0), phi=0.0,
                 fov=np.deg2rad(52.0), width=W, height=H)
    t0 = time.perf_counter()
    img = raytrace.render_rays(cam, disk_rin=disk.r_in, disk_rout=disk.r_out,
                               rtol=1e-7, atol=1e-9, r_escape=500.0,
                               progress=True)
    print(f"traced {W * H} rays in {time.perf_counter() - t0:.0f} s")

    stars = render.Starfield(seed=7)
    name = "composite_draft.png" if draft else "composite.png"
    p = render.composite_figure(
        OUT / name, img, disk, starfield=stars,
        t_scale_kelvin=16000.0, exposure=1.4,
        title="Schwarzschild black hole with Novikov–Thorne disk "
              "— camera 45M out, 80\N{DEGREE SIGN} inclination")
    print(f"wrote {p}")


if __name__ == "__main__":
    main(draft="--draft" in sys.argv)

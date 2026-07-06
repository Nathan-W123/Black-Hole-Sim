"""Deliverable 3: the black hole shadow from an arbitrary 3D camera.

Traces every pixel from a camera off the equatorial plane and overlays the
analytic shadow radius. Produces output/shadow.png and prints timing so
composite-render resolution can be budgeted.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from blackhole import raytrace, render
from blackhole.raytrace import Camera

OUT = Path(__file__).resolve().parents[1] / "output"
OUT.mkdir(exist_ok=True)


def main():
    cam = Camera(r=30.0, theta=np.deg2rad(55.0), phi=0.0,
                 fov=np.deg2rad(60.0), width=240, height=240)
    t0 = time.perf_counter()
    img = raytrace.render_rays(cam, progress=True)
    dt = time.perf_counter() - t0
    n = cam.width * cam.height
    print(f"traced {n} rays in {dt:.1f} s ({1e3 * dt / n:.2f} ms/ray)")

    frac_shadow = np.mean(img.kind == raytrace.SHADOW)
    print(f"shadow fraction: {frac_shadow:.4f}")
    p = render.shadow_figure(OUT / "shadow.png", img)
    print(f"wrote {p}")


if __name__ == "__main__":
    main()

"""Deliverable 5 (flagship): the full lensed view of the black hole.

Near-edge-on camera; opaque Novikov-Thorne disk 6M..18M with combined
gravitational + Doppler shift and g^4 beaming; secondary (wrapped) disk
images over and under the shadow; background starfield warped by lensing.

    python examples/05_composite.py          # full render (~15 min)
    python examples/05_composite.py --draft  # fast low-res draft
    python examples/05_composite.py --retone # reuse cached rays, remap only

Produces output/composite.png (and composite_draft.png in draft mode).
The full render caches its ray-trace arrays in output/composite_rays.npz
so tone-mapping/color choices can be iterated without re-tracing.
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


CACHE = OUT / "composite_rays.npz"


def save_cache(img):
    cam = img.camera
    np.savez_compressed(
        CACHE, kind=img.kind, r_hit=img.r_hit, E=img.E, Lz=img.Lz,
        n_crossings=img.n_crossings, bg_theta=img.bg_theta,
        bg_phi=img.bg_phi,
        cam=np.array([cam.r, cam.theta, cam.phi, cam.fov,
                      cam.width, cam.height]))


def load_cache():
    z = np.load(CACHE)
    c = z["cam"]
    cam = Camera(r=c[0], theta=c[1], phi=c[2], fov=c[3],
                 width=int(c[4]), height=int(c[5]))
    return raytrace.ImageResult(
        kind=z["kind"], r_hit=z["r_hit"], E=z["E"], Lz=z["Lz"],
        n_crossings=z["n_crossings"], bg_theta=z["bg_theta"],
        bg_phi=z["bg_phi"], camera=cam)


def main(draft=False, retone=False):
    disk = Disk(r_in=6.0, r_out=18.0, t_star=1.0)
    if retone:
        img = load_cache()
    else:
        W, H = (160, 100) if draft else (520, 325)
        cam = Camera(r=45.0, theta=np.deg2rad(80.0), phi=0.0,
                     fov=np.deg2rad(52.0), width=W, height=H)
        t0 = time.perf_counter()
        img = raytrace.render_rays(cam, disk_rin=disk.r_in,
                                   disk_rout=disk.r_out,
                                   rtol=1e-7, atol=1e-9, r_escape=500.0,
                                   progress=True)
        print(f"traced {W * H} rays in {time.perf_counter() - t0:.0f} s")
        if not draft:
            save_cache(img)

    stars = render.Starfield(seed=7)
    name = "composite_draft.png" if draft else "composite.png"
    p = render.composite_figure(
        OUT / name, img, disk, starfield=stars,
        t_scale_kelvin=16000.0, exposure=0.9,
        title="Schwarzschild black hole with Novikov–Thorne disk "
              "— camera 45M out, 80\N{DEGREE SIGN} inclination")
    print(f"wrote {p}")


if __name__ == "__main__":
    main(draft="--draft" in sys.argv, retone="--retone" in sys.argv)

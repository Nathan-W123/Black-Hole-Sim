"""Deliverable 1: effective potentials and 3D orbits with precession.

Produces:
  output/effective_potential.png
  output/orbits_3d.png   (equatorial precessing orbit + inclined orbits)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from blackhole import geodesic, metric, render

OUT = Path(__file__).resolve().parents[1] / "output"
OUT.mkdir(exist_ok=True)


def main():
    p1 = render.plot_effective_potentials(OUT / "effective_potential.png")
    print(f"wrote {p1}")

    # Eccentric equatorial orbit: strong perihelion precession.
    ecc = geodesic.integrate_timelike(
        (12.0, np.pi / 2, 0.0), (0.0, 0.0, 0.335), lam_max=3000.0,
        max_points=8000)

    # Same orbit tilted 35 degrees: precession of a non-planar geodesic.
    tilted = geodesic.integrate_timelike(
        (12.0, np.pi / 2, 0.0),
        (0.0, -0.335 * np.sin(np.deg2rad(35)), 0.335 * np.cos(np.deg2rad(35))),
        lam_max=3000.0, max_points=8000)

    # Inclined circular orbit at r = 8M for contrast.
    y0, E, Lz = geodesic.circular_orbit_ic(8.0, inclination=np.deg2rad(60))
    circ = geodesic.integrate(y0, E, Lz, mu=1.0, lam_max=1500.0,
                              max_points=4000)

    for name, tr in (("eccentric", ecc), ("tilted", tilted), ("circular", circ)):
        rep = tr.conservation_report()
        print(f"{name}: fate={tr.fate}  drift={rep}")

    p2 = render.plot_orbits_3d(
        OUT / "orbits_3d.png", [ecc, tilted, circ],
        labels=["eccentric, equatorial (precessing)",
                "same orbit, inclined 35\N{DEGREE SIGN}",
                "circular, inclined 60\N{DEGREE SIGN}"],
        title="Timelike geodesics around a Schwarzschild black hole (M = 1)")
    print(f"wrote {p2}")


if __name__ == "__main__":
    main()

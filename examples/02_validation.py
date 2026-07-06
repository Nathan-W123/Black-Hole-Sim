"""Deliverable 2: print the physics validation summary.

Runs the key analytic checks (the same physics the test suite enforces)
and prints measured vs. expected values.  Full assertions: pytest tests/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from blackhole import geodesic, metric, raytrace


def row(name, measured, expected, note=""):
    err = abs(measured - expected)
    rel = err / abs(expected) if expected else err
    print(f"{name:34s} {measured:14.9f} {expected:14.9f} {rel:9.2e}  {note}")


def main():
    print(f"{'check':34s} {'measured':>14s} {'expected':>14s} {'rel.err':>9s}")
    print("-" * 82)

    # Conservation along a long non-planar bound orbit.
    traj = geodesic.integrate_timelike((10.0, 1.2, 0.3), (0.05, 0.15, 0.35),
                                       lam_max=5000.0)
    rep = traj.conservation_report()
    row("L_total drift (5000M orbit)", rep["L_total_drift"], 0.0,
        "tolerance 1e-8")
    row("constraint violation", rep["constraint_violation"], 0.0,
        "g^uv p_u p_v + 1")

    # ISCO from the circular-orbit family.
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda r: metric.circular_orbit(r)[1],
                          bounds=(3.5, 30.0), method="bounded",
                          options={"xatol": 1e-12})
    row("ISCO radius r/M", res.x, 6.0)

    # Photon sphere: potential peak.
    res = minimize_scalar(lambda r: -metric.v_eff_null(r), bounds=(2.1, 20.0),
                          method="bounded", options={"xatol": 1e-12})
    row("photon sphere r/M", res.x, 3.0)

    # Critical impact parameter by capture bisection.
    b = raytrace.critical_impact_parameter(r_launch=100.0)
    row("critical impact parameter b/M", b, float(metric.B_CRIT),
        "3*sqrt(3)")

    # Weak-field light bending.
    for bb in (50.0, 200.0, 1000.0):
        d = raytrace.deflection_angle(bb)
        row(f"deflection, b = {bb:g}M", d, 4.0 / bb, "vs 4M/b")

    # Horizon capture.
    t2 = geodesic.integrate_null((8.0, 0.4, 0.0), (-1.0, -0.2, 0.05),
                                 lam_max=1000.0)
    stopped = t2.r[-1]
    row("capture stop radius r/M", stopped,
        metric.R_HORIZON * (1 + geodesic.HORIZON_EPS),
        f"fate = {t2.fate}")


if __name__ == "__main__":
    main()

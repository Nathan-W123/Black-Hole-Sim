"""Tests for the analysis sweeps (kept small: correctness over coverage)."""

import numpy as np

from blackhole import analysis, raytrace
from blackhole.disk import Disk
from blackhole.raytrace import Camera


def test_deflection_sweep_dataframe():
    df = analysis.deflection_sweep(b_values=(20, 100))
    assert list(df["b"]) == [20.0, 100.0]
    # converges to the weak-field limit from above
    assert np.all(df["ratio_first"] > 1.0)
    assert df["ratio_first"].iloc[1] < df["ratio_first"].iloc[0]
    assert abs(df["ratio_first"].iloc[1] - 1.0) < 0.05


def test_shadow_metrics_match_analytic():
    """Coarse full-frame render: equivalent shadow radius within pixel
    error of the analytic value, and circular (axis ratio ~ 1)."""
    cam = Camera(r=30.0, theta=np.deg2rad(50.0), phi=0.0,
                 fov=np.deg2rad(50.0), width=81, height=81)
    img = raytrace.render_rays(cam, rtol=1e-7, atol=1e-9)
    m = analysis.shadow_metrics(img)
    assert abs(m["shadow_radius"] - m["analytic_radius"]) \
        < 2.0 * m["analytic_radius"] / 40  # ~2 pixel radii of slack
    assert abs(m["axis_ratio"] - 1.0) < 0.06


def test_inclination_sweep_shapes():
    df, _ = analysis.inclination_sweep(inclinations_deg=(0, 75), res=41,
                                       disk=Disk(r_in=6.0, r_out=15.0))
    assert len(df) == 2
    # Schwarzschild: the bare shadow size is identical at all inclinations
    r0, r1 = df["shadow_radius"]
    assert abs(r0 - r1) < 0.05 * r0
    # ... but the foreground disk occludes part of it near edge-on
    assert df["shadow_occluded_fraction"].iloc[0] < 0.05
    assert df["shadow_occluded_fraction"].iloc[1] > 0.05
    # face-on: no blueshift anywhere; near-edge-on: approaching side g > 1
    assert df["g_max"].iloc[0] < 1.0
    assert df["g_max"].iloc[1] > 1.0

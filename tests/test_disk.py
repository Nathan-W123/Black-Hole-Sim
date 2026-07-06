"""Tests for the Novikov-Thorne disk model and the combined redshift.

Check 8 (project spec): the temperature profile peaks at (49/36) r_in and
vanishes at the inner edge; redshift reduces to the analytic face-on value
sqrt(1 - 3M/r); an inclined view is blueshifted on the approaching side and
redshifted on the receding side.  The end-to-end redshift checks trace real
photons with the ray tracer rather than trusting the formula twice.
"""

import numpy as np
import pytest

from blackhole import disk as disk_mod
from blackhole import metric, raytrace
from blackhole.disk import Disk, blackbody_rgb, disk_dataframe
from blackhole.raytrace import Camera, DISK


def test_temperature_profile_shape():
    d = Disk(r_in=6.0, r_out=40.0)
    r = np.linspace(6.0, 40.0, 4000)
    T = d.temperature(r)
    # vanishes at the inner edge, positive inside, zero outside
    assert d.temperature(6.0) == 0.0
    assert np.all(T[1:] > 0.0)
    assert d.temperature(41.0) == 0.0
    assert d.temperature(5.9) == 0.0
    # peak at 49/36 r_in
    r_peak_num = r[np.argmax(T)]
    assert abs(r_peak_num - d.peak_temperature_radius()) < 0.02
    assert np.isclose(d.peak_temperature_radius(), 49.0 / 6.0)


def test_inner_edge_below_isco_rejected():
    with pytest.raises(ValueError):
        Disk(r_in=5.0, r_out=20.0)


def test_faceon_redshift_matches_analytic_via_raytracing():
    """Trace real photons from a camera on the polar axis: the measured g
    must equal sqrt(1 - 3M/r_hit)/sqrt(f(r_cam)) with no Doppler asymmetry."""
    d = Disk(r_in=6.0, r_out=20.0)
    cam = Camera(r=500.0, theta=1e-6, phi=0.0)
    for alpha in (0.017, 0.025, 0.035):
        res = raytrace.trace_ray(cam, cam.direction_at_angle(alpha),
                                 disk_rin=d.r_in, disk_rout=d.r_out,
                                 rtol=1e-10, atol=1e-12)
        assert res.kind == DISK
        g = d.redshift(res.r_hit, res.E, res.Lz, cam.r)
        g_analytic = d.redshift_faceon(res.r_hit, cam.r)
        # traced Lz ~ 0 on-axis, so the two must agree tightly
        assert abs(g - g_analytic) < 1e-6
        assert g < 1.0  # net redshift face-on


def test_inclined_doppler_asymmetry_via_raytracing():
    """Near-edge-on view: the approaching side is blueshifted relative to
    the receding side, and for a large disk radius the shifts bracket 1."""
    d = Disk(r_in=6.0, r_out=30.0)
    cam = Camera(r=300.0, theta=np.deg2rad(85.0), phi=0.0)
    edge_on_g = {}
    for side, sign in (("left", -1.0), ("right", +1.0)):
        gs = []
        for alpha in np.linspace(0.03, 0.09, 15):
            res = raytrace.trace_ray(cam, cam.direction_at_angle(alpha * sign),
                                     disk_rin=d.r_in, disk_rout=d.r_out)
            if res.kind == DISK:
                gs.append(d.redshift(res.r_hit, res.E, res.Lz, cam.r))
        assert gs, f"no disk hits on {side} side"
        edge_on_g[side] = gs
    # Disk rotates with +Omega (prograde, counterclockwise seen from north);
    # at phi_cam = 0 the approaching side is -phi_hat, the image left.
    assert max(edge_on_g["left"]) > 1.05   # blueshifted approaching limb
    assert min(edge_on_g["right"]) < 0.85  # redshifted receding limb
    assert max(edge_on_g["left"]) > max(edge_on_g["right"])


def test_redshift_formula_sign_convention():
    """Unit check of the traced-photon sign convention: a photon traced
    *with* the disk rotation (L_z > 0) was physically emitted against it,
    i.e. by receding matter -> g < face-on value; and vice versa."""
    d = Disk()
    r, r_cam = 10.0, 1e4
    E = 1.0
    g0 = d.redshift(r, E, 0.0, r_cam)
    g_with = d.redshift(r, E, +2.0, r_cam)
    g_against = d.redshift(r, E, -2.0, r_cam)
    assert g_with < g0 < g_against
    assert np.isclose(g0, d.redshift_faceon(r, r_cam), rtol=1e-12)


def test_disk_dataframe():
    df = disk_dataframe(Disk(r_in=6.0, r_out=25.0), n=100)
    assert list(df.columns) == ["r", "T_emit", "Omega", "u_t", "v_local",
                                "g_faceon", "T_obs_faceon", "flux_faceon"]
    assert len(df) == 100
    assert df["r"].iloc[0] == 6.0 and df["r"].iloc[-1] == 25.0
    # ISCO row: v = 1/2, u_t = sqrt(2), g(faceon, infinity) = sqrt(1/2)
    assert np.isclose(df["v_local"].iloc[0], 0.5, rtol=1e-10)
    assert np.isclose(df["u_t"].iloc[0], np.sqrt(2.0), rtol=1e-12)
    assert np.isclose(df["g_faceon"].iloc[0], np.sqrt(0.5), rtol=1e-12)
    # monotonic Omega decrease, flux peak strictly inside the disk
    assert np.all(np.diff(df["Omega"]) < 0)
    peak = df["flux_faceon"].idxmax()
    assert 0 < peak < len(df) - 1


def test_blackbody_rgb():
    rgb = blackbody_rgb([2000.0, 6600.0, 20000.0])
    assert rgb.shape == (3, 3)
    assert np.all((rgb >= 0.0) & (rgb <= 1.0))
    # cool = red-dominated, ~6600K = near white, hot = blue-dominated
    assert rgb[0, 0] > rgb[0, 2] + 0.3
    assert np.all(np.abs(rgb[1] - 1.0) < 0.12)
    assert rgb[2, 2] > rgb[2, 0] + 0.2

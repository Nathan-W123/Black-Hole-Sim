"""Tests for blackhole.metric: characteristic radii and potential shapes."""

import numpy as np
from scipy.optimize import minimize_scalar

from blackhole import metric


def test_horizon_photon_isco_constants():
    assert metric.R_HORIZON == 2.0
    assert metric.R_PHOTON == 3.0
    assert metric.R_ISCO == 6.0
    assert np.isclose(metric.B_CRIT, 3.0 * np.sqrt(3.0), rtol=0, atol=1e-15)


def test_metric_inverse_consistency():
    rng = np.random.default_rng(0)
    for _ in range(20):
        r = rng.uniform(2.1, 50.0)
        th = rng.uniform(0.05, np.pi - 0.05)
        prod = metric.metric_diag(r, th) * metric.inverse_metric_diag(r, th)
        assert np.allclose(prod, 1.0, rtol=1e-14)


def test_photon_sphere_is_null_potential_maximum():
    """W(r) = f/r^2 must peak at r = 3M with peak value 1/b_crit^2."""
    res = minimize_scalar(lambda r: -metric.v_eff_null(r), bounds=(2.1, 20.0),
                          method="bounded", options={"xatol": 1e-12})
    # Locating a smooth extremum is limited to ~sqrt(machine eps) in x.
    assert np.isclose(res.x, 3.0, rtol=0, atol=1e-6)
    assert np.isclose(metric.v_eff_null(res.x), 1.0 / metric.B_CRIT**2,
                      rtol=1e-12)


def test_isco_from_circular_orbit_families():
    """Circular orbits exist only for L >= sqrt(12) M and merge at r = 6M."""
    # The stable/unstable branches must bracket the ISCO and merge there.
    r_un, r_st = metric.circular_orbit_radii(np.sqrt(12.0) + 1e-12)
    assert np.isclose(r_un, 6.0, atol=1e-4)
    assert np.isclose(r_st, 6.0, atol=1e-4)
    # Minimum of L(r) over circular orbits is at r = 6M.
    res = minimize_scalar(lambda r: metric.circular_orbit(r)[1],
                          bounds=(3.5, 30.0), method="bounded",
                          options={"xatol": 1e-12})
    assert np.isclose(res.x, 6.0, rtol=0, atol=1e-6)
    assert np.isclose(metric.circular_orbit(res.x)[1], np.sqrt(12.0), rtol=1e-12)


def test_isco_marginal_stability():
    """V''(r_isco) = 0 for the ISCO angular momentum (numerical derivative)."""
    _, L, _ = metric.circular_orbit(6.0)
    h = 1e-4
    r = 6.0

    def V(x):
        return metric.v_eff_timelike(x, L)

    d1 = (V(r + h) - V(r - h)) / (2 * h)
    d2 = (V(r + h) - 2 * V(r) + V(r - h)) / h**2
    assert abs(d1) < 1e-8
    assert abs(d2) < 1e-6


def test_circular_orbit_known_values():
    """ISCO: E = 2*sqrt(2)/3, L = 2*sqrt(3), local speed v = 1/2."""
    E, L, Omega = metric.circular_orbit(6.0)
    assert np.isclose(E, 2.0 * np.sqrt(2.0) / 3.0, rtol=1e-14)
    assert np.isclose(L, 2.0 * np.sqrt(3.0), rtol=1e-14)
    assert np.isclose(Omega, 6.0**-1.5, rtol=1e-14)
    v_local = L * np.sqrt(metric.f(6.0)) / (6.0 * E)
    assert np.isclose(v_local, 0.5, rtol=1e-12)

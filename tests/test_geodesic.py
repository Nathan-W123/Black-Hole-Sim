"""Physics regression tests for the 3D geodesic integrator.

Checks (from the project spec):
  1. Conservation of E, L (and the constraint) along every trajectory.
  2. ISCO at r = 6M: marginal stability under integration.
  3. Photon sphere at r = 3M: unstable circular null orbit.
  6. Horizon: inward-crossing geodesics are flagged captured and integration
     stops; captured trajectories never re-emerge.
Plus the strongest 3D check: a tilted orbit stays in its own plane (the
angular-momentum vector is constant), which would fail immediately if the
theta sector of the integrator were wrong.
"""

import numpy as np
import pytest

from blackhole import geodesic, metric

TOL_DRIFT = 1e-8


def _report_ok(traj, tol=TOL_DRIFT):
    rep = traj.conservation_report()
    assert rep["L_total_drift"] < tol, rep
    assert rep["L_vector_drift"] < tol, rep
    assert rep["constraint_violation"] < tol, rep


# ---------------------------------------------------------------- check 1

def test_conservation_nonplanar_bound_orbit():
    """Long non-planar bound orbit: L^2, L_vec, constraint drift < 1e-8."""
    # Eccentric orbit tilted out of the equatorial plane (L > sqrt(12) M,
    # E < 1, and E^2 below the centrifugal barrier, so it is truly bound).
    traj = geodesic.integrate_timelike(
        (10.0, 1.2, 0.3), (0.05, 0.15, 0.35), lam_max=5000.0)
    assert traj.fate == geodesic.TIMED_OUT  # bound: neither captured nor escaped
    assert traj.lam[-1] == 5000.0
    _report_ok(traj)


def test_conservation_nonplanar_null_geodesic():
    """Photon on a strongly bent non-planar path keeps its invariants."""
    traj = geodesic.integrate_null(
        (30.0, 1.0, 0.0), (-0.95, 0.2, 0.25), lam_max=500.0)
    _report_ok(traj)


def test_energy_lz_exact_by_construction():
    """E and L_z are ODE parameters, hence exactly constant; verify the
    reconstructed p_t and p_phi from the trajectory agree with them."""
    traj = geodesic.integrate_timelike(
        (12.0, 1.0, 0.0), (0.0, 0.1, 0.28), lam_max=2000.0, max_points=8000)
    # dt/dlam * f must equal E everywhere: sample via finite differences
    # (second-order accurate on the dense uniform grid).
    fr = metric.f(traj.r)
    dt = np.gradient(traj.t, traj.lam)
    assert np.allclose((dt * fr)[2:-2], traj.E, rtol=1e-4)
    dphi = np.gradient(traj.phi, traj.lam)
    Lz_rec = dphi * (traj.r * np.sin(traj.theta)) ** 2
    assert np.allclose(Lz_rec[2:-2], traj.Lz, rtol=1e-4)


# ------------------------------------------------------------- 3D geometry

def test_tilted_circular_orbit_stays_circular_and_planar():
    """A circular orbit inclined 40 deg must keep r constant, oscillate in
    theta with amplitude = inclination, and keep its plane normal fixed."""
    inc = np.deg2rad(40.0)
    y0, E, Lz = geodesic.circular_orbit_ic(8.0, inclination=inc)
    traj = geodesic.integrate(y0, E, Lz, mu=1.0, lam_max=3000.0,
                              max_points=6000)
    assert traj.fate == geodesic.TIMED_OUT
    # r constant to tight tolerance over ~13 orbital periods
    assert np.max(np.abs(traj.r - 8.0)) < 1e-7
    # theta oscillates between pi/2 - inc and pi/2 + inc
    assert np.isclose(np.max(traj.theta), np.pi / 2 + inc, atol=1e-6)
    assert np.isclose(np.min(traj.theta), np.pi / 2 - inc, atol=1e-6)
    _report_ok(traj)
    # plane normal: L_vec direction constant and tilted by inc from z-axis
    Lx, Ly, Lzv = traj.angular_momentum_vector()
    Lnorm = np.sqrt(Lx**2 + Ly**2 + Lzv**2)
    cos_tilt = Lzv / Lnorm
    assert np.allclose(cos_tilt, np.cos(inc), atol=1e-9)


def test_tilted_orbit_matches_rotated_equatorial_orbit():
    """Spherical symmetry: an inclined eccentric orbit must be the rigid
    rotation of the equatorial orbit with identical (E, L)."""
    r0, v_r, v_perp = 9.0, 0.08, 0.32
    inc = np.deg2rad(35.0)
    eq = geodesic.integrate_timelike((r0, np.pi / 2, 0.0),
                                     (v_r, 0.0, v_perp),
                                     lam_max=800.0, max_points=2000)
    ti = geodesic.integrate_timelike((r0, np.pi / 2, 0.0),
                                     (v_r, -v_perp * np.sin(inc),
                                      v_perp * np.cos(inc)),
                                     lam_max=800.0, max_points=2000)
    # same conserved E and total L
    assert np.isclose(eq.E, ti.E, rtol=1e-14)
    assert np.isclose(eq.L_total()[0], ti.L_total()[0], rtol=1e-12)
    # r(lambda) identical: radial dynamics depends only on (E, L)
    assert np.allclose(eq.r, ti.r, atol=1e-8)
    # tilted path equals equatorial path rotated by `inc` about the x-axis
    ex, ey, ez = eq.cartesian()
    tx, ty, tz = ti.cartesian()
    assert np.allclose(tx, ex, atol=1e-7)
    assert np.allclose(ty, ey * np.cos(inc), atol=1e-7)
    assert np.allclose(tz, ey * np.sin(inc), atol=1e-7)


def test_polar_orbit_through_axis():
    """L_z = 0 orbit crossing the polar axis integrates cleanly."""
    traj = geodesic.integrate_timelike(
        (10.0, np.pi / 2, 0.0), (0.0, 0.35, 0.0), lam_max=1500.0)
    assert traj.fate == geodesic.TIMED_OUT
    # theta sweeps through the pole (continued chart: theta grows monotonically)
    assert np.ptp(traj.theta) > 2 * np.pi
    rep = traj.conservation_report()
    assert rep["L_total_drift"] < TOL_DRIFT
    assert rep["constraint_violation"] < TOL_DRIFT


# ---------------------------------------------------------------- check 2

def test_isco_at_6M():
    """Perturbed circular orbits: stable above 6M, unstable below.

    Near the ISCO the centrifugal well is only ~1e-7 deep in E^2, so the
    perturbing kick must be small compared to that depth for the orbit to
    stay bound; the kick energy scale ~gamma^2 v_r^2 f sets the size below.
    """
    # Just above the ISCO: a 1e-4 inward kick stays bounded.
    r = 6.05
    E, L, _ = metric.circular_orbit(r)
    v = L * np.sqrt(metric.f(r)) / (r * E)
    traj = geodesic.integrate_timelike(
        (r, np.pi / 2, 0.0), (-1e-4, 0.0, v), lam_max=8000.0)
    assert traj.fate == geodesic.TIMED_OUT
    assert np.min(traj.r) > 6.0  # bounded radial oscillation

    # Below the ISCO (unstable branch) the same relative kick plunges.
    r = 5.8
    E, L, _ = metric.circular_orbit(r)
    v = L * np.sqrt(metric.f(r)) / (r * E)
    traj = geodesic.integrate_timelike(
        (r, np.pi / 2, 0.0), (-1e-3, 0.0, v), lam_max=8000.0)
    assert traj.fate == geodesic.CAPTURED


def _plunge_boundary(v_kick):
    """Bisect the plunge/no-plunge radius for a given inward kick."""
    def is_stable(r):
        E, L, _ = metric.circular_orbit(r)
        v = L * np.sqrt(metric.f(r)) / (r * E)
        traj = geodesic.integrate_timelike(
            (r, np.pi / 2, 0.0), (-v_kick, 0.0, v), lam_max=20000.0,
            rtol=1e-11, atol=1e-13)
        return traj.fate == geodesic.TIMED_OUT

    lo, hi = 5.5, 6.5
    assert not is_stable(lo) and is_stable(hi)
    for _ in range(11):
        mid = 0.5 * (lo + hi)
        if is_stable(mid):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def test_isco_radius_convergence():
    """The plunge boundary converges to r = 6M as the kick shrinks.

    A finite kick can push a particle over the shallow well just above 6M,
    so the boundary sits at 6M + O(kick^(2/3)); it must move toward 6M as
    the kick decreases and land within 1e-2 for a 1e-5 kick.
    """
    b4 = _plunge_boundary(1e-4)
    b5 = _plunge_boundary(1e-5)
    assert b4 > b5 > 6.0 - 1e-3
    assert abs(b5 - 6.0) < 1e-2


# ---------------------------------------------------------------- check 3

def test_photon_sphere_at_3M():
    """A tangential photon at r = 3M orbits many times before the
    instability ejects it; off 3M it leaves quickly."""
    # Exactly at the photon sphere (b = b_crit by construction).
    traj = geodesic.integrate_null((3.0, np.pi / 2, 0.0), (0.0, 0.0, 1.0),
                                   lam_max=200.0, rtol=1e-12, atol=1e-14)
    on_sphere = np.abs(traj.r - 3.0) < 1e-3
    phi_on = traj.phi[on_sphere]
    assert phi_on[-1] - phi_on[0] > 4 * np.pi  # >= 2 full windings while r ~ 3M
    b = traj.Lz / traj.E
    assert np.isclose(b, metric.B_CRIT, rtol=1e-12)

    # Tangential photons slightly off 3M peel away (near-critical escape is
    # slow: the ray lingers near the sphere, then must travel to r_escape).
    for r0, fate in ((2.9, geodesic.CAPTURED), (3.1, geodesic.ESCAPED)):
        t2 = geodesic.integrate_null((r0, np.pi / 2, 0.0), (0.0, 0.0, 1.0),
                                     lam_max=5e4)
        assert t2.fate == fate


def test_photon_sphere_tilted_plane():
    """Same instability structure for a photon orbit tilted 60 degrees --
    the photon sphere is a genuinely 3D structure."""
    inc = np.deg2rad(60.0)
    n = (0.0, -np.sin(inc), np.cos(inc))
    traj = geodesic.integrate_null((3.0, np.pi / 2, 0.0), n,
                                   lam_max=200.0, rtol=1e-12, atol=1e-14)
    # The orbit is unstable (e-folding scale ~3 in lambda), so machine-eps
    # in the tilted ICs grows visibly by lambda ~ 100; demand it holds to
    # lambda = 60, which is > 3 full windings (angular speed L/r^2 = 1/3).
    assert np.max(np.abs(traj.r[traj.lam < 60.0] - 3.0)) < 1e-3
    _report_ok(traj, tol=1e-7)


# ---------------------------------------------------------------- check 6

def test_horizon_capture_flagged_and_stopped():
    """Inward geodesics at several inclinations terminate exactly at the
    capture radius, flagged CAPTURED, and are not integrated further."""
    r_cap = metric.R_HORIZON * (1.0 + geodesic.HORIZON_EPS)
    cases = [
        geodesic.integrate_timelike((8.0, np.pi / 2, 0.0), (-0.3, 0.0, 0.1),
                                    lam_max=1000.0),
        geodesic.integrate_timelike((8.0, 0.7, 1.0), (-0.2, 0.15, 0.05),
                                    lam_max=1000.0),
        geodesic.integrate_null((8.0, 1.9, 2.0), (-1.0, 0.1, 0.1),
                                lam_max=1000.0),
        geodesic.integrate_null((8.0, 0.4, 0.0), (-1.0, -0.2, 0.05),
                                lam_max=1000.0),
    ]
    for traj in cases:
        assert traj.fate == geodesic.CAPTURED
        assert np.isclose(traj.r[-1], r_cap, rtol=1e-9)
        assert np.all(traj.r >= r_cap * (1 - 1e-12))  # never inside
        assert traj.lam[-1] < 1000.0  # stopped early, not integrated on


def test_nothing_escapes_after_capture():
    """Radial infall with large E still ends captured; the trajectory's
    radius is monotonically decreasing at the end (no bounce)."""
    traj = geodesic.integrate_timelike((20.0, 1.0, 0.5), (-0.9, 0.0, 0.0),
                                       lam_max=1000.0, max_points=3000)
    assert traj.fate == geodesic.CAPTURED
    tail = traj.r[-50:]
    assert np.all(np.diff(tail) < 0)


def test_start_inside_capture_radius_rejected():
    with pytest.raises(ValueError):
        geodesic.init_timelike((2.0001, np.pi / 2, 0.0), (0.0, 0.0, 0.1))
    with pytest.raises(ValueError):
        geodesic.init_null((1.5, np.pi / 2, 0.0), (1.0, 0.0, 0.0))


# ------------------------------------------------------------ escape event

def test_escape_event():
    """Outward null ray escapes and is flagged, stopping at r_escape."""
    traj = geodesic.integrate_null((10.0, 1.0, 0.0), (1.0, 0.05, 0.05),
                                   lam_max=1e6, r_escape=1e4)
    assert traj.fate == geodesic.ESCAPED
    assert np.isclose(traj.r[-1], 1e4, rtol=1e-9)

"""Schwarzschild metric: components, effective potentials, characteristic radii.

Geometrized units G = c = 1 with M = 1:

    event horizon              r_h    = 2M   (= 1 Schwarzschild radius)
    photon sphere              r_ph   = 3M
    ISCO (massive particles)   r_isco = 6M
    critical impact parameter  b_crit = 3*sqrt(3)*M

Line element:

    ds^2 = -f(r) dt^2 + f(r)^-1 dr^2 + r^2 dtheta^2 + r^2 sin^2(theta) dphi^2

with f(r) = 1 - 2M/r.
"""

import numpy as np

M = 1.0
R_HORIZON = 2.0 * M
R_PHOTON = 3.0 * M
R_ISCO = 6.0 * M
B_CRIT = 3.0 * np.sqrt(3.0) * M


def f(r):
    """Metric function f(r) = 1 - 2M/r."""
    return 1.0 - 2.0 * M / np.asarray(r, dtype=float)


def df_dr(r):
    """df/dr = 2M/r^2."""
    return 2.0 * M / np.asarray(r, dtype=float) ** 2


def metric_diag(r, theta):
    """Diagonal components (g_tt, g_rr, g_thth, g_phph) of the metric."""
    r = np.asarray(r, dtype=float)
    fr = f(r)
    return np.array([-fr, 1.0 / fr, r**2, (r * np.sin(theta)) ** 2])


def inverse_metric_diag(r, theta):
    """Diagonal components of the inverse metric g^{mu nu}."""
    r = np.asarray(r, dtype=float)
    fr = f(r)
    return np.array([-1.0 / fr, fr, 1.0 / r**2, 1.0 / (r * np.sin(theta)) ** 2])


def v_eff_timelike(r, L):
    """Effective potential for massive particles: (dr/dtau)^2 = E^2 - V(r).

    V(r) = (1 - 2M/r)(1 + L^2/r^2), where L is the total angular momentum
    per unit rest mass (in 3D, L^2 = p_theta^2 + p_phi^2/sin^2 theta).
    """
    r = np.asarray(r, dtype=float)
    return f(r) * (1.0 + L**2 / r**2)


def v_eff_null(r):
    """Effective potential for photons per unit L^2: (dr/dlam)^2 = E^2 - L^2 W(r).

    W(r) = (1 - 2M/r)/r^2.  Its maximum sits at the photon sphere r = 3M and
    equals 1/b_crit^2 = 1/27 (with M = 1).
    """
    r = np.asarray(r, dtype=float)
    return f(r) / r**2


def circular_orbit(r):
    """(E, L, Omega) of a timelike circular geodesic at radius r.

    E = (1 - 2M/r)/sqrt(1 - 3M/r),  L = r sqrt(M/(r - 3M)),
    Omega = dphi/dt = sqrt(M/r^3).  Requires r > 3M; stable only for r >= 6M.
    """
    r = float(r)
    if r <= 3.0 * M:
        raise ValueError(f"no circular orbit exists at r = {r} <= 3M")
    E = f(r) / np.sqrt(1.0 - 3.0 * M / r)
    L = r * np.sqrt(M / (r - 3.0 * M))
    Omega = np.sqrt(M / r**3)
    return E, L, Omega


def circular_orbit_radii(L):
    """Radii (r_unstable, r_stable) of circular orbits with total ang. mom. L.

    Roots of V'(r) = 0: r = (L^2 -+ L sqrt(L^2 - 12 M^2)) / (2M).
    Requires L >= sqrt(12) M; at equality both merge at the ISCO r = 6M.
    """
    L = float(L)
    disc = L**2 - 12.0 * M**2
    if disc < -1e-9:
        raise ValueError(f"no circular orbits for L = {L} < sqrt(12) M")
    disc = max(disc, 0.0)  # clamp float noise at the marginal case L = sqrt(12)
    root = L * np.sqrt(disc)
    return (L**2 - root) / (2.0 * M), (L**2 + root) / (2.0 * M)

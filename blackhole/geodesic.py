"""3D geodesic integration in Schwarzschild spacetime, Hamiltonian form.

State vector y = (t, r, theta, phi, p_r, p_theta).  The exactly conserved
momenta E = -p_t and L_z = p_phi enter as parameters of the ODE system, so
they cannot drift by construction.  The genuinely dynamical conserved
quantities used as accuracy diagnostics are:

  * total angular momentum  L^2 = p_theta^2 + L_z^2 / sin^2(theta)
    (the Schwarzschild equivalent of the Carter constant),
  * the full angular-momentum vector (L_x, L_y, L_z) -- its direction is
    the orbital-plane normal, conserved by spherical symmetry,
  * the Hamiltonian constraint g^{mu nu} p_mu p_nu = -mu^2
    (mu = 1 for timelike geodesics parametrized by proper time, 0 for null).

Integration uses scipy.solve_ivp (DOP853 by default) with terminal events
for horizon capture (r decreasing through 2M(1 + eps), stopping *outside*
the coordinate singularity at r = 2M) and escape (r increasing through
r_escape).
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from . import metric

CAPTURED = "captured"
ESCAPED = "escaped"
TIMED_OUT = "timed_out"

#: Fractional margin above the horizon at which integration stops.
HORIZON_EPS = 1e-4


def geodesic_rhs(lam, y, E, Lz):
    """Hamilton's equations for H = (1/2) g^{mu nu} p_mu p_nu.

    dt/dlam     = E / f
    dr/dlam     = f p_r
    dtheta/dlam = p_theta / r^2
    dphi/dlam   = L_z / (r^2 sin^2 theta)
    dp_r/dlam     = -f'/2 (E^2/f^2 + p_r^2) + p_theta^2/r^3 + L_z^2/(r^3 sin^2)
    dp_theta/dlam = L_z^2 cos(theta) / (r^2 sin^3 theta)
    """
    t, r, th, ph, pr, pth = y
    fr = 1.0 - 2.0 * metric.M / r
    fp = 2.0 * metric.M / (r * r)
    r2 = r * r
    r3 = r2 * r
    dt = E / fr
    dr = fr * pr
    dth = pth / r2
    if Lz != 0.0:
        s = np.sin(th)
        s2 = s * s
        dph = Lz / (r2 * s2)
        cent = Lz * Lz / (r3 * s2)
        dpth = Lz * Lz * np.cos(th) / (r2 * s2 * s)
    else:
        dph = 0.0
        cent = 0.0
        dpth = 0.0
    dpr = -0.5 * fp * (E * E / (fr * fr) + pr * pr) + pth * pth / r3 + cent
    return (dt, dr, dth, dph, dpr, dpth)


def _check_start_radius(r):
    r_min = metric.R_HORIZON * (1.0 + HORIZON_EPS)
    if r <= r_min:
        raise ValueError(
            f"initial radius r = {r} is inside the capture radius "
            f"{r_min}; the Schwarzschild chart used here does not cover "
            "the horizon interior")


def init_timelike(pos, v_local):
    """Initial state for a massive particle from position and local velocity.

    pos      : (r, theta, phi)
    v_local  : 3-velocity (v_rhat, v_thetahat, v_phihat) measured by a static
               observer at pos, |v| < 1.

    Returns (y0, E, Lz).  Proper time is the affine parameter (mu = 1).
    """
    r, th, ph = (float(x) for x in pos)
    _check_start_radius(r)
    v = np.asarray(v_local, dtype=float)
    v2 = float(v @ v)
    if v2 >= 1.0:
        raise ValueError(f"|v| = {np.sqrt(v2)} >= 1 (must be subluminal)")
    gamma = 1.0 / np.sqrt(1.0 - v2)
    sqf = np.sqrt(metric.f(r))
    E = gamma * sqf
    p_r = gamma * v[0] / sqf
    p_th = gamma * v[1] * r
    Lz = gamma * v[2] * r * np.sin(th)
    return np.array([0.0, r, th, ph, p_r, p_th]), float(E), float(Lz)


def init_null(pos, n_local, e_local=1.0):
    """Initial state for a photon from position and local direction.

    pos     : (r, theta, phi)
    n_local : propagation direction (n_rhat, n_thetahat, n_phihat) in the
              static observer's orthonormal frame; normalized internally.
    e_local : photon energy measured by the static observer (scales the
              affine parameter only).

    Returns (y0, E, Lz).
    """
    r, th, ph = (float(x) for x in pos)
    _check_start_radius(r)
    n = np.asarray(n_local, dtype=float)
    norm = np.linalg.norm(n)
    if norm == 0.0:
        raise ValueError("null direction must be non-zero")
    n = n / norm
    sqf = np.sqrt(metric.f(r))
    E = e_local * sqf
    p_r = e_local * n[0] / sqf
    p_th = e_local * n[1] * r
    Lz = e_local * n[2] * r * np.sin(th)
    return np.array([0.0, r, th, ph, p_r, p_th]), float(E), float(Lz)


def circular_orbit_ic(r, inclination=0.0, phi0=0.0):
    """Initial conditions for a circular orbit of radius r, tilted by
    `inclination` (radians) out of the equatorial plane.

    The particle starts at the ascending node (theta = pi/2, phi = phi0)
    with its velocity rotated out of the plane, so the resulting orbital
    plane is inclined by the requested angle.  Returns (y0, E, Lz).
    """
    E, L, _ = metric.circular_orbit(r)
    v = L * np.sqrt(metric.f(r)) / (r * E)  # local orbital speed
    v_local = (0.0, -v * np.sin(inclination), v * np.cos(inclination))
    return init_timelike((r, np.pi / 2.0, phi0), v_local)


@dataclass
class Trajectory:
    """Integrated geodesic with conserved-quantity diagnostics."""

    lam: np.ndarray
    t: np.ndarray
    r: np.ndarray
    theta: np.ndarray
    phi: np.ndarray
    p_r: np.ndarray
    p_theta: np.ndarray
    E: float
    Lz: float
    mu: float          # 1 for timelike, 0 for null
    fate: str          # CAPTURED / ESCAPED / TIMED_OUT

    def cartesian(self):
        """(x, y, z) arrays of the spatial path."""
        s = np.sin(self.theta)
        return (self.r * s * np.cos(self.phi),
                self.r * s * np.sin(self.phi),
                self.r * np.cos(self.theta))

    def L_total(self):
        """Total angular momentum sqrt(p_theta^2 + L_z^2/sin^2) along the path."""
        return np.sqrt(self.p_theta**2 + self.Lz**2 / np.sin(self.theta) ** 2)

    def angular_momentum_vector(self):
        """Cartesian components (L_x, L_y, L_z) along the path.

        All three are conserved in Schwarzschild; their direction is the
        orbital-plane normal.
        """
        cot = np.cos(self.theta) / np.sin(self.theta)
        Lx = -np.sin(self.phi) * self.p_theta - np.cos(self.phi) * cot * self.Lz
        Ly = np.cos(self.phi) * self.p_theta - np.sin(self.phi) * cot * self.Lz
        Lz = np.full_like(Lx, self.Lz)
        return Lx, Ly, Lz

    def hamiltonian_constraint(self):
        """g^{mu nu} p_mu p_nu along the path; should equal -mu^2 exactly."""
        fr = metric.f(self.r)
        return (-self.E**2 / fr + fr * self.p_r**2
                + self.p_theta**2 / self.r**2
                + self.Lz**2 / (self.r * np.sin(self.theta)) ** 2)

    def conservation_report(self):
        """Max relative drift of L_total, L_vec and the constraint violation."""
        L = self.L_total()
        scale = max(abs(L[0]), 1e-30)
        report = {
            "L_total_drift": float(np.max(np.abs(L - L[0])) / scale),
            "constraint_violation": float(
                np.max(np.abs(self.hamiltonian_constraint() + self.mu**2))
                / max(self.E**2, 1.0)),
        }
        Lvec = np.array(self.angular_momentum_vector())
        drift = np.max(np.linalg.norm(Lvec - Lvec[:, :1], axis=0))
        report["L_vector_drift"] = float(drift / scale)
        return report


def integrate(y0, E, Lz, mu, lam_max, method="DOP853", rtol=1e-10, atol=1e-12,
              r_escape=1e4, dense_output=False, max_points=None):
    """Integrate a geodesic until capture, escape, or lam_max.

    y0       : initial state (t, r, theta, phi, p_r, p_theta)
    E, Lz    : conserved energy and azimuthal angular momentum
    mu       : 1.0 for timelike (lambda = proper time), 0.0 for null
    lam_max  : affine-parameter horizon for the integration

    Returns a Trajectory.
    """
    r_capture = metric.R_HORIZON * (1.0 + HORIZON_EPS)

    def hit_horizon(lam, y, *args):
        return y[1] - r_capture
    hit_horizon.terminal = True
    hit_horizon.direction = -1  # only when moving inward

    def escaped(lam, y, *args):
        return y[1] - r_escape
    escaped.terminal = True
    escaped.direction = 1

    t_eval = np.linspace(0.0, lam_max, max_points) if max_points else None
    sol = solve_ivp(geodesic_rhs, (0.0, lam_max), y0, args=(E, Lz),
                    method=method, rtol=rtol, atol=atol,
                    events=(hit_horizon, escaped), t_eval=t_eval,
                    dense_output=dense_output)
    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")

    if sol.t_events[0].size > 0:
        fate = CAPTURED
    elif sol.t_events[1].size > 0:
        fate = ESCAPED
    else:
        fate = TIMED_OUT

    lam, ys = sol.t, sol.y
    # Append the exact event state if t_eval clipped it off.
    for k, f_ate in ((0, CAPTURED), (1, ESCAPED)):
        if fate == f_ate and (lam.size == 0 or sol.t_events[k][0] > lam[-1]):
            lam = np.append(lam, sol.t_events[k][0])
            ys = np.column_stack([ys, sol.y_events[k][0]])

    return Trajectory(lam=lam, t=ys[0], r=ys[1], theta=ys[2], phi=ys[3],
                      p_r=ys[4], p_theta=ys[5], E=E, Lz=Lz, mu=mu, fate=fate)


def integrate_timelike(pos, v_local, lam_max, **kw):
    """Convenience wrapper: integrate a massive particle from local ICs."""
    y0, E, Lz = init_timelike(pos, v_local)
    return integrate(y0, E, Lz, mu=1.0, lam_max=lam_max, **kw)


def integrate_null(pos, n_local, lam_max, **kw):
    """Convenience wrapper: integrate a photon from local ICs."""
    y0, E, Lz = init_null(pos, n_local)
    return integrate(y0, E, Lz, mu=0.0, lam_max=lam_max, **kw)

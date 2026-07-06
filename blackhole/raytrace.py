"""Backward ray tracing from a pinhole camera at an arbitrary 3D position.

The camera is a static observer at (r, theta, phi).  Each pixel maps to a
propagation direction in the observer's orthonormal tetrad

    e_that = f^-1/2 d_t,  e_rhat = f^1/2 d_r,
    e_thetahat = r^-1 d_theta,  e_phihat = (r sin theta)^-1 d_phi,

and a null geodesic is integrated *forward* from the camera (the spacetime
is static, so the path of the photon that arrives from that direction is
the same curve traversed backward).  Each ray is classified as:

    SHADOW     -- crossed the capture radius: the pixel sees the horizon;
    DISK       -- crossed the equatorial plane inside [r_in, r_out] of an
                  optically thick thin disk (first crossing wins; crossings
                  outside the disk annulus are stepped over, which is what
                  produces the secondary image of the far side);
    BACKGROUND -- escaped; the asymptotic direction indexes a celestial
                  sphere;
    DARK       -- affine-parameter budget exhausted (near-critical rays).

For DISK pixels the traced photon's conserved (E, L_z) and the hit radius
are recorded so the disk model can compute the combined gravitational +
Doppler shift.  Time reversal maps the traced photon's momentum q to the
physical photon's momentum p via p_t = q_t, p_i = -q_i, hence
E_phys = E_traced but L_z,phys = -L_z,traced; the redshift formula in
disk.py accounts for this.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from . import geodesic, metric

SHADOW, DISK, BACKGROUND, DARK = 0, 1, 2, 3


@dataclass
class Camera:
    """Static pinhole camera looking at the black hole.

    r, theta, phi : position in Schwarzschild coordinates
    fov           : full horizontal field of view, radians
    width, height : image resolution in pixels
    """

    r: float
    theta: float
    phi: float
    fov: float = np.deg2rad(16.0)
    width: int = 300
    height: int = 200

    def __post_init__(self):
        # Nudge off the polar axis so the tetrad basis below is defined.
        eps = 1e-6
        if self.theta < eps:
            self.theta = eps
        elif self.theta > np.pi - eps:
            self.theta = np.pi - eps

    def pixel_directions(self):
        """(height, width, 3) local propagation directions (rhat, thhat, phhat).

        The camera looks at the hole: forward = -e_rhat; image "up" points
        toward the north pole (-e_thetahat), image "right" along +e_phihat.
        """
        tan_half = np.tan(self.fov / 2.0)
        aspect = self.height / self.width
        xs = np.linspace(-tan_half, tan_half, self.width)
        ys = np.linspace(-tan_half * aspect, tan_half * aspect, self.height)
        X, Y = np.meshgrid(xs, ys)
        d = np.empty((self.height, self.width, 3))
        d[..., 0] = -1.0        # -rhat (toward the hole)
        d[..., 1] = -Y          # -thetahat (up in the image = toward N pole)
        d[..., 2] = X           # +phihat (right in the image)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def direction_at_angle(self, alpha, orientation=0.0):
        """Local direction at angle alpha from the optical axis.

        orientation = 0 tilts toward +phihat; pi/2 toward the north pole.
        """
        return (-np.cos(alpha),
                -np.sin(alpha) * np.sin(orientation),
                np.sin(alpha) * np.cos(orientation))


def shadow_angular_radius(r_obs):
    """Exact angular radius of the shadow seen by a static observer:
    sin(alpha) = b_crit * sqrt(f(r)) / r   (for r >= 3M)."""
    return np.arcsin(np.clip(metric.B_CRIT * np.sqrt(metric.f(r_obs)) / r_obs,
                             0.0, 1.0))


@dataclass
class RayResult:
    kind: int
    r_hit: float = np.nan      # disk-crossing radius (DISK only)
    E: float = np.nan          # traced photon conserved energy
    Lz: float = np.nan         # traced photon conserved azimuthal ang. mom.
    n_crossings: int = 0       # equatorial crossings before termination
    direction: tuple = field(default=None)  # asymptotic (theta*, phi*) (BACKGROUND)


def _asymptotic_direction(y, E, Lz):
    """Celestial-sphere direction (theta*, phi*) of an escaped ray from its
    final state: the propagation direction in global Cartesian coordinates."""
    _, r, th, ph, pr, pth = y
    fr = metric.f(r)
    # Coordinate velocities -> local orthonormal spatial vector.
    v_r = fr * pr / np.sqrt(fr)            # sqrt(f) dr/dlam / ... = rhat comp
    v_th = (pth / r**2) * r                # r dtheta/dlam
    v_ph = (Lz / (r * np.sin(th)))         # r sin(th) dphi/dlam
    st, ct = np.sin(th), np.cos(th)
    sp, cp = np.sin(ph), np.cos(ph)
    rhat = np.array([st * cp, st * sp, ct])
    thhat = np.array([ct * cp, ct * sp, -st])
    phhat = np.array([-sp, cp, 0.0])
    v = v_r * rhat + v_th * thhat + v_ph * phhat
    v /= np.linalg.norm(v)
    theta_star = np.arccos(np.clip(v[2], -1.0, 1.0))
    phi_star = np.arctan2(v[1], v[0]) % (2.0 * np.pi)
    return theta_star, phi_star


def trace_ray(camera, n_local, disk_rin=None, disk_rout=None,
              rtol=1e-8, atol=1e-10, r_escape=None, lam_max=None,
              max_crossings=12):
    """Trace one ray from the camera; returns a RayResult.

    disk_rin/disk_rout : radial extent of an opaque equatorial thin disk,
                         or None to trace without a disk.
    """
    y, E, Lz = geodesic.init_null((camera.r, camera.theta, camera.phi), n_local)
    if r_escape is None:
        r_escape = max(1.5 * camera.r, 1e3)
    if lam_max is None:
        lam_max = 12.0 * r_escape
    r_capture = metric.R_HORIZON * (1.0 + geodesic.HORIZON_EPS)
    has_disk = disk_rin is not None

    def hit_horizon(lam, s, *a):
        return s[1] - r_capture
    hit_horizon.terminal = True
    hit_horizon.direction = -1

    def escaped(lam, s, *a):
        return s[1] - r_escape
    escaped.terminal = True
    escaped.direction = 1

    def crossed_equator(lam, s, *a):
        return np.cos(s[2])
    crossed_equator.terminal = True

    events = (hit_horizon, escaped, crossed_equator) if has_disk \
        else (hit_horizon, escaped)

    lam0 = 0.0
    n_cross = 0
    while lam0 < lam_max:
        sol = solve_ivp(geodesic.geodesic_rhs, (lam0, lam_max), y,
                        args=(E, Lz), method="DOP853", rtol=rtol, atol=atol,
                        events=events)
        if sol.t_events[0].size:
            return RayResult(SHADOW, E=E, Lz=Lz, n_crossings=n_cross)
        if sol.t_events[1].size:
            yf = sol.y_events[1][0]
            return RayResult(BACKGROUND, E=E, Lz=Lz, n_crossings=n_cross,
                             direction=_asymptotic_direction(yf, E, Lz))
        if has_disk and sol.t_events[2].size:
            lam_x = sol.t_events[2][0]
            y_x = sol.y_events[2][0]
            r_x = y_x[1]
            n_cross += 1
            if disk_rin <= r_x <= disk_rout:
                return RayResult(DISK, r_hit=float(r_x), E=E, Lz=Lz,
                                 n_crossings=n_cross)
            if n_cross >= max_crossings:
                return RayResult(DARK, E=E, Lz=Lz, n_crossings=n_cross)
            # Step past the crossing with one small RK4 step, then resume.
            h = 1e-6 * max(r_x, 1.0)
            y = _rk4_step(y_x, lam_x, h, E, Lz)
            lam0 = lam_x + h
            continue
        # No event: lam_max exhausted (near-critical orbiting ray).
        return RayResult(DARK, E=E, Lz=Lz, n_crossings=n_cross)
    return RayResult(DARK, E=E, Lz=Lz, n_crossings=n_cross)


def _rk4_step(y, lam, h, E, Lz):
    y = np.asarray(y, dtype=float)
    k1 = np.array(geodesic.geodesic_rhs(lam, y, E, Lz))
    k2 = np.array(geodesic.geodesic_rhs(lam + h / 2, y + h / 2 * k1, E, Lz))
    k3 = np.array(geodesic.geodesic_rhs(lam + h / 2, y + h / 2 * k2, E, Lz))
    k4 = np.array(geodesic.geodesic_rhs(lam + h, y + h * k3, E, Lz))
    return y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


@dataclass
class ImageResult:
    """Per-pixel ray-tracing output for a camera."""

    kind: np.ndarray        # (H, W) int, SHADOW/DISK/BACKGROUND/DARK
    r_hit: np.ndarray       # (H, W) disk-crossing radius or nan
    E: np.ndarray           # (H, W) traced photon energy
    Lz: np.ndarray          # (H, W) traced photon azimuthal ang. momentum
    n_crossings: np.ndarray  # (H, W) equatorial crossings
    bg_theta: np.ndarray    # (H, W) background celestial theta* or nan
    bg_phi: np.ndarray      # (H, W) background celestial phi* or nan
    camera: Camera = None


def render_rays(camera, disk_rin=None, disk_rout=None, rtol=1e-8, atol=1e-10,
                r_escape=None, lam_max=None, progress=False):
    """Trace every pixel of the camera; returns an ImageResult."""
    dirs = camera.pixel_directions()
    H, W = camera.height, camera.width
    out = ImageResult(kind=np.full((H, W), DARK, dtype=np.int8),
                      r_hit=np.full((H, W), np.nan),
                      E=np.full((H, W), np.nan),
                      Lz=np.full((H, W), np.nan),
                      n_crossings=np.zeros((H, W), dtype=np.int16),
                      bg_theta=np.full((H, W), np.nan),
                      bg_phi=np.full((H, W), np.nan),
                      camera=camera)
    for i in range(H):
        for j in range(W):
            res = trace_ray(camera, dirs[i, j], disk_rin=disk_rin,
                            disk_rout=disk_rout, rtol=rtol, atol=atol,
                            r_escape=r_escape, lam_max=lam_max)
            out.kind[i, j] = res.kind
            out.r_hit[i, j] = res.r_hit
            out.E[i, j] = res.E
            out.Lz[i, j] = res.Lz
            out.n_crossings[i, j] = res.n_crossings
            if res.kind == BACKGROUND:
                out.bg_theta[i, j], out.bg_phi[i, j] = res.direction
        if progress and (i % 10 == 0 or i == H - 1):
            print(f"  row {i + 1}/{H}", flush=True)
    return out


def critical_impact_parameter(r_launch=100.0, iterations=60):
    """Numerically bisect the photon capture boundary in impact parameter.

    Photons are launched inward from r_launch in the equatorial plane with
    exact impact parameter b = L/E; converges to b_crit = 3 sqrt(3) M.
    """
    def captured(b):
        sqf = np.sqrt(metric.f(r_launch))
        n_ph = b * sqf / r_launch          # gives L/E = b exactly
        n_r = -np.sqrt(1.0 - n_ph**2)
        traj = geodesic.integrate_null(
            (r_launch, np.pi / 2, 0.0), (n_r, 0.0, n_ph),
            lam_max=1e4, r_escape=2.0 * r_launch, rtol=1e-11, atol=1e-13)
        return traj.fate == geodesic.CAPTURED

    lo, hi = 4.0, 6.0
    assert captured(lo) and not captured(hi)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if captured(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def deflection_angle(b, r_start=1e6, rtol=1e-11, atol=1e-13):
    """Total bending angle of a photon with impact parameter b >> b_crit.

    Launched from r_start with exact b; the finite start/end radii are
    corrected with the flat-space asymptote angle arcsin(b/r), so the
    result converges to the true infinity-to-infinity deflection.
    Weak field: delta ~ 4M/b + 15 pi M^2 / (4 b^2) + ...
    """
    sqf = np.sqrt(metric.f(r_start))
    n_ph = b * sqf / r_start
    n_r = -np.sqrt(1.0 - n_ph**2)
    traj = geodesic.integrate_null((r_start, np.pi / 2, 0.0), (n_r, 0.0, n_ph),
                                   lam_max=20.0 * r_start, r_escape=r_start,
                                   rtol=rtol, atol=atol)
    if traj.fate != geodesic.ESCAPED:
        raise ValueError(f"photon with b = {b} did not escape ({traj.fate})")
    dphi = traj.phi[-1] - traj.phi[0]
    return (abs(dphi) + np.arcsin(b / r_start)
            + np.arcsin(b / traj.r[-1]) - np.pi)

"""Thin accretion disk: Novikov-Thorne temperature and relativistic shifts.

The disk is geometrically thin, optically thick, and lies in the equatorial
plane between r_in (default the ISCO, 6M) and r_out.  Matter moves on
prograde circular geodesics with angular velocity Omega = sqrt(M/r^3) and

    u^t = 1 / sqrt(1 - 3M/r),    u^phi = Omega u^t.

Temperature profile (Novikov-Thorne / Shakura-Sunyaev with the zero-torque
inner boundary), in arbitrary units set by t_star:

    T(r) = t_star * [ (r_in/r)^3 (1 - sqrt(r_in/r)) ]^(1/4)

which peaks at r = (49/36) r_in and vanishes at r_in.

Redshift of a disk element seen by a *static* observer at r_cam, for a ray
traced backward from the camera with conserved (E, L_z):

    g = nu_obs / nu_em = (E / sqrt(f(r_cam))) / (u^t (E + Omega L_z))

The +Omega L_z sign is not a typo: time reversal maps the traced photon's
momentum q to the physical photon's p via p_t = q_t, p_i = -q_i, so the
physical L_z is -L_z(traced).  g combines gravitational redshift and
special-relativistic Doppler in one covariant expression; face-on it
reduces to sqrt(1 - 3M/r) for a camera at infinity.

Observed bolometric intensity scales as g^4 (I_nu/nu^3 invariance) and the
observed color temperature is T_obs = g T_em.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metric


@dataclass
class Disk:
    r_in: float = metric.R_ISCO
    r_out: float = 20.0
    t_star: float = 1.0  # temperature normalization (arbitrary units)

    def __post_init__(self):
        if self.r_in < metric.R_ISCO:
            raise ValueError(
                f"r_in = {self.r_in} < ISCO (6M): no stable circular orbits")
        if self.r_out <= self.r_in:
            raise ValueError("r_out must exceed r_in")

    def temperature(self, r):
        """Novikov-Thorne T(r); zero outside [r_in, r_out]."""
        r = np.asarray(r, dtype=float)
        x = self.r_in / r
        T = self.t_star * np.where(
            (r >= self.r_in) & (r <= self.r_out),
            (x**3 * np.clip(1.0 - np.sqrt(x), 0.0, None)) ** 0.25, 0.0)
        return T

    @staticmethod
    def omega(r):
        """Angular velocity dphi/dt of prograde circular orbits."""
        return np.sqrt(metric.M / np.asarray(r, dtype=float) ** 3)

    @staticmethod
    def u_t(r):
        """Time component of the circular-orbit 4-velocity."""
        return 1.0 / np.sqrt(1.0 - 3.0 * metric.M / np.asarray(r, dtype=float))

    def redshift(self, r_hit, E, Lz, r_cam):
        """g = nu_obs/nu_em for a backward-traced photon with conserved
        (E, L_z) hitting the disk at r_hit, seen by a static camera at r_cam.
        """
        return ((E / np.sqrt(metric.f(r_cam)))
                / (self.u_t(r_hit) * (E + self.omega(r_hit) * Lz)))

    def redshift_faceon(self, r, r_cam=np.inf):
        """Analytic g for a face-on view (traced L_z = 0): combined
        gravitational + transverse-Doppler shift sqrt(1 - 3M/r) referenced
        to the camera's own gravitational potential."""
        r = np.asarray(r, dtype=float)
        f_cam = 1.0 if np.isinf(r_cam) else metric.f(r_cam)
        return np.sqrt(1.0 - 3.0 * metric.M / r) / np.sqrt(f_cam)

    def peak_temperature_radius(self):
        """T(r) is maximal at (49/36) r_in."""
        return 49.0 / 36.0 * self.r_in


def disk_dataframe(disk=None, n=200, r_cam=np.inf):
    """Radial sweep of the disk as a pandas DataFrame.

    Columns: r, T_emit, Omega, u_t, v_local (orbital speed measured by a
    local static observer), g_faceon, T_obs_faceon, flux_faceon (~ g^4 T^4).
    """
    if disk is None:
        disk = Disk()
    r = np.linspace(disk.r_in, disk.r_out, n)
    T = disk.temperature(r)
    g = disk.redshift_faceon(r, r_cam)
    E_c, L_c, _ = np.vectorize(metric.circular_orbit)(r)
    v_local = L_c * np.sqrt(metric.f(r)) / (r * E_c)
    df = pd.DataFrame({
        "r": r,
        "T_emit": T,
        "Omega": disk.omega(r),
        "u_t": disk.u_t(r),
        "v_local": v_local,
        "g_faceon": g,
        "T_obs_faceon": g * T,
        "flux_faceon": (g * T) ** 4,
    })
    return df


def blackbody_rgb(T_kelvin):
    """Approximate sRGB (0..1) of a blackbody at T_kelvin (vectorized).

    Piecewise fit in the style of Tanner Helland's published approximation,
    valid ~1000K..40000K; used only for display color, not photometry.
    """
    T = np.clip(np.asarray(T_kelvin, dtype=float), 1000.0, 40000.0) / 100.0

    r = np.where(T <= 66.0, 255.0,
                 329.698727446 * np.clip(T - 60.0, 1e-6, None) ** -0.1332047592)
    g = np.where(T <= 66.0,
                 99.4708025861 * np.log(T) - 161.1195681661,
                 288.1221695283 * np.clip(T - 60.0, 1e-6, None) ** -0.0755148492)
    b = np.where(T >= 66.0, 255.0,
                 np.where(T <= 19.0, 0.0,
                          138.5177312231 * np.log(np.clip(T - 10.0, 1e-6, None))
                          - 305.0447927307))
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0.0, 255.0) / 255.0

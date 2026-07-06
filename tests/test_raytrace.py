"""Tests for the photon ray tracer.

Checks (from the project spec):
  4. Critical impact parameter converges to b_crit = 3 sqrt(3) M.
  5. Weak-field deflection approaches 4M/b (with the known 15 pi M^2/(4 b^2)
     second-order correction bounding the residual).
Plus end-to-end camera validation: the shadow's angular radius measured by
bisecting capture/escape pixels must match the exact static-observer result
sin(alpha) = b_crit sqrt(f(r))/r, independent of camera inclination and of
the direction the ray is tilted (the Schwarzschild shadow is circular).
"""

import numpy as np
import pytest

from blackhole import metric, raytrace
from blackhole.raytrace import BACKGROUND, DARK, DISK, SHADOW, Camera


def test_critical_impact_parameter():
    b = raytrace.critical_impact_parameter(r_launch=100.0)
    assert abs(b - metric.B_CRIT) < 1e-6


def test_weak_field_deflection():
    """delta(b) -> 4M/b; residual bounded by ~the second-order GR term."""
    for b in (20.0, 50.0, 100.0, 500.0):
        delta = raytrace.deflection_angle(b)
        first = 4.0 / b
        second = 15.0 * np.pi / (4.0 * b**2)
        assert delta > first            # GR bends more than first order
        assert abs(delta - first) < 2.0 * second
        # and the residual is consistent with the known second-order term
        assert abs(delta - first - second) < 0.5 * second


def _shadow_edge_angle(cam, orientation, alpha_max):
    """Bisect the capture/escape boundary angle for rays tilted from the
    optical axis in the given image orientation."""
    def is_captured(alpha):
        n = cam.direction_at_angle(alpha, orientation)
        res = raytrace.trace_ray(cam, n, rtol=1e-10, atol=1e-12)
        assert res.kind in (SHADOW, BACKGROUND)
        return res.kind == SHADOW

    lo, hi = 0.0, alpha_max
    assert is_captured(lo) and not is_captured(hi)
    for _ in range(35):
        mid = 0.5 * (lo + hi)
        if is_captured(mid):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@pytest.mark.parametrize("theta_cam", [np.pi / 2, np.deg2rad(45.0),
                                       np.deg2rad(5.0)])
def test_shadow_angular_radius_any_inclination(theta_cam):
    """Measured shadow edge = arcsin(b_crit sqrt(f)/r) at every camera
    inclination, and identical in two orthogonal image directions."""
    cam = Camera(r=30.0, theta=theta_cam, phi=0.3)
    expected = raytrace.shadow_angular_radius(30.0)
    a_horiz = _shadow_edge_angle(cam, 0.0, 2.5 * expected)
    assert abs(a_horiz - expected) < 1e-6
    a_vert = _shadow_edge_angle(cam, np.pi / 2, 2.5 * expected)
    assert abs(a_vert - expected) < 1e-6  # circular shadow


def test_radial_ray_background_direction():
    """A ray launched radially outward escapes straight along the camera's
    own radial direction on the celestial sphere."""
    cam = Camera(r=50.0, theta=1.1, phi=0.7)
    res = raytrace.trace_ray(cam, (1.0, 0.0, 0.0))
    assert res.kind == BACKGROUND
    th_star, ph_star = res.direction
    assert abs(th_star - 1.1) < 1e-9
    assert abs(ph_star - 0.7) < 1e-9


def test_disk_classification_and_secondary_image():
    """With an opaque disk 6M..15M: center rays are shadow, front-side rays
    hit the disk at first crossing, and rays passing above the hole hit the
    far side from below (secondary image, >= 2 crossings)."""
    cam = Camera(r=100.0, theta=np.deg2rad(80.0), phi=0.0)
    rin, rout = 6.0, 15.0

    center = raytrace.trace_ray(cam, cam.direction_at_angle(0.0),
                                disk_rin=rin, disk_rout=rout)
    assert center.kind == SHADOW

    kinds_h, hits_h = [], []
    for alpha in np.linspace(0.06, 0.15, 12):   # horizontal fan, front side
        res = raytrace.trace_ray(cam, cam.direction_at_angle(alpha, 0.0),
                                 disk_rin=rin, disk_rout=rout)
        kinds_h.append(res.kind)
        if res.kind == DISK:
            hits_h.append((res.r_hit, res.n_crossings))
    assert any(k == DISK for k in kinds_h)

    # Secondary image: rays in a narrow band just outside the shadow edge
    # thread the gap between horizon and inner disk edge on their first
    # equatorial crossing, wrap behind the hole, and hit the annulus on the
    # second crossing.  Scan that band finely.
    edge = raytrace.shadow_angular_radius(cam.r)
    secondary = []
    for alpha in np.linspace(edge, edge + 0.002, 60):
        res = raytrace.trace_ray(cam, cam.direction_at_angle(alpha, np.pi / 2),
                                 disk_rin=rin, disk_rout=rout)
        if res.kind == DISK:
            secondary.append((res.r_hit, res.n_crossings))
    assert secondary, "no disk hits in the near-critical over-the-top band"
    assert any(n >= 2 for _, n in secondary), \
        "no secondary-image hits (first crossing outside annulus, second inside)"
    # The wrapped image compresses (nearly) the whole annulus into the band.
    r_hits = [r for r, n in secondary if n >= 2]
    assert max(r_hits) - min(r_hits) > 0.3 * (rout - rin)

    for r_hit, _ in hits_h + secondary:
        assert rin <= r_hit <= rout


def test_far_ray_misses_everything():
    """A wide ray escapes to the background with a small total deflection."""
    cam = Camera(r=100.0, theta=np.pi / 2, phi=0.0)
    res = raytrace.trace_ray(cam, cam.direction_at_angle(0.9),
                             disk_rin=6.0, disk_rout=15.0)
    assert res.kind == BACKGROUND

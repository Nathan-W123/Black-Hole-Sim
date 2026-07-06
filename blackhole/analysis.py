"""pandas-based parameter sweeps.

  * impact parameter vs. deflection angle (weak-field 4M/b comparison)
  * disk radius vs. temperature/redshift (see disk.disk_dataframe)
  * camera inclination vs. shadow size/shape and disk appearance
"""

import numpy as np
import pandas as pd

from . import disk as disk_mod
from . import raytrace
from .raytrace import Camera


def deflection_sweep(b_values=(10, 15, 20, 30, 50, 75, 100, 200, 500, 1000)):
    """Deflection angle vs. impact parameter, with weak-field references.

    Columns: b, deflection, weak_field (4M/b), second_order
    (4M/b + 15 pi M^2/4b^2), ratio_first (deflection/(4M/b)).
    """
    rows = []
    for b in b_values:
        delta = raytrace.deflection_angle(float(b))
        first = 4.0 / b
        rows.append({
            "b": float(b),
            "deflection": delta,
            "weak_field": first,
            "second_order": first + 15.0 * np.pi / (4.0 * b**2),
            "ratio_first": delta / first,
        })
    return pd.DataFrame(rows)


def shadow_metrics(image):
    """Size/shape of the shadow in an ImageResult.

    Returns dict with the equivalent angular radius (from the captured
    solid angle), the x/y axis ratio, and the analytic prediction.
    """
    cam = image.camera
    H, W = image.kind.shape
    tan_half = np.tan(cam.fov / 2.0)
    dx = 2.0 * tan_half / (W - 1)
    dy = 2.0 * tan_half * (H / W) / (H - 1)
    mask = image.kind == raytrace.SHADOW
    area = mask.sum() * dx * dy
    alpha_eq = np.arctan(np.sqrt(area / np.pi))
    cols = np.any(mask, axis=0)
    rows = np.any(mask, axis=1)
    width = cols.sum() * dx
    height = rows.sum() * dy
    return {
        "shadow_radius": alpha_eq,
        "axis_ratio": height / width if width > 0 else np.nan,
        "analytic_radius": raytrace.shadow_angular_radius(cam.r),
        "shadow_fraction": float(mask.mean()),
    }


def inclination_sweep(inclinations_deg=(0, 30, 60, 80, 89),
                      r_cam=60.0, fov_deg=45.0, res=101,
                      disk=None, rtol=1e-7, atol=1e-9, progress=False,
                      keep_images=False):
    """Shadow and disk appearance vs. camera inclination.

    Renders two small frames per inclination: one *without* the disk to
    measure the bare shadow (whose size and circularity are
    inclination-independent for Schwarzschild), and one *with* the opaque
    disk for appearance statistics -- fraction of disk pixels, fraction of
    the bare shadow occluded by the foreground disk, min/max redshift g
    over the visible disk, and the fraction of blueshifted (g > 1) pixels.

    Returns (DataFrame, images) where images is a list of the disk-frame
    ImageResults (empty unless keep_images).
    """
    if disk is None:
        disk = disk_mod.Disk(r_in=6.0, r_out=18.0)
    rows, images = [], []
    for inc in inclinations_deg:
        cam = Camera(r=r_cam, theta=np.deg2rad(inc), phi=0.0,
                     fov=np.deg2rad(fov_deg), width=res, height=res)
        bare = raytrace.render_rays(cam, rtol=rtol, atol=atol)
        img = raytrace.render_rays(cam, disk_rin=disk.r_in,
                                   disk_rout=disk.r_out, rtol=rtol,
                                   atol=atol, progress=False)
        m = shadow_metrics(bare)
        occluded = (bare.kind == raytrace.SHADOW) & (img.kind == raytrace.DISK)
        m["shadow_occluded_fraction"] = (
            float(occluded.sum() / max((bare.kind == raytrace.SHADOW).sum(), 1)))
        hit = img.kind == raytrace.DISK
        row = {"inclination_deg": float(inc), **m,
               "disk_fraction": float(hit.mean())}
        if np.any(hit):
            g = disk.redshift(img.r_hit[hit], img.E[hit], img.Lz[hit], cam.r)
            row.update(g_min=float(g.min()), g_max=float(g.max()),
                       blueshifted_fraction=float(np.mean(g > 1.0)))
        else:
            row.update(g_min=np.nan, g_max=np.nan,
                       blueshifted_fraction=np.nan)
        rows.append(row)
        if keep_images:
            images.append(img)
        if progress:
            print(f"  inclination {inc} deg done", flush=True)
    return pd.DataFrame(rows), images

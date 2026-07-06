"""3D Schwarzschild black hole simulator.

Geometrized units G = c = 1 with black hole mass M = 1, so the
Schwarzschild radius is Rs = 2M = 2. Coordinates (t, r, theta, phi),
metric signature (-, +, +, +).
"""

from . import metric

__all__ = ["metric"]

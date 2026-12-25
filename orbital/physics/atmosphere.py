"""Atmospheric density for drag: piecewise-exponential layers.

Earth follows the tabulated exponential model in Vallado, "Fundamentals of
Astrodynamics" (CIRA-72 / US Standard 1976 mean conditions). Venus and Mars are
COARSE anchor-point fits, only good enough to say "an atmosphere is here".
Solar activity, day/night variation and the oblate surface are not modelled.
"""
import math

import numpy as np
from numba import njit

# altitude km, density kg/m^3
_EARTH = [(0, 1.225), (25, 3.899e-2), (30, 1.774e-2), (40, 3.972e-3), (50, 1.057e-3), (60, 3.206e-4),
          (70, 8.770e-5), (80, 1.905e-5), (90, 3.396e-6), (100, 5.297e-7), (110, 9.661e-8), (120, 2.438e-8),
          (130, 8.484e-9), (140, 3.845e-9), (150, 2.070e-9), (180, 5.464e-10), (200, 2.789e-10),
          (250, 7.248e-11), (300, 2.418e-11), (350, 9.518e-12), (400, 3.725e-12), (450, 1.585e-12),
          (500, 6.967e-13), (600, 1.454e-13), (700, 3.614e-14), (800, 1.170e-14), (900, 5.245e-15),
          (1000, 3.019e-15)]
_VENUS = [(0, 64.8), (50, 1.6), (70, 8.4e-2), (100, 7.9e-5), (150, 2e-9), (250, 1e-13)]
_MARS = [(0, 1.6e-2), (50, 1e-4), (100, 5e-8), (150, 1e-10), (250, 1e-13)]
MODELS = {"Earth": _EARTH, "Venus": _VENUS, "Mars": _MARS}


def layer_table(model):
    """Rows of [base altitude m, density at base, scale height m]; density is continuous."""
    pts = MODELS[model]
    rows = [[z0 * 1e3, d0, (z1 - z0) * 1e3 / math.log(d0 / d1)] for (z0, d0), (z1, d1) in zip(pts, pts[1:])]
    return np.array(rows), pts[-1][0] * 1e3


@njit(cache=True, nogil=True)
def density(env, body, altitude):
    if altitude >= env.atm_top[body]:
        return 0.0
    lo, hi = env.atm_range[body, 0], env.atm_range[body, 1]
    k = lo
    while k + 1 < hi and altitude >= env.atm_layers[k + 1, 0]:
        k += 1
    base, rho, H = env.atm_layers[k, 0], env.atm_layers[k, 1], env.atm_layers[k, 2]
    return rho * math.exp(-(max(altitude, 0.0) - base) / H)

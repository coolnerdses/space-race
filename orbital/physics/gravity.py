"""Newtonian point-mass gravity plus the J2 oblateness term.

    a = -GM r/r^3 - (GM k / r^5) [ (1 - 5 z^2/r^2) r + 2 z p ],   k = 3/2 J2 R^2

with p the unit pole of the oblate body and z = r.p. See docs/PHYSICS.md.
"""
import math

from numba import njit


@njit(cache=True, nogil=True)
def add_gravity(dx, dy, dz, gm, k, px, py, pz):
    """Acceleration at offset (dx,dy,dz) from a body."""
    r2 = dx * dx + dy * dy + dz * dz
    f = -gm / (r2 * math.sqrt(r2))
    if k == 0.0:
        return f * dx, f * dy, f * dz
    z = dx * px + dy * py + dz * pz
    q = k / r2
    c = 1.0 + q * (1.0 - 5.0 * z * z / r2)
    s = 2.0 * q * z
    return f * (c * dx + s * px), f * (c * dy + s * py), f * (c * dz + s * pz)


@njit(cache=True, nogil=True)
def add_j2_only(dx, dy, dz, gm, k, px, py, pz):
    """The oblateness part of `add_gravity` on its own."""
    r2 = dx * dx + dy * dy + dz * dz
    z = dx * px + dy * py + dz * pz
    f = -gm * k / (r2 * r2 * math.sqrt(r2))
    c, s = 1.0 - 5.0 * z * z / r2, 2.0 * z
    return f * (c * dx + s * px), f * (c * dy + s * py), f * (c * dz + s * pz)


@njit(cache=True, nogil=True)
def nbody_accel(pos, gm, j2k, pole, acc):
    """Mutual acceleration of all bodies. Every force has an equal, opposite reaction."""
    n = pos.shape[0]
    acc[:, :] = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy, dz = pos[j, 0] - pos[i, 0], pos[j, 1] - pos[i, 1], pos[j, 2] - pos[i, 2]
            # Point-mass and i's oblateness acting on j ...
            x, y, z = add_gravity(dx, dy, dz, 1.0, j2k[i], pole[i, 0], pole[i, 1], pole[i, 2])
            if j2k[j] != 0.0:  # ... plus j's oblateness (force is symmetric in the masses)
                u, v, w = add_j2_only(dx, dy, dz, 1.0, j2k[j], pole[j, 0], pole[j, 1], pole[j, 2])
                x, y, z = x + u, y + v, z + w
            acc[j, 0] += gm[i] * x
            acc[j, 1] += gm[i] * y
            acc[j, 2] += gm[i] * z
            acc[i, 0] -= gm[j] * x
            acc[i, 1] -= gm[j] * y
            acc[i, 2] -= gm[j] * z


@njit(cache=True, nogil=True)
def potential_energy(pos, gm, j2k, pole):
    """Total potential energy multiplied by G."""
    n, u = pos.shape[0], 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d = pos[j] - pos[i]
            r2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2
            si = (d[0] * pole[i, 0] + d[1] * pole[i, 1] + d[2] * pole[i, 2]) ** 2 / r2
            sj = (d[0] * pole[j, 0] + d[1] * pole[j, 1] + d[2] * pole[j, 2]) ** 2 / r2
            corr = 1.0 - (j2k[i] * (3 * si - 1) + j2k[j] * (3 * sj - 1)) / (3 * r2)
            u -= gm[i] * gm[j] / math.sqrt(r2) * corr
    return u

"""How much of the Sun a point can see: umbra, penumbra and annular eclipses by any body."""
import math

from numba import njit

from .ephemeris import body_position


@njit(cache=True, nogil=True)
def sunlight(env, ref, t, r):
    """Visible fraction of the star's disc (0 to 1) at `r`, metres from body `ref`.

    Bodies are airless spheres and the star is a uniform disc; the angular discs are treated as flat.
    Only the reference body, its parent, its moons and its sister moons are considered: anything
    else is millions of km away and at most a faint speck on the Sun.
    """
    cx, cy, cz = body_position(env.eph, ref, t)
    cx, cy, cz = cx + r[0], cy + r[1], cz + r[2]
    sx, sy, sz = body_position(env.eph, 0, t)
    sx, sy, sz = sx - cx, sy - cy, sz - cz
    ds = math.sqrt(sx * sx + sy * sy + sz * sz)
    if ds <= env.radius[0]:
        return 1.0
    sx, sy, sz = sx / ds, sy / ds, sz / ds
    a_s, light = math.asin(env.radius[0] / ds), 1.0
    up = env.parent[ref]
    for j in range(1, env.gm.shape[0]):
        if not (j == ref or j == up or env.parent[j] == ref or (up > 0 and env.parent[j] == up)):
            continue
        x, y, z = body_position(env.eph, j, t)
        x, y, z = x - cx, y - cy, z - cz
        along = x * sx + y * sy + z * sz
        d = math.sqrt(x * x + y * y + z * z)
        if along <= 0.0 or d >= ds:
            continue
        a = math.asin(min(1.0, env.radius[j] / d))
        ux, uy, uz = y * sz - z * sy, z * sx - x * sz, x * sy - y * sx
        sep = math.atan2(math.sqrt(ux * ux + uy * uy + uz * uz), along)
        if sep >= a + a_s:
            continue
        if sep <= a - a_s:
            return 0.0
        if sep <= a_s - a:
            hidden = (a / a_s) ** 2
        else:  # overlap of two circles
            p = min(1.0, max(-1.0, (sep * sep + a_s * a_s - a * a) / (2 * sep * a_s)))
            q = min(1.0, max(-1.0, (sep * sep + a * a - a_s * a_s) / (2 * sep * a)))
            k = max(0.0, (a_s + a - sep) * (sep + a_s - a) * (sep - a_s + a) * (sep + a_s + a))
            hidden = (a_s * a_s * math.acos(p) + a * a * math.acos(q) - 0.5 * math.sqrt(k)) / (math.pi * a_s * a_s)
        light = min(light, max(0.0, 1.0 - hidden))
    return light

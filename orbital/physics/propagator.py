"""Spacecraft translation: adaptive 8th-order integration in the full gravity field.

State is held relative to the locally dominant body, which keeps full double
precision near a planet even 30 AU from the barycentre:

    r'' = g(ship) - g(reference body) + (thrust + drag) / m

Every body always contributes. Changing the reference body only re-centres the
coordinates.

Determinism: a Trajectory follows its own natural step sequence. `state_at(t)`
takes a separate partial step from the last committed state and never feeds
back, so the path does not depend on how often, or how fast, time is advanced.
"""
import math
from typing import NamedTuple

import numpy as np
from numba import njit

from . import dop853
from .atmosphere import density, layer_table
from .ephemeris import EphemerisView, body_position, body_velocity
from .gravity import add_gravity, add_j2_only

A, B, C_, E3, E5, STAGES = dop853.A, dop853.B, dop853.C, dop853.E3, dop853.E5, dop853.STAGES

REL_TOL = 1e-13       # local error per step, relative to distance / speed
ABS_TOL_R = 1e-6      # m
ABS_TOL_V = 1e-9      # m/s
MAX_STEP = 5 * 86400.0
APPROACH = 0.3        # a step may cover at most this fraction of (distance / speed) to any body

# Layout of the flat trajectory record `S`
T0, Y0, REF, H, T1, Y1, HNEXT, IMPACT, SIZE = 0, 1, 8, 9, 10, 11, 18, 19, 20


class Env(NamedTuple):
    eph: EphemerisView
    gm: np.ndarray
    j2k: np.ndarray
    pole: np.ndarray
    spin: np.ndarray
    radius: np.ndarray
    parent: np.ndarray
    soi: np.ndarray
    atm_top: np.ndarray
    atm_range: np.ndarray
    atm_layers: np.ndarray


class Control(NamedTuple):
    """Non-gravitational inputs, constant over a trajectory segment.

    `frame` < 0: the force is fixed in inertial space. Otherwise it is fixed in the
    [prograde, normal, radial-out] axes of the orbit around that body, so it turns with the orbit.
    """
    fx: float
    fy: float
    fz: float
    mdot: float
    cd_area: float
    frame: int = -1


class State(NamedTuple):
    ref: int            # index of the reference body
    r: np.ndarray       # m, relative to it
    v: np.ndarray
    mass: float


@njit(cache=True, nogil=True)
def orbital_to_inertial(x, y, z, u, v, w, p, n, o):
    """Turn [prograde, normal, radial-out] components into inertial ones, for a relative state."""
    s = 1.0 / max(math.sqrt(u * u + v * v + w * w), 1e-12)
    px, py, pz = u * s, v * s, w * s
    nx, ny, nz = y * w - z * v, z * u - x * w, x * v - y * u
    s = 1.0 / max(math.sqrt(nx * nx + ny * ny + nz * nz), 1e-12)
    nx, ny, nz = nx * s, ny * s, nz * s
    ox, oy, oz = py * nz - pz * ny, pz * nx - px * nz, px * ny - py * nx
    return p * px + n * nx + o * ox, p * py + n * ny + o * oy, p * pz + n * nz + o * oz


@njit(cache=True, nogil=True)
def _deriv(env, ctl, ref, t, y, dy):
    n = env.gm.shape[0]
    rx, ry, rz = y[0], y[1], y[2]
    ax, ay, az = add_gravity(rx, ry, rz, env.gm[ref], env.j2k[ref], env.pole[ref, 0], env.pole[ref, 1], env.pole[ref, 2])
    cx, cy, cz = body_position(env.eph, ref, t)
    kr = env.j2k[ref]
    for j in range(n):
        if j == ref:
            continue
        bx, by, bz = body_position(env.eph, j, t)
        bx, by, bz = bx - cx, by - cy, bz - cz
        gm, k = env.gm[j], env.j2k[j]
        px, py, pz = env.pole[j, 0], env.pole[j, 1], env.pole[j, 2]
        u, v, w = add_gravity(rx - bx, ry - by, rz - bz, gm, k, px, py, pz)
        a, b, c = add_gravity(-bx, -by, -bz, gm, k, px, py, pz)
        ax += u - a
        ay += v - b
        az += w - c
        if kr != 0.0:  # reaction of the reference body's own oblateness
            u, v, w = add_j2_only(bx, by, bz, gm, kr, env.pole[ref, 0], env.pole[ref, 1], env.pole[ref, 2])
            ax += u
            ay += v
            az += w
    m = y[6]
    fx, fy, fz = ctl.fx, ctl.fy, ctl.fz
    if ctl.frame >= 0:
        fx, fy, fz = orbital_to_inertial(*_relative(env, ref, ctl.frame, t, y), fx, fy, fz)
    ax += fx / m
    ay += fy / m
    az += fz / m
    if ctl.cd_area > 0.0 and env.atm_top[ref] > 0.0:
        alt = math.sqrt(rx * rx + ry * ry + rz * rz) - env.radius[ref]
        if alt < env.atm_top[ref]:
            w = env.spin[ref]  # the atmosphere co-rotates with the planet
            ox, oy, oz = w * env.pole[ref, 0], w * env.pole[ref, 1], w * env.pole[ref, 2]
            ux, uy, uz = y[3] - (oy * rz - oz * ry), y[4] - (oz * rx - ox * rz), y[5] - (ox * ry - oy * rx)
            q = -0.5 * density(env, ref, alt) * ctl.cd_area / m * math.sqrt(ux * ux + uy * uy + uz * uz)
            ax += q * ux
            ay += q * uy
            az += q * uz
    dy[0], dy[1], dy[2], dy[3], dy[4], dy[5], dy[6] = y[3], y[4], y[5], ax, ay, az, -ctl.mdot


@njit(cache=True, nogil=True)
def _rk_step(env, ctl, ref, t, y, h, out):
    """One DOP853 step into `out`; returns the scaled error norm (accept if < 1)."""
    K = np.empty((STAGES + 1, 7))
    tmp = np.empty(7)
    _deriv(env, ctl, ref, t, y, K[0])
    for s in range(1, STAGES):
        for c in range(7):
            acc = 0.0
            for q in range(s):
                acc += A[s, q] * K[q, c]
            tmp[c] = y[c] + h * acc
        _deriv(env, ctl, ref, t + C_[s] * h, tmp, K[s])
    for c in range(7):
        acc = 0.0
        for q in range(STAGES):
            acc += B[q] * K[q, c]
        out[c] = y[c] + h * acc
    _deriv(env, ctl, ref, t + h, out, K[STAGES])
    sr = ABS_TOL_R + REL_TOL * math.sqrt(y[0] ** 2 + y[1] ** 2 + y[2] ** 2)
    sv = ABS_TOL_V + REL_TOL * math.sqrt(y[3] ** 2 + y[4] ** 2 + y[5] ** 2)
    n5 = n3 = 0.0
    for c in range(6):
        e5 = e3 = 0.0
        for q in range(STAGES + 1):
            e5 += E5[q] * K[q, c]
            e3 += E3[q] * K[q, c]
        scale = sr if c < 3 else sv
        n5 += (e5 / scale) ** 2
        n3 += (e3 / scale) ** 2
    if n5 == 0.0 and n3 == 0.0:
        return 0.0
    return abs(h) * n5 / math.sqrt((n5 + 0.01 * n3) * 6)


@njit(cache=True, nogil=True)
def _relative(env, ref, j, t, y):
    """Ship position and velocity relative to body j."""
    if j == ref:
        return y[0], y[1], y[2], y[3], y[4], y[5]
    a, b, c = body_position(env.eph, ref, t)
    d, e, f = body_position(env.eph, j, t)
    g, h, i = body_velocity(env.eph, ref, t)
    k, l, m = body_velocity(env.eph, j, t)
    return y[0] + a - d, y[1] + b - e, y[2] + c - f, y[3] + g - k, y[4] + h - l, y[5] + i - m


@njit(cache=True, nogil=True)
def _approach_limit(env, ref, t, y):
    lim = MAX_STEP
    for j in range(env.gm.shape[0]):
        x, yy, z, u, v, w = _relative(env, ref, j, t, y)
        speed = math.sqrt(u * u + v * v + w * w)
        lim = min(lim, APPROACH * math.sqrt(x * x + yy * yy + z * z) / max(speed, 1e-9))
    return lim


@njit(cache=True, nogil=True)
def _find_impact(env, ctl, ref, t, y, h, y1):
    """First surface crossing inside a step: (body or -1, offset from t). `y1` becomes the impact state."""
    best, best_dt = -1, h
    for j in range(env.gm.shape[0]):
        R = env.radius[j]
        ax, ay, az, au, av, aw = _relative(env, ref, j, t, y)
        d0 = math.sqrt(ax * ax + ay * ay + az * az)
        bx, by, bz, bu, bv, bw = _relative(env, ref, j, t + h, y1)
        reach = max(math.sqrt(au * au + av * av + aw * aw), math.sqrt(bu * bu + bv * bv + bw * bw)) * h
        d1 = math.sqrt(bx * bx + by * by + bz * bz)
        if d0 <= R or min(d0, d1) - R > reach:
            continue
        prev, m = 0.0, 16
        for k in range(1, m + 1):
            s = k / m
            s2, s3 = s * s, s * s * s
            p, q, a, b = 2 * s3 - 3 * s2 + 1, -2 * s3 + 3 * s2, (s3 - 2 * s2 + s) * h, (s3 - s2) * h
            x, yy, z = p * ax + q * bx + a * au + b * bu, p * ay + q * by + a * av + b * bv, p * az + q * bz + a * aw + b * bw
            if x * x + yy * yy + z * z < (R + 10.0) ** 2:
                # Confirm and refine with real integration steps.
                lo, hi, tmp, hit = prev * h, s * h, np.empty(7), False
                for _ in range(60):
                    mid = hi if not hit else 0.5 * (lo + hi)
                    _rk_step(env, ctl, ref, t, y, mid, tmp)
                    X, Y, Z, _u, _v, _w = _relative(env, ref, j, t + mid, tmp)
                    inside = X * X + Y * Y + Z * Z < R * R
                    if not hit:
                        if not inside:
                            break
                        hit = True
                    elif inside:
                        hi = mid
                    else:
                        lo = mid
                    if hi - lo < 1e-5:
                        break
                if hit:
                    if hi < best_dt or best < 0:
                        best, best_dt = j, hi
                    break
            prev = s
    if best >= 0:
        _rk_step(env, ctl, ref, t, y, best_dt, y1)
    return best, best_dt


@njit(cache=True, nogil=True)
def dominant_body(env, t, x, y, z):
    """Innermost sphere of influence containing a barycentric point."""
    ref = 0
    while True:
        inner = -1
        for j in range(env.gm.shape[0]):
            if env.parent[j] == ref:
                a, b, c = body_position(env.eph, j, t)
                if (x - a) ** 2 + (y - b) ** 2 + (z - c) ** 2 < env.soi[j] ** 2:
                    inner = j
        if inner < 0:
            return ref
        ref = inner


@njit(cache=True, nogil=True)
def _plan_step(env, ctl, S):
    """Compute the next natural step from the committed state and store it as pending."""
    ref, t, y = int(S[REF]), S[T0], S[Y0:Y0 + 7]
    h = min(S[H], _approach_limit(env, ref, t, y))
    y1 = S[Y1:Y1 + 7]
    while True:
        h = (t + h) - t  # the step that is exactly representable at this time
        err = _rk_step(env, ctl, ref, t, y, h, y1)
        factor = 6.0 if err < 1e-14 else min(6.0, max(0.2, 0.9 * err ** -0.125))
        if err < 1.0 or h < 1e-5:
            break
        h *= min(factor, 0.9)
    S[HNEXT] = h * factor
    body, dt = _find_impact(env, ctl, ref, t, y, h, y1)
    S[IMPACT] = body
    S[T1] = t + (dt if body >= 0 else h)


@njit(cache=True, nogil=True)
def _commit(env, ctl, S, fixed_ref):
    S[T0], S[Y0:Y0 + 7], S[H] = S[T1], S[Y1:Y1 + 7], S[HNEXT]
    if S[IMPACT] >= 0:
        return
    if not fixed_ref:
        ref, t, y = int(S[REF]), S[T0], S[Y0:Y0 + 7]
        a, b, c = body_position(env.eph, ref, t)
        new = dominant_body(env, t, y[0] + a, y[1] + b, y[2] + c)
        if new != ref:
            y[0], y[1], y[2], y[3], y[4], y[5] = _relative(env, ref, new, t, y)
            S[REF] = new
    _plan_step(env, ctl, S)


@njit(cache=True, nogil=True)
def _advance(env, ctl, S, t, fixed_ref):
    """Commit natural steps until the pending one reaches past `t`. Returns steps taken."""
    n = 0
    while S[T1] <= t:
        _commit(env, ctl, S, fixed_ref)
        n += 1
        if S[IMPACT] >= 0 and S[T0] == S[T1]:
            break
    return n


@njit(cache=True, nogil=True)
def _record(env, ctl, S, t_end, fixed_ref, out):
    """Fly a copy to `t_end`, writing [t, ref, r, v, mass] rows. Returns the row count."""
    n = 0
    while n < out.shape[0]:
        out[n, 0], out[n, 1], out[n, 2:9] = S[T0], S[REF], S[Y0:Y0 + 7]
        n += 1
        if (S[IMPACT] >= 0 and S[T0] == S[T1]) or S[T0] >= t_end:
            break
        if S[T1] > t_end:
            if n < out.shape[0]:
                y = np.empty(7)
                _rk_step(env, ctl, int(S[REF]), S[T0], S[Y0:Y0 + 7], t_end - S[T0], y)
                out[n, 0], out[n, 1], out[n, 2:9] = t_end, S[REF], y
                n += 1
            break
        _commit(env, ctl, S, fixed_ref)
    return n


class Field:
    """Everything that can act on a ship: ephemeris, gravity constants, atmospheres."""
    LOOKAHEAD = 2 * MAX_STEP  # a pending step may reach this far past the requested time

    def __init__(self, ephemeris, atmospheres=None):
        self.ephemeris, s = ephemeris, ephemeris.system
        self.system = s
        if atmospheres is None:
            atmospheres = {n: n for n in ("Earth", "Venus", "Mars") if n in s.names}
        top, rng, rows = np.zeros(len(s)), np.zeros((len(s), 2), dtype=np.int64), []
        for name, model in atmospheres.items():
            table, ceiling = layer_table(model)
            i = s.index(name)
            top[i], rng[i] = ceiling, (len(rows), len(rows) + len(table))
            rows += list(table)
        self._static = (s.gm, s.j2k, s.pole, s.spin, s.radius, s.parent.astype(np.int64), s.soi,
                        top, rng, np.array(rows) if rows else np.zeros((1, 3)))

    @property
    def env(self):
        return Env(self.ephemeris.view, *self._static)

    def covering(self, t):
        self.ephemeris.ensure(t + self.LOOKAHEAD)
        return self.env

    def dominant(self, t, position):
        return dominant_body(self.covering(t), t, *position)


class Trajectory:
    """One continuous segment of flight with constant thrust vector and mass flow."""

    def __init__(self, field, t, ref, r, v, mass, thrust=(0.0, 0.0, 0.0), mdot=0.0, cd_area=0.0, frame=-1,
                 fixed_ref=False):
        self.field, self.fixed_ref = field, fixed_ref
        self.control = Control(float(thrust[0]), float(thrust[1]), float(thrust[2]), float(mdot), float(cd_area),
                               int(frame))
        S = np.zeros(SIZE)
        S[T0], S[Y0:Y0 + 3], S[Y0 + 3:Y0 + 6], S[Y0 + 6], S[REF] = t, r, v, mass, ref
        S[H] = 0.01 * np.linalg.norm(r) / max(np.linalg.norm(v), 1.0)
        self.S = S
        _plan_step(field.covering(t), self.control, S)

    @classmethod
    def from_state(cls, field, t, state, **kw):
        return cls(field, t, state.ref, state.r, state.v, state.mass, **kw)

    def copy(self):
        c = object.__new__(Trajectory)
        c.field, c.fixed_ref, c.control, c.S = self.field, self.fixed_ref, self.control, self.S.copy()
        return c

    @property
    def impact_body(self):
        """Index of the body struck, once the impact has been reached."""
        return int(self.S[IMPACT]) if self.S[IMPACT] >= 0 and self.S[T0] == self.S[T1] else None

    @property
    def t_impact(self):
        return float(self.S[T0]) if self.impact_body is not None else math.inf

    def advance(self, t):
        if self.impact_body is None and self.S[T1] <= t:
            return _advance(self.field.covering(t), self.control, self.S, float(t), self.fixed_ref)
        return 0

    def state_at(self, t):
        """State at `t`, between the last committed step and the pending one."""
        S, y = self.S, np.empty(7)
        if self.impact_body is not None or t == S[T0]:
            y[:] = S[Y0:Y0 + 7]
        else:
            if not S[T0] <= t <= S[T1]:
                raise ValueError(f"t={t} is outside the current step [{S[T0]}, {S[T1]}]")
            _rk_step(self.field.env, self.control, int(S[REF]), S[T0], S[Y0:Y0 + 7], t - S[T0], y)
        return State(int(S[REF]), y[:3], y[3:6], float(y[6]))

    def barycentric(self, t):
        s = self.state_at(t)
        pos, vel = self.field.ephemeris.states(t)
        return s.r + pos[s.ref], s.v + vel[s.ref]

    def record(self, t_end, max_rows=20000):
        """Future path as rows of [t, ref, r(3), v(3), mass], without disturbing this trajectory."""
        out = np.empty((max_rows, 9))
        n = _record(self.field.covering(t_end), self.control, self.S.copy(), float(t_end), self.fixed_ref, out)
        return out[:n].copy()

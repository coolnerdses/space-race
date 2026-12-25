"""Celestial motion: a rolling N-body ephemeris.

All bodies attract each other and are integrated together with the 4th-order
symplectic PEFRL scheme (Omelyan, Mryglod & Folk 2002) at a fixed step, so
energy error stays bounded instead of drifting. States are stored at nodes and
interpolated with quintic Hermite polynomials (position, velocity, acceleration
at both ends).

Ships do not attract planets, so this motion never depends on gameplay. It can
be computed ahead of time and shared by the simulation and trajectory
prediction. The step grid is fixed, so results never depend on time warp.
"""
import math
import threading
from typing import NamedTuple

import numpy as np
from numba import njit

from .gravity import nbody_accel, potential_energy

CHUNK = 128  # integration steps per stored chunk


class EphemerisView(NamedTuple):
    """Immutable snapshot that compiled code can read without locking."""
    nodes: np.ndarray    # [chunk, node, (pos, vel, acc)]
    t_base: float
    h: float
    offsets: np.ndarray
    strides: np.ndarray


class Invariants(NamedTuple):
    energy: float
    momentum: np.ndarray
    angular_momentum: np.ndarray


@njit(cache=True, nogil=True)
def _integrate_chunk(pos, vel, gm, j2k, pole, h, offsets, strides, out):
    XI, LAM, CHI = 0.1786178958448091, -0.2123418310626054, -0.06626458266981849
    c0, c1, c2 = XI * h, CHI * h, (1.0 - 2.0 * (CHI + XI)) * h
    d0, d1 = (1.0 - 2.0 * LAM) * h / 2.0, LAM * h
    n = pos.shape[0]
    acc = np.empty_like(pos)
    for step in range(CHUNK + 1):
        stored = False
        for i in range(n):
            if step % strides[i] == 0:
                if not stored:
                    nbody_accel(pos, gm, j2k, pole, acc)
                    stored = True
                k = offsets[i] + step // strides[i]
                for c in range(3):
                    out[k, c], out[k, 3 + c], out[k, 6 + c] = pos[i, c], vel[i, c], acc[i, c]
        if step == CHUNK:
            break
        for stage in range(5):
            pos += (c0 if stage in (0, 4) else c1 if stage in (1, 3) else c2) * vel
            if stage < 4:
                nbody_accel(pos, gm, j2k, pole, acc)
                vel += (d0 if stage in (0, 3) else d1) * acc


@njit(cache=True, nogil=True)
def body_position(eph, i, t):
    chunk = min(int((t - eph.t_base) / (CHUNK * eph.h)), eph.nodes.shape[0] - 1)
    local = t - (eph.t_base + chunk * CHUNK * eph.h)
    H = eph.strides[i] * eph.h
    k = min(int(local / H), CHUNK // eph.strides[i] - 1)
    u = local / H - k
    a, b = eph.nodes[chunk, eph.offsets[i] + k], eph.nodes[chunk, eph.offsets[i] + k + 1]
    u3 = u * u * u
    u4, u5 = u3 * u, u3 * u * u
    p1 = 10 * u3 - 15 * u4 + 6 * u5
    v0, v1 = (u - 6 * u3 + 8 * u4 - 3 * u5) * H, (-4 * u3 + 7 * u4 - 3 * u5) * H
    a0, a1 = (0.5 * u * u - 1.5 * u3 + 1.5 * u4 - 0.5 * u5) * H * H, (0.5 * u3 - u4 + 0.5 * u5) * H * H
    return (a[0] + p1 * (b[0] - a[0]) + v0 * a[3] + v1 * b[3] + a0 * a[6] + a1 * b[6],
            a[1] + p1 * (b[1] - a[1]) + v0 * a[4] + v1 * b[4] + a0 * a[7] + a1 * b[7],
            a[2] + p1 * (b[2] - a[2]) + v0 * a[5] + v1 * b[5] + a0 * a[8] + a1 * b[8])


@njit(cache=True, nogil=True)
def body_velocity(eph, i, t):
    chunk = min(int((t - eph.t_base) / (CHUNK * eph.h)), eph.nodes.shape[0] - 1)
    local = t - (eph.t_base + chunk * CHUNK * eph.h)
    H = eph.strides[i] * eph.h
    k = min(int(local / H), CHUNK // eph.strides[i] - 1)
    u = local / H - k
    a, b = eph.nodes[chunk, eph.offsets[i] + k], eph.nodes[chunk, eph.offsets[i] + k + 1]
    u2 = u * u
    u3, u4 = u2 * u, u2 * u2
    p1 = 30 * (u2 - 2 * u3 + u4) / H
    v0, v1 = 1 - 18 * u2 + 32 * u3 - 15 * u4, -12 * u2 + 28 * u3 - 15 * u4
    a0, a1 = (u - 4.5 * u2 + 6 * u3 - 2.5 * u4) * H, (1.5 * u2 - 4 * u3 + 2.5 * u4) * H
    return (p1 * (b[0] - a[0]) + v0 * a[3] + v1 * b[3] + a0 * a[6] + a1 * b[6],
            p1 * (b[1] - a[1]) + v0 * a[4] + v1 * b[4] + a0 * a[7] + a1 * b[7],
            p1 * (b[2] - a[2]) + v0 * a[5] + v1 * b[5] + a0 * a[8] + a1 * b[8])


@njit(cache=True, nogil=True)
def _all_states(eph, t, pos, vel):
    for i in range(pos.shape[0]):
        pos[i, 0], pos[i, 1], pos[i, 2] = body_position(eph, i, t)
        vel[i, 0], vel[i, 1], vel[i, 2] = body_velocity(eph, i, t)


@njit(cache=True, nogil=True)
def _track(eph, i, times, pos, vel):
    for k in range(times.shape[0]):
        pos[k, 0], pos[k, 1], pos[k, 2] = body_position(eph, i, times[k])
        vel[k, 0], vel[k, 1], vel[k, 2] = body_velocity(eph, i, times[k])


class Ephemeris:
    def __init__(self, system, step=300.0, node_tolerance=1e-3, start=None):
        self.system, self.step = system, step
        self._lock = threading.Lock()
        self.strides = self._choose_strides(node_tolerance)
        counts = CHUNK // self.strides + 1
        self.offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        self._width = int(counts.sum())
        t0, pos, vel = start or (0.0, system.pos0, system.vel0)
        self._pos, self._vel = np.array(pos, float), np.array(vel, float)
        self._store = np.empty((8, self._width, 9))
        self._n = 0
        self.view = EphemerisView(self._store[:0], float(t0), step, self.offsets, self.strides)
        self.ensure(t0)

    def _choose_strides(self, tol):
        """Per-body node spacing keeping the Hermite error A(wH)^6/46080 under `tol` metres."""
        s, h = self.system, self.step
        best = np.full(len(s), CHUNK, dtype=np.int64)
        if tol <= 0:
            return np.ones(len(s), dtype=np.int64)

        def limit(i, amplitude, w):
            while best[i] > 1 and amplitude * (w * best[i] * h) ** 6 / 46080 > tol:
                best[i] //= 2

        for i, p in enumerate(s.parent):
            if p < 0:
                continue
            r = np.linalg.norm(s.pos0[i] - s.pos0[p])
            v2 = np.sum((s.vel0[i] - s.vel0[p]) ** 2)
            mu = s.gm[i] + s.gm[p]
            a = abs(1 / (2 / r - v2 / mu))
            h_vec = np.cross(s.pos0[i] - s.pos0[p], s.vel0[i] - s.vel0[p])
            e = math.sqrt(max(0.0, 1 - h_vec @ h_vec / (mu * a)))
            w = math.sqrt(mu / (a * max(1 - e, 0.05)) ** 3)  # angular rate scale at periapsis
            limit(i, a, w)
            limit(p, a * s.gm[i] / mu, w)
            if s.bodies[i].kind in ("asteroid", "comet"):
                best[i] = min(best[i], 4)  # may pass close to a planet
        for i, p in enumerate(s.parent):  # moons inherit their planet's wobble
            if p >= 0 and s.parent[p] >= 0:
                best[i] = min(best[i], best[p])
        return best

    @property
    def t_start(self):
        return self.view.t_base

    @property
    def t_end(self):
        return self.view.t_base + self._n * CHUNK * self.step

    def ensure(self, t):
        """Extend the ephemeris so that time `t` (and a margin) is covered. Thread-safe."""
        if t < self.t_end:
            return
        with self._lock:
            while t >= self.t_end:
                if self._n == len(self._store):
                    grown = np.empty((2 * self._n, self._width, 9))
                    grown[:self._n] = self._store
                    self._store = grown
                s = self.system
                _integrate_chunk(self._pos, self._vel, s.gm, s.j2k, s.pole, self.step,
                                 self.offsets, self.strides, self._store[self._n])
                self._n += 1
                self.view = self.view._replace(nodes=self._store[:self._n])

    def trim(self, t):
        """Forget whole chunks that end before `t`."""
        with self._lock:
            drop = min(int((t - self.t_start) // (CHUNK * self.step)), self._n - 1)
            if drop <= 0:
                return
            keep = self._n - drop
            store = np.empty((max(8, 2 * keep), self._width, 9))
            store[:keep] = self._store[drop:self._n]
            self._store, self._n = store, keep
            self.view = self.view._replace(nodes=store[:keep],
                                           t_base=self.view.t_base + drop * CHUNK * self.step)

    def _check(self, t):
        if t < self.t_start:
            raise ValueError(f"t={t} precedes stored ephemeris ({self.t_start})")
        self.ensure(t)

    def states(self, t):
        """Barycentric (positions, velocities) of all bodies at time t."""
        self._check(t)
        pos, vel = np.empty((len(self.system), 3)), np.empty((len(self.system), 3))
        _all_states(self.view, t, pos, vel)
        return pos, vel

    def track_states(self, i, times):
        """Positions and velocities of body i at many times."""
        times = np.asarray(times, float)
        pos, vel = np.empty((len(times), 3)), np.empty((len(times), 3))
        if len(times):
            self._check(times.min())
            self.ensure(times.max())
            _track(self.view, i, times, pos, vel)
        return pos, vel

    def track(self, i, times):
        return self.track_states(i, times)[0]

    def checkpoint(self, t):
        """Exact integrator state at the start of the chunk holding `t`, for save games."""
        self._check(t)
        v = self.view
        c = min(int((t - v.t_base) / (CHUNK * v.h)), self._n - 1)
        first = v.nodes[c, v.offsets]
        return v.t_base + c * CHUNK * v.h, first[:, :3].copy(), first[:, 3:6].copy()

    # --- diagnostics -------------------------------------------------------
    def invariants(self, t):
        """Conserved quantities, multiplied by G."""
        s = self.system
        pos, vel = self.states(t)
        kinetic = 0.5 * np.sum(s.gm * np.sum(vel ** 2, axis=1))
        return Invariants(kinetic + potential_energy(pos, s.gm, s.j2k, s.pole),
                          (s.gm[:, None] * vel).sum(0),
                          (s.gm[:, None] * np.cross(pos, vel)).sum(0))

    def momentum_scale(self, t):
        return np.sum(self.system.gm * np.linalg.norm(self.states(t)[1], axis=1))

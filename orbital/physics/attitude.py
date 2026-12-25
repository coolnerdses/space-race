"""Rigid-body rotation with reaction wheels and thrusters.

    I w' = T_wheel + T_rcs - w x (I w + h),   h' = -T_wheel,   q' = q*(0,w)/2

q is body to inertial [w,x,y,z]; w, h and torques are in body axes. Integrated
with fixed-step RK4 and torque held constant over each step, as a digital
controller would. Gravity-gradient, solar and aerodynamic torques are neglected.
"""
import math
from typing import NamedTuple

import numpy as np
from numba import njit

DT = 0.1                 # controller period, s
MAX_RATE = math.radians(2.0)
SETTLED_ANGLE = 5e-4     # rad (0.03 deg)
SETTLED_RATE = 2e-4      # rad/s
HISTORY_EVERY = 10       # controller steps per stored history sample


class SlewResult(NamedTuple):
    q: np.ndarray
    wheel_momentum: np.ndarray
    duration: float
    settled: bool
    rcs_impulse: float      # integral of |thruster torque|, N m s
    history: np.ndarray     # attitude quaternion every DT*HISTORY_EVERY seconds


@njit(cache=True, nogil=True)
def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@njit(cache=True, nogil=True)
def quat_mul(a, b):
    return np.array([a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                     a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                     a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                     a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]])


@njit(cache=True, nogil=True)
def rotate(q, v):
    """Body vector to inertial axes."""
    u = q[1:4].copy()
    t = 2.0 * _cross(u, v)
    return v + q[0] * t + _cross(u, t)


@njit(cache=True, nogil=True)
def _rates(q, w, h, I, Iinv, tw, tr):
    dq = 0.5 * quat_mul(q, np.array([0.0, w[0], w[1], w[2]]))
    return dq, Iinv @ (tw + tr - _cross(w, I @ w + h)), -tw


@njit(cache=True, nogil=True)
def rigid_step(q, w, h, I, Iinv, wheel_torque, rcs_torque, dt):
    a = _rates(q, w, h, I, Iinv, wheel_torque, rcs_torque)
    b = _rates(q + dt / 2 * a[0], w + dt / 2 * a[1], h + dt / 2 * a[2], I, Iinv, wheel_torque, rcs_torque)
    c = _rates(q + dt / 2 * b[0], w + dt / 2 * b[1], h + dt / 2 * b[2], I, Iinv, wheel_torque, rcs_torque)
    d = _rates(q + dt * c[0], w + dt * c[1], h + dt * c[2], I, Iinv, wheel_torque, rcs_torque)
    q = q + dt / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0])
    return (q / math.sqrt((q * q).sum()), w + dt / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1]),
            h + dt / 6 * (a[2] + 2 * b[2] + 2 * c[2] + d[2]))


@njit(cache=True, nogil=True)
def _slew(q, w, h, I, Iinv, target, wheel_t, wheel_h, rcs_t, max_steps, hist):
    impulse, n_hist = 0.0, 0
    authority = max(wheel_t, rcs_t)
    conj = np.array([1.0, -1.0, -1.0, -1.0])
    for step in range(max_steps):
        if step % HISTORY_EVERY == 0:
            hist[n_hist] = q
            n_hist += 1
        e = quat_mul(q * conj, target)  # rotation still to do, in body axes
        if e[0] < 0:
            e = -e
        s = math.sqrt(e[1] ** 2 + e[2] ** 2 + e[3] ** 2)
        angle = 2.0 * math.atan2(s, e[0])
        rate = math.sqrt((w * w).sum())
        if angle < SETTLED_ANGLE and rate < SETTLED_RATE and np.abs(h + I @ w).max() <= max(wheel_h, 1e-9):
            # Wheels take up the last trace of spin; total angular momentum is unchanged.
            return q, h + I @ w, step, True, impulse, n_hist
        axis = e[1:4] / max(s, 1e-300)
        need = max(np.abs(I @ axis).max(), 1e-300)  # zero when already pointing the right way
        brake = math.sqrt(0.8 * authority / need * angle)  # rate that can still be stopped in time
        want = min(MAX_RATE, brake, 0.25 * angle) * axis
        torque = I @ (want - w) + _cross(w, I @ w + h)
        tw, tr = np.zeros(3), np.zeros(3)
        for c in range(3):
            x = min(wheel_t, max(-wheel_t, torque[c]))
            limit = 0.9 * wheel_h  # the last 10% is kept to absorb residual spin at the end
            x = min((h[c] + limit) / DT, max((h[c] - limit) / DT, x))
            tw[c] = x
            tr[c] = min(rcs_t, max(-rcs_t, torque[c] - x))
            impulse += abs(tr[c]) * DT
        q, w, h = rigid_step(q, w, h, I, Iinv, tw, tr, DT)
    return q, h, max_steps, False, impulse, n_hist


def slew(q, wheel_momentum, inertia, target, wheel_torque, wheel_capacity, rcs_torque, max_time=4 * 3600.0,
         spin=(0.0, 0.0, 0.0)):
    """Rotate from `q`, turning at `spin`, to rest at `target` using only the available torque."""
    steps = int(max_time / DT)
    hist = np.empty((steps // HISTORY_EVERY + 1, 4))
    inertia = np.ascontiguousarray(inertia, dtype=float)
    if max(wheel_torque, rcs_torque) <= 0:
        return SlewResult(q, wheel_momentum, 0.0, False, 0.0, hist[:0])
    q1, h1, n, ok, impulse, nh = _slew(np.array(q, float), np.array(spin, float), np.array(wheel_momentum, float), inertia,
                                       np.linalg.inv(inertia), np.array(target, float), float(wheel_torque),
                                       float(wheel_capacity), float(rcs_torque), steps, hist)
    return SlewResult(q1, h1, n * DT, ok, impulse, hist[:nh].copy())


@njit(cache=True, nogil=True)
def tumble(q, w, h, I, Iinv, dt, steps):
    """Free rotation with nothing controlling it."""
    zero = np.zeros(3)
    for _ in range(steps):
        q, w, h = rigid_step(q, w, h, I, Iinv, zero, zero, dt)
    return q, w


def conjugate(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def from_axes(axes):
    """Quaternion taking components along the rows of `axes` to inertial components."""
    m = np.asarray(axes, float).T
    k = np.array([[m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0],
                  [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
                  [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
                  [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], m[0, 0] + m[1, 1] + m[2, 2]]])
    x, y, z, w = np.linalg.eigh(k)[1][:, 3]  # largest eigenvalue; uses the lower triangle only
    return np.array([w, x, y, z])


def pointing(q, direction):
    """Attitude reached by the smallest rotation that puts body +X along `direction`."""
    x = rotate(np.asarray(q, float), np.array([1.0, 0.0, 0.0]))
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    c = float(x @ d)
    if c < -1 + 1e-12:  # opposite: any perpendicular axis will do
        axis = np.cross(x, [0.0, 0, 1.0] if abs(x[2]) < 0.9 else [1.0, 0, 0])
        r = np.concatenate([[0.0], axis / np.linalg.norm(axis)])
    else:
        r = np.concatenate([[1 + c], np.cross(x, d)])
        r /= np.linalg.norm(r)
    return quat_mul(r, np.asarray(q, float))

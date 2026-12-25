"""Trajectory prediction: flies a copy of the craft with the real propagator.

Points between integration steps are filled in with cubic Hermite interpolation
for drawing and for the closest-approach search. For low Earth orbit the
interpolation error is a few metres.
"""
import math
from typing import NamedTuple

import numpy as np

from ..physics.ephemeris import Ephemeris
from ..physics.propagator import Trajectory


class Approach(NamedTuple):
    t: float
    distance: float         # m, centre to centre
    relative_speed: float   # m/s


class Prediction:
    def __init__(self, field, rows, burns, impact):
        self.field, self.rows, self.burns, self.impact = field, rows, burns, impact
        self.t, self.ref = rows[:, 0], rows[:, 1].astype(int)
        pos, vel = _body_states(field.ephemeris, self.ref, self.t)
        self._pos, self._vel = rows[:, 2:5] + pos, rows[:, 5:8] + vel

    @property
    def t_end(self):
        return float(self.t[-1])

    def until(self, t):
        """The same prediction, shown only up to `t`."""
        if t >= self.t_end:
            return self
        k = int(np.searchsorted(self.t, t))
        r, v = self.sample([t])
        ref = self.ref[max(k - 1, 0)]
        pos, vel = _body_states(self.field.ephemeris, np.array([ref]), np.array([t]))
        last = np.concatenate([[t, ref], r[0] - pos[0], v[0] - vel[0], [self.rows[k, 8]]])
        burns = [(a, min(b, t)) for a, b in self.burns if a < t]
        impact = self.impact if self.impact and self.impact[0] <= t else None
        return Prediction(self.field, np.vstack([self.rows[:k], last]), burns, impact)

    def dense_times(self, per_step=6):
        t = self.t
        f = np.arange(per_step) / per_step
        return np.append((t[:-1, None] + np.diff(t)[:, None] * f).ravel(), t[-1])

    def sample(self, times):
        """Barycentric position and velocity at arbitrary times inside the prediction."""
        times = np.clip(np.asarray(times, float), self.t[0], self.t[-1])
        if len(self.t) == 1:
            return np.repeat(self._pos, len(times), 0), np.repeat(self._vel, len(times), 0)
        k = np.clip(np.searchsorted(self.t, times, side="right") - 1, 0, len(self.t) - 2)
        ref, h = self.ref[k], np.maximum(self.t[k + 1] - self.t[k], 1e-12)
        s = ((times - self.t[k]) / h)[:, None]
        h = h[:, None]
        bp, bv = _body_states(self.field.ephemeris, ref, self.t[k + 1])
        r0, v0 = self.rows[k, 2:5], self.rows[k, 5:8]
        r1, v1 = self._pos[k + 1] - bp, self._vel[k + 1] - bv
        s2, s3 = s * s, s * s * s
        r = (2 * s3 - 3 * s2 + 1) * r0 + (s3 - 2 * s2 + s) * h * v0 + (3 * s2 - 2 * s3) * r1 + (s3 - s2) * h * v1
        v = (6 * s2 - 6 * s) / h * (r0 - r1) + (3 * s2 - 4 * s + 1) * v0 + (3 * s2 - 2 * s) * v1
        np_, nv = _body_states(self.field.ephemeris, ref, times)
        return r + np_, v + nv

    def path(self, frame, per_step=6):
        """(times, positions relative to body `frame` at those times), for drawing."""
        t = self.dense_times(per_step)
        return t, self.sample(t)[0] - self.field.ephemeris.track(frame, t)


def _body_states(eph: Ephemeris, refs, times):
    pos, vel = np.empty((len(times), 3)), np.empty((len(times), 3))
    for b in np.unique(refs):
        m = refs == b
        pos[m], vel[m] = eph.track_states(int(b), times[m])
    return pos, vel


def coast(field, t, ref, r, v, span):
    """Path of an unpowered object, such as a tracked contact, by the same propagator that flies the ships."""
    rows = Trajectory(field, t, ref, r, v, 1.0).record(t + span)
    if len(rows) and rows[0, 0] > t:
        rows = np.vstack([[t, ref, *r, *v, 1.0], rows])
    return Prediction(field, rows, [], None)


class _Recorder:
    """Flies a craft copy and keeps its path."""

    def __init__(self, craft):
        self.c, self.rows, self.burns = craft, [], []
        craft.path_only = True

    def fly(self, t):
        self.c.advance(t, self._record)

    def _record(self, chunk):
        c, burns, start = self.c, self.burns, chunk[0, 0]
        if self.rows:  # after a pause mid-step a chunk starts again from the step's beginning
            chunk = chunk[chunk[:, 0] > self.rows[-1][-1, 0]]
        if not len(chunk):
            return
        self.rows.append(chunk)
        if c.thrust_now > 0:  # one entry per stretch of thrust, joining those that touch
            a, b = float(start), float(chunk[-1, 0])
            if burns and burns[-1][1] >= a:
                burns[-1] = burns[-1][0], b
            else:
                burns.append((a, b))

    def result(self):
        c = self.c
        impact = (c.t_destroyed, c.destroyed_by) if c.destroyed else None
        return Prediction(c.field, np.concatenate(self.rows), self.burns, impact)


def predict(craft, t, t_end, nodes=None):
    """Fly a copy of `craft` from now to `t_end`, optionally with different orders."""
    c = craft.copy()
    if nodes is not None and c.phase == "coast":
        c.inbox = []
        c.receive(t, nodes)
    flight = _Recorder(c)
    flight.fly(t_end)
    return flight.result()


def closest_approach(field, pred, target, t_from=-math.inf):
    """Closest approach of a predicted path to another prediction or to a body index."""
    is_body = not isinstance(target, Prediction)

    def separation(times):
        times = np.asarray(times, float)
        p, v = pred.sample(times)
        q, w = field.ephemeris.track_states(target, times) if is_body else target.sample(times)
        return p - q, v - w

    times = pred.dense_times()
    lo, hi = max(t_from, pred.t[0]), pred.t_end
    if not is_body:
        times = np.union1d(times, target.dense_times())
        lo, hi = max(lo, target.t[0]), min(hi, target.t_end)
    times = times[(times >= lo) & (times <= hi)]
    if not len(times):
        return None
    d = np.linalg.norm(separation(times)[0], axis=1)
    # Refine the few best local minima by golden-section search.
    padded = np.concatenate([[np.inf], d, [np.inf]])
    minima = np.flatnonzero((padded[1:-1] <= padded[:-2]) & (padded[1:-1] <= padded[2:]))
    best = None
    for k in minima[np.argsort(d[minima])][:6]:
        a, b, g = times[max(k - 1, 0)], times[min(k + 1, len(times) - 1)], (math.sqrt(5) - 1) / 2
        while b - a > 1e-3:
            x, y = b - g * (b - a), a + g * (b - a)
            r = np.linalg.norm(separation([x, y])[0], axis=1)
            a, b = (a, y) if r[0] < r[1] else (x, b)
        r, v = separation([(a + b) / 2])
        cand = Approach((a + b) / 2, float(np.linalg.norm(r)), float(np.linalg.norm(v)))
        if best is None or cand.distance < best.distance:
            best = cand
    return best


ESCAPE_HORIZON, MAX_HORIZON = 30 * 86400.0, 800 * 86400.0


def predict_auto(craft, t, nodes=None, horizon=None):
    """Predict far enough to show the final orbit: one revolution after the last burn.

    Returns (prediction, elements after the last burn or None, their reference body, messages).
    """
    c = craft.copy()
    messages = []
    c.log = lambda when, _, text: messages.append((when, text))
    if nodes is not None and c.phase == "coast":
        c.inbox = []
        c.receive(t, nodes)
    flight = _Recorder(c)
    while not (c.idle or c.destroyed) and c.t_now < t + MAX_HORIZON:
        # Events can move (an eclipse stops an ion engine), so never skip more than a day blindly.
        flight.fly(min(max(c.next_event()[0], c.t_now), c.t_now + 86400.0))
    after = ref = None
    span = 0.0
    if not c.destroyed:
        el, ref = c.elements(c.t_now), c.state(c.t_now).ref
        after = el if c.t_idle > t else None
        span = el.period * 1.02 if el.e < 1 else ESCAPE_HORIZON
        soi = c.field.system.soi[ref]
        if ref != 0 and (el.e >= 1 or el.apoapsis > soi):  # leaving: show a good part of the new solar orbit
            settled = c.t_now
            flight.fly(settled + ESCAPE_HORIZON)
            if not c.destroyed and c.state(c.t_now).ref == 0:
                e2 = c.elements(c.t_now)
                span = (e2.period if e2.e < 1 else MAX_HORIZON) - ESCAPE_HORIZON
            else:
                span -= ESCAPE_HORIZON
    if not c.destroyed:
        flight.fly(max(t + horizon if horizon else 0.0, c.t_now + min(max(span, 0.0), MAX_HORIZON), t + 1.0))
    result = flight.result()
    return result.until(t + horizon) if horizon else result, after, ref, messages

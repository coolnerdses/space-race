"""Interplanetary transfers: when to leave, and the burn that does it.

Finding a window is a sketch: planets on fixed ellipses, instant burns, one gravity at a time. The burn itself is then
corrected against the real thing: the ship's own prediction, with finite thrust and every body pulling. Only the
corrected plan is offered, and it is an ordinary manoeuvre node like any other.
"""
import math
from typing import NamedTuple

import numpy as np
from numba import njit

from ..constants import DAY
from ..physics import kepler
from .manoeuvre import AUTO, Node
from .prediction import closest_approach, predict

CLEARANCE = 1.5          # planned closest pass, in planet radii, before any capture burn
PLAN_AHEAD = 100 * DAY    # how long before a window its burn can be planned: a low orbit cannot be foretold for years
ARRIVAL_ALTITUDE = 500e3  # m, where the capture burn is costed


class NoTransfer(Exception):
    pass


class Window(NamedTuple):
    depart: float
    arrive: float
    dv_depart: float     # m/s from a circular parking orbit in the best possible plane
    dv_arrive: float     # m/s to be barely captured by the target

    @property
    def total(self):
        return self.dv_depart + self.dv_arrive


class Plan(NamedTuple):
    window: Window
    node: Node
    distance: float      # m, predicted closest approach to the target's centre
    t_closest: float
    arrival_speed: float


@njit(cache=True, nogil=True)
def _stumpff(z):
    if z > 1e-6:
        s = math.sqrt(z)
        return (1 - math.cos(s)) / z, (s - math.sin(s)) / s ** 3
    if z < -1e-6:
        s = math.sqrt(-z)
        return (math.cosh(s) - 1) / -z, (math.sinh(s) - s) / s ** 3
    return 0.5 - z / 24, 1 / 6 - z / 120


@njit(cache=True, nogil=True)
def lambert(mu, r1, r2, tof):
    """Velocities at both ends of the orbit from r1 to r2 taking `tof`: less than one turn, anticlockwise seen from +Z.

    Universal variables, solved by bisection. NaN where there is no answer (exactly opposite points have no plane).
    """
    a, b = math.sqrt((r1 * r1).sum()), math.sqrt((r2 * r2).sum())
    cosine = min(1.0, max(-1.0, (r1 * r2).sum() / (a * b)))
    angle = math.acos(cosine)
    if r1[0] * r2[1] - r1[1] * r2[0] < 0:
        angle = 2 * math.pi - angle
    A = math.sin(angle) * math.sqrt(a * b / max(1 - cosine, 1e-300))
    none = np.full(3, np.nan)
    if abs(A) < 1e-6 * math.sqrt(a * b) or tof <= 0:
        return none, none
    lo, hi, y = -4 * math.pi ** 2 * 4, 4 * math.pi ** 2 - 1e-9, 0.0
    for _ in range(80):
        z = (lo + hi) / 2
        C, S = _stumpff(z)
        y = a + b + A * (z * S - 1) / math.sqrt(C)
        if y < 0 or (y / C) ** 1.5 * S + A * math.sqrt(y) < math.sqrt(mu) * tof:
            lo = z
        else:
            hi = z
    if not y > 0 or hi - lo > 1e-6:
        return none, none
    f, g, dg = 1 - y / a, A * math.sqrt(y / mu), 1 - y / b
    return (r2 - f * r1) / g, (dg * r2 - r1) / g


@njit(cache=True, nogil=True)
def _grid(mu, R1, V1, R2, V2, times, tofs, step, out):
    """Excess speeds (leaving, arriving) for each departure and flight time. R2 is sampled every `step` s from times[0]."""
    for i in range(times.shape[0]):
        for j in range(tofs.shape[0]):
            k = int(round((times[i] - times[0] + tofs[j]) / step))
            a, b = lambert(mu, R1[i], R2[k], tofs[j])
            out[i, j, 0] = math.sqrt(((a - V1[i]) ** 2).sum())
            out[i, j, 1] = math.sqrt(((b - V2[k]) ** 2).sum())


def _ellipse(system, pos, vel, t, body):
    """The orbit of a planet, together with its moons, about the Sun as it is at `t`. Returns state(times)."""
    group = [body] + [j for j in range(len(system)) if system.parent[j] == body]
    w = system.gm[group] / system.gm[group].sum()
    el = kepler.from_state(w @ pos[group] - pos[0], w @ vel[group] - vel[0], system.gm[0] + system.gm[group].sum())
    P, Q = kepler.perifocal_axes(el)
    E0 = 2 * math.atan2(math.sqrt(1 - el.e) * math.sin(el.nu / 2), math.sqrt(1 + el.e) * math.cos(el.nu / 2))
    M0, n = E0 - el.e * math.sin(E0), math.sqrt(el.mu / el.a ** 3)

    def state(times):
        M = M0 + n * (np.asarray(times, float) - t)
        E = M.copy()
        for _ in range(30):
            E = E - (E - el.e * np.sin(E) - M) / (1 - el.e * np.cos(E))
        b, rate = el.a * math.sqrt(1 - el.e ** 2), n / (1 - el.e * np.cos(E))
        r = el.a * (np.cos(E) - el.e)[:, None] * P + b * np.sin(E)[:, None] * Q
        return r, -el.a * (np.sin(E) * rate)[:, None] * P + b * (np.cos(E) * rate)[:, None] * Q
    return state, el


def windows(system, pos, vel, t, origin, target, parking_radius, span=None):
    """Good times to leave body `origin` for `target`, soonest first. `pos` and `vel` are the bodies' states at `t`."""
    if 0 in (origin, target) or system.parent[origin] != 0 or system.parent[target] != 0 or origin == target:
        raise NoTransfer("transfers go between two different bodies that orbit the Sun")
    leave, a = _ellipse(system, pos, vel, t, origin)
    reach, b = _ellipse(system, pos, vel, t, target)
    synodic = 1 / max(abs(1 / a.period - 1 / b.period), 1e-12)
    span = span or min(1.15 * synodic, 5 * 365.25 * DAY)
    ideal = math.pi * math.sqrt(((a.a + b.a) / 2) ** 3 / system.gm[0])
    step = max(DAY, ideal / 90)
    times = t + DAY + np.arange(0, span, step)
    tofs = step * np.arange(max(1, int(0.35 * ideal / step)), int(1.7 * ideal / step))
    every = times[0] + step * np.arange(len(times) + int(tofs[-1] / step) + 2)
    excess = np.empty((len(times), len(tofs), 2))
    _grid(system.gm[0], *leave(times), *reach(every), times, tofs, step, excess)
    mu1, mu2, r2 = system.gm[origin], system.gm[target], system.radius[target] + ARRIVAL_ALTITUDE
    out = np.sqrt(excess[..., 0] ** 2 + 2 * mu1 / parking_radius) - math.sqrt(mu1 / parking_radius)
    into = np.sqrt(excess[..., 1] ** 2 + 2 * mu2 / r2) - math.sqrt(2 * mu2 / r2)
    total = np.where(np.isfinite(out + into), out + into, np.inf)
    best, j = total.min(1), total.argmin(1)
    padded = np.concatenate([[np.inf], best, [np.inf]])
    low = np.flatnonzero((best <= padded[:-2]) & (best < padded[2:]) & np.isfinite(best))
    low = [i for i in low if best[i] <= best[max(0, i - 20):i + 21].min()]
    return [Window(float(times[i]), float(times[i] + tofs[j[i]]), float(out[i, j[i]]), float(into[i, j[i]])) for i in low]


def departure_velocity(mu, r, excess):
    """Velocity needed at `r` to end up far away moving at `excess`."""
    R, v = np.linalg.norm(r), np.linalg.norm(excess)
    u, w = np.asarray(r) / R, np.asarray(excess) / v
    D = math.sqrt(mu / (R * max(1 + u @ w, 1e-12)) + v * v / 4)
    return (D + v / 2) * w + (D - v / 2) * u


def _newton(f, x, wobble, tolerance, why):
    """Solve f(x) = 0 for three unknowns, never accepting a step that makes things worse."""
    y = f(x)
    for _ in range(25):
        size = np.linalg.norm(y)
        if size < tolerance:
            return x
        J = np.stack([(f(x + h) - f(x - h)) / (2 * wobble) for h in wobble * np.eye(3)], 1)
        try:
            step, scale = np.linalg.solve(J, -y), 1.0
        except np.linalg.LinAlgError:
            raise NoTransfer(why) from None
        while True:
            try:
                new = f(x + scale * step)
            except NoTransfer:
                new = np.full(3, np.inf)
            if np.linalg.norm(new) < size:
                break
            scale /= 2
            if scale < 1e-3:
                raise NoTransfer(why)
        x, y = x + scale * step, new
    raise NoTransfer(why)


def _ordered(held, t, node, dv):
    c = held.copy()
    c.path_only = True
    c.receive(t, [Node(node.t, tuple(float(x) for x in dv), node.ref, node.steer)])
    if c.plan is None:
        raise NoTransfer("the flight computer rejects this burn")
    return c


def _shape(held, t, node, excess):
    """Allow for the length of the burn: adjust it until the ship leaves with the velocity `excess`."""
    system, eph = held.field.system, held.field.ephemeris

    def short(dv):
        c = _ordered(held, t, node, dv)
        while not (c.idle or c.destroyed):
            c.advance(min(max(c.next_event()[0], c.t_now), c.t_now + DAY))
            if c.t_now > node.t + 2 * DAY:
                raise NoTransfer("this ship's engines are too weak to leave in one burn")
        if c.destroyed:
            raise NoTransfer("the burn is so long that the ship falls into the atmosphere")
        r, v = c.barycentric(c.t_now)
        pos, vel = eph.states(c.t_now)
        r, v = r - pos[node.ref], v - vel[node.ref]
        return departure_velocity(system.gm[node.ref], r, excess) - v
    return _newton(short, np.array(node.dv, float), 1.0, 0.5, "not enough thrust or propellant to leave in one burn")


def _solve(held, t, node, target, arrive):
    """Adjust a node until the predicted path passes the target at a safe distance at time `arrive`.

    The path is judged just before the target's gravity takes over and extended in a straight line from there,
    because the last stretch bends too sharply to be corrected step by step.
    """
    field, s = held.field, held.field.system
    why = "no burn was found that reaches the target"

    def ahead(dv, early):
        c = _ordered(held, t, node, dv)
        when = arrive - early
        c.advance(when)
        if c.destroyed:
            raise NoTransfer("the path hits something on the way")
        r, v = c.barycentric(when)
        q, w = field.ephemeris.track_states(target, [when])
        return r - q[0] + (v - w[0]) * early, v - w[0]

    dv = np.array(node.dv, float)
    speed = ahead(dv, 0.1 * (arrive - node.t))[1]
    vinf = float(np.linalg.norm(speed))
    early = min(1.5 * s.soi[target] / vinf, 0.2 * (arrive - node.t))
    low = CLEARANCE * s.radius[target]
    offset = low * math.sqrt(1 + 2 * s.gm[target] / (low * vinf ** 2))
    side = np.cross(speed, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    for _ in range(6):
        dv = _newton(lambda x: ahead(x, early)[0] - offset * side, dv, 0.02, 0.01 * offset, why)
        final = Node(node.t, tuple(float(x) for x in dv), node.ref, node.steer)
        path = predict(held, t, arrive + min(20 * DAY, 0.1 * (arrive - node.t)), [final])
        a = closest_approach(field, path, target, t_from=node.t + 0.5 * (arrive - node.t))
        if path.impact is None and abs(a.distance - low) < 0.1 * low:
            return final, a
        offset += 1.5 * (low - (0.0 if path.impact else a.distance))
    raise NoTransfer(why)


def plan(craft, t, target, window, spread=10 * DAY):
    """The burn that sends an orbiting ship to `target`, leaving within `spread` of a window. Slow: seconds."""
    s, eph = craft.field.system, craft.field.ephemeris
    ref = craft.state(t).ref
    if ref == 0 or s.parent[ref] != 0:
        raise NoTransfer("the ship must be orbiting a planet to leave it")
    if window.depart - t > PLAN_AHEAD:
        raise NoTransfer(f"too early to plan this burn: come back within {PLAN_AHEAD / DAY:.0f} days of the window")
    if not craft.idle:
        raise NoTransfer("finish or cancel the ship's current orders first")
    if craft.elements(t).e > 0.9:
        raise NoTransfer("the ship must be in a closed orbit")
    eph.ensure(window.arrive + DAY)
    goal = eph.track(target, [window.arrive])[0] - eph.track(0, [window.arrive])[0]
    c, best = craft.copy(), None
    now = max(t + 60.0, window.depart - spread)
    while now <= max(window.depart + spread, t + DAY):
        c.advance(now)
        if c.destroyed:
            raise NoTransfer("the ship falls from its orbit before the window")
        if c.state(now).ref != ref:
            raise NoTransfer("the ship will have left this planet before the window")
        pos, vel = eph.states(now)
        v1, _ = lambert(s.gm[0], pos[ref] - pos[0], goal, window.arrive - now)
        excess = v1 - (vel[ref] - vel[0])
        el = c.elements(now)
        if np.isfinite(excess).all():
            for nu in np.linspace(0, 2 * math.pi, 180, endpoint=False):
                r, v = kepler.to_state(kepler.Elements(el.a, el.e, el.i, el.raan, el.argp, nu, el.mu))
                wait = el.time_to_nu(nu)
                wait += math.ceil(max(0.0, 7200.0 - wait) / el.period) * el.period  # time to turn and centre the burn
                need = departure_velocity(el.mu, r, excess) - v
                cost = float(np.linalg.norm(need))
                if best is None or cost < best[0]:
                    best = cost, now + wait, kepler.local_axes(r, v) @ need, excess, now, c.copy()
        now += DAY / 2
    if best is None:
        raise NoTransfer("there is no path for these dates")
    cost, when, dv, excess, start, held = best
    if cost > craft.design.delta_v(craft.propellant(t), float(craft.stores.sum())):
        raise NoTransfer(f"this ship cannot do it: leaving from its orbit takes {cost:,.0f} m/s")
    dv = _shape(held, start, Node(when, tuple(dv), ref, AUTO), excess)
    node, a = _solve(held, start, Node(when, tuple(dv), ref, AUTO), target, window.arrive)
    if held.design.delta_v(held.propellant(start), float(held.stores.sum())) < node.magnitude:
        raise NoTransfer(f"this ship cannot do it: with its engines the burn takes {node.magnitude:,.0f} m/s")
    return Plan(window._replace(depart=when, dv_depart=node.magnitude), node, a.distance, a.t, a.relative_speed)


def correct(craft, t, when, target, arrive):
    """The small burn at `when` that makes a ship already on its way arrive at `arrive`."""
    if craft.state(t).ref != 0:
        raise NoTransfer("corrections are for ships already orbiting the Sun")
    if not craft.idle:
        raise NoTransfer("finish or cancel the ship's current orders first")
    if arrive < when + 5 * DAY:
        raise NoTransfer("too close to arrival: plan the capture burn by hand")
    held = craft.copy()
    start = max(t, when - 7200.0)
    held.advance(start)
    c = held.copy()
    c.advance(when)
    pos, vel = craft.field.ephemeris.states(when)
    craft.field.ephemeris.ensure(arrive + DAY)
    goal = craft.field.ephemeris.track(target, [arrive])[0] - craft.field.ephemeris.track(0, [arrive])[0]
    r, v = c.barycentric(when)
    v1, _ = lambert(craft.field.system.gm[0], r - pos[0], goal, arrive - when)
    dv = kepler.local_axes(r - pos[0], v - vel[0]) @ (v1 - (v - vel[0]))
    if not np.isfinite(dv).all():
        raise NoTransfer("there is no path for these dates")
    if np.linalg.norm(dv) < 0.01:
        dv = np.array([0.01, 0.0, 0.0])
    node, a = _solve(held, start, Node(when, tuple(dv), 0, AUTO), target, arrive)
    return Plan(Window(when, arrive, node.magnitude, 0.0), node, a.distance, a.t, a.relative_speed)

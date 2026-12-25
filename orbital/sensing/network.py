"""The sensing clock: every SENSE seconds, who sees whom, who can talk to whom, and what command learns.

Each side fuses reports at its command post: mission control's ground stations for side 0, its first
surviving ship for any other. A report counts only if a route to command exists, and command knows it only
after the signal has travelled there. Ships work from the picture command sends back, again after a delay.
"""
import math
from typing import NamedTuple

import numpy as np
from numba import njit

from ..universe.bodies import body_axes
from . import columns as K
from . import links as L
from . import tracking as TK
from .columns import SENSE
from .detect import C, FIELD, STARE, look
from .tracking import BEARING, TRACKED, UNSEEN  # noqa: F401  (part of this module's interface)

SIDES = 2
HISTORY = 48             # past versions of a track kept while newer ones are still on their way
QUICK = 2.0              # s between looks at targets already being followed while weapons are in use
SETTLED_EVERY = 10       # a well-known target is looked at every 10th tick
SMALL = 5.0              # m^2 on radar below which a contact is no ship
OBSERVERS = 3            # best observers used per target and tick
STATIONS = ((35.3, -116.9), (40.4, -4.2), (-35.4, 149.0))  # latitude, longitude: the real deep-space sites
STATION_NAMES = ("Goldstone", "Madrid", "Canberra")


@njit(cache=True, nogil=True)
def _normal(seed, a, b, c):
    """A normal deviate that depends only on its arguments, so results never depend on how time is sliced."""
    out = np.empty(2)
    x = np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(a) * np.uint64(0xBF58476D1CE4E5B9) \
        + np.uint64(b) * np.uint64(0x94D049BB133111EB) + np.uint64(c) * np.uint64(0xD6E8FEB86659FD93)
    for i in range(2):
        x += np.uint64(0x9E3779B97F4A7C15)
        z = x
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        out[i] = (float(z >> np.uint64(11)) + 0.5) / 9007199254740992.0
    return math.sqrt(-2 * math.log(out[0])) * math.cos(2 * math.pi * out[1])


@njit(cache=True, nogil=True)
def _sight(rows, bodies, radii, out):
    n = rows.shape[0]
    for a in range(n):
        out[a, a] = False
        for b in range(a):
            ok = rows[a, K.T] == rows[a, K.T] and rows[b, K.T] == rows[b, K.T]
            out[a, b] = out[b, a] = ok and L.clear(bodies, radii, rows[a, K.X:K.X + 3], rows[b, K.X:K.X + 3])


@njit(cache=True, nogil=True)
def _command(side, rows, s, n):
    """Node where a side's reports are fused, or -1."""
    if s == 0:
        return n
    for i in range(n):
        if side[i] == s and rows[i, K.T] == rows[i, K.T] and (rows[i, K.RADIO_ON] > 0 or rows[i, K.LASER_D] > 0):
            return i
    return -1


@njit(cache=True, nogil=True)
def _bodies_at(env, t, out):
    for j in range(out.shape[0]):
        out[j, 0], out[j, 1], out[j, 2] = TK.body_position(env.eph, j, t)


@njit(cache=True, nogil=True)
def _in_view(rows, ids, side, sight, tracks, s, a, u):
    """Whether direction u is in the field of view of ship a while it stares at something it follows."""
    for c in range(rows.shape[0]):
        if side[c] != s and sight[a, c] and tracks[s, ids[c], TK.STATUS] > 0:
            d = rows[c, K.X:K.X + 3] - rows[a, K.X:K.X + 3]
            if (d * u).sum() > math.cos(FIELD / 2) * math.sqrt((d * d).sum()):
                return True
    return False


@njit(cache=True, nogil=True)
def _observe_side(env, s, hub, rows, ids, side, sight, bodies, delay, t, tick, tracks, looks, past, marks, seed, quick):
    n = rows.shape[0]
    followed = 0
    for b in range(n):
        followed += side[b] != s and rows[b, K.T] == rows[b, K.T] and tracks[s, ids[b], TK.STATUS] > 0
    share = min(1.0, QUICK / (STARE * max(followed, 1))) if quick else 1.0  # quick looks divide their time
    found, best, use = np.empty((n, 7)), np.empty(n), np.empty(n, dtype=np.int64)
    sun = np.empty((n, 3))
    for i in range(n):
        d = bodies[0] - rows[i, K.X:K.X + 3]
        sun[i] = d / math.sqrt((d * d).sum())
    for b in range(n):
        if side[b] == s or rows[b, K.T] != rows[b, K.T]:
            continue
        trk = tracks[s, ids[b]]
        if trk[TK.STATUS] == TRACKED and t > trk[TK.KEEN] and tick % SETTLED_EVERY and not quick:
            continue
        soonest = np.inf
        for a in range(n):
            best[a] = np.inf
            if side[a] != s or not sight[a, b] or not delay[a, hub] < np.inf:
                continue
            d = rows[b, K.X:K.X + 3] - rows[a, K.X:K.X + 3]
            R = max(math.sqrt((d * d).sum()), 1.0)
            following = share if trk[TK.STATUS] > 0 else 0.0
            if quick and not following:
                if not _in_view(rows, ids, side, sight, tracks, s, a, d / R):
                    continue
                following = share
            noise = 0.0
            if rows[a, K.RADAR_P] > 0:
                inside, outside = L.jamming_at(rows, side, sight, a, d / R, 0.01)
                area = math.pi / 4 * rows[a, K.RADAR_D] ** 2 * 0.6
                noise = area * (inside + 1e-3 * outside)
            full = L.behind(bodies, env.radius, rows[a, K.X:K.X + 3], rows[b, K.X:K.X + 3])
            if look(rows[a], rows[b], following, 1.0 if full else 0.0, sun[a], sun[b], noise, found[a]):
                best[a] = found[a, 0] * R * (0.01 if found[a, 1] > 0 else 1.0)
                soonest = min(soonest, delay[a, hub])
        used = 0
        for _ in range(OBSERVERS):
            a = int(np.argmin(best))
            if best[a] == np.inf:
                break
            best[a] = np.inf
            if delay[a, hub] <= soonest + SENSE:
                use[used] = a
                used += 1
        if not used:
            continue
        m, late, seen_by = np.empty(TK.M_WIDTH), 0.0, np.zeros(6)
        for k in range(used):
            a = use[k]
            o, v = rows[a, K.X:K.X + 3], rows[a, K.VX:K.VX + 3]
            vb = rows[b, K.VX:K.VX + 3]
            d = rows[b, K.X:K.X + 3] - o
            d = d - vb * (math.sqrt((d * d).sum()) / C)  # we see where it was when the light left
            R = math.sqrt((d * d).sum())
            u = d / R
            e = np.zeros(3)
            e[np.argmin(np.abs(u))] = 1.0
            e1 = np.cross(u, e)
            e1 /= math.sqrt((e1 * e1).sum())
            e2 = np.cross(u, e1)
            who = ids[a] * 1000003 + ids[b]
            sigma = found[a, 0]
            seen = u + sigma * _normal(seed, who, tick, 0) * e1 + sigma * _normal(seed, who, tick, 1) * e2
            m[TK.M_T], m[TK.M_O:TK.M_O + 3], m[TK.M_V:TK.M_V + 3] = t, o, v
            m[TK.M_D:TK.M_D + 3] = seen / math.sqrt((seen * seen).sum())
            m[TK.M_SIGMA], m[TK.M_SR], m[TK.M_SS] = sigma, found[a, 1], found[a, 2]
            m[TK.M_RANGE] = m[TK.M_SPEED] = 0.0
            if found[a, 1] > 0:
                m[TK.M_RANGE] = R + found[a, 1] * _normal(seed, who, tick, 2)
                m[TK.M_SPEED] = (u * (vb - v)).sum() + found[a, 2] * _normal(seed, who, tick, 3)
            m[TK.M_DELAY], m[TK.M_SOURCE], m[TK.M_KINDS] = delay[a, hub], ids[a], found[a, 3]
            m[TK.M_IR], m[TK.M_RES], m[TK.M_AREA] = found[a, 4], found[a, 5], found[a, 6]
            TK.observe(env, trk, looks[s, ids[b]], m)
            late = max(late, delay[a, hub])
            seen_by[2 * k], seen_by[2 * k + 1] = ids[a], found[a, 3]
        trk[TK.BY:TK.BY + 6] = seen_by
        trk[TK.KNOWN] = max(trk[TK.KNOWN], t + late)
        # Keep dated versions, spaced so that the ones still in transit always fit.
        if t >= trk[TK.PUSHED] + late / (HISTORY / 2) or trk[TK.STATUS] == BEARING and trk[TK.COUNT] <= 1:
            trk[TK.PUSHED] = t
            past[s, ids[b], marks[s, ids[b]] % HISTORY] = trk
            marks[s, ids[b]] += 1


@njit(cache=True, nogil=True)
def _run(env, times, first, ship_rows, ids, side, stations, up, tracks, looks, past, marks, seed, down, upward, command, quick=False):
    """All ticks in `times`. Returns the delays between nodes at the last one. down[k, i] is the delay from ship i to its command, upward[k, i] the way back."""
    n, m = ship_rows.shape[1], stations.shape[1]
    N = n + m
    sight, bodies = np.empty((n, n), dtype=np.bool_), np.empty((env.gm.shape[0], 3))
    medium, rate, delay, step = np.empty((N, N), dtype=np.int64), np.empty((N, N)), np.empty((N, N)), np.empty((N, N), dtype=np.int64)
    for k in range(times.shape[0]):
        rows, t = ship_rows[k], times[k]
        _bodies_at(env, t, bodies)
        _sight(rows, bodies, env.radius, sight)
        L.network(rows, side, stations[k], up[k], bodies, env.radius, sight, medium, rate, delay)
        L.routes(delay, step)
        down[k], upward[k] = np.inf, np.inf
        for s in range(SIDES):
            hub = _command(side, rows, s, n)
            command[k, s] = hub
            if hub < 0 or hub >= N:
                continue
            for i in range(n):
                if side[i] == s:
                    down[k, i], upward[k, i] = delay[i, hub], delay[hub, i]
            _observe_side(env, s, hub, rows, ids, side, sight, bodies, delay, t, first + k, tracks, looks, past, marks, seed, quick)
    return delay


class Link(NamedTuple):
    medium: str
    rate: float     # bit/s
    delay: float    # s, light time plus sending a short message


class Links(NamedTuple):
    """The communications picture at one instant. Nodes are ships in world order, then ground stations."""
    t: float
    ids: list
    names: list
    positions: np.ndarray
    medium: np.ndarray
    rate: np.ndarray
    direct: np.ndarray
    delay: np.ndarray
    step: np.ndarray
    commands: tuple

    def route(self, a, b):
        """Node indices along the quickest route, or None."""
        if a < 0 or b < 0 or not math.isfinite(self.delay[a, b]):
            return None
        out = [a]
        while out[-1] != b:
            out.append(int(self.step[out[-1], b]))
        return out


class Contact(NamedTuple):
    """What a side believes about a ship that is not its own."""
    id: int
    label: str
    status: int
    t_seen: float           # time of the last observation used
    t_known: float          # when command received it
    t_known_here: float     # when the asking node did
    age: float              # s since the last observation
    delay: float            # s from observation to the asking node
    first: float
    n: int
    kinds: int              # sensor bits of the last observation
    observers: list         # (craft id, sensor bits) of every ship that made it, best first
    intensity: float        # infrared W/sr, if measured
    t_manoeuvre: float
    origin: np.ndarray      # where the last look was made from, and its direction
    direction: np.ndarray
    ref: int
    r: np.ndarray           # estimated barycentric state now (TRACKED only)
    v: np.ndarray
    relative: np.ndarray    # the same relative to body `ref`
    P: np.ndarray
    area: float             # m^2 seen by radar, 0 if never measured

    @property
    def small(self):
        """Shell, missile or debris size, by radar."""
        return 0 < self.area < SMALL

    @property
    def sigma(self):
        """Typical position error, m (one standard deviation along the worst axis)."""
        return math.sqrt(max(np.linalg.eigvalsh(self.P[:3, :3])[-1], 0.0)) if self.status == TRACKED else math.inf


class Network:
    def __init__(self, world, seed=1):
        self.world, self.seed = world, seed
        self.next = math.ceil(world.t / SENSE)     # index of the next tick
        self.tracks = np.zeros((SIDES, 0, TK.WIDTH))
        self.looks = np.zeros((SIDES, 0, TK.KEPT, TK.M_WIDTH))
        self.past = np.zeros((SIDES, 0, HISTORY, TK.WIDTH))
        self.marks = np.zeros((SIDES, 0), dtype=np.int64)
        self._live = {}

    def reserve(self, top):
        """Make room for craft ids up to `top`."""
        have = self.marks.shape[1]
        if top >= have:
            for name in ("tracks", "looks", "past", "marks"):
                old = getattr(self, name)
                new = np.zeros((SIDES, max(top + 1, 2 * have, 16)) + old.shape[2:], dtype=old.dtype)
                new[:, :have] = old
                setattr(self, name, new)
            self.tracks[:, have:, TK.PUSHED] = -1e30

    def forget(self, cid):
        """Drop everything about an object that no longer exists."""
        for a in (self.tracks, self.looks, self.past, self.marks):
            a[:, cid] = 0
        self.tracks[:, cid, TK.PUSHED] = -1e30

    # --- running ---------------------------------------------------------------
    def _stations(self, times):
        """(positions, verticals) of the ground stations at each time."""
        w = self.world
        body, home = w.system.bodies[w.home], w.home
        lat, lon = np.radians(np.array(STATIONS)).T
        fixed = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
        x, _, z = body_axes(body, 0.0, w.system.epoch_jd)
        a = body.spin_rate * np.asarray(times, float)[:, None]
        X = np.cos(a) * x + np.sin(a) * np.cross(z, x)
        axes = np.stack([X, np.cross(z, X), np.broadcast_to(z, X.shape)], 1)
        up = np.einsum("ij,kjl->kil", fixed, axes)
        centre = w.ephemeris.track(home, times)
        return centre[:, None, :] + body.radius * up, up

    def process(self, t):
        """Run every tick up to `t`. Returns (tick times, delays ship to command, delays command to ship)."""
        w = self.world
        last = math.floor(t / SENSE)
        if last < self.next:
            return np.empty(0), None, None
        times = np.arange(self.next, last + 1) * SENSE
        n = len(w.craft)
        rows = np.full((len(times), n, K.SIZE), np.nan)
        for i, c in enumerate(w.craft):
            got = c.take_samples()
            if len(got):
                k = np.rint(got[:, K.T] / SENSE).astype(int) - self.next
                keep = k >= 0
                rows[k[keep], i] = got[keep]
        ids = np.array([c.id for c in w.craft], dtype=np.int64)
        side = np.array([c.side for c in w.craft], dtype=np.int64)
        stations, up = self._stations(times)
        down, upward = np.empty((len(times), n)), np.empty((len(times), n))
        command = np.empty((len(times), SIDES), dtype=np.int64)
        if n:
            _run(w.field.covering(t), times, self.next, rows, ids, side, stations, up, self.tracks, self.looks, self.past,
                 self.marks, self.seed, down, upward, command)
        self.next = last + 1
        return times, down, upward

    def quick(self, t):
        """An extra look, between ticks, at what is being followed. Returns the delay between every two nodes."""
        w, n = self.world, len(self.world.craft)
        rows = np.full((1, n, K.SIZE), np.nan)
        for i, c in enumerate(w.craft):
            if not c.destroyed:
                rows[0, i] = c.signature(t)
        ids = np.array([c.id for c in w.craft], dtype=np.int64)
        side = np.array([c.side for c in w.craft], dtype=np.int64)
        stations, up = self._stations([t])
        waste = np.empty((1, n)), np.empty((1, n)), np.empty((1, SIDES), dtype=np.int64)
        return _run(w.field.covering(t), np.array([float(t)]), 10 ** 9 + int(t), rows, ids, side, stations, up, self.tracks, self.looks,
                    self.past, self.marks, self.seed, *waste, True)

    # --- the picture right now ---------------------------------------------------
    def links(self, believed=False):
        """Links and routes at the present instant: as they are, or as each ship's owner `believed` them to be."""
        w = self.world
        t = w.t
        key = (t, tuple((c.id, c.revision, c.silent) for c in w.craft))
        if self._live.get(believed, (None,))[0] == key:
            return self._live[believed][1]
        ships = [w.view_of(c) for c in w.craft] if believed else w.craft
        n, m = len(w.craft), len(STATIONS)
        rows = np.full((n, K.SIZE), np.nan)
        for i, c in enumerate(ships):
            if not c.destroyed:
                rows[i] = c.signature(t)
        side = np.array([c.side for c in w.craft], dtype=np.int64)
        stations, up = self._stations([t])
        env, N = w.field.covering(t), n + m
        bodies, sight = np.empty((len(w.system), 3)), np.empty((n, n), dtype=np.bool_)
        medium, rate, direct, step = np.empty((N, N), dtype=np.int64), np.empty((N, N)), np.empty((N, N)), np.empty((N, N), dtype=np.int64)
        _bodies_at(env, t, bodies)
        _sight(rows, bodies, env.radius, sight)
        L.network(rows, side, stations[0], up[0], bodies, env.radius, sight, medium, rate, direct)
        delay = direct.copy()
        L.routes(delay, step)
        home = w.system.names[w.home]
        names = [c.name for c in w.craft] + [n if home == "Earth" else f"{home} station {k + 1}" for k, n in enumerate(STATION_NAMES)]
        out = Links(t, [c.id for c in w.craft], names, np.vstack([rows[:, K.X:K.X + 3], stations[0]]), medium, rate, direct, delay, step,
                    tuple(_command(side, rows, s, n) for s in range(SIDES)))
        self._live[believed] = key, out
        return out

    def link(self, a, b):
        """Direct link from craft a to craft b now, or None."""
        p = self.links()
        i, j = p.ids.index(a.id), p.ids.index(b.id)
        if p.medium[i, j] == L.NONE:
            return None
        return Link(L.MEDIA[p.medium[i, j]], float(p.rate[i, j]), float(p.direct[i, j]))

    # --- contacts --------------------------------------------------------------------
    def contacts(self, side, t, cutoff=None, lag=0.0):
        """Contacts as known by `t`. A node that is `lag` behind command only has what was sent by `cutoff`."""
        cutoff, out = t if cutoff is None else cutoff, []
        env = self.world.field.covering(t)
        for i in np.flatnonzero(self.marks[side]):
            versions = [self.tracks[side, i]] + [self.past[side, i, k % HISTORY] for k in
                                                 range(self.marks[side, i] - 1, max(-1, self.marks[side, i] - HISTORY - 1), -1)]
            trk = next((x for x in versions if x[TK.KNOWN] <= cutoff), None)
            if trk is None or trk[TK.STATUS] == UNSEEN:
                continue
            ref = int(trk[TK.REF])
            r = v = rel = np.full(3, np.nan)
            y, P = np.full(6, np.nan), np.full((6, 6), np.nan)
            if trk[TK.STATUS] == TRACKED:
                TK.forecast(env, trk, t, y, P)
                pos, vel = self.world.ephemeris.states(t)
                r, v = y[:3] + pos[ref], y[3:] + vel[ref]
            label = f"Contact {i}" + (" (small)" if 0 < trk[TK.AREA] < SMALL else "")
            if trk[TK.RESOLVED]:
                label = next((f"{c.design.name} class ({i})" for c in self.world.craft if c.id == i), label)
            seen, known = trk[TK.TIME], trk[TK.KNOWN]
            out.append(Contact(int(i), label, int(trk[TK.STATUS]), seen, known, known + lag, t - seen, known + lag - seen,
                               trk[TK.FIRST], int(trk[TK.COUNT]), int(trk[TK.KINDS]),
                               [(int(a), int(b)) for a, b in trk[TK.BY:TK.BY + 6].reshape(3, 2) if a], trk[TK.INTENSITY],
                               trk[TK.MANOEUVRE], trk[TK.OX:TK.OX + 3].copy(), trk[TK.DX:TK.DX + 3].copy(), ref, r, v, y, P, float(trk[TK.AREA])))
        return out

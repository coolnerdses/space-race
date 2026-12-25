"""Electrical and thermal state of a ship's parts, stepped inside the compiled flight loop.

Every part has a temperature, a health and a reason for being off (if it is). Energy goes from
sunlight, reactors and engines, through loads and the battery, into heat, and leaves only as
radiation or exhaust. The step runs on the ship's own fixed clock (TICK), never per frame, so
results do not depend on time warp. Assumptions are listed in docs/PHYSICS.md.
"""
import math
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from numba import njit

from ..constants import AU, SOLAR_CONSTANT
from ..physics.ephemeris import body_position, body_velocity
from ..physics.propagator import IMPACT, REF, T0, T1, Y0, Y1, _commit, orbital_to_inertial
from ..physics.shadow import sunlight
from ..sensing import columns as K
from ..sensing.detect import ir_share

SIGMA = 5.670374419e-8
TICK = 60.0              # s between engineering updates
HEAT_CAPACITY = 900.0    # J/kg/K, aluminium structure
EMISSIVITY = 0.85        # radiators and other bare surfaces
INSULATED = 0.03         # effective emissivity through multi-layer insulation
CHARGE_EFFICIENCY = 0.95
CHARGE_TIME = 7200.0     # s, fastest full charge
MIN_THROTTLE = 0.1       # electric engines cannot run below this
ENGINE_HEAT = 1e-3       # share of a rocket's jet power that ends up in its structure
WORKS = 0.5              # a machine stops working below this health

OK, BROKEN, HOT, COLD, UNPOWERED, OFF = range(6)
REASONS = ("working", "broken", "too hot", "too cold", "no power", "switched off")
# kind: (coldest, hottest) working temperature and where heat starts doing damage, K
LIMITS = {"computer": (243, 333, 400), "radio": (243, 343, 400), "module": (253, 323, 400), "wheels": (243, 343, 420),
          "battery": (243, 328, 400), "electric": (0, 650, 900), "rocket": (0, 1400, 1700), "reactor": (0, 1400, 1600),
          "optical": (233, 323, 400), "infrared": (233, 323, 400), "radar": (233, 343, 420), "listener": (233, 343, 420),
          "laser": (233, 323, 400), "jammer": (233, 343, 420), "solar": (0, 420, 500), "tank": (0, 1e9, 600), "rcs": (0, 1e9, 600),
          "railgun": (200, 800, 1000), "gun": (200, 700, 900), "launcher": (200, 343, 420), "beam": (233, 360, 420)}
MACHINES = ("computer", "radio", "module", "wheels", "engine", "reactor", "rcs",
            "optical", "infrared", "radar", "listener", "laser", "jammer",
            "railgun", "gun", "launcher", "beam")
SWITCHED = ("radar", "jammer")                       # give the ship away or cost much power, so off until ordered
EQUIPMENT = {"optical": K.OPTICAL, "infrared": K.INFRARED, "radar": K.RADAR_D, "listener": K.LISTENER, "radio": K.DISH,
             "antenna": K.DISH, "laser": K.LASER_D, "jammer": K.JAM_P}
# Share of jet power radiated by the exhaust in the 4-12 um band
PLUME = {"chemical": 5e-3, "nuclear thermal": 5e-4, "ion": 1e-4, "hall": 1e-4}
PRIORITY = {"computer": 0, "wheels": 1, "radio": 2}  # everything else goes first
SHED_AT = np.array([0.0, 0.1, 0.2, 0.4])             # battery charge at which each priority is cut off
RESTORE = 0.1                                        # extra charge needed before it comes back

# Scalars in the state vector X
LAST, CHARGE, THROTTLE, BURNING, LIGHT, FLUX, GEN, USED, BATTERY_POWER = range(9)
SOLAR, REACTOR, ENGINE, RADIATED, JET, HITS = range(9, 15)  # energy ledger, J
XSIZE = 15


class Layout(NamedTuple):
    """Constants of a design, one entry per part unless noted. Nodes n and n+1 are the coolant loops."""
    capacity: np.ndarray    # J/K, n+2 entries
    limits: np.ndarray      # (cold, hot, damage)
    machine: np.ndarray     # stops working at half health rather than at zero
    load: np.ndarray
    priority: np.ndarray
    emit: np.ndarray        # emissivity * area
    absorb: np.ndarray      # absorptivity * projected area
    scaled: np.ndarray      # emission, absorption and coolant flow shrink with damage
    loop: np.ndarray        # node index of its coolant loop, or -1
    loop_g: np.ndarray      # W/K
    radiator: np.ndarray
    frame: int              # part everything is bolted to
    frame_g: np.ndarray     # W/K conducted to it
    cells: np.ndarray       # efficiency * area of solar arrays
    reactor: np.ndarray     # electrical output, W
    reactor_eff: np.ndarray
    battery: np.ndarray     # J
    electric: np.ndarray    # electric engine demand, W
    electric_eff: np.ndarray
    rocket: np.ndarray      # jet power of thermal rockets, W
    equipment: np.ndarray   # column of the signature row a sensor or antenna fills, or -1
    aperture: np.ndarray
    tx: np.ndarray
    plume: np.ndarray       # W/sr from its exhaust at full thrust, in the infrared band
    front: np.ndarray       # silhouette from ahead and from the side, m^2 (solar arrays separate)
    side: np.ndarray
    face: np.ndarray
    shunt: int              # node where unused reactor power is burned off


def _limits(p):
    key = p.kind if p.kind != "engine" else "electric" if p.electric else "rocket"
    return LIMITS.get(key, (0, 1e9, 900))


@lru_cache(maxsize=None)
def layout(design):
    ps, n = design.parts, len(design.parts)
    arr = lambda f: np.array([float(f(p)) for p in ps])
    radiators = [p for p in ps if p.kind == "radiator"]
    hot = any(p.loop == "hot" for p in radiators)
    reactors = [p for p in ps if p.kind == "reactor"]
    waste = sum(p.power / p.efficiency for p in reactors) + sum(p.power * (1 - p.efficiency) for p in ps if p.electric)

    def loop(p):
        if p.kind == "radiator":
            return p.loop == "hot"
        if p.kind == "reactor" or p.electric:
            return hot
        return False if p.load or p.kind in ("battery", "structure", "antenna") else -1

    def conductance(p):  # coolant plumbing is sized for the part it cools
        if p.kind == "radiator":
            return 40.0 * p.area
        if p.kind == "reactor":
            return p.power * (1 / p.efficiency - 1) / 700
        if p.electric:
            return p.power * (1 - p.efficiency) / 100
        return max(5.0, (p.load + (1 - CHARGE_EFFICIENCY) * p.energy / CHARGE_TIME) / 8, p.mass * 0.02 if p.kind == "structure" else 0.0)

    def emit(p):
        if p.kind == "radiator":
            return EMISSIVITY * p.area
        if p.kind == "solar":
            return EMISSIVITY * 2 * p.area
        return (EMISSIVITY if p.kind in ("engine", "slug") else INSULATED) * p.surface

    def absorb(p):
        if p.kind == "solar":
            return 0.9 * p.area
        if p.kind == "radiator":
            return 0.1 * p.area / 4
        return (0.3 if p.kind == "engine" else 0.015) * p.surface / 4

    frames = [i for i, p in enumerate(ps) if p.kind == "structure"]
    frame = max(frames, key=lambda i: ps[i].mass) if frames else 0
    loops = [-1 if loop(p) == -1 else n + int(loop(p)) for p in ps]
    return Layout(
        np.append(arr(lambda p: max(p.mass, 1.0) * HEAT_CAPACITY), [max(2e4, 20 * design.bus_power), max(2e4, 2.5 * waste)]),
        np.array([_limits(p) for p in ps], float), arr(lambda p: p.kind in MACHINES), arr(lambda p: p.load),
        np.array([PRIORITY.get(p.kind, 3) for p in ps]), arr(emit), arr(absorb),
        arr(lambda p: p.kind in ("solar", "radiator")), np.array(loops), arr(conductance),
        arr(lambda p: p.kind == "radiator"), frame,
        np.array([0.0 if i == frame or p.kind in ("solar", "radiator") else 1.0 for i, p in enumerate(ps)]),
        arr(lambda p: p.area * p.efficiency if p.kind == "solar" else 0), arr(lambda p: p.power if p.kind == "reactor" else 0),
        arr(lambda p: p.efficiency if p.kind == "reactor" else 1), arr(lambda p: p.energy),
        arr(lambda p: p.power if p.electric else 0), arr(lambda p: p.efficiency if p.electric else 1),
        arr(lambda p: p.thrust * p.isp * 9.80665 / 2 if p.kind == "engine" and not p.electric else 0),
        np.array([EQUIPMENT.get(p.kind, -1) if p.aperture else -1 for p in ps]), arr(lambda p: p.aperture), arr(lambda p: p.tx_power),
        arr(lambda p: PLUME.get(p.engine, 0) / (4 * math.pi) * (p.power * p.efficiency if p.electric else p.thrust * p.isp * 9.80665 / 2)
            if p.kind == "engine" else 0),
        arr(lambda p: 0 if p.kind == "solar" else p.size[1] * p.size[2] * (math.pi / 4 if p.shape == "cylinder" else 1)),
        arr(lambda p: 0 if p.kind == "solar" else p.size[0] * (p.size[1] + p.size[2]) / 2),
        arr(lambda p: p.area if p.kind == "solar" else 0),
        n + 1 if hot else (n if radiators else frame))


@njit(cache=True, nogil=True)
def _supply(L, health, why, X):
    """(generating power, usable battery capacity) right now."""
    gen = cap = 0.0
    for i in range(health.shape[0]):
        if why[i] == OK:
            gen += health[i] * (L.cells[i] * X[FLUX] * X[LIGHT] + L.reactor[i])
            cap += health[i] * L.battery[i]
    return gen, cap


@njit(cache=True, nogil=True)
def _assess(L, T, health, why, X, switch):
    """Decide what works, share out power, and set the electric throttle. Returns True if anything changed."""
    n, changed = health.shape[0], False
    cooled = False
    for i in range(n):
        cooled |= L.radiator[i] > 0 and health[i] > 0 and L.loop[i] == L.shunt
    was_shed = np.zeros(4, dtype=np.bool_)
    before = why.copy()
    for i in range(n):
        cold, hot, _ = L.limits[i]
        if why[i] == UNPOWERED:
            was_shed[L.priority[i]] = True
        margin = 200.0 if L.reactor[i] > 0 else 5.0
        if health[i] <= 0 or (L.machine[i] and health[i] < WORKS):
            why[i] = BROKEN
        elif switch[i] == 0:
            why[i] = OFF
        elif T[i] > hot or (before[i] == HOT and (T[i] > hot - margin or (L.reactor[i] > 0 and not cooled))):
            why[i] = HOT  # a tripped reactor restarts only once cool, and only if it has a radiator
        elif T[i] < cold or (before[i] == COLD and T[i] < cold + 5.0):
            why[i] = COLD
        else:
            why[i] = OK
    gen, cap = _supply(L, health, why, X)
    X[GEN] = gen
    charge = X[CHARGE] / cap if cap > 0 else -1.0
    total = 0.0
    for level in range(4):
        want = 0.0
        for i in range(n):
            if why[i] == OK and L.priority[i] == level:
                want += L.load[i]
        if want == 0.0:
            continue
        limit = SHED_AT[level] + (RESTORE if was_shed[level] else 0.0)
        if total + want > gen and charge <= limit:
            for i in range(n):
                if why[i] == OK and L.priority[i] == level and L.load[i] > 0:
                    why[i] = UNPOWERED
        else:
            total += want
    demand = 0.0
    for i in range(n):
        changed |= why[i] != before[i]
        if why[i] == OK:
            demand += L.electric[i]
    throttle = 1.0
    if demand > 0:  # engines run on spare generation only, after a share for recharging
        spare = max(0.0, gen - total)
        spare -= min(0.5 * spare, max(0.0, cap - X[CHARGE]) / 3600.0, cap / CHARGE_TIME)
        throttle = min(1.0, math.floor(100.0 * spare / demand + 1e-9) / 100.0)
        if throttle < MIN_THROTTLE:
            throttle = 0.0
    changed |= X[BURNING] > 0 and throttle != X[THROTTLE]
    X[THROTTLE] = throttle
    return changed


@njit(cache=True, nogil=True)
def _valve(T, regulated):
    """Coolant flow fraction and its slope. The electronics loop bypasses its radiator when cold."""
    if not regulated:
        return 1.0, 0.0
    x = (T - 278.0) / 10.0
    return (0.02, 0.0) if x < 0.02 else (1.0, 0.0) if x > 1.0 else (x, 0.1)


@njit(cache=True, nogil=True)
def _solve(A, b):
    """Gaussian elimination; the thermal matrix is diagonally dominant, so no pivoting."""
    n = b.shape[0]
    for k in range(n):
        for i in range(k + 1, n):
            if A[i, k] != 0.0:
                f = A[i, k] / A[k, k]
                for j in range(k, n):
                    A[i, j] -= f * A[k, j]
                b[i] -= f * b[k]
    for k in range(n - 1, -1, -1):
        for j in range(k + 1, n):
            b[k] -= A[k, j] * b[j]
        b[k] /= A[k, k]


@njit(cache=True, nogil=True)
def _integrate(L, T, health, why, X, dt):
    """Move energy for `dt` seconds with a linearly implicit step that balances exactly."""
    n = health.shape[0]
    m = n + 2
    q = np.zeros(m)
    sun = X[FLUX] * X[LIGHT]
    # --- electricity ---
    gen, cap = _supply(L, health, why, X)
    loads = thrusters = 0.0
    burning = X[BURNING] > 0
    for i in range(n):
        if why[i] == OK:
            loads += L.load[i]
            if burning:
                thrusters += X[THROTTLE] * L.electric[i]
    need, met, used = loads + thrusters, 1.0, 0.0
    if need > gen:
        drawn = min(need - gen, X[CHARGE] / dt)
        X[CHARGE] = max(0.0, X[CHARGE] - drawn * dt)
        met, used, X[BATTERY_POWER] = (gen + drawn) / need, gen, -drawn
    else:
        p = min(gen - need, max(0.0, cap - X[CHARGE]) / (CHARGE_EFFICIENCY * dt), cap / CHARGE_TIME)
        X[CHARGE] += CHARGE_EFFICIENCY * p * dt
        used, X[BATTERY_POWER] = need + p, p
        for i in range(n):
            if cap > 0 and why[i] == OK:
                q[i] += (1 - CHARGE_EFFICIENCY) * p * health[i] * L.battery[i] / cap
    X[USED] = need * met
    solar_gen = 0.0
    for i in range(n):
        if why[i] == OK:
            solar_gen += health[i] * L.cells[i] * sun
    from_sun = min(used, solar_gen)
    # --- heat put into each part ---
    for i in range(n):
        size = health[i] if L.scaled[i] else 1.0
        light = L.absorb[i] * size * sun
        X[SOLAR] += light * dt
        q[i] += light
        if why[i] != OK:
            continue
        q[i] += L.load[i] * met
        if L.cells[i] > 0 and solar_gen > 0:
            q[i] -= from_sun * health[i] * L.cells[i] * sun / solar_gen
        if L.reactor[i] > 0:  # constant power; what nobody uses is burned off in the coolant loop
            heat, electric = health[i] * L.reactor[i] / L.reactor_eff[i], health[i] * L.reactor[i]
            X[REACTOR] += heat * dt
            q[i] += heat - electric
            q[L.shunt] += electric - (used - from_sun) * electric / max(gen - solar_gen, 1e-30)
        if burning and L.electric[i] > 0:
            p = X[THROTTLE] * L.electric[i] * met
            q[i] += p * (1 - L.electric_eff[i])
            X[JET] += p * L.electric_eff[i] * dt
        if burning and L.rocket[i] > 0:
            q[i] += ENGINE_HEAT * L.rocket[i]
            X[ENGINE] += (1 + ENGINE_HEAT) * L.rocket[i] * dt
            X[JET] += L.rocket[i] * dt
    # --- conduction, coolant and radiation ---
    A = np.zeros((m, m))
    for i in range(m):
        A[i, i] = L.capacity[i] / dt
    out = 0.0
    for i in range(n):
        size = health[i] if L.scaled[i] else 1.0
        e = SIGMA * L.emit[i] * size * T[i] ** 3
        q[i] -= e * T[i]
        A[i, i] += 4 * e
        g = L.frame_g[i]
        if g > 0:
            f, flow = L.frame, g * (T[i] - T[L.frame])
            q[i] -= flow
            q[f] += flow
            A[i, i] += g
            A[f, f] += g
            A[i, f] -= g
            A[f, i] -= g
        k = L.loop[i]
        if k >= 0:
            g = L.loop_g[i] * size
            slope = g
            if L.radiator[i]:
                v, dv = _valve(T[k], k == n)
                slope = g * max(0.02, v + dv * (T[k] - T[i]))
                g *= v
            flow = g * (T[k] - T[i])
            q[i] += flow
            q[k] -= flow
            A[i, i] += g
            A[k, k] += slope
            A[i, k] -= slope
            A[k, i] -= g
    _solve(A, q)
    for i in range(n):
        e = SIGMA * L.emit[i] * (health[i] if L.scaled[i] else 1.0) * T[i] ** 3
        out += e * (T[i] + 4 * q[i])
    X[RADIATED] += out * dt
    hurt = False
    for i in range(m):
        T[i] = max(2.7, T[i] + q[i])
        if i < n and T[i] > L.limits[i, 2] and health[i] > 0:
            old = health[i]
            health[i] = max(0.0, old - dt / 300.0 * (T[i] / L.limits[i, 2] - 1.0) - dt / 36000.0)
            hurt |= math.ceil(old * 4) != math.ceil(health[i] * 4)
    return hurt


@njit(cache=True, nogil=True)
def _look(env, X, ref, t, r):
    """Update sunlight for a ship at `r` from body `ref`."""
    ax, ay, az = body_position(env.eph, ref, t)
    bx, by, bz = body_position(env.eph, 0, t)
    d2 = (ax + r[0] - bx) ** 2 + (ay + r[1] - by) ** 2 + (az + r[2] - bz) ** 2
    X[FLUX] = SOLAR_CONSTANT * AU * AU / d2
    X[LIGHT] = sunlight(env, ref, t, r)


@njit(cache=True, nogil=True)
def _update(env, L, T, health, why, X, switch, ref, t, r):
    _look(env, X, ref, t, r)
    hurt = False
    if t > X[LAST]:
        hurt = _integrate(L, T, health, why, X, t - X[LAST])
        X[LAST] = t
    return _assess(L, T, health, why, X, switch) or hurt


@njit(cache=True, nogil=True)
def _sample(env, L, T, health, why, X, aim, ref, t, r, v, out):
    """Describe how the ship looks and what equipment it has working, for the sensing code."""
    out[:] = 0.0
    a, b, c = body_position(env.eph, ref, t)
    d, e, f = body_velocity(env.eph, ref, t)
    out[K.T], out[K.X], out[K.Y], out[K.Z] = t, a + r[0], b + r[1], c + r[2]
    out[K.VX], out[K.VY], out[K.VZ] = d + v[0], e + v[1], f + v[2]
    frame = int(aim[3])
    out[K.STEADY] = 0.0 if frame == -2 else 1.0
    if frame == -1:
        out[K.AX:K.AX + 3] = aim[:3]
    elif frame >= 0:
        g, h, i = body_position(env.eph, frame, t)
        j, k, l = body_velocity(env.eph, frame, t)
        out[K.AX], out[K.AY], out[K.AZ] = orbital_to_inertial(
            out[K.X] - g, out[K.Y] - h, out[K.Z] - i, out[K.VX] - j, out[K.VY] - k, out[K.VZ] - l, aim[0], aim[1], aim[2])
    x, y, z = body_position(env.eph, 0, t)
    d2 = (out[K.X] - x) ** 2 + (out[K.Y] - y) ** 2 + (out[K.Z] - z) ** 2
    out[K.SUN] = SOLAR_CONSTANT * AU * AU / d2 * sunlight(env, ref, t, r)
    burning, brains, running = X[BURNING] > 0, 0, 0
    for n in range(health.shape[0]):
        if L.priority[n] == 0:
            brains, running = brains + 1, running + (why[n] == OK)
        size = health[n] if L.scaled[n] else 1.0
        if L.emit[n] * size > 0:
            out[K.IR_BODY] += SIGMA * L.emit[n] * size * T[n] ** 4 * ir_share(T[n]) / (4 * math.pi)
        out[K.FRONT] += L.front[n]
        out[K.SIDE] += L.side[n]
        out[K.PANELS] += L.face[n] * health[n]
        if why[n] != OK:
            continue
        if burning:
            out[K.IR_PLUME] += L.plume[n] * (X[THROTTLE] if L.electric[n] > 0 else 1.0)
        col = L.equipment[n]
        if col < 0:
            continue
        if col == K.JAM_P:
            out[K.JAM_P] += L.tx[n]
        else:
            out[col] = max(out[col], L.aperture[n])
            if col == K.RADAR_D:
                out[K.RADAR_P] = max(out[K.RADAR_P], L.tx[n])
            elif col == K.LASER_D:
                out[K.LASER_P] = max(out[K.LASER_P], L.tx[n])
            elif col == K.DISH and L.tx[n] > 0:
                out[K.RADIO_P], out[K.RADIO_ON] = max(out[K.RADIO_P], L.tx[n]), 1.0
    if brains and not running:  # nothing is operated without a flight computer
        out[K.OPTICAL:K.STEADY] = 0.0
    if aim[4] > 0:  # radio silence
        out[K.RADIO_P] = 0.0
    if out[K.STEADY] == 0:  # tumbling: nothing can be pointed, only the simple antennas still work
        out[K.OPTICAL] = out[K.INFRARED] = out[K.RADAR_P] = out[K.LASER_D] = out[K.DISH] = 0.0


@njit(cache=True, nogil=True)
def _fly(env, ctl, S, fixed_ref, L, T, health, why, X, switch, t, aim, sense, buffer):
    """Fly and run the ship's systems until `t`, or until something changes that may affect flight.

    Position between integration steps comes from cubic interpolation: metres of error, for shadows only.
    """
    r, v = np.empty(3), np.empty(3)
    while True:
        while min(X[LAST] + TICK, sense[0]) <= min(t, S[T1]):
            looked = sense[0] <= X[LAST] + TICK
            now, h = sense[0] if looked else X[LAST] + TICK, S[T1] - S[T0]
            s = (now - S[T0]) / h if h > 0 else 0.0
            a, b, c, d = (1 + 2 * s) * (1 - s) ** 2, s * (1 - s) ** 2 * h, s * s * (3 - 2 * s), s * s * (s - 1) * h
            for k in range(3):
                r[k] = a * S[Y0 + k] + b * S[Y0 + 3 + k] + c * S[Y1 + k] + d * S[Y1 + 3 + k]
            if looked:
                if h > 0:
                    a, b, c, d = (6 * s * s - 6 * s) / h, 3 * s * s - 4 * s + 1, (6 * s - 6 * s * s) / h, 3 * s * s - 2 * s
                    for k in range(3):
                        v[k] = a * S[Y0 + k] + b * S[Y0 + 3 + k] + c * S[Y1 + k] + d * S[Y1 + 3 + k]
                else:
                    v[:] = S[Y0 + 3:Y0 + 6]
                _sample(env, L, T, health, why, X, aim, int(S[REF]), now, r, v, buffer[int(sense[1])])
                sense[0] += K.SENSE
                sense[1] += 1
                if sense[1] == buffer.shape[0]:
                    return now, False  # full: the caller empties it and continues
                continue
            if _update(env, L, T, health, why, X, switch, int(S[REF]), now, r):
                return now, True
        if S[T1] > t or (S[IMPACT] >= 0 and S[T0] == S[T1]):
            return t, False
        _commit(env, ctl, S, fixed_ref)


class Systems:
    """State of every part of one ship."""

    def __init__(self, design, t):
        self.design, self.L = design, layout(design)
        L = self.L
        self.T = np.full(len(design.parts) + 2, float(design.start_T))
        for i, p in enumerate(design.parts):
            if p.kind == "reactor":  # ships start with their reactor running
                self.T[i] = 1050.0
            elif p.kind == "radiator" and p.loop == "hot":
                self.T[i] = self.T[-1] = 345.0
        self.health, self.why = np.ones(len(design.parts)), np.zeros(len(design.parts), dtype=np.int64)
        self.switch = np.array([p.kind not in SWITCHED for p in design.parts], dtype=np.int64)
        self.X = np.zeros(XSIZE)
        self.X[LAST], self.X[CHARGE] = t, L.battery.sum()

    def copy(self):
        c = object.__new__(Systems)
        c.design, c.L = self.design, self.L
        c.T, c.health, c.why, c.X, c.switch = (x.copy() for x in (self.T, self.health, self.why, self.X, self.switch))
        return c

    # --- running -------------------------------------------------------------
    def fly(self, trajectory, t, aim, sense, buffer):
        """Advance the trajectory together with the systems. Returns (time reached, something changed)."""
        if trajectory.impact_body is not None:
            return t, False
        return _fly(trajectory.field.covering(t), trajectory.control, trajectory.S, trajectory.fixed_ref,
                    self.L, self.T, self.health, self.why, self.X, self.switch, float(t), aim, sense, buffer)

    def sample(self, field, t, state, aim):
        """The signature row at `t` (see sensing/columns.py)."""
        out = np.empty(K.SIZE)
        _sample(field.covering(t), self.L, self.T, self.health, self.why, self.X, aim, state.ref, float(t), state.r, state.v, out)
        return out

    def sync(self, field, t, state):
        """Bring the systems exactly to `t`, between ticks, because something is about to change."""
        _update(field.covering(t), self.L, self.T, self.health, self.why, self.X, self.switch, state.ref, float(t), state.r)

    def spend(self, joules):
        """Take a pulse of energy from the batteries. Returns whether they held enough."""
        if self.X[CHARGE] < joules:
            return False
        self.X[CHARGE] -= joules
        return True

    def reduced(self, design, keep):
        """The same systems after the ship has lost every part but `keep`."""
        c = object.__new__(Systems)
        c.design, c.L = design, layout(design)
        n = len(self.design.parts)
        c.T = self.T[np.append(keep, [n, n + 1])]
        c.health, c.why, c.switch, c.X = self.health[keep], self.why[keep], self.switch[keep], self.X.copy()
        cells = self.L.battery * self.health
        c.X[CHARGE] *= cells[keep].sum() / cells.sum() if cells.sum() > 0 else 0.0
        return c

    def set_burning(self, on):
        self.X[BURNING] = float(on)

    def add_heat(self, i, joules):
        self.T[i] += joules / self.L.capacity[i]
        self.X[HITS] += joules

    # --- reading ---------------------------------------------------------------
    @property
    def on(self):
        return (self.why == OK).astype(int)

    @property
    def failed(self):
        """Parts not working for any reason other than being switched off."""
        return [i for i, w in enumerate(self.why) if w not in (OK, OFF)]

    @property
    def shed(self):
        """How many parts are switched off to save power."""
        return int((self.why == UNPOWERED).sum())

    def has(self, kind):
        """Whether a function is available. A design that lists no such part is assumed to have it built in."""
        on = [w == OK for p, w in zip(self.design.parts, self.why) if p.kind == kind]
        return any(on) if on else True

    @property
    def charge(self):
        return float(self.X[CHARGE])

    @property
    def battery_capacity(self):
        return float(sum(p.energy * h for p, h in zip(self.design.parts, self.health)))

    @property
    def charge_fraction(self):
        cap = self.battery_capacity
        return self.charge / cap if cap else 0.0

    @property
    def throttle(self):
        return float(self.X[THROTTLE])

    @property
    def light(self):
        return float(self.X[LIGHT])

    def power(self):
        """(generation available, consumption, battery charging rate), W."""
        return float(self.X[GEN]), float(self.X[USED]), float(self.X[BATTERY_POWER])

    def stored_energy(self):
        return float(self.L.capacity @ self.T) + self.charge

    def ledger(self):
        """Energy that has crossed the ship's boundary since it was created, J."""
        names = ("solar", "reactor", "engine", "radiated", "jet", "hits")
        return dict(zip(names, self.X[SOLAR:HITS + 1].tolist()))

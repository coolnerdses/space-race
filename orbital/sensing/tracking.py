"""From noisy directions to an orbit with error bars.

A new contact is only a bearing. Once there are enough looks, a least-squares fit over many trial
ranges finds the orbit that explains them. While range is still loose the fit is repeated from all stored
looks, because a filter that assumes small errors would become confidently wrong; once range is well known
an extended Kalman filter takes over. Both use
the same gravity as the ships. Nothing here ever sees the target's true state.
"""
import math

import numpy as np
from numba import njit

from ..physics.ephemeris import body_position, body_velocity
from ..physics.propagator import Control, _deriv, dominant_body
from ..spacecraft.systems import _solve

C = 299_792_458.0
UNSEEN, BEARING, TRACKED = 0, 1, 2
# Track record. Y is relative to body REF, P is its 6x6 covariance.
STATUS, TIME, REF, Y = 0, 1, 2, 3
P = 9
COUNT, KEEN, BAD, FIRST, KNOWN, MANOEUVRE, KINDS, RESOLVED, INTENSITY = range(45, 54)
OX, DX, SOURCE, DELAY, NBUF, PUSHED, LOOSE = 54, 57, 60, 61, 62, 63, 64
FIT = 65                 # an unconfirmed first answer: spread (0 for none), time, body, state
BY = 74                  # who made the last observations: up to three pairs of craft id (0 for none), sensor bits
AREA = 80                # m^2, size on radar, 0 if never measured
WIDTH = 81
# One observation
(M_T, M_O, M_V, M_D, M_SIGMA, M_RANGE, M_SR, M_SPEED, M_SS, M_DELAY, M_SOURCE, M_KINDS, M_IR, M_RES, M_AREA) = \
    (0, 1, 4, 7, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)
M_WIDTH = 21
KEPT = 16               # observations held for the first fit
SHORTEST = 180.0        # s of observation before a passive fit is attempted
KEEN_TIME = 1800.0      # s of rapid looks after finding a target or losing its path
UNMODELLED = 1e-4       # m/s^2, unexplained acceleration always allowed for
PLAUSIBLE = 0.05        # relative range error at which a fit is worth reporting as a position
CERTAIN = 0.005         # and at which the filter may take over from repeated fits
RIVAL = 25.0            # a second solution must be this much worse in chi-square to be ruled out
GATE = 30.0             # chi-square beyond which a look does not fit the track
STEP = 0.08             # rad of orbit per integration step: errors of metres per orbit, well under the noise
EXACT, FITTING, ROUGH = 0, 1, 2   # how `carry` treats a path: fits give up on one that goes underground
COASTING = Control(0.0, 0.0, 0.0, 0.0, 0.0, -1)


@njit(cache=True, nogil=True)
def _pull(env, ref, t, z, out, mode):
    """Rate of change of state z: full gravity, or the reference body alone when ROUGH."""
    if mode != ROUGH:
        _deriv(env, COASTING, ref, t, z, out)
        return
    g = -env.gm[ref] / (z[0] ** 2 + z[1] ** 2 + z[2] ** 2) ** 1.5
    for i in range(3):
        out[i], out[i + 3] = z[i + 3], g * z[i]


@njit(cache=True, nogil=True)
def carry(env, ref, y, t0, t1, Phi, mode=EXACT):
    """Move state `y` from t0 to t1 in place; `Phi` accumulates the state transition matrix."""
    k1, k2, k3, k4, z = np.empty(7), np.empty(7), np.empty(7), np.empty(7), np.ones(7)
    A = np.zeros((6, 6))
    left = t1 - t0
    t, gm = t0, env.gm[ref]
    while abs(left) > 1e-9:
        r = math.sqrt(y[0] ** 2 + y[1] ** 2 + y[2] ** 2)
        if mode != EXACT and not r > 0.98 * env.radius[ref]:
            y[:] = np.nan
            return
        speed = math.sqrt(y[3] ** 2 + y[4] ** 2 + y[5] ** 2)
        limit = min(STEP * math.sqrt(r ** 3 / gm), STEP * r / max(speed, 1.0), 43200.0)
        h = left / math.ceil(abs(left) / max(limit, 0.5))
        z[:6] = y
        _pull(env, ref, t, z, k1, mode)
        z[:6] = y + h / 2 * k1[:6]
        _pull(env, ref, t + h / 2, z, k2, mode)
        x0, x1, x2 = z[0], z[1], z[2]
        z[:6] = y + h / 2 * k2[:6]
        _pull(env, ref, t + h / 2, z, k3, mode)
        z[:6] = y + h * k3[:6]
        _pull(env, ref, t + h, z, k4, mode)
        y[:] = y + h / 6 * (k1[:6] + 2 * k2[:6] + 2 * k3[:6] + k4[:6])
        # Gravity gradient of the reference body at mid-step
        d2 = x0 * x0 + x1 * x1 + x2 * x2
        g = gm / d2 ** 1.5
        x = (x0, x1, x2)
        A[:] = 0.0
        for i in range(3):
            for j in range(3):
                G = g * (3 * x[i] * x[j] / d2 - (1.0 if i == j else 0.0))
                same = 1.0 if i == j else 0.0
                A[i, j] = same + G * h * h / 2
                A[i + 3, j + 3] = same + G * h * h / 2
                A[i, j + 3] = same * h + G * h ** 3 / 6
                A[i + 3, j] = G * h
        Phi[:] = A @ Phi
        t += h
        left -= h


@njit(cache=True, nogil=True)
def _expected(env, ref, y, m):
    """(vector from observer to where the light left the target, range, velocity relative to the observer)."""
    a, b, c = body_position(env.eph, ref, m[M_T])
    d, e, f = body_velocity(env.eph, ref, m[M_T])
    v = np.array([y[3] + d, y[4] + e, y[5] + f])
    s = np.array([y[0] + a - m[M_O], y[1] + b - m[M_O + 1], y[2] + c - m[M_O + 2]])
    s = s - v * (math.sqrt((s * s).sum()) / C)
    return s, math.sqrt((s * s).sum()), v - m[M_V:M_V + 3]


@njit(cache=True, nogil=True)
def _rows(env, ref, y, m, H, res):
    """Whitened residuals and their derivatives with respect to the state at the time of the observation."""
    s, R, v = _expected(env, ref, y, m)
    u, d = s / R, m[M_D:M_D + 3]
    e = np.zeros(3)
    e[np.argmin(np.abs(d))] = 1.0
    e1 = np.cross(d, e)
    e1 /= math.sqrt((e1 * e1).sum())
    e2 = np.cross(d, e1)
    H[:] = 0.0
    w = 1.0 / m[M_SIGMA]
    if (u * d).sum() < 0.2:  # looking the wrong way entirely
        w *= 1e3
    for k, axis in enumerate((e1, e2)):
        p = (axis * u).sum()
        res[k] = -p * w
        H[k, :3] = (axis - p * u) / R * w
    n = 2
    if m[M_RANGE] > 0:
        res[2] = (m[M_RANGE] - R) / m[M_SR]
        H[2, :3] = u / m[M_SR]
        speed = (u * v).sum()
        res[3] = (m[M_SPEED] - speed) / m[M_SS]
        H[3, 3:] = u / m[M_SS]
        H[3, :3] = (v - speed * u) / R / m[M_SS]
        n = 4
    return n


@njit(cache=True, nogil=True)
def _normal(env, ref, y, looks, n, scale, N, g, mode=FITTING):
    """Normal equations of the fit about state `y` at the last look. Returns chi-square."""
    N[:], g[:] = 0.0, 0.0
    z, Phi, H, res, chi = y.copy(), np.eye(6), np.empty((4, 6)), np.empty(4), 0.0
    t = looks[n - 1, M_T]
    for k in range(n - 1, -1, -1):
        carry(env, ref, z, t, looks[k, M_T], Phi, mode)
        t = looks[k, M_T]
        if not z[0] ** 2 + z[1] ** 2 + z[2] ** 2 > env.radius[ref] ** 2:
            return 1e30
        rows = _rows(env, ref, z, looks[k], H, res)
        J = (H[:rows] @ Phi) * scale
        N += J.T @ J
        g += J.T @ res[:rows]
        chi += (res[:rows] ** 2).sum()
    return chi if chi == chi else 1e30


@njit(cache=True, nogil=True)
def _descend(env, ref, y, looks, n, scale, damping, iterations, mode):
    """Levenberg-Marquardt in place. Returns (chi-square, damping)."""
    N, g, N2, g2 = np.empty((6, 6)), np.empty(6), np.empty((6, 6)), np.empty(6)
    chi = _normal(env, ref, y, looks, n, scale, N, g, mode)
    for _ in range(iterations):
        A, step = N.copy(), g.copy()
        for i in range(6):
            A[i, i] = A[i, i] * (1 + damping) + 1e-30
        _solve(A, step)
        trial = y + step * scale
        chi2 = _normal(env, ref, trial, looks, n, scale, N2, g2, mode)
        if chi2 < chi:
            done = chi - chi2 < 1e-3 * (1.0 + chi2) and damping < 1e-2
            y[:], chi, N[:], g[:] = trial, chi2, N2, g2
            damping = max(damping * 0.2, 1e-9)
            if done:
                break
        else:
            damping = min(damping * 8.0, 1e12)
            if damping >= 1e12:
                break
    return chi, damping


@njit(cache=True, nogil=True)
def first_orbit(env, looks, n, trk):
    """Fit an orbit to the first `n` looks. Fills `trk` and returns True if the answer is trustworthy."""
    last = looks[n - 1]
    o, d, vo = last[M_O:M_O + 3], last[M_D:M_D + 3], last[M_V:M_V + 3]
    j = max(0, n - 4)
    dt = last[M_T] - looks[j, M_T]
    if dt <= 0:
        return False
    turn = (d - looks[j, M_D:M_D + 3]) / dt
    # Trial ranges: 10 km to 2.5e9 km, then a closer look around any planet or moon near the line of sight.
    seeds, radial = np.empty(28 + 12), np.zeros(28 + 12)
    count = 28
    for k in range(28):
        seeds[k] = 10.0 ** (4.0 + 0.2 * k)
    if last[M_RANGE] > 0:
        seeds[0], count, radial[0] = last[M_RANGE], 1, last[M_SPEED]
    else:
        for j in range(1, env.gm.shape[0]):
            a, b, c = body_position(env.eph, j, last[M_T])
            s = np.array([a - o[0], b - o[1], c - o[2]])
            along = (s * d).sum()
            if along <= 2 * env.soi[j] or (s * s).sum() - along * along > env.soi[j] ** 2 or count + 4 > seeds.shape[0]:
                continue
            a, b, c = body_velocity(env.eph, j, last[M_T])
            for f in (-0.4, -0.1, 0.1, 0.4):
                seeds[count] = along + f * env.soi[j]
                radial[count] = (a - vo[0]) * d[0] + (b - vo[1]) * d[1] + (c - vo[2]) * d[2]
                count += 1
        order = np.argsort(seeds[:count])
        seeds[:count], radial[:count] = seeds[:count][order], radial[:count][order]
    ys, chis, dampings, refs = np.empty((count, 6)), np.full(count, 1e30), np.zeros(count), np.zeros(count, dtype=np.int64)
    scale = np.ones(6)
    for k in range(count):
        p, v = o + seeds[k] * d, vo + seeds[k] * turn + radial[k] * d
        ref = dominant_body(env, last[M_T], p[0], p[1], p[2])
        refs[k] = ref
        a, b, c = body_position(env.eph, ref, last[M_T])
        ys[k, 0], ys[k, 1], ys[k, 2] = p[0] - a, p[1] - b, p[2] - c
        a, b, c = body_velocity(env.eph, ref, last[M_T])
        ys[k, 3], ys[k, 4], ys[k, 5] = v[0] - a, v[1] - b, v[2] - c
        r = math.sqrt((ys[k, :3] ** 2).sum())
        speed = math.sqrt((ys[k, 3:] ** 2).sum())
        fastest = 1.3 * math.sqrt(2 * env.gm[ref] / r)
        if r < env.radius[ref]:
            continue
        if speed > fastest:  # keep the trial physically reasonable; the fit will correct it
            ys[k, 3:] *= fastest / speed
        scale[:3], scale[3:] = seeds[k], 1000.0
        chis[k], dampings[k] = _descend(env, ref, ys[k], looks, n, scale, 1e-2, 4, ROUGH)  # sorting out candidates needs no perturbations
    # Follow each valley of the misfit along range, not just the deepest one.
    first = chis.copy()
    for k in range(count):
        if k > 0 and chis[k - 1] < chis[k] or k < count - 1 and chis[k + 1] < chis[k]:
            first[k] = min(first[k] * 1e6, 1e29) if chis[k] < 1e30 else 1e30
    order = np.argsort(first)
    best, chi = -1, 1e30
    for k in order[:min(count, 6)]:
        if chis[k] >= 1e30:
            continue
        scale[:3], scale[3:] = seeds[k], 1000.0
        chis[k], dampings[k] = _descend(env, refs[k], ys[k], looks, n, scale, dampings[k], 8, FITTING)
        if chis[k] < chi:
            best, chi = k, chis[k]
    if best >= 0:
        scale[:3], scale[3:] = seeds[best], 1000.0
        chi, _ = _descend(env, refs[best], ys[best], looks, n, scale, dampings[best], 20, FITTING)
    # Probe the valley: restart from nearer and farther versions of the answer and see where they settle.
    probes, probe_chi = np.empty((6, 6)), np.full(6, 1e30)
    if best >= 0 and last[M_RANGE] == 0 and chi < 20.0 + 4 * n:
        _, R, _ = _expected(env, refs[best], ys[best], last)
        for k, f in enumerate((-0.15, -0.04, -0.01, 0.01, 0.04, 0.15)):
            probes[k, :3] = ys[best, :3] + f * R * d
            probes[k, 3:] = ys[best, 3:] + f * R * turn
            probe_chi[k], _ = _descend(env, refs[best], probes[k], looks, n, scale, 1e-3, 8, FITTING)
        k = int(np.argmin(probe_chi))
        if probe_chi[k] < chi:
            old, old_chi = ys[best].copy(), chi
            ys[best], chi = probes[k], probe_chi[k]
            probes[k], probe_chi[k] = old, old_chi
            chi, _ = _descend(env, refs[best], ys[best], looks, n, scale, 1e-3, 20, FITTING)
    ranged = 0
    for k in range(n):
        ranged += 2 if looks[k, M_RANGE] > 0 else 0
    freedom = 2 * n + ranged - 6
    if best < 0 or chi > freedom + 4.0 * math.sqrt(2.0 * freedom) + 4.0:
        return False
    y, ref = ys[best], refs[best]
    scale[:3], scale[3:] = seeds[best], 1000.0
    N, g = np.empty((6, 6)), np.empty(6)
    _normal(env, ref, y, looks, n, scale, N, g)
    cov = np.empty((6, 6))
    for i in range(6):
        e = np.zeros(6)
        e[i] = 1.0
        A = N.copy()
        for q in range(6):
            A[q, q] *= 1 + 1e-13
        _solve(A, e)
        cov[:, i] = e
    for i in range(6):
        if not cov[i, i] > 0:
            return False
        for q in range(6):
            cov[i, q] *= scale[i] * scale[q]
    s, R, _ = _expected(env, ref, y, last)
    if math.sqrt(cov[0, 0] + cov[1, 1] + cov[2, 2]) > PLAUSIBLE * R or R < 500.0:
        return False
    # If a clearly different orbit explains the looks about as well, nobody can tell yet which is right.
    spread = math.sqrt(cov[0, 0] + cov[1, 1] + cov[2, 2])
    for k in range(count):
        if k != best and chis[k] < chi + RIVAL:
            _, other, _ = _expected(env, refs[k], ys[k], last)
            if abs(other - R) > 5.0 * spread + 100.0:
                return False
    for k in range(6):
        if probe_chi[k] < chi + RIVAL:
            _, other, _ = _expected(env, ref, probes[k], last)
            if abs(other - R) > 5.0 * spread + 100.0:
                return False
    if trk[STATUS] != TRACKED and last[M_RANGE] == 0:
        # Report a position only when two fits in a row agree: a lucky early one is replaced by the next.
        old = trk[FIT:FIT + 9].copy()
        trk[FIT], trk[FIT + 1], trk[FIT + 2] = spread, last[M_T], ref
        trk[FIT + 3:FIT + 9] = y
        if old[0] == 0:
            return False
        before = old[3:].copy()
        carry(env, int(old[2]), before, old[1], last[M_T], np.eye(6), FITTING)
        _, earlier, _ = _expected(env, int(old[2]), before, last)
        if not abs(earlier - R) < 3.0 * (old[0] + spread):
            return False
    trk[FIT] = 0.0
    trk[STATUS], trk[TIME], trk[REF], trk[LOOSE] = TRACKED, last[M_T], ref, 1.0 if spread > CERTAIN * R else 0.0
    trk[Y:Y + 6] = y
    cov = 2.0 * (cov + cov.T)  # four times the formal variance: the fit is only locally linear
    trk[P:P + 36] = cov.reshape(36)
    return True


@njit(cache=True, nogil=True)
def forecast(env, trk, t, y, cov):
    """State and covariance of a track carried to time `t`."""
    y[:] = trk[Y:Y + 6]
    Phi = np.eye(6)
    carry(env, int(trk[REF]), y, trk[TIME], t, Phi)
    cov[:] = Phi @ trk[P:P + 36].copy().reshape(6, 6) @ Phi.T
    dt = abs(t - trk[TIME])
    q = UNMODELLED ** 2 * 600.0
    for i in range(3):  # white acceleration
        cov[i, i] += q * dt ** 3 / 3
        cov[i + 3, i + 3] += q * dt
        cov[i, i + 3] += q * dt * dt / 2
        cov[i + 3, i] += q * dt * dt / 2


@njit(cache=True, nogil=True)
def _refine(env, trk, m):
    """Kalman update. Returns False if the look does not fit the track."""
    y, cov = np.empty(6), np.empty((6, 6))
    forecast(env, trk, m[M_T], y, cov)
    H, res = np.empty((4, 6)), np.empty(4)
    n = _rows(env, int(trk[REF]), y, m, H, res)
    H, r = H[:n].copy(), res[:n].copy()
    S = H @ cov @ H.T
    # The filter treats geometry as straight lines. Count what that neglects as extra measurement error,
    # or one precise look after a long gap would be believed far more than it deserves.
    s, R, _ = _expected(env, int(trk[REF]), y, m)
    u = s / R
    along = 0.0
    for i in range(3):
        for j in range(3):
            along += u[i] * cov[i, j] * u[j]
    along = max(along, 0.0)
    across = max(cov[0, 0] + cov[1, 1] + cov[2, 2] - along, 0.0)
    noise = np.ones(n)
    noise[:2] += along * across / (R ** 4 * m[M_SIGMA] ** 2)
    if n == 4:
        noise[2] += (across / (2 * R * m[M_SR])) ** 2
        noise[3] += across * (cov[3, 3] + cov[4, 4] + cov[5, 5]) / (R * m[M_SS]) ** 2
    for i in range(n):
        S[i, i] += noise[i]
    A, w = S.copy(), r.copy()
    _solve(A, w)
    if not (w * r).sum() < GATE:
        return False
    gain = np.empty((n, 6))
    HP = H @ cov
    for j in range(6):
        A, w = S.copy(), HP[:, j].copy()
        _solve(A, w)
        gain[:, j] = w
    G = gain.T
    y += G @ r
    J = np.eye(6) - G @ H
    cov = J @ cov @ J.T + (G * noise) @ G.T
    trk[TIME] = m[M_T]
    trk[Y:Y + 6] = y
    trk[P:P + 36] = (0.5 * (cov + cov.T)).reshape(36)
    return True


@njit(cache=True, nogil=True)
def chase(env, trk, m):
    """Feed a missile seeker's look to its own track. If it does not fit, believe the seeker and doubt the track."""
    if _refine(env, trk, m):
        return
    y, cov = np.empty(6), np.empty((6, 6))
    forecast(env, trk, m[M_T], y, cov)
    for i in range(3):
        cov[i, i] += 1e3 ** 2
        cov[i + 3, i + 3] += 30.0 ** 2
    trk[TIME], trk[Y:Y + 6], trk[P:P + 36] = m[M_T], y, cov.reshape(36)
    _refine(env, trk, m)


@njit(cache=True, nogil=True)
def observe(env, trk, looks, m):
    """Feed one observation to a track."""
    if trk[STATUS] == UNSEEN:
        trk[STATUS], trk[FIRST], trk[KEEN], trk[NBUF], trk[MANOEUVRE] = BEARING, m[M_T], m[M_T] + KEEN_TIME, 0, -1e30
    trk[COUNT] += 1
    trk[KINDS], trk[SOURCE], trk[DELAY] = m[M_KINDS], m[M_SOURCE], m[M_DELAY]
    trk[RESOLVED] = max(trk[RESOLVED], m[M_RES])
    if m[M_IR] > 0:
        trk[INTENSITY] = m[M_IR]
    if m[M_AREA] > 0:
        trk[AREA] = m[M_AREA]
    trk[OX:OX + 3], trk[DX:DX + 3] = m[M_O:M_O + 3], m[M_D:M_D + 3]
    if trk[STATUS] == TRACKED and trk[LOOSE] == 0:
        if _refine(env, trk, m):
            trk[BAD] = 0
            return
        trk[BAD] += 1
        settled = m[M_T] > trk[KEEN] or m[M_RANGE] > 0  # radar range leaves no doubt about where it is now
        if settled:
            trk[MANOEUVRE] = m[M_T]
        if trk[BAD] == 1 and settled:  # it moved in a way gravity does not explain
            y, cov = np.empty(6), np.empty((6, 6))
            forecast(env, trk, m[M_T], y, cov)
            for i in range(3):
                cov[i, i] += 2e4 ** 2
                cov[i + 3, i + 3] += 200.0 ** 2
            trk[TIME], trk[Y:Y + 6], trk[P:P + 36] = m[M_T], y, cov.reshape(36)
            trk[KEEN] = m[M_T] + KEEN_TIME
            if _refine(env, trk, m):
                trk[BAD] = 0
            return
        # A young track that fails was wrong, or the target is still burning: start again from directions.
        trk[STATUS], trk[NBUF], trk[BAD], trk[COUNT], trk[FIT] = BEARING, 0, 0, 1, 0
        trk[KEEN] = m[M_T] + KEEN_TIME
    if m[M_SIGMA] > 5e-3 and m[M_RANGE] == 0:  # a radio bearing alone is too rough to fit
        if trk[STATUS] == BEARING:
            trk[TIME] = m[M_T]
        return
    n = int(trk[NBUF])
    if n == KEPT:  # thin the older looks so the span keeps growing
        for k in range(KEPT // 2):
            looks[k] = looks[2 * k]
        n = KEPT // 2
    looks[n] = m
    n += 1
    trk[NBUF] = n
    if trk[STATUS] == BEARING:
        trk[TIME] = m[M_T]
    span = m[M_T] - looks[0, M_T]
    enough = n >= 2 and span > 0 if m[M_RANGE] > 0 else n >= 4 and span >= SHORTEST and (n <= 12 and n % 2 == 0 or n == KEPT)
    if enough:
        if first_orbit(env, looks, n, trk):
            trk[KEEN], trk[BAD] = m[M_T] + KEEN_TIME, 0
        elif trk[STATUS] == TRACKED:  # the newest looks no longer support the earlier answer
            trk[STATUS], trk[LOOSE], trk[TIME] = BEARING, 0, m[M_T]

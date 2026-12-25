"""Radio and laser links: who can talk to whom, how fast, and by what route."""
import math

import numpy as np
from numba import njit

from . import columns as K
from .detect import BOLTZMANN, C, JAM_BAND, JAM_GAIN, PLANCK

RADIO_WAVE, RADIO_BAND = 0.036, 1e7     # X band
SHIP_NOISE, GROUND_NOISE = 400.0, 40.0  # K
GROUND_POWER, GROUND_DISH = 2e4, 34.0
HORIZON = math.sin(math.radians(5.0))   # a ground dish needs the ship this far above the horizon
LASER_WAVE, JITTER = 1.55e-6, 2e-6      # m, rad of pointing error
LASER_LOSS, PHOTONS_PER_BIT, LASER_MAX = 0.3, 5.0, 1e10
LASER_GLARE = math.cos(math.radians(3.0))
USABLE_RADIO, USABLE_LASER = 100.0, 1e4  # bit/s
MESSAGE = 2000.0                         # bits in an order or a short report
NONE, RADIO, LASER, CABLE = 0, 1, 2, 3
MEDIA = ("none", "radio", "laser", "ground line")
CABLE_DELAY = 0.05


@njit(cache=True, nogil=True)
def dish_gain(D):
    return max(1.0, 0.6 * (math.pi * D / RADIO_WAVE) ** 2)


@njit(cache=True, nogil=True)
def radio_rate(P, Dt, Dr, R, noise_temp, jamming):
    """Shannon capacity, bit/s, for transmitter power P and two dishes. `jamming` is W/Hz at the receiver."""
    received = P * dish_gain(Dt) * dish_gain(Dr) * (RADIO_WAVE / (4 * math.pi * R)) ** 2
    return RADIO_BAND * math.log2(1.0 + received / ((BOLTZMANN * noise_temp + jamming) * RADIO_BAND))


@njit(cache=True, nogil=True)
def laser_rate(P, Dt, Dr, R):
    """Photon-counting link. The beam is spread by diffraction and by how steadily it is pointed."""
    spread = 1.22 * LASER_WAVE / Dt
    caught = min(1.0, (Dr / (2 * spread * R)) ** 2) * math.exp(-2 * (JITTER / spread) ** 2)
    return min(LASER_MAX, P * LASER_LOSS * caught * LASER_WAVE / (PLANCK * C * PHOTONS_PER_BIT))


@njit(cache=True, nogil=True)
def clear(bodies, radii, a, b):
    """True if no body blocks the straight line between two points."""
    dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    L2 = dx * dx + dy * dy + dz * dz + 1e-9
    for j in range(radii.shape[0]):
        x, y, z = bodies[j, 0] - a[0], bodies[j, 1] - a[1], bodies[j, 2] - a[2]
        s = (x * dx + y * dy + z * dz) / L2
        if 0.0 < s < 1.0:
            x, y, z = x - s * dx, y - s * dy, z - s * dz
            if x * x + y * y + z * z < radii[j] ** 2:
                return False
    return True


@njit(cache=True, nogil=True)
def behind(bodies, radii, a, b):
    """True if a planet fills the view just beyond b, as seen from a."""
    dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    L2 = dx * dx + dy * dy + dz * dz + 1e-9
    for j in range(1, radii.shape[0]):
        x, y, z = bodies[j, 0] - a[0], bodies[j, 1] - a[1], bodies[j, 2] - a[2]
        s = (x * dx + y * dy + z * dz) / L2
        if s > 1.0:
            x, y, z = x - s * dx, y - s * dy, z - s * dz
            if x * x + y * y + z * z < radii[j] ** 2:
                return True
    return False


@njit(cache=True, nogil=True)
def jamming_at(rows, side, sight, i, aim, width):
    """Jammer noise density (W/Hz per unit receiving area) at ship i, whose dish points along `aim`.

    A jammer inside the beam gets the full aperture; from elsewhere it enters through a side lobe.
    Returns (in the beam, outside it).
    """
    inside = outside = 0.0
    for j in range(rows.shape[0]):
        if rows[j, K.JAM_P] > 0 and side[j] != side[i] and sight[i, j]:
            d = rows[j, K.X:K.X + 3] - rows[i, K.X:K.X + 3]
            R = max(math.sqrt((d * d).sum()), 1.0)
            s = rows[j, K.JAM_P] * JAM_GAIN / (4 * math.pi * R * R) / JAM_BAND
            if (d * aim).sum() / R > math.cos(width):
                inside += s
            else:
                outside += s
    return inside, outside


@njit(cache=True, nogil=True)
def network(rows, side, stations, up, bodies, radii, sight, medium, rate, delay):
    """Fill the link matrices for ships (first) and ground stations (last). `up` is each station's vertical."""
    n, m = rows.shape[0], stations.shape[0]
    iso = RADIO_WAVE ** 2 / (4 * math.pi)
    medium[:], rate[:], delay[:] = NONE, 0.0, np.inf
    for a in range(n + m):
        delay[a, a] = 0.0
        for b in range(n + m):
            if a == b:
                continue
            if a >= n and b >= n:
                medium[a, b], rate[a, b], delay[a, b] = CABLE, 1e10, CABLE_DELAY
                continue
            if (a < n and rows[a, K.T] != rows[a, K.T]) or (b < n and rows[b, K.T] != rows[b, K.T]):
                continue
            if a < n and b < n:
                if side[a] != side[b] or not sight[a, b]:
                    continue
                p, q = rows[a, K.X:K.X + 3], rows[b, K.X:K.X + 3]
            else:
                ship, k = (a, b - n) if a < n else (b, a - n)
                if side[ship] != 0:
                    continue
                e = rows[ship, K.X:K.X + 3] - stations[k]
                if (e * up[k]).sum() < HORIZON * math.sqrt((e * e).sum()):
                    continue
                if not clear(bodies, radii, stations[k] + 1e4 * up[k], rows[ship, K.X:K.X + 3]):
                    continue
                p = rows[a, K.X:K.X + 3] if a < n else stations[k]
                q = rows[b, K.X:K.X + 3] if b < n else stations[k]
            d = q - p
            R = max(math.sqrt((d * d).sum()), 1.0)
            d = d / R
            best, how = 0.0, NONE
            P, Dt = (rows[a, K.RADIO_P], rows[a, K.DISH]) if a < n else (GROUND_POWER, GROUND_DISH)
            if P > 0 and (b >= n or rows[b, K.RADIO_ON] > 0):
                Dr, temp, noise = (rows[b, K.DISH], SHIP_NOISE, 0.0) if b < n else (GROUND_DISH, GROUND_NOISE, 0.0)
                if b < n:
                    gain = dish_gain(Dr)
                    inside, outside = jamming_at(rows, side, sight, b, -d, 2.0 / math.sqrt(gain))
                    noise = (inside * gain + outside) * iso
                r = radio_rate(P, Dt, Dr, R, temp, noise)
                if r >= USABLE_RADIO:
                    best, how = r, RADIO
            if a < n and b < n and rows[a, K.LASER_D] > 0 and rows[b, K.LASER_D] > 0:
                s = bodies[0] - q
                if -(s * d).sum() / math.sqrt((s * s).sum()) < LASER_GLARE:
                    r = laser_rate(rows[a, K.LASER_P], rows[a, K.LASER_D], rows[b, K.LASER_D], R)
                    if r >= USABLE_LASER and r > best:
                        best, how = r, LASER
            if how != NONE:
                medium[a, b], rate[a, b], delay[a, b] = how, best, R / C + MESSAGE / best


@njit(cache=True, nogil=True)
def routes(delay, step):
    """Quickest delays between all nodes (Floyd-Warshall). `step[a, b]` is the next node on the way from a to b."""
    n = delay.shape[0]
    for a in range(n):
        for b in range(n):
            step[a, b] = b if delay[a, b] < np.inf else -1
    for k in range(n):
        for a in range(n):
            if delay[a, k] == np.inf:
                continue
            for b in range(n):
                d = delay[a, k] + delay[k, b]
                if d < delay[a, b]:
                    delay[a, b], step[a, b] = d, step[a, k]

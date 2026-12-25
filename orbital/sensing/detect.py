"""Can this sensor see that ship? Signal against noise for telescopes, radar and radio listeners.

Hardware constants are engineering estimates (docs/PHYSICS.md). Sensors have no built-in range:
range follows from what the target emits or reflects, the aperture, the looking time and the background.
"""
import math

import numpy as np
from numba import njit

from . import columns as K

PLANCK, BOLTZMANN, C = 6.62607015e-34, 1.380649e-23, 299_792_458.0
OPTICAL, INFRARED = 0, 1
OPTICAL_BIT, INFRARED_BIT, RADAR_BIT, RADIO_BIT = 1, 2, 4, 8
#                 mean wavelength m, sky W/m2/sr, planet behind W/m2/sr, Sun exclusion rad
BANDS = np.array([[0.55e-6, 4e-7, 60.0, math.radians(35)],    # visible, 0.4-0.7 um; sky is zodiacal light
                  [8.0e-6, 2e-3, 25.0, math.radians(20)]])    # 4-12 um; sky includes the cooled optics' own glow
IR_BAND = (4e-6, 12e-6)
EFFICIENCY = 0.35            # optics times detector
FIELD, PIXELS = 0.17, 4096   # rad across the field of view, detector elements across it
CLUTTER = 1e-3               # background unevenness that cannot be averaged away
SEARCH = K.SENSE * FIELD ** 2 / (4 * math.pi)   # s spent on any one direction when scanning the whole sky
STARE = 0.05 * K.SENSE       # s spent on a target already being followed
NEEDED = 6.0                 # signal to noise for a detection
POINTING = 5e-6              # rad, best absolute direction accuracy (about one arcsecond)
VISIBLE = 0.45               # share of sunlight in the visible band
HULL_ALBEDO, PANEL_ALBEDO = 0.3, 0.08
RADAR_WAVE, RADAR_LOSS, RADAR_TEMP, RADAR_NEEDED = 0.03, 10.0, 500.0, 20.0
RADAR_RANGE_ERROR, RADAR_SPEED_ERROR = 15.0, 0.2
JAM_GAIN, JAM_BAND, SIDELOBE = 10.0, 5e8, 1e-3
LISTEN_TEMP, LISTEN_NEEDED, LISTEN_ERROR = 1000.0, 10.0, 0.01
RADAR_BAND, RADIO_BAND = 1e7, 1e6


@njit(cache=True, nogil=True)
def _below(x):
    """Fraction of blackbody power at wavelengths shorter than lambda, x = h c / (lambda k T)."""
    if x > 60.0:
        return 0.0
    total = 0.0
    for n in range(1, 30 if x < 1.0 else 12):
        total += math.exp(-n * x) * (x ** 3 / n + 3 * x * x / n ** 2 + 6 * x / n ** 3 + 6 / n ** 4)
    return 15.0 / math.pi ** 4 * total


@njit(cache=True, nogil=True)
def band_fraction(T, short, long):
    c2 = PLANCK * C / BOLTZMANN
    return _below(c2 / (long * T)) - (_below(c2 / (short * T)) if short > 0 else 0.0)


IR_SHARE = np.array([0.0] + [band_fraction(5.0 * k, *IR_BAND) for k in range(1, 801)])  # every 5 K up to 4000 K


@njit(cache=True, nogil=True)
def ir_share(T):
    """band_fraction over the infrared band, from a table: ships need it for every part at every look."""
    x = min(max(T / 5.0, 0.0), 799.999)
    k = int(x)
    return IR_SHARE[k] + (x - k) * (IR_SHARE[k + 1] - IR_SHARE[k])


@njit(cache=True, nogil=True)
def passive_snr(intensity, R, D, band, planet_behind, seconds):
    """Signal to noise of a point source of `intensity` W/sr in band, for a telescope of aperture D."""
    wave, sky, planet, _ = BANDS[band]
    photons = math.pi / 4 * D * D * EFFICIENCY * seconds * wave / (PLANCK * C)
    signal = intensity / (R * R) * photons
    pixel = max(FIELD / PIXELS, 1.22 * wave / D)
    ground = (sky + planet * planet_behind) * pixel * pixel * photons
    return signal / math.sqrt(signal + ground + (CLUTTER * ground) ** 2 + 25.0)


@njit(cache=True, nogil=True)
def radar_snr(P, D, area, R, following, jamming):
    """Radar equation. `jamming` is noise power density at the receiver, W/Hz.

    `following` is 0 for a search, or the share of the full staring time given to a target already being followed.
    """
    A = math.pi / 4 * D * D * 0.6
    noise = (BOLTZMANN * RADAR_TEMP + jamming) * RADAR_LOSS
    if following:
        gain = 4 * math.pi * A / RADAR_WAVE ** 2
        return P * gain * A * area * STARE * following / ((4 * math.pi) ** 2 * R ** 4 * noise)
    return P * A * area * K.SENSE / ((4 * math.pi) ** 2 * R ** 4 * noise)


@njit(cache=True, nogil=True)
def visible_intensity(b, to_observer, to_sun):
    """Sunlight a ship scatters toward an observer, W/sr: a rough diffuse body plus flat panels facing the Sun."""
    cosine = to_observer[0] * to_sun[0] + to_observer[1] * to_sun[1] + to_observer[2] * to_sun[2]
    phase = math.acos(min(1.0, max(-1.0, cosine)))
    lambert = (math.sin(phase) + (math.pi - phase) * math.cos(phase)) / math.pi
    body = 2 / 3 * HULL_ALBEDO * profile(b, to_observer) * lambert
    return b[K.SUN] * VISIBLE / math.pi * (body + PANEL_ALBEDO * b[K.PANELS] * max(0.0, cosine))


@njit(cache=True, nogil=True)
def profile(b, direction):
    """Area seen from a direction, m^2: smallest from ahead or behind."""
    if b[K.STEADY] == 0:
        return 0.5 * (b[K.FRONT] + b[K.SIDE])  # tumbling: average
    c = abs(b[K.AX] * direction[0] + b[K.AY] * direction[1] + b[K.AZ] * direction[2])
    return c * b[K.FRONT] + math.sqrt(max(0.0, 1 - c * c)) * b[K.SIDE]


@njit(cache=True, nogil=True)
def heard_snr(b, R, D):
    """Strongest radio emission of ship b in a listener of aperture D."""
    A = math.pi / 4 * D * D * 0.6 / (4 * math.pi * R * R)
    noise = BOLTZMANN * LISTEN_TEMP
    radar = b[K.RADAR_P] * 4 * math.pi * (math.pi / 4 * b[K.RADAR_D] ** 2 * 0.6) / RADAR_WAVE ** 2 * A / (noise * RADAR_BAND)
    radio = b[K.RADIO_P] * A / (noise * RADIO_BAND)      # what leaks around the dish
    jammer = b[K.JAM_P] * JAM_GAIN * A / (noise * JAM_BAND)
    return max(radar, radio, jammer)


@njit(cache=True, nogil=True)
def look(a, b, following, planet_behind, sun_dir, sun_dir_b, jamming, out):
    """Everything ship a's sensors get from ship b, assuming a clear line of sight.

    out = [direction error, range error or 0, speed error, sensor bits, infrared intensity, resolved, radar cross-section]
    """
    dx, dy, dz = b[K.X] - a[K.X], b[K.Y] - a[K.Y], b[K.Z] - a[K.Z]
    R = math.sqrt(dx * dx + dy * dy + dz * dz)
    if R < 1.0:
        return False
    u = np.array([dx / R, dy / R, dz / R])
    out[:] = 0.0
    if a[K.STEADY] == 0:
        return False
    seconds = STARE * following if following else SEARCH
    glare = math.acos(min(1.0, max(-1.0, u[0] * sun_dir[0] + u[1] * sun_dir[1] + u[2] * sun_dir[2])))
    weight, bits = 0.0, 0
    for band in range(2):
        D = a[K.OPTICAL + band]
        if D <= 0 or glare < BANDS[band, 3]:
            continue
        I = b[K.IR_BODY] + b[K.IR_PLUME] if band == INFRARED else visible_intensity(b, -u, sun_dir_b)
        snr = passive_snr(I, R, D, band, planet_behind, seconds)
        if snr < NEEDED:
            continue
        pixel = max(FIELD / PIXELS, 1.22 * BANDS[band, 0] / D)
        weight += 1.0 / (POINTING ** 2 + (pixel / snr) ** 2)
        bits |= 1 << band
        if band == INFRARED:
            out[4] = I
        elif snr > 20 and math.sqrt(b[K.SIDE]) / R > 12 * BANDS[0, 0] / D:
            out[5] = 1.0  # about ten resolution elements across: the shape can be recognised
    if a[K.RADAR_P] > 0:
        snr = radar_snr(a[K.RADAR_P], a[K.RADAR_D], profile(b, -u), R, following, jamming)
        if snr >= RADAR_NEEDED:
            beam = RADAR_WAVE / a[K.RADAR_D]
            weight += 1.0 / (1e-4 ** 2 + (beam / math.sqrt(2 * snr)) ** 2)
            bits |= RADAR_BIT
            out[1], out[2], out[6] = RADAR_RANGE_ERROR, RADAR_SPEED_ERROR, profile(b, -u)
    if a[K.LISTENER] > 0 and heard_snr(b, R, a[K.LISTENER]) >= LISTEN_NEEDED:
        weight += 1.0 / LISTEN_ERROR ** 2
        bits |= RADIO_BIT
    if bits == 0:
        return False
    out[0], out[3] = 1.0 / math.sqrt(weight), bits
    return True


def detection_range(observer, target, field, t):
    """How far `observer` could first pick up `target` with each kind of sensor, m, against empty sky, side-lit.

    'heard' is the range at which a radio listener like the target's own could hear the observer.
    """
    a, b = observer.signature(t), target.signature(t)
    away = np.array([b[K.AY], -b[K.AX], 0.0]) if abs(b[K.AZ]) < 0.9 else np.array([0.0, 1.0, 0.0])
    away = away / max(np.linalg.norm(away), 1e-9)
    side = np.cross(away, [0.0, 0.0, 1.0])
    light = visible_intensity(b, away, side / max(np.linalg.norm(side), 1e-9)) if b[K.SUN] > 0 else 0.0

    def reach(snr, needed):
        lo, hi = 1.0, 1e14
        if snr(lo) < needed:
            return 0.0
        for _ in range(80):
            mid = math.sqrt(lo * hi)
            lo, hi = (mid, hi) if snr(mid) >= needed else (lo, mid)
        return lo

    return {
        "optical": reach(lambda R: passive_snr(light, R, a[K.OPTICAL], OPTICAL, 0.0, SEARCH), NEEDED) if a[K.OPTICAL] else 0.0,
        "infrared": reach(lambda R: passive_snr(b[K.IR_BODY] + b[K.IR_PLUME], R, a[K.INFRARED], INFRARED, 0.0, SEARCH),
                          NEEDED) if a[K.INFRARED] else 0.0,
        "radar": reach(lambda R: radar_snr(a[K.RADAR_P], a[K.RADAR_D], profile(b, away), R, False, 0.0),
                       RADAR_NEEDED) if a[K.RADAR_P] else 0.0,
        "radio": reach(lambda R: heard_snr(b, R, a[K.LISTENER]), LISTEN_NEEDED) if a[K.LISTENER] else 0.0,
        "heard": reach(lambda R: heard_snr(a, R, b[K.LISTENER] or 0.12), LISTEN_NEEDED),
    }

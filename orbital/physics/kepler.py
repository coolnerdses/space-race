"""Analytic two-body mechanics: osculating elements, transfers, reference solutions.

Used for telemetry, planning aids and tests. Ships are never moved by these
formulae; motion comes from the numerical propagator.
"""
import math
from dataclasses import dataclass

import numpy as np

TAU = 2 * math.pi


@dataclass(frozen=True)
class Elements:
    a: float      # semi-major axis, m (negative for hyperbolae)
    e: float
    i: float      # radians throughout
    raan: float
    argp: float
    nu: float     # true anomaly
    mu: float

    @property
    def p(self):
        return self.a * (1 - self.e ** 2)

    @property
    def periapsis(self):
        return self.a * (1 - self.e)

    @property
    def apoapsis(self):
        return self.a * (1 + self.e) if self.e < 1 else math.inf

    @property
    def period(self):
        return TAU * math.sqrt(self.a ** 3 / self.mu) if self.e < 1 else math.inf

    @property
    def energy(self):
        """Specific orbital energy, J/kg."""
        return -self.mu / (2 * self.a)

    def mean_anomaly(self, nu):
        if self.e < 1:
            E = 2 * math.atan2(math.sqrt(1 - self.e) * math.sin(nu / 2), math.sqrt(1 + self.e) * math.cos(nu / 2))
            return E - self.e * math.sin(E)
        H = 2 * math.atanh(math.sqrt((self.e - 1) / (self.e + 1)) * math.tan(nu / 2))
        return self.e * math.sinh(H) - H

    def time_to_nu(self, nu):
        """Seconds until true anomaly `nu` (next occurrence; may be negative on a hyperbola)."""
        dM = self.mean_anomaly(nu) - self.mean_anomaly(self.nu)
        n = math.sqrt(self.mu / abs(self.a) ** 3)
        if self.e < 1:
            dM %= TAU
            if TAU - dM < 1e-12:
                dM = 0.0
        return dM / n


def from_state(r, v, mu):
    r, v = np.asarray(r, float), np.asarray(v, float)
    rn = math.sqrt(r @ r)
    h = np.cross(r, v)
    hn = math.sqrt(h @ h)
    evec = np.cross(v, h) / mu - r / rn
    e = math.sqrt(evec @ evec)
    energy = v @ v / 2 - mu / rn
    a = -mu / (2 * energy) if energy != 0 else math.inf
    i = math.acos(max(-1.0, min(1.0, h[2] / hn)))
    node = np.array([-h[1], h[0], 0.0])
    nn = math.hypot(node[0], node[1])
    # Degenerate cases: equatorial orbits measure from +X, circular ones from the node.
    n_hat = node / nn if nn > 1e-11 * hn else np.array([1.0, 0.0, 0.0])
    m_hat = np.cross(h / hn, n_hat)
    raan = math.atan2(n_hat[1], n_hat[0]) % TAU
    u = math.atan2(r @ m_hat, r @ n_hat)
    argp = math.atan2(evec @ m_hat, evec @ n_hat) % TAU if e > 1e-11 else 0.0
    return Elements(a, e, i, raan, argp, (u - argp) % TAU, mu)


def perifocal_axes(el):
    cO, sO, ci, si = math.cos(el.raan), math.sin(el.raan), math.cos(el.i), math.sin(el.i)
    cw, sw = math.cos(el.argp), math.sin(el.argp)
    P = np.array([cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si])
    Q = np.array([-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si])
    return P, Q


def to_state(el):
    P, Q = perifocal_axes(el)
    r = el.p / (1 + el.e * math.cos(el.nu))
    k = math.sqrt(el.mu / el.p)
    return (r * (math.cos(el.nu) * P + math.sin(el.nu) * Q),
            k * (-math.sin(el.nu) * P + (el.e + math.cos(el.nu)) * Q))


def orbit_points(el, n=256, r_max=None):
    """Points on the osculating conic, densest around the current position."""
    s = np.linspace(-1, 1, n | 1)
    s = 0.15 * s + 0.85 * s ** 3
    if el.e < 1:
        nu = el.nu + math.pi * s
    else:
        lim = math.acos(-1 / el.e)
        if r_max:
            lim = min(lim, math.acos(max(-1.0, min(1.0, (el.p / r_max - 1) / el.e))))
        now = (el.nu + math.pi) % TAU - math.pi
        lim = max(lim * 0.999, abs(now))
        nu = np.where(s < 0, now + (now + lim) * s, now + (lim - now) * s)
    P, Q = perifocal_axes(el)
    r = el.p / (1 + el.e * np.cos(nu))
    return r[:, None] * (np.cos(nu)[:, None] * P + np.sin(nu)[:, None] * Q)


def solve_kepler(M, e, iterations=60):
    """Eccentric anomaly for arrays of mean anomaly and eccentricity (e < 1)."""
    M = np.asarray(M, float)
    M = np.remainder(M + math.pi, TAU) - math.pi
    E = np.where(np.asarray(e) < 0.8, M, math.pi * np.sign(M))
    for _ in range(iterations):
        d = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E = E - d
        if np.max(np.abs(d)) < 1e-14:
            break
    return E


def circular_velocity(mu, r):
    return math.sqrt(mu / r)


def escape_velocity(mu, r):
    return math.sqrt(2 * mu / r)


def hohmann(mu, r1, r2):
    """Impulsive transfer between coplanar circular orbits: (dv1, dv2, time of flight)."""
    a = (r1 + r2) / 2
    dv1 = math.sqrt(mu * (2 / r1 - 1 / a)) - math.sqrt(mu / r1)
    dv2 = math.sqrt(mu / r2) - math.sqrt(mu * (2 / r2 - 1 / a))
    return dv1, dv2, math.pi * math.sqrt(a ** 3 / mu)


def local_axes(r, v):
    """Unit [prograde, normal, radial-out] vectors as rows, for a relative state."""
    pro = np.asarray(v) / np.linalg.norm(v)
    normal = np.cross(r, v)
    normal /= np.linalg.norm(normal)
    return np.array([pro, normal, np.cross(pro, normal)])

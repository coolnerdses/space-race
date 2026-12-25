"""The asteroid population: real objects from JPL's Small-Body Database.

SIMPLIFIED MODEL: these follow fixed two-body orbits around the Sun from their
published osculating elements, with no perturbations and no gravity of their
own. They are not in the N-body system and ships cannot collide with them yet.
The large asteroids in data/solar_system.json are fully simulated.
"""
import json
import math

import numpy as np

from ..constants import AU
from ..physics import kepler
from .bodies import DATA


class AsteroidField:
    def __init__(self, epoch_jd, mu_sun, exclude=(), path=None):
        d = json.loads((path or DATA / "asteroids.json").read_text())
        rows = [r for r in d["rows"] if r[3] < 0.99 and not any(f" {n} " in f" {r[0]} " for n in exclude)]
        self.names = [r[0] for r in rows]
        self.classes = [r[1] for r in rows]
        self.near_earth = np.array([c in ("AMO", "APO", "ATE", "IEO") for c in self.classes])
        el = np.array([r[2:9] for r in rows], float)
        epoch, self.e, self.a = el[:, 0], el[:, 1], el[:, 2] * AU
        inc, node, argp, M = np.radians(el[:, 3:7]).T
        self.n = np.sqrt(mu_sun / self.a ** 3)
        self.M0 = M + self.n * (epoch_jd - epoch) * 86400.0
        cO, sO, ci, si, cw, sw = np.cos(node), np.sin(node), np.cos(inc), np.sin(inc), np.cos(argp), np.sin(argp)
        self.P = np.stack([cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si], 1) * self.a[:, None]
        self.Q = np.stack([-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si], 1) * (self.a * np.sqrt(1 - self.e ** 2))[:, None]

    def __len__(self):
        return len(self.names)

    def positions(self, t):
        """Positions relative to the Sun, m."""
        E = kepler.solve_kepler(self.M0 + self.n * t, self.e)
        return (np.cos(E) - self.e)[:, None] * self.P + np.sin(E)[:, None] * self.Q

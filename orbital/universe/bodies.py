"""Celestial body catalogue: the physical definition of a planetary system."""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..constants import G, JD_J2000, OBLIQUITY_J2000

DATA = Path(__file__).resolve().parents[2] / "data"


@dataclass
class Body:
    name: str
    kind: str                       # star | planet | dwarf | moon | asteroid | comet
    parent: str | None
    gm: float                       # m^3/s^2
    radius: float                   # mean radius, m (collision sphere)
    state: np.ndarray               # barycentric [x y z vx vy vz] at the epoch
    j2: float = 0.0
    j2_radius: float = 0.0
    pole_ra_deg: float = 0.0
    pole_dec_deg: float = 90.0
    pm_deg: float = 0.0             # prime meridian angle at J2000
    spin_deg_per_day: float = 0.0
    note: str = ""
    reference: dict = field(default_factory=dict)  # {days after epoch: JPL state}, for validation

    @property
    def mass(self):
        return self.gm / G

    @property
    def surface_gravity(self):
        return self.gm / self.radius ** 2

    @property
    def spin_rate(self):
        """Rotation rate, rad/s (negative = retrograde about the IAU pole)."""
        return math.radians(self.spin_deg_per_day) / 86400.0


def equatorial_to_ecliptic(v):
    e = math.radians(OBLIQUITY_J2000)
    c, s = math.cos(e), math.sin(e)
    x, y, z = v
    return np.array([x, c * y + s * z, -s * y + c * z])


def body_axes(body, t, epoch_jd):
    """Rows are the body-fixed X (prime meridian), Y and Z (pole) axes, ecliptic frame.

    Uses the IAU linear rotation model; pole precession is neglected.
    """
    ra, dec = math.radians(body.pole_ra_deg), math.radians(body.pole_dec_deg)
    node = np.array([-math.sin(ra), math.cos(ra), 0.0])  # ascending node of the equator on ICRF XY
    pole = np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])
    days = epoch_jd - JD_J2000 + t / 86400.0
    w = math.radians((body.pm_deg + body.spin_deg_per_day * days) % 360.0)
    x = math.cos(w) * node + math.sin(w) * np.cross(pole, node)
    return np.array([equatorial_to_ecliptic(a) for a in (x, np.cross(pole, x), pole)])


class BodySystem:
    """Immutable set of bodies as flat arrays, ready for the numerical kernels."""

    def __init__(self, bodies, epoch_jd=2461406.5):
        self.bodies = list(bodies)
        self.epoch_jd = epoch_jd
        self.names = [b.name for b in self.bodies]
        self._index = {n: i for i, n in enumerate(self.names)}
        self.parent = np.array([-1 if b.parent is None else self._index[b.parent] for b in self.bodies])
        self.gm = np.array([b.gm for b in self.bodies])
        self.radius = np.array([b.radius for b in self.bodies])
        self.j2k = np.array([1.5 * b.j2 * b.j2_radius ** 2 for b in self.bodies])
        self.pole = np.array([body_axes(b, 0.0, epoch_jd)[2] for b in self.bodies])
        self.spin = np.array([b.spin_rate for b in self.bodies])
        self.pos0 = np.array([b.state[:3] for b in self.bodies], dtype=float)
        self.vel0 = np.array([b.state[3:] for b in self.bodies], dtype=float)
        self.soi = self._spheres_of_influence()

    def __len__(self):
        return len(self.bodies)

    def index(self, name):
        return self._index[name]

    def _spheres_of_influence(self):
        """Laplace radius a(m/M)^(2/5), from the epoch distance to the parent.

        Used only to choose the reference body for coordinates and display.
        It never switches gravity on or off.
        """
        soi = np.full(len(self.bodies), np.inf)
        for i, p in enumerate(self.parent):
            if p >= 0:
                d = np.linalg.norm(self.pos0[i] - self.pos0[p])
                soi[i] = d * (self.gm[i] / self.gm[p]) ** 0.4
        return soi


def load_solar_system(path=None):
    d = json.loads(Path(path or DATA / "solar_system.json").read_text())
    bodies = []
    for b in d["bodies"]:
        b.pop("horizons_target")
        b.pop("equatorial_radius")
        b["state"] = np.array(b["state"])
        b["reference"] = {day: np.array(s) for day, s in zip(d["reference_days"], b["reference"])}
        bodies.append(Body(**b))
    return BodySystem(bodies, d["epoch_jd_tdb"])

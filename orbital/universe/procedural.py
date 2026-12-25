"""Deterministic procedural star systems.

Ported from the original project's universe.py (kept in legacy/): every value is
derived from a SHA-256 hash of its coordinates, so nothing needs to be stored and
the same coordinates always give the same system.

Changes from the original:
* Each property draws from its own hash stream. The original seeded "does a star
  exist?" and "what type is it?" identically, which made every star a Red Dwarf.
* Planets get mass, eccentricity, inclination and velocity, so the result is a
  BodySystem that the real physics engine can run. Radii depend on planet type.
* Orbits closer than 10 mutual Hill radii are dropped as unstable.
"""
import hashlib
import math
import random

import numpy as np

from ..constants import AU, G
from ..physics import kepler
from .bodies import Body, BodySystem

GM_SUN = 1.32712440041e20
STAR_CHANCE = 0.075

# mass in solar masses, radius in metres
STAR_DATA = {
    "Red Dwarf":    {"temp_k": (2300, 3900),      "mass_msun": (0.08, 0.45), "radius": (0.1 * 6.957e8, 0.45 * 6.957e8)},
    "Yellow Star":  {"temp_k": (5300, 6000),      "mass_msun": (0.8, 1.04),  "radius": (0.85 * 6.957e8, 1.1 * 6.957e8)},
    "Blue Giant":   {"temp_k": (10000, 33000),    "mass_msun": (2.1, 16),    "radius": (2 * 6.957e8, 7 * 6.957e8)},
    "White Dwarf":  {"temp_k": (8000, 40000),     "mass_msun": (0.5, 1.4),   "radius": (3e6, 9e6)},
    "Neutron Star": {"temp_k": (600000, 1000000), "mass_msun": (1.4, 2.2),   "radius": (1.1e4, 1.3e4)},
}
# semi-major axis range (AU, original values), radius (km), mean density (kg/m^3), atmosphere chance (original)
PLANET_DATA = {
    "Rocky":     ((0.3, 2.2),  (1500, 8000),   (3900, 5600), 0.25),
    "Volcanic":  ((0.2, 1.8),  (1500, 7000),   (3500, 5600), 0.4),
    "Desert":    ((0.5, 2.5),  (2500, 8000),   (3700, 5500), 0.6),
    "Ocean":     ((0.7, 2.8),  (4000, 10000),  (2500, 5500), 0.9),
    "Ice World": ((2.5, 15.0), (1000, 25000),  (1300, 2000), 0.5),
    "Gas Giant": ((4.0, 30.0), (30000, 75000), (700, 1700),  1.0),
}


def _rng(coords, purpose):
    key = ":".join(str(c) for c in (*coords, purpose))
    return random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))


def star_exists(coords):
    return _rng(coords, "exists").random() < STAR_CHANCE


def star_type(coords):
    return _rng(coords, "star").choice(list(STAR_DATA))


def generate_region(center, radius):
    cx, cy, cz = center
    span = range(-radius, radius + 1)
    return [{"coords": c, "star_type": star_type(c)}
            for dx in span for dy in span for dz in span
            if star_exists(c := (cx + dx, cy + dy, cz + dz))]


def describe_system(coords):
    kind = star_type(coords)
    rng = _rng(coords, "star properties")
    data = STAR_DATA[kind]
    f = rng.random()  # heavier stars are hotter and (except degenerate ones) larger
    lerp = lambda pair, x: pair[0] + (pair[1] - pair[0]) * x
    degenerate = kind in ("White Dwarf", "Neutron Star")
    planets = []
    for i in range(_rng(coords, "planet count").randint(0, 8)):
        r = _rng(coords, f"planet {i}")
        ptype = r.choice(list(PLANET_DATA))
        axis, size, rho, air = PLANET_DATA[ptype]
        radius = r.uniform(*size) * 1e3
        planets.append({
            "type": ptype, "a": r.uniform(*axis) * AU, "radius": radius,
            "gm": G * 4 / 3 * math.pi * radius ** 3 * r.uniform(*rho),
            "has_atmosphere": r.random() < air,
            "e": r.uniform(0, 0.08), "i": math.radians(r.uniform(0, 3)),
            "angles": [r.uniform(0, 2 * math.pi) for _ in range(3)],
        })
    gm = lerp(data["mass_msun"], f) * GM_SUN
    planets.sort(key=lambda p: p["a"])
    stable = []
    for p in planets:
        if stable:
            q = stable[-1]
            hill = (p["a"] + q["a"]) / 2 * ((p["gm"] + q["gm"]) / (3 * gm)) ** (1 / 3)
            if p["a"] - q["a"] < 10 * hill:
                continue
        stable.append(p)
    return {"coords": tuple(coords), "star_type": kind, "gm": gm, "temp_k": lerp(data["temp_k"], f),
            "radius": lerp(data["radius"], 1 - f if degenerate else f), "planets": stable}


def build_system(coords):
    """A BodySystem in its centre-of-mass frame, ready for the ephemeris."""
    d = describe_system(coords)
    tag = "-".join(map(str, coords))
    bodies = [Body(f"Star {tag}", "star", None, d["gm"], d["radius"], np.zeros(6), note=d["star_type"])]
    for n, p in enumerate(d["planets"]):
        el = kepler.Elements(p["a"], p["e"], p["i"], *p["angles"], d["gm"] + p["gm"])
        bodies.append(Body(f"{tag}-P{n + 1}", "planet", bodies[0].name, p["gm"], p["radius"],
                           np.concatenate(kepler.to_state(el)), note=p["type"]))
    gm = np.array([b.gm for b in bodies])
    centre = (gm[:, None] * np.array([b.state for b in bodies])).sum(0) / gm.sum()
    for b in bodies:
        b.state = b.state - centre
    return BodySystem(bodies)

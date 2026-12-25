"""Starting situations. All of them use the same universe and physics."""
import math

import numpy as np

from ..physics import kepler
from ..physics.propagator import State
from ..spacecraft.design import load_designs
from .world import World

DESIGNS = load_designs()


def orbit_state(world, body, periapsis_alt, apoapsis_alt, inclination=0.0, raan=0.0, argp=0.0, anomaly=0.0):
    """State on an orbit given by altitudes (m) and angles (deg) relative to the body's equator."""
    s = world.system
    i = s.index(body)
    rp, ra = s.radius[i] + min(periapsis_alt, apoapsis_alt), s.radius[i] + max(periapsis_alt, apoapsis_alt)
    el = kepler.Elements((rp + ra) / 2, (ra - rp) / (ra + rp), *map(math.radians, (inclination, raan, argp, anomaly)), s.gm[i])
    r, v = kepler.to_state(el)
    z = s.pole[i]
    x = np.cross([0.0, 0.0, 1.0], z)  # where the equator crosses the ecliptic
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-9 else np.array([1.0, 0, 0])
    axes = np.array([x, np.cross(z, x), z])
    return State(i, r @ axes, v @ axes, 0.0)


def spawn_in_orbit(world, design, name, body, periapsis_alt, apoapsis_alt, side=0, **angles):
    state = orbit_state(world, body, periapsis_alt, apoapsis_alt, **angles)
    return world.add_craft(name, DESIGNS[design], state, side=side)


def _established(w):
    spawn_in_orbit(w, "Harbour", "Harbour Station", "Earth", 418e3, 422e3, inclination=51.6)
    spawn_in_orbit(w, "Dray", "Dray 1", "Earth", 400e3, 400e3, inclination=51.6, anomaly=-5)
    spawn_in_orbit(w, "Ox", "Ox 1", "Earth", 600e3, 600e3, inclination=28.5, raan=60)
    spawn_in_orbit(w, "Halberd", "Halberd", "Earth", 500e3, 500e3, inclination=28.5, raan=60, anomaly=40)
    spawn_in_orbit(w, "Kestrel", "Kestrel 1", "Earth", 700e3, 700e3, inclination=98.2, raan=120)
    for n, a in enumerate((0, 120, 240)):
        spawn_in_orbit(w, "Relay-G", f"Relay {n + 1}", "Earth", 35793e3, 35793e3, anomaly=a)
    spawn_in_orbit(w, "Kestrel", "Kestrel Luna", "Moon", 2000e3, 5000e3, inclination=80)
    spawn_in_orbit(w, "Kestrel", "Kestrel Mars", "Mars", 400e3, 4000e3, inclination=93)
    spawn_in_orbit(w, "Long Wire", "Long Wire", "Earth", 60000e3, 60000e3, inclination=10, raan=200)
    w.craft[0].configure(w.t, radar=True)  # the station's traffic radar
    # Two foreign ships. They only follow their orbits: nothing commands them yet.
    spawn_in_orbit(w, "Kestrel", "Foreign Kestrel", "Earth", 900e3, 1400e3, side=1, inclination=63.4, raan=20)
    spawn_in_orbit(w, "Halberd", "Foreign Halberd", "Moon", 3000e3, 9000e3, side=1, inclination=35)


SCENARIOS = {
    "established": ("Established Solar System", _established),
    "blank": ("Blank Sandbox", lambda w: None),
}


def build(key):
    world = World()
    SCENARIOS[key][1](world)
    return world

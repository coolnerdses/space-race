from collections import Counter

import numpy as np

from orbital.constants import DAY
from orbital.physics.ephemeris import Ephemeris
from orbital.universe import procedural


def test_same_coordinates_always_give_the_same_system():
    assert procedural.describe_system((3, -2, 7)) == procedural.describe_system((3, -2, 7))


def test_star_types_vary():
    """The original generator reused one random stream, so every star was a Red Dwarf."""
    kinds = Counter(s["star_type"] for s in procedural.generate_region((0, 0, 0), 10))
    assert len(kinds) == len(procedural.STAR_DATA) and max(kinds.values()) < 0.5 * sum(kinds.values())


def test_generated_system_runs_in_the_real_physics():
    coords = next(s["coords"] for s in procedural.generate_region((0, 0, 0), 6)
                  if len(procedural.describe_system(s["coords"])["planets"]) >= 3)
    system = procedural.build_system(coords)
    eph = Ephemeris(system)
    a, b = eph.invariants(0.0), eph.invariants(50 * DAY)
    assert abs(b.energy / a.energy - 1) < 1e-8
    assert np.linalg.norm(a.momentum) < 1e-9 * eph.momentum_scale(0.0)

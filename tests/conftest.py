import numpy as np
import pytest

from orbital.constants import OBLIQUITY_J2000
from orbital.physics.ephemeris import Ephemeris
from orbital.universe.bodies import Body, BodySystem, load_solar_system


@pytest.fixture(scope="session")
def solar():
    return load_solar_system()


@pytest.fixture(scope="session")
def solar_eph(solar):
    return Ephemeris(solar)


def lone_body(gm=3.986004418e14, radius=6.378e6, j2=0.0, **kw):
    """A single body at rest, pole along ecliptic north: the exact two-body problem."""
    b = Body(name="Primary", kind="planet", parent=None, gm=gm, radius=radius, j2=j2,
             j2_radius=radius, pole_ra_deg=270.0, pole_dec_deg=90 - OBLIQUITY_J2000, state=np.zeros(6), **kw)
    return BodySystem([b])

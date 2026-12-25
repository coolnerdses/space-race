"""N-body celestial motion, validated against JPL Horizons reference states."""
import numpy as np
import pytest

from orbital.physics.ephemeris import Ephemeris
from orbital.physics.gravity import nbody_accel
from orbital.universe.bodies import Body, BodySystem

DAY = 86400.0


def two_body():
    mu1, mu2, d = 1.0e14, 2.0e13, 5.0e7
    v = np.sqrt((mu1 + mu2) / d)
    f1, f2 = mu2 / (mu1 + mu2), mu1 / (mu1 + mu2)
    return BodySystem([
        Body(name="A", kind="planet", parent=None, gm=mu1, radius=1e6, state=np.array([-f1 * d, 0, 0, 0, -f1 * v, 0])),
        Body(name="B", kind="moon", parent="A", gm=mu2, radius=1e6, state=np.array([f2 * d, 0, 0, 0, f2 * v, 0])),
    ]), 2 * np.pi * np.sqrt(d ** 3 / (mu1 + mu2))


def test_two_body_orbit_closes_after_one_period():
    system, period = two_body()
    eph = Ephemeris(system, step=60.0)
    p0, _ = eph.states(0.0)
    p1, _ = eph.states(period)
    assert np.linalg.norm(p1 - p0, axis=1).max() < 5e-2  # metres, on a 50,000 km orbit


def test_acceleration_conserves_momentum_including_oblateness(solar):
    acc = np.zeros((len(solar), 3))
    nbody_accel(solar.pos0, solar.gm, solar.j2k, solar.pole, acc)
    net = (solar.gm[:, None] * acc).sum(0)
    assert np.linalg.norm(net) < 1e-12 * np.abs(solar.gm[:, None] * acc).sum()


def test_j2_acceleration_matches_closed_form():
    # On the equator the J2 term adds 1.5*J2*(R/r)^2 to gravity; over the pole it removes twice that.
    acc = np.zeros((2, 3))
    gm, r, k = np.array([4e14, 1e-3]), 7e6, 1.5 * 1e-3 * 6.4e6 ** 2
    pole = np.array([[0, 0, 1.0], [0, 0, 1.0]])
    f = k / r ** 2
    nbody_accel(np.array([[0, 0, 0], [r, 0, 0.0]]), gm, np.array([k, 0]), pole, acc)
    assert acc[1, 0] == pytest.approx(-gm[0] / r ** 2 * (1 + f), rel=1e-12)
    acc[:] = 0
    nbody_accel(np.array([[0, 0, 0], [0, 0, r]]), gm, np.array([k, 0]), pole, acc)
    assert acc[1, 2] == pytest.approx(-gm[0] / r ** 2 * (1 - 2 * f), rel=1e-12)


def test_energy_and_momentum_conserved_over_100_days(solar_eph):
    a, b = solar_eph.invariants(0.0), solar_eph.invariants(100 * DAY)
    assert abs(b.energy / a.energy - 1) < 1e-10
    assert np.linalg.norm(b.momentum - a.momentum) < 1e-10 * solar_eph.momentum_scale(0.0)
    assert np.linalg.norm(b.angular_momentum - a.angular_momentum) < 1e-10 * np.linalg.norm(a.angular_momentum)


def test_interpolation_error_is_below_a_centimetre(solar):
    """Values between stored nodes must agree with directly integrating to that instant."""
    coarse, fine = Ephemeris(solar), Ephemeris(solar, node_tolerance=0.0)
    for t in (12345.6, 90001.0, 200123.4):
        dp = np.linalg.norm(coarse.states(t)[0] - fine.states(t)[0], axis=1)
        assert dp.max() < 1e-2, solar.names[int(dp.argmax())]


# Allowed error in km against JPL after 30 days.
# Phobos and Deimos are limited by Mars' equatorial C22/S22 gravity terms, which the force
# model omits (verified: adding them cuts the 10-day error from 98 to 16 km and 68 to 6 km).
# Io and Europa are limited by Jupiter's J4. See docs/PHYSICS.md.
LIMITS_30D = {"Mercury": 20, "Venus": 5, "Earth": 5, "Moon": 5, "Mars": 5, "Jupiter": 50, "Saturn": 50,
              "Phobos": 350, "Deimos": 220, "Titan": 50, "Io": 400, "Europa": 200, "Ganymede": 100, "Callisto": 100}


@pytest.mark.parametrize("name", LIMITS_30D)
def test_position_matches_jpl_horizons_after_30_days(solar, solar_eph, name):
    i = solar.index(name)
    ref = solar.bodies[i].reference[30]
    pos, _ = solar_eph.states(30 * DAY)
    assert np.linalg.norm(pos[i] - ref[:3]) / 1e3 < LIMITS_30D[name]


def test_result_does_not_depend_on_how_the_ephemeris_was_extended(solar):
    a, b = Ephemeris(solar), Ephemeris(solar)
    for d in range(1, 11):
        a.states(d * DAY)
    assert np.array_equal(a.states(10 * DAY)[0], b.states(10 * DAY)[0])


def test_checkpoint_restart_is_bit_identical(solar):
    a = Ephemeris(solar)
    t = 5.3 * DAY
    a.ensure(9 * DAY)
    b = Ephemeris(solar, start=a.checkpoint(t))
    assert np.array_equal(a.states(8 * DAY)[0], b.states(8 * DAY)[0])


def test_trimming_the_past_keeps_the_present(solar):
    a = Ephemeris(solar)
    before = a.states(20 * DAY)[0]
    a.trim(15 * DAY)
    assert np.array_equal(before, a.states(20 * DAY)[0])
    with pytest.raises(ValueError):
        a.states(1 * DAY)

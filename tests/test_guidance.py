"""Steering during burns, especially long low-thrust ones."""
import math

import numpy as np
import pytest

from orbital.constants import DAY
from orbital.physics import kepler
from orbital.physics.attitude import rotate
from orbital.sim.manoeuvre import FOLLOW, HOLD, Node
from orbital.sim.prediction import predict
from orbital.sim.scenarios import spawn_in_orbit
from orbital.sim.world import World


@pytest.fixture
def world(solar):
    return World(solar)


def thrust_angle(c, t, axis=0):
    s = c.state(t)
    want = kepler.local_axes(s.r, s.v)[axis]
    return math.degrees(math.acos(np.clip(rotate(c.attitude(t), np.array([1.0, 0, 0])) @ want, -1, 1)))


def test_long_ion_burn_stays_prograde_and_actually_raises_the_orbit(world):
    c = spawn_in_orbit(world, "Long Wire", "LW", "Earth", 60000e3, 60000e3, inclination=10)
    el0 = c.elements(0.0)
    c.receive(0.0, [Node(DAY, (300.0, 0, 0), world.home)])
    p = c.plan
    assert p.steer == FOLLOW and p.t_cutoff - p.t_ignition > 5 * el0.period
    for f in np.linspace(0.02, 0.98, 25):
        t = p.t_ignition + f * (p.t_cutoff - p.t_ignition)
        world.advance(t)
        assert thrust_angle(c, t) < 0.5
    world.advance(c.plan.t_cutoff + 60)
    el = c.elements(world.t)
    # Slow circular spiral: delta-v equals the drop in circular speed (Edelbaum).
    v0 = kepler.circular_velocity(el0.mu, el0.a)
    assert el.a == pytest.approx(el0.mu / (v0 - 300.0) ** 2, rel=0.01)
    assert el.e < 0.03


def test_holding_one_direction_over_many_orbits_is_allowed_but_warned_about(world):
    c = spawn_in_orbit(world, "Long Wire", "LW", "Earth", 60000e3, 60000e3)
    c.receive(0.0, [Node(DAY, (300.0, 0, 0), world.home, HOLD)])
    assert any("orbit" in e.text and "fixed" in e.text for e in world.log)


def test_follow_steering_keeps_a_mixed_direction_in_the_orbital_frame(world):
    c = spawn_in_orbit(world, "Halberd", "H", "Earth", 400e3, 400e3)
    c.receive(0.0, [Node(3000.0, (0.0, 1500.0, 0), world.home, FOLLOW)])
    p = c.plan
    for f in (0.1, 0.5, 0.9):
        t = p.t_ignition + f * (p.t_cutoff - p.t_ignition)
        world.advance(t)
        assert thrust_angle(c, t, axis=1) < 0.5


def test_followed_burn_is_flown_exactly_as_predicted(world):
    c = spawn_in_orbit(world, "Long Wire", "LW", "Earth", 60000e3, 60000e3)
    nodes = [Node(DAY, (40.0, 0, 0), world.home)]
    end = 6 * DAY
    pred = predict(c, 0.0, end, nodes)
    c.receive(0.0, nodes)
    for t in np.arange(20000.0, end, 20000.0):
        world.advance(t)
    world.advance(end)
    assert np.array_equal(pred.rows[-1, 2:5], c.state(end).r)

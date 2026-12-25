"""Flight operations: burns, orders, prediction, collisions of plans with physics, warp and saves."""
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from orbital.constants import AU, C, DAY
from orbital.physics import kepler
from orbital.sim import save
from orbital.sim.manoeuvre import FOLLOW, HOLD, Node
from orbital.sim.prediction import closest_approach, predict
from orbital.sim.scenarios import SCENARIOS, build, spawn_in_orbit
from orbital.sim.timecontrol import TimeControl
from orbital.sim.world import World


@pytest.fixture
def world(solar):
    return World(solar)


def ship(world, design="Dray", body="Earth", pe=400e3, ap=400e3, **kw):
    return spawn_in_orbit(world, design, "Test", body, pe, ap, **kw)


def elements(world, c, t=None):
    return c.elements(world.t if t is None else t)


def test_spawned_ship_has_the_requested_orbit(world):
    c = ship(world, pe=300e3, ap=900e3, inclination=51.6)
    el = elements(world, c)
    R = world.system.bodies[world.system.index("Earth")].radius
    assert el.periapsis - R == pytest.approx(300e3, abs=1)
    assert el.apoapsis - R == pytest.approx(900e3, abs=1)


def test_prograde_burn_raises_apoapsis_as_vis_viva_predicts(world):
    c = ship(world, pe=500e3, ap=500e3)
    el0 = elements(world, c)
    earth = world.system.index("Earth")
    c.receive(0.0, [Node(1800.0, (100.0, 0.0, 0.0), earth)])
    fuel0 = c.propellant(0.0)["LOX/LH2"]
    m0 = c.mass(0.0) - c.plan.rcs_used
    world.advance(2400.0)
    el = elements(world, c)
    v = kepler.circular_velocity(el0.mu, el0.a) + 100
    a = 1 / (2 / el0.a - v * v / el0.mu)
    assert el.a - el0.a == pytest.approx(a - el0.a, rel=0.03)  # J2 makes 'a' breathe slightly
    prop = c.design.propulsion(AU)
    used = fuel0 - c.propellant(world.t)["LOX/LH2"]
    assert used == pytest.approx(m0 * (1 - math.exp(-100 / prop.exhaust_velocity)), rel=1e-6)


def test_burn_is_spread_over_time_not_instantaneous(world):
    c = ship(world, "Halberd")
    c.receive(0.0, [Node(3000.0, (500.0, 0, 0), world.system.index("Earth"))])
    p = c.plan
    assert p.t_cutoff - p.t_ignition > 100
    world.advance((p.t_ignition + p.t_cutoff) / 2)
    assert c.phase == "burn"
    mid = c.mass(world.t)
    world.advance(p.t_cutoff + 1)
    assert c.phase == "coast" and c.mass(world.t) < mid


def test_flown_path_equals_the_predicted_path(world):
    c = ship(world, "Halberd", inclination=28.0)
    nodes = [Node(2500.0, (300.0, 50.0, -20.0), world.system.index("Earth")),
             Node(9000.0, (-120.0, 0.0, 10.0), world.system.index("Earth"))]
    pred = predict(c, 0.0, 15000.0, nodes)
    c.receive(0.0, nodes)
    for t in np.arange(100.0, 15000.1, 100.0):
        world.advance(t)
    s = c.state(15000.0)
    assert np.array_equal(pred.rows[-1, 2:5], s.r) and np.array_equal(pred.rows[-1, 5:8], s.v)
    assert len(pred.burns) == 2


def test_ship_without_enough_propellant_stops_burning_when_dry(world):
    c = ship(world, "Kestrel")
    c.receive(0.0, [Node(6000.0, (50000.0, 0, 0), world.system.index("Earth"))])
    assert any("propellant" in e.text for e in world.log)
    world.advance(c.plan.t_cutoff + 10)
    assert c.propellant(world.t)[c.design.engines[0].propellant] == pytest.approx(0.0, abs=1e-6)


def test_station_without_engines_refuses_the_order(world):
    c = ship(world, "Harbour")
    c.receive(0.0, [Node(6000.0, (10.0, 0, 0), world.system.index("Earth"))])
    assert c.plan is None and any("no propulsion" in e.text.lower() for e in world.log)


def test_leo_to_geo_transfer_flown_with_real_burns(world):
    earth = world.system.index("Earth")
    c = ship(world, "Dray", pe=400e3, ap=400e3)
    r1, r2, mu = elements(world, c).a, 42.164e6, world.system.gm[earth]
    dv1, dv2, tof = kepler.hohmann(mu, r1, r2)
    c.receive(0.0, [Node(3000.0, (dv1, 0, 0), earth), Node(3000.0 + tof, (dv2, 0, 0), earth)])
    world.advance(3000 + tof + 4000)
    el = elements(world, c)
    # The first burn lasts nine minutes, so finite-burn losses must leave it short of the
    # impulsive ideal, by a few percent. The burn itself is checked independently below.
    assert 0.93 * r2 < el.a < r2
    assert el.e < 0.15


@pytest.mark.parametrize("steer", [HOLD, FOLLOW])
def test_long_burn_agrees_with_an_independent_integrator(world, steer):
    """Re-fly a nine-minute burn with SciPy and separately written equations of motion."""
    earth = world.system.index("Earth")
    c = ship(world, "Dray")
    c.receive(0.0, [Node(3000.0, (2400.0, 0, 0), earth, steer)])
    p = c.plan
    world.advance(p.t_ignition)
    s0 = c.state(p.t_ignition)
    world.advance(p.t_cutoff)
    s1 = c.state(p.t_cutoff)
    mu, R, J2, pole = world.system.gm[earth], 6378136.6, 1.08262668e-3, world.system.pole[earth]

    def rhs(t, y):
        r, m = y[:3], s0.mass - p.mdot * t
        d = np.linalg.norm(r)
        z = r @ pole
        g = -mu * r / d ** 3 - 1.5 * J2 * mu * R ** 2 / d ** 5 * ((1 - 5 * z * z / d ** 2) * r + 2 * z * pole)
        way = p.direction if steer == HOLD else y[3:] / np.linalg.norm(y[3:])
        return np.concatenate([y[3:], g + p.thrust * way / m])

    sol = solve_ivp(rhs, (0, p.t_cutoff - p.t_ignition), np.concatenate([s0.r, s0.v]), rtol=1e-11, atol=1e-6)
    # The Sun and Moon are absent from this check: their tide is about 1e-6 m/s^2.
    assert np.linalg.norm(sol.y[:3, -1] - s1.r) < 1.0
    assert np.linalg.norm(sol.y[3:, -1] - s1.v) < 5e-3


# --- communications ----------------------------------------------------------
def test_orders_travel_at_light_speed(world):
    c = ship(world, "Kestrel", body="Mars", pe=500e3, ap=500e3)
    delay = world.transmit(c, [Node(DAY, (10.0, 0, 0), world.system.index("Mars"))])
    pos, _ = world.ephemeris.states(0.0)
    d = np.linalg.norm(pos[world.system.index("Mars")] - pos[world.system.index("Earth")])
    assert delay == pytest.approx(d / C, rel=1e-3) and delay > 180
    world.advance(delay - 1)
    assert c.plan is None
    world.advance(delay + 1)
    assert c.plan is not None


def test_order_that_arrives_too_late_is_not_executed(world):
    c = ship(world, "Kestrel", body="Mars", pe=500e3, ap=500e3)
    world.transmit(c, [Node(60.0, (10.0, 0, 0), world.system.index("Mars"))])
    world.advance(2000.0)
    assert c.plan is None and any("too late" in e.text for e in world.log)


# --- encounters ----------------------------------------------------------------
def test_deorbited_ship_is_destroyed_at_the_surface_and_reported(world):
    c = ship(world, pe=400e3, ap=400e3)
    c.receive(0.0, [Node(1000.0, (-400.0, 0, 0), world.system.index("Earth"))])
    pred = predict(c, 0.0, 9000.0, c.nodes)
    world.advance(9000.0)
    assert c.destroyed and "Earth" in [e.text for e in world.log if "impact" in e.text.lower()][0]
    assert pred.impact[0] == pytest.approx(c.t_destroyed)


def test_closest_approach_between_two_ships(world):
    # Same circular orbit, opposite directions: they meet almost head on, twice per orbit.
    a = ship(world, inclination=0.0, pe=800e3, ap=800e3)
    b = ship(world, inclination=180.0, pe=800e3, ap=800e3, anomaly=180.0)
    pa, pb = predict(a, 0, 8000.0), predict(b, 0, 8000.0)
    ca = closest_approach(world.field, pa, pb)
    assert ca.distance < 60e3
    v = kepler.circular_velocity(elements(world, a).mu, elements(world, a).a)
    assert ca.relative_speed == pytest.approx(2 * v, rel=0.01)


# --- time control ----------------------------------------------------------------
def test_time_never_stops():
    tc = TimeControl()
    assert min(tc.LEVELS) == 1
    tc.set(0)
    assert tc.requested >= 1


def test_warp_slows_before_an_event_and_lands_on_it_at_real_time():
    tc, t, event = TimeControl(), 0.0, 5000.0
    tc.set(100000)
    seen = []
    while t < event:
        w = tc.effective(t, [event])
        seen.append(w)
        t += w / 60
    assert seen[0] > 1000 and seen[-1] < 2.5 and t - event < 0.05


def test_warp_level_does_not_change_the_outcome(solar):
    out = []
    for dt in (0.7, 300.0, 20000.0):
        w = World(solar)
        c = ship(w, "Halberd")
        c.receive(0.0, [Node(1500.0, (50.0, 0, 0), solar.index("Earth"))])
        while w.t < 20000.0:
            w.advance(min(w.t + dt, 20000.0))
        assert any("cut-off" in e.text for e in w.log)  # the burn really happened
        out.append(np.concatenate([c.state(w.t).r, c.state(w.t).v, [c.mass(w.t)], c.attitude(w.t)]))
    assert np.array_equal(out[0], out[1]) and np.array_equal(out[0], out[2])


# --- scenarios and saves ------------------------------------------------------------
def test_scenarios_share_the_same_universe():
    full, blank = build("established"), build("blank")
    assert len(full.craft) >= 6 and len(blank.craft) == 0
    assert np.array_equal(full.ephemeris.states(1e5)[0], blank.ephemeris.states(1e5)[0])
    assert set(SCENARIOS) == {"established", "blank"}


@pytest.mark.parametrize("when", [500.0, "slew", "burn"])
def test_save_and_load_continue_bit_identically(solar, tmp_path, when):
    a = World(solar)
    c = ship(a, "Halberd")
    earth = solar.index("Earth")
    c.receive(0.0, [Node(3000.0, (400.0, 0, 0), earth), Node(8000.0, (0, 60.0, 0), earth)])
    p = c.plan
    a.advance({"slew": p.t_slew + 5, "burn": p.t_ignition + 5}.get(when, when))
    save.save(a, tmp_path / "s.json")
    b = save.load(tmp_path / "s.json")
    a.advance(12000.0), b.advance(12000.0)
    x, y = a.craft[0], b.craft[0]
    assert np.array_equal(x.state(a.t).r, y.state(b.t).r)
    assert x.mass(a.t) == y.mass(b.t) and np.array_equal(x.attitude(a.t), y.attitude(b.t))

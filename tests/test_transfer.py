"""Milestone 7: interplanetary transfers."""
import math

import numpy as np
import pytest

from orbital.constants import DAY
from orbital.physics import kepler
from orbital.sim import transfer
from orbital.sim.prediction import closest_approach, predict
from orbital.sim.scenarios import spawn_in_orbit
from orbital.sim.world import World

MU = 1.32712440018e20


@pytest.mark.parametrize("angle", [40.0, 120.0, 200.0, 300.0])
def test_lambert_recovers_a_known_orbit(angle):
    el = kepler.Elements(1.3 * 1.496e11, 0.25, 0.1, 0.4, 0.8, 0.3, MU)
    after = kepler.Elements(el.a, el.e, el.i, el.raan, el.argp, 0.3 + math.radians(angle), MU)
    (r1, v1), (r2, v2) = kepler.to_state(el), kepler.to_state(after)
    tof = el.time_to_nu(after.nu % (2 * math.pi))
    a, b = transfer.lambert(MU, r1, r2, tof)
    assert np.allclose(a, v1, atol=1e-3) and np.allclose(b, v2, atol=1e-3)


def test_departure_velocity_leads_to_the_wanted_excess_velocity():
    mu, r = 3.986e14, np.array([7e6, 1e5, 2e5])
    want = np.array([1200.0, 2900.0, -400.0])
    v = transfer.departure_velocity(mu, r, want)
    el = kepler.from_state(r, v, mu)
    assert math.sqrt(-mu / el.a) == pytest.approx(np.linalg.norm(want), rel=1e-9)
    far = kepler.Elements(el.a, el.e, el.i, el.raan, el.argp, math.acos(-1 / el.e) - 1e-7, mu)
    _, late = kepler.to_state(far)
    assert late @ want / np.linalg.norm(late) / np.linalg.norm(want) == pytest.approx(1.0, abs=1e-5)


def test_the_known_mars_window_of_late_2028_is_found(solar):
    w = World(solar)
    pos, vel = w.ephemeris.states(0.0)
    s = w.system
    found = transfer.windows(s, pos, vel, 0.0, s.index("Earth"), s.index("Mars"), s.radius[s.index("Earth")] + 500e3)
    best = min(found, key=lambda x: x.total)
    # Real missions leave in November-December 2028 (day 670 to 730 after 1 January 2027) with C3 of about 9 km2/s2
    assert 640 < best.depart / DAY < 750 and 150 < (best.arrive - best.depart) / DAY < 400
    assert 3300 < best.dv_depart < 4000


def test_a_planned_transfer_flown_by_the_real_physics_reaches_mars(solar):
    s = solar
    earth, mars = s.index("Earth"), s.index("Mars")
    early = World(s)
    window = min(transfer.windows(s, *early.ephemeris.states(0.0), 0.0, earth, mars, s.radius[earth] + 600e3), key=lambda x: x.total)
    w = World(s, start=early.ephemeris.checkpoint(window.depart - 12 * DAY))
    c = spawn_in_orbit(w, "Dray", "Dray", "Earth", 600e3, 600e3, inclination=51.6, raan=60)
    plan = transfer.plan(c, w.t, mars, window)
    a = closest_approach(w.field, predict(c, w.t, window.arrive + 5 * DAY, [plan.node]), mars)
    assert a.distance == pytest.approx(plan.distance, abs=1e3)
    assert 1.1 < a.distance / s.radius[mars] < 2.0       # close, but not into the ground


def test_a_burn_cannot_be_planned_years_ahead_or_beyond_the_ships_means(solar):
    w = World(solar)
    c = spawn_in_orbit(w, "Kestrel", "K", "Earth", 600e3, 600e3)
    mars = solar.index("Mars")
    with pytest.raises(transfer.NoTransfer, match="too early"):
        transfer.plan(c, 0.0, mars, transfer.Window(600 * DAY, 900 * DAY, 0.0, 0.0))
    with pytest.raises(transfer.NoTransfer, match="cannot do it"):
        transfer.plan(c, 0.0, mars, transfer.Window(2 * DAY, 250 * DAY, 0.0, 0.0), spread=DAY)


def test_a_correction_on_the_way_fixes_a_bad_course(solar):
    w = World(solar)
    s = w.system
    earth, mars = s.index("Earth"), s.index("Mars")
    pos, vel = w.ephemeris.states(0.0)
    arrive = 250 * DAY
    w.ephemeris.ensure(arrive)
    r1 = pos[earth] - pos[0] + np.array([3e9, 2e9, 0.0])
    v1, _ = transfer.lambert(s.gm[0], r1, w.ephemeris.states(arrive)[0][mars] - w.ephemeris.states(arrive)[0][0], arrive)
    from orbital.physics.propagator import State
    from orbital.sim.scenarios import DESIGNS
    c = w.add_craft("Ox", DESIGNS["Ox"], State(0, r1, v1 + np.array([25.0, -10.0, 5.0]), 0.0))
    before = closest_approach(w.field, predict(c, 0.0, arrive + 5 * DAY), mars).distance
    fix = transfer.correct(c, 0.0, 2 * DAY, mars, arrive)
    after = closest_approach(w.field, predict(c, 0.0, arrive + 5 * DAY, [fix.node]), mars).distance
    assert before > 1e8 and after < 2e7 and fix.node.magnitude < 200


def test_impossible_requests_are_refused(solar):
    w = World(solar)
    s = w.system
    moon = spawn_in_orbit(w, "Ox", "Ox", "Moon", 600e3, 600e3)
    window = transfer.Window(20 * DAY, 220 * DAY, 0.0, 0.0)
    with pytest.raises(transfer.NoTransfer):
        transfer.plan(moon, 0.0, s.index("Mars"), window)

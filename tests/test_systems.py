"""Milestone 4: power, heat, damage, and how they affect flight."""
import math

import numpy as np
import pytest

from orbital.constants import AU, DAY
from orbital.physics.shadow import sunlight
from orbital.sim import damage, save
from orbital.sim.manoeuvre import Node
from orbital.sim.prediction import predict, predict_auto
from orbital.sim.scenarios import DESIGNS, build, spawn_in_orbit
from orbital.sim.world import World


@pytest.fixture
def world(solar):
    return World(solar)


def ship(world, design="Halberd", alt=500e3, body="Earth", **kw):
    return spawn_in_orbit(world, design, design, body, alt, alt, **kw)


def part(c, kind):
    return next(i for i, p in enumerate(c.design.parts) if p.kind == kind)


def wreck(world, c, kind):
    for i, p in enumerate(c.design.parts):
        if p.kind == kind:
            c.damage_part(world.t, i, 1.0)


def logged(world, text):
    return any(text in e.text for e in world.log)


# --- sunlight ----------------------------------------------------------------
def test_eclipse_geometry(world):
    env = world.field.covering(0.0)
    pos, _ = world.ephemeris.states(0.0)
    e = world.home
    s = (pos[e] - pos[0]) / np.linalg.norm(pos[e] - pos[0])
    side = np.cross(s, [0, 0, 1.0])
    assert sunlight(env, e, 0.0, -s * 7e6) == 1.0                  # day side
    assert sunlight(env, e, 0.0, s * 7e6) == 0.0                   # umbra
    assert sunlight(env, e, 0.0, s * 7e6 + side * 9e6) == 1.0      # behind, but clear of the shadow
    edge = [sunlight(env, e, 0.0, s * 4.2e7 + side * y) for y in np.linspace(6.0e6, 6.8e6, 80)]
    assert np.all(np.diff(edge) >= -1e-9) and any(0.05 < x < 0.95 for x in edge)  # penumbra
    beyond = s * 2.0e9  # past the tip of Earth's umbra the Sun is only ringed, not hidden
    assert 0.0 < sunlight(env, e, 0.0, beyond) < 1.0


def test_low_orbit_eclipse_lasts_as_long_as_geometry_says(world):
    c = ship(world, "Kestrel", 500e3)
    dark = 0
    period = c.elements(0.0).period
    ts = np.linspace(0, period, 400)
    for t in ts:
        world.advance(t)
        s = c.state(t)
        dark += sunlight(world.field.env, s.ref, t, s.r) < 0.5
    R, a = 6.371e6, 6.871e6
    longest = math.asin(R / a) / math.pi
    assert 0.2 < dark / 400 <= longest + 0.01


# --- energy ------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(DESIGNS))
def test_all_energy_is_accounted_for(world, name):
    c = ship(world, name, 800e3)
    s = c.systems
    u0 = s.stored_energy()
    world.advance(DAY)
    e = s.ledger()
    gain = s.stored_energy() - u0
    flow_in = e["solar"] + e["reactor"] + e["engine"]
    assert flow_in > 0
    assert gain == pytest.approx(flow_in - e["radiated"] - e["jet"], abs=1e-6 * flow_in)


@pytest.mark.parametrize("scenario_ship", range(11))
def test_healthy_starting_ships_run_indefinitely(scenario_ship):
    """No preset may overheat, freeze or run flat simply by existing."""
    w = build("established")
    w.craft = [w.craft[scenario_ship]]
    c = w.craft[0]
    for d in range(1, 9):
        w.advance(d * DAY)
        s = c.systems
        assert np.all(s.health == 1.0), [p.name for p, h in zip(c.design.parts, s.health) if h < 1]
        assert not s.failed, [(c.design.parts[i].name, round(s.T[i])) for i in s.failed]
        assert s.shed == 0


def test_battery_drains_in_eclipse_and_recharges_in_sunlight(world):
    c = ship(world, "Kestrel", 500e3)
    low, period = 1.0, c.elements(0.0).period
    for t in np.linspace(0, 3 * period, 300):
        world.advance(t)
        low = min(low, c.systems.charge_fraction)
    assert 0.4 < low < 0.95
    for t in np.linspace(3 * period, 4 * period, 100):
        world.advance(t)
        if c.systems.charge_fraction > 0.98:
            return
    pytest.fail("battery never recovered")


def test_power_is_cut_in_order_of_priority(world):
    c = ship(world, "Kestrel", 700e3)
    wreck(world, c, "solar")
    order = []
    for t in np.arange(0, 3 * DAY, 300.0):
        world.advance(t)
        for kind in ("optical", "radio", "wheels", "computer"):
            if kind not in order and not c.systems.on[part(c, kind)]:
                order.append(kind)
    assert order == ["optical", "radio", "wheels", "computer"]


def test_ship_without_power_cannot_receive_orders(world):
    c = ship(world, "Kestrel", 700e3)
    wreck(world, c, "solar")
    world.advance(2 * DAY)
    world.transmit(c, [Node(world.t + 5000, (10.0, 0, 0), world.home)])
    world.advance(world.t + 60)
    assert c.plan is None and logged(world, "no link")   # its silence is known, so the orders wait
    c.receive(world.t, [Node(world.t + 5000, (10.0, 0, 0), world.home)])
    assert c.plan is None and logged(world, "orders lost")  # and a signal sent anyway is not acted on


# --- heat -----------------------------------------------------------------------------
def test_losing_radiators_overheats_the_reactor_and_cascades(world):
    c = ship(world, "Long Wire", 40000e3)
    world.advance(DAY)
    r = part(c, "reactor")
    calm = c.systems.T[r]
    wreck(world, c, "radiator")
    c.receive(world.t, [Node(world.t + 600, (200.0, 0, 0), world.home)])
    peak = calm
    for _ in range(400):
        world.advance(world.t + 600)
        peak = max(peak, c.systems.T[r])
    assert peak > calm + 200
    assert not c.systems.on[r]                       # reactor shut down
    assert logged(world, "Fission reactor")
    assert c.phase != "burn"                         # and the electric engines went with it


def test_losing_one_radiator_only_raises_temperature(world):
    a, b = ship(world, "Long Wire", 40000e3), ship(world, "Long Wire", 40000e3)
    b.damage_part(0.0, part(b, "radiator"), 1.0)
    world.advance(2 * DAY)
    r = part(a, "reactor")
    assert a.systems.T[r] + 10 < b.systems.T[r] and b.systems.on[r]


# --- effects on flight -------------------------------------------------------------------
def test_solar_electric_ship_coasts_through_eclipse(world):
    c = ship(world, "Relay-G", 2000e3)
    c.receive(0.0, [Node(1000.0, (5.0, 0, 0), world.home)])
    lit = dark = 0
    t = c.plan.t_ignition + 1
    while c.phase != "coast" or world.t < t:
        world.advance(world.t + 60)
        if c.phase == "burn":
            st = c.state(world.t)
            f = sunlight(world.field.env, st.ref, world.t, st.r)
            if f == 0.0 and c.systems_age(world.t) > 0:
                assert c.thrust_now <= 0.29
                dark += c.thrust_now == 0
            lit += f == 1.0 and c.thrust_now > 0.28
        assert world.t < 5 * DAY
    assert lit > 10 and dark > 10
    assert c.dv_delivered == pytest.approx(5.0, rel=1e-6)


def test_eclipsed_burn_is_still_flown_as_predicted(world):
    c = ship(world, "Relay-G", 2000e3)
    nodes = [Node(1000.0, (3.0, 0, 0), world.home)]
    end = 1.5 * DAY
    pred = predict(c, 0.0, end, nodes)
    c.receive(0.0, nodes)
    world.advance(5000.0), world.advance(end)
    assert np.array_equal(pred.rows[-1, 2:5], c.state(end).r)


def test_punctured_tank_leaks_until_empty(world):
    c = ship(world, "Dray")
    i = next(k for k, p in enumerate(c.design.parts) if p.propellant == "LOX/LH2")
    c.damage_part(0.0, i, 0.5)
    m0 = c.mass(0.0)
    world.advance(600.0)
    first = m0 - c.mass(600.0)
    assert first > 0
    world.advance(DAY)
    assert c.propellant(DAY)["LOX/LH2"] == 0.0
    assert m0 - c.mass(DAY) == pytest.approx(22000.0, rel=1e-9)


def test_engine_failure_mid_burn_halves_thrust_but_still_delivers_the_delta_v(world):
    c = ship(world)
    c.receive(0.0, [Node(3000.0, (600.0, 0, 0), world.home)])
    world.advance(c.plan.t_ignition + 20)
    full, planned = c.thrust_now, c.plan.t_cutoff
    c.damage_part(world.t, part(c, "engine"), 1.0)
    assert c.thrust_now == pytest.approx(full / 2)
    assert c.plan.t_cutoff > planned + 60
    world.advance(c.plan.t_cutoff + 1)
    assert c.dv_delivered == pytest.approx(600.0, rel=1e-6)


def test_losing_the_flight_computer_stops_the_burn(world):
    c = ship(world)
    c.receive(0.0, [Node(3000.0, (600.0, 0, 0), world.home)])
    world.advance(c.plan.t_ignition + 20)
    c.damage_part(world.t, part(c, "computer"), 1.0)
    assert c.phase == "coast" and c.thrust_now == 0.0 and logged(world, "aborted")


# --- hits ------------------------------------------------------------------------------------
def test_projectile_damages_what_it_passes_through_and_conserves_momentum(world):
    c = ship(world)
    s0, m = c.state(0.0), c.mass(0.0)
    hits = damage.strike(c, 0.0, point=(11.0, 0, 0), direction=(0, 1.0, 0), mass=0.5, speed=8000.0)
    assert {c.design.parts[i].name for i, _ in hits} >= {"LH2 tank A"}
    dv = c.state(0.0).v - s0.v
    assert 0 < np.linalg.norm(dv) * m <= 0.5 * 8000.0 * (1 + 1e-6)
    assert c.systems.health[next(i for i, p in enumerate(c.design.parts) if p.name == "LH2 tank A")] < 1.0


def test_a_miss_does_nothing(world):
    c = ship(world)
    assert damage.strike(c, 0.0, point=(200.0, 0, 0), direction=(0, 1.0, 0), mass=1.0, speed=8000.0) == []
    assert np.all(c.systems.health == 1.0)


def test_heavy_hit_on_bipropellant_tank_explodes_into_its_neighbours(world):
    c = ship(world, "Ox")
    damage.strike(c, 0.0, point=(5.0, 0, 0), direction=(0, 1.0, 0), mass=20.0, speed=9000.0)
    assert logged(world, "exploded")
    hurt = [p.name for p, h in zip(c.design.parts, c.systems.health) if h < 1]
    assert len(hurt) > 3


def test_off_centre_hit_spins_the_ship_and_it_recovers(world):
    c = ship(world)
    damage.strike(c, 0.0, point=(24.0, 0, 0), direction=(0, 1.0, 0), mass=0.2, speed=9000.0)
    assert np.linalg.norm(c.spin) > 0 or c.phase == "recover"
    world.advance(3600.0)
    assert c.phase == "coast" and np.linalg.norm(c.spin) == 0.0


def test_without_attitude_control_the_ship_tumbles_and_conserves_angular_momentum(world):
    from orbital.physics.attitude import rotate
    c = ship(world)
    wreck(world, c, "wheels"), wreck(world, c, "rcs")
    damage.strike(c, 0.0, point=(24.0, 0, 0), direction=(0, 1.0, 0.3), mass=0.2, speed=9000.0)
    I = c.inertia(0.0)
    L0 = rotate(c.attitude(0.0), I @ c.spin)
    assert np.linalg.norm(L0) > 0
    q0 = c.attitude(0.0)
    world.advance(3600.0)
    assert np.allclose(rotate(c.attitude(3600.0), I @ c.spin), L0, atol=1e-4 * np.linalg.norm(L0))
    assert not np.allclose(c.attitude(3600.0), q0)
    c.receive(world.t, [Node(world.t + 3000, (10.0, 0, 0), world.home)])
    assert c.plan is None and logged(world, "attitude control")


# --- the invariants still hold --------------------------------------------------------------------
def test_warp_does_not_change_systems_or_damage(solar):
    out = []
    for dt in (7.3, 500.0, 40000.0):
        w = World(solar)
        c = ship(w, "Relay-G", 1500e3)
        c.receive(0.0, [Node(2000.0, (2.0, 0, 0), w.home)])
        w.advance(1000.0)
        damage.strike(c, 1000.0, point=(0.0, 0, 0), direction=(0, 0.2, 1.0), mass=0.0002, speed=9000.0)
        while w.t < 40000.0:
            w.advance(min(w.t + dt, 40000.0))
        s = c.systems
        out.append(np.concatenate([c.state(w.t).r, s.T, s.health, [s.charge, c.mass(w.t)], c.attitude(w.t)]))
    assert np.array_equal(out[0], out[1]) and np.array_equal(out[0], out[2])


def test_saves_keep_systems_state(solar, tmp_path):
    a = World(solar)
    c = ship(a, "Relay-G", 1500e3)
    c.receive(0.0, [Node(2000.0, (4.0, 0, 0), a.home)])
    c.damage_part(0.0, part(c, "battery"), 0.4)
    a.advance(9000.0)
    save.save(a, tmp_path / "s.json")
    b = save.load(tmp_path / "s.json")
    a.advance(60000.0), b.advance(60000.0)
    x, y = a.craft[0], b.craft[0]
    assert np.array_equal(x.systems.T, y.systems.T) and x.systems.charge == y.systems.charge
    assert np.array_equal(x.state(a.t).r, y.state(b.t).r)


@pytest.mark.parametrize("phase", ["slew", "hold", "burn", "recover"])
def test_a_hit_in_any_phase_survives_warp_and_saving(solar, tmp_path, phase):
    """Hits that land mid-turn, in the pause before ignition, mid-burn, and while stopping a spin."""
    def fly(dt, through_save):
        w = World(solar)
        c = ship(w)
        c.receive(0.0, [Node(3000.0, (400.0, 0, 0), w.home)])
        p = c.plan
        when = {"slew": (p.t_slew + p.t_settle) / 2, "hold": p.t_ignition - 5, "burn": p.t_ignition + 30, "recover": 100.0}[phase]
        w.advance(when)
        if phase == "recover":
            damage.strike(c, when, (24.0, 0, 0), (0, 1.0, 0), 0.2, 9000.0)
            when += 5.0
            w.advance(when)
        assert c.phase == phase
        damage.strike(c, when, (-15.0, 0, 0), (0, 0.4, 1.0), 0.3, 9000.0)
        if through_save:
            save.save(w, tmp_path / "s.json")
            w = save.load(tmp_path / "s.json")
        while w.t < 9000.0:
            w.advance(min(w.t + dt, 9000.0))
        c = w.craft[0]
        return np.concatenate([c.state(w.t).r, c.attitude(w.t), c.systems.T, c.systems.health, [c.mass(w.t)]])
    a, b, d = fly(9000.0, False), fly(41.0, False), fly(700.0, True)
    assert np.isfinite(a).all() and np.array_equal(a, b) and np.array_equal(a, d)


def test_prediction_shows_an_interrupted_burn_and_its_final_orbit(world):
    c = ship(world, "Relay-G", 2000e3)
    nodes = [Node(1000.0, (5.0, 0, 0), world.home)]
    pred, after, ref, _ = predict_auto(c, 0.0, nodes)
    assert np.all(np.diff(pred.t) > 0) and len(pred.burns) > 3 and ref == world.home
    c.receive(0.0, nodes)
    world.advance(c.plan.t_ignition)
    while c.phase == "burn":
        world.advance(world.t + 500.0)
    assert c.t_idle == pytest.approx(pred.burns[-1][1])
    short = predict_auto(c, world.t, None, 1000.0)[0]
    assert short.t_end == pytest.approx(world.t + 1000.0)
    world.advance(world.t + 1000.0)
    assert np.linalg.norm(short.sample([world.t])[0][0] - c.barycentric(world.t)[0]) < 50.0

"""Milestone 6: weapons are objects or beams obeying the same physics as everything else."""
import math

import numpy as np
import pytest

from orbital.combat import aim, beams
from orbital.sensing.network import TRACKED
from orbital.sim import damage, save
from orbital.sim.scenarios import orbit_state, spawn_in_orbit
from orbital.sim.world import World
from orbital.spacecraft.design import find_design


@pytest.fixture
def world(solar):
    return World(solar)


def relays(w):
    return [spawn_in_orbit(w, "Relay-G", f"R{a}", "Earth", 35793e3, 35793e3, anomaly=a) for a in (0, 120, 240)]


def pair(w, gap_deg=2.0, alt=2000e3, foe="Halberd", **kw):
    """Two ships on the same orbit, `gap_deg` apart (about 146 km per degree at 2,000 km)."""
    relays(w)
    a = spawn_in_orbit(w, "Halberd", "Mine", "Earth", alt, alt)
    b = spawn_in_orbit(w, foe, "Foe", "Earth", alt, alt, anomaly=gap_deg, side=1, **kw)
    a.configure(0.0, radar=True)
    b.configure(0.0, radar=True)
    return a, b


def run(w, t, step=10.0, until=None):
    while w.t < t:
        w.advance(min(w.t + step, t))
        if until and until():
            return True
    return False


def shots(w, name):
    return [c for c in w.craft if c.design.name == name]


def passive(ship):
    ship.defend = False


# --- aiming ---------------------------------------------------------------------------------
def test_an_aimed_shot_flown_by_the_real_propagator_meets_its_target(world):
    a, b = pair(world, 4.0)
    run(world, 900.0)
    trk = world.combat.track(a, b.id)
    shot = aim.gun(world.field, trk, a, world.t, 4000.0)
    assert shot is not None and np.linalg.norm(shot.dv) == pytest.approx(4000.0, rel=1e-4)
    c = a.copy()
    c._segment(world.t, shot.dv)
    c.advance(world.t + shot.flight)
    b2 = b.copy()
    b2.advance(world.t + shot.flight)
    miss = np.linalg.norm(c.barycentric(world.t + shot.flight)[0] - b2.barycentric(world.t + shot.flight)[0])
    assert miss < 5 * shot.sigma + 10.0


def test_no_shot_exists_through_the_planet(world):
    a, b = pair(world, 180.0)
    p, v = b.barycentric(0.0)
    assert aim.gun(world.field, aim.exact_track(world.field, b, 0.0), a, 0.0, 4000.0, longest=1200.0) is None


# --- guns -------------------------------------------------------------------------------------
def test_firing_costs_ammunition_energy_heat_and_recoil(world):
    a, b = pair(world)
    run(world, 300.0)
    i = next(k for k, p in enumerate(a.design.parts) if p.kind == "railgun")
    part, shell = a.design.parts[i], find_design(a.design.parts[i].shot)
    charge, T, m, v = a.systems.charge, a.systems.T[i], a.mass(world.t), a.barycentric(world.t)[1]
    before, tanks = a.rounds(i), a.propellant(world.t)["Hydrazine"]
    s = world.combat.fire(a, i, np.array([0.0, 0.0, 1.0]), world.t)
    assert a.rounds(i) == before - part.burst and s.count == part.burst
    used = tanks - a.propellant(world.t)["Hydrazine"]            # thrusters cancel the turning moment
    assert a.mass(world.t) == pytest.approx(m - part.burst * shell.dry_mass - used)
    energy = part.burst * 0.5 * shell.dry_mass * part.muzzle ** 2
    assert charge - a.systems.charge == pytest.approx(energy / part.efficiency, rel=1e-3)
    assert a.systems.T[i] > T
    kick = a.barycentric(world.t)[1] - v
    assert kick @ [0, 0, -1] == pytest.approx(part.burst * shell.dry_mass * part.muzzle / m, rel=1e-3)
    assert np.linalg.norm(s.barycentric(world.t)[1] - v) == pytest.approx(part.muzzle, rel=1e-6)


def test_a_projectile_takes_time_to_arrive_and_wrecks_parts_not_hit_points(world):
    a, b = pair(world, 1.0)
    passive(b)
    run(world, 300.0)
    world.combat.order(a, b.id, "Railgun dorsal", 4)
    world.advance(world.t + 2)
    assert shots(world, "Slug") and min(b.systems.health) == 1.0   # still on its way
    assert run(world, 1500.0, until=lambda: min(b.systems.health) < 1.0)
    assert any("hit by" in e.text and e.craft == "Foe" for e in world.log)


def test_scatter_makes_distant_fire_less_effective(world):
    a, b = pair(world)
    near, far = (aim.expected_hits(10, 200.0, 5e-5 * R, 0.0) for R in (1e6, 1e7))
    assert near == pytest.approx(100 * far, rel=0.02)


# --- weapons are objects: detected, tracked, targeted ------------------------------------------------
def test_projectiles_and_missiles_show_up_as_contacts(world):
    a, b = pair(world, 3.0)
    passive(a)
    run(world, 300.0)
    slug = world.combat.fire(b, next(k for k, p in enumerate(b.design.parts) if p.kind == "railgun"), np.array([0, 0, 1.0]), world.t)
    lance = world.combat.launch(b, "Lance launcher port", a.id, world.t)
    run(world, 330.0, 1.0)
    seen = {c.id: c for c in world.contacts(0)}
    assert slug.id in seen and lance.id in seen
    assert seen[lance.id].status == TRACKED and seen[lance.id].area < 5.0


def test_small_missiles_can_be_ordered_to_shoot_down_an_enemy_missile(world):
    a, b = pair(world, 5.0)
    passive(a)
    run(world, 300.0)
    lance = world.combat.launch(b, "Lance launcher port", a.id, world.t)
    run(world, 340.0, 1.0)
    world.transmit(a, {"engage": lance.id, "weapon": "Dart launcher port", "shots": 3})
    hit = lambda: lance.destroyed or min(lance.systems.health) < 0.5
    assert run(world, 1500.0, 1.0, until=hit)
    assert min(a.systems.health) == 1.0


def test_point_defence_acts_by_itself_and_improves_the_odds(solar):
    def damage_taken(defend):
        w, total = World(solar), 0.0
        a, b = pair(w, 5.0)
        a.defend = defend
        run(w, 300.0)
        for side in ("port", "starboard"):
            w.combat.launch(b, f"Lance launcher {side}", a.id, w.t)
        run(w, 1500.0, 5.0)
        return np.sum(1 - a.systems.health), w
    unprotected, _ = damage_taken(False)
    protected, w = damage_taken(True)
    assert unprotected > 0.5 and protected < 0.3 * unprotected
    assert any("point defence" in e.text for e in w.log)


# --- missiles ------------------------------------------------------------------------------------------
def test_a_guided_missile_steers_onto_a_target_that_dodges(world):
    a, b = pair(world, 5.0)
    passive(b)
    run(world, 300.0)
    m = world.combat.launch(a, "Lance launcher port", b.id, world.t)
    fuel = m.propellant(world.t)["MMH/NTO"]
    run(world, 330.0, 1.0)
    assert m.propellant(world.t)["MMH/NTO"] < fuel and m.mass(world.t) < find_design("Lance").mass_properties({"MMH/NTO": fuel})[0]
    b.push(world.t, np.array([0.0, 0.0, 15.0]) * b.mass(world.t), np.zeros(3))
    assert run(world, 2000.0, 1.0, until=lambda: min(b.systems.health) < 1.0)


def test_a_missile_without_fuel_cannot_correct_its_course(world):
    a, b = pair(world, 5.0)
    passive(b)
    run(world, 300.0)
    m = world.combat.launch(a, "Lance launcher port", b.id, world.t)
    run(world, 330.0, 1.0)
    for i, p in enumerate(m.design.parts):
        if p.kind == "tank":
            m.lose_contents(world.t, i)
    b.push(world.t, np.array([0.0, 0.0, 15.0]) * b.mass(world.t), np.zeros(3))
    run(world, 1500.0, 5.0)
    assert min(b.systems.health) == 1.0


def test_decoys_can_lure_a_missile_away(solar):
    def hurt(decoys):
        w = World(solar)
        a, b = pair(w, 5.0)
        passive(b)
        run(w, 300.0)
        m = w.combat.launch(a, "Lance launcher port", b.id, w.t)
        i = next(k for k, p in enumerate(b.design.parts) if p.name == "Decoy launcher port")
        while w.t < 2000 and min(b.systems.health) == 1.0:
            w.advance(w.t + 1)
            if decoys and m in w.craft and np.linalg.norm(m.barycentric(w.t)[0] - b.barycentric(w.t)[0]) < 90e3 and b.rounds(i) > 0:
                w.combat.fire(b, i, np.array([0, 0, 1.0]), w.t)
        return min(b.systems.health) < 1.0
    assert hurt(False) and not hurt(True)


# --- lasers ---------------------------------------------------------------------------------------------
def test_laser_spot_grows_with_distance_and_needs_a_good_track():
    near, far = beams.spot(1.0, 1e5), beams.spot(1.0, 1e6)
    assert far == pytest.approx(10 * near)
    assert beams.on_target(1.0, 1e5, 1.0, 0.0) > beams.on_target(1.0, 1e6, 1.0, 0.0) > beams.on_target(1.0, 1e6, 1.0, 50.0)


def test_laser_heats_the_target_and_drains_the_ship(world):
    a, b = pair(world, 1.0)
    passive(b)
    run(world, 300.0)
    charge, T = a.systems.charge, b.systems.T[:-2].copy()
    world.combat.order(a, b.id, "Laser cannon", 20)
    run(world, 340.0, 1.0)
    p = next(p for p in a.design.parts if p.kind == "beam")
    assert charge - a.systems.charge > 10 * p.power * 0.9
    assert (b.systems.T[:-2] - T).max() > 5.0


# --- conduct --------------------------------------------------------------------------------------------------
def test_foreign_ships_do_not_start_fights_but_return_fire(world):
    a, b = pair(world, 3.0)
    run(world, 3000.0, 60.0)
    mine = lambda: [c for c in world.craft if c.side == 1 and c.design.munition]
    assert not mine() and b.rounds_of("Lance") == 8
    world.combat.launch(a, "Lance launcher port", b.id, world.t)
    assert run(world, 4500.0, 5.0, until=lambda: b.rounds_of("Lance") < 8)


def test_orders_to_fire_travel_and_need_a_link(world):
    c = spawn_in_orbit(world, "Halberd", "Far", "Mars", 17000e3, 17000e3)
    foe = spawn_in_orbit(world, "Kestrel", "Foe", "Mars", 17000e3, 17000e3, anomaly=1.0, side=1)
    world.advance(600.0)
    delay = world.signal_delay(c)
    world.transmit(c, {"engage": foe.id, "weapon": "Lance launcher port", "shots": 1})
    world.advance(600.0 + delay - 5)
    assert not c.engagements and not shots(world, "Lance")
    run(world, 600.0 + delay + 120)
    assert shots(world, "Lance")


# --- invariants -------------------------------------------------------------------------------------------------
def _battle(solar):
    w = World(solar)
    a, b = pair(w, 4.0)
    w.advance(300.0)
    w.transmit(a, {"engage": b.id, "weapon": "Lance launcher port", "shots": 2})
    w.transmit(a, {"engage": b.id, "weapon": "Railgun dorsal", "shots": 2})
    return w


def _digest(w):
    return [(c.name, c.count, c.state(w.t).r.tobytes(), c.systems.health.tobytes()) for c in w.craft if not c.destroyed], w._heard


def test_warp_does_not_change_a_battle(solar):
    out = []
    for dt in (0.7, 30.0, 700.0):
        w = _battle(solar)
        run(w, 1000.0, dt)
        out.append(_digest(w))
    assert len(out[0][0]) > 5 and out[0] == out[1] == out[2]


def test_a_battle_survives_saving(solar, tmp_path):
    a = _battle(solar)
    run(a, 345.0)
    save.save(a, tmp_path / "s.json")
    b = save.load(tmp_path / "s.json")
    for w in (a, b):
        run(w, 900.0)
    assert _digest(a) == _digest(b)


def test_spent_shots_are_cleared_away(world):
    a, b = pair(world, 3.0)
    run(world, 300.0)
    world.combat.fire(a, next(k for k, p in enumerate(a.design.parts) if p.kind == "gun"), np.array([0, 0, 1.0]), world.t)
    run(world, 6 * 3600.0, 600.0)
    assert not shots(world, "Flak shell") and world.combat.next == math.inf

"""Milestone 6, damage side: a ship whose structure fails breaks into pieces that keep obeying physics."""
import numpy as np
import pytest

from orbital.sim import damage, save
from orbital.sim.scenarios import DESIGNS, spawn_in_orbit
from orbital.sim.world import World


def halberd(world, side=0, **kw):
    return spawn_in_orbit(world, "Halberd", "Halberd", "Earth", 2000e3, 2000e3, side=side, **kw)


def break_truss(world, c):
    """A heavy hit on the main truss."""
    damage.strike(c, world.t, (3.0, 0, 0), (0, 1.0, 0.0), 40.0, 9000.0)


@pytest.fixture
def world(solar):
    w = World(solar)
    w.advance(100.0)
    return w


def test_breaking_the_truss_makes_two_objects_that_conserve_mass_and_momentum(world):
    c = halberd(world)
    whole, r0 = c.mass(world.t), c.barycentric(world.t)[0]
    before = c.loads_at(world.t).sum()
    break_truss(world, c)
    wreck = next(x for x in world.craft if x is not c)
    t = world.t
    lost = before - c.loads_at(t).sum() - wreck.loads_at(t).sum() \
        + DESIGNS["Halberd"].full_magazines @ DESIGNS["Halberd"].round_mass - c.stores.sum() - wreck.stores.sum()
    m1, m2 = c.mass(t), wreck.mass(t)
    assert m1 + m2 + lost == pytest.approx(whole, rel=1e-9)
    assert not {p.name for p in c.design.parts} & {p.name for p in wreck.design.parts}
    assert len(c.design.parts) + len(wreck.design.parts) == len(DESIGNS["Halberd"].parts)
    assert any(p.kind == "computer" for p in c.design.parts)
    assert np.linalg.norm(wreck.barycentric(t)[0] - r0) < 40.0  # it starts where its parts were


def test_splitting_by_itself_changes_neither_total_momentum_nor_centre_of_mass(world):
    c = halberd(world)
    t, m = world.t, c.mass(world.t)
    r, v = c.barycentric(t)
    k = next(i for i, p in enumerate(c.design.parts) if p.name == "Main truss")
    c.damage_part(t, k, 1.0)
    world.break_up(c, t)
    wreck = next(x for x in world.craft if x is not c)
    pieces = [(x.mass(t), *x.barycentric(t)) for x in (c, wreck)]
    assert sum(p[0] for p in pieces) == pytest.approx(m, rel=1e-12)
    assert np.allclose(sum(p[0] * p[1] for p in pieces) / m, r, atol=1e-2)
    assert np.allclose(sum(p[0] * p[2] for p in pieces) / m, v, atol=1e-6)
    world.advance(t + 3000.0)
    assert np.linalg.norm(c.barycentric(world.t)[0] - wreck.barycentric(world.t)[0]) > 100.0


def test_wreckage_is_dead_but_can_be_detected(world):
    for a in (0, 120, 240):
        spawn_in_orbit(world, "Relay-G", f"R{a}", "Earth", 35793e3, 35793e3, anomaly=a)
    foe = halberd(world, side=1, anomaly=3.0)
    eye = halberd(world)
    eye.configure(world.t, radar=True)
    break_truss(world, foe)
    wreck = next(x for x in world.craft if "wreck" in x.name)
    assert not any(wreck.systems.why == 0)
    world.advance(world.t + 600.0)
    row = wreck.signature(world.t)
    from orbital.sensing import columns as K
    assert row[K.RADIO_ON] == 0 and row[K.RADAR_P] == 0 and row[K.SIDE] > 0
    assert world.network.marks[0, wreck.id] > 0


def test_a_broken_ship_survives_saving_and_warp(solar, tmp_path):
    out = []
    for step in (1000.0, 37.0):
        w = World(solar)
        c = halberd(w)
        w.advance(100.0)
        break_truss(w, c)
        while w.t < 1100.0:
            w.advance(min(w.t + step, 1100.0))
        out.append([x.barycentric(w.t)[0].tobytes() + x.systems.T.tobytes() for x in w.craft])
    save.save(w, tmp_path / "s.json")
    b = save.load(tmp_path / "s.json")
    for x in (w, b):
        x.advance(5000.0)
    assert len(out[0]) == 2 and out[0] == out[1]
    assert [x.barycentric(w.t)[0].tobytes() for x in w.craft] == [x.barycentric(b.t)[0].tobytes() for x in b.craft]
    assert [x.design for x in w.craft] == [x.design for x in b.craft]


def test_stored_missiles_explode_when_their_launcher_is_wrecked(world):
    c = halberd(world)
    i = next(k for k, p in enumerate(c.design.parts) if p.shot == "Lance")
    m = c.mass(world.t)
    damage.strike(c, world.t, c.design.parts[i].pos, (0, 0, 1.0), 20.0, 9000.0)  # past the radiators
    assert any("exploded" in e.text for e in world.log)
    assert c.rounds_of("Lance") <= 4
    assert c.mass(world.t) < m


def test_ammunition_counts_towards_mass():
    d = DESIGNS["Halberd"]
    w = World()
    c = halberd(w)
    assert c.mass(0.0) == pytest.approx(d.wet_mass + d.full_magazines @ d.round_mass)

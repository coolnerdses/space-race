"""The place where a combat module plugs in (docs/COMBAT_SPEC.md)."""
import math

from orbital.sim.scenarios import spawn_in_orbit
from orbital.sim.world import World


class Recorder:
    def __init__(self):
        self.next, self.steps = math.inf, []

    def step(self, t):
        self.steps.append(t)
        self.next = t + 10 if len(self.steps) < 4 else math.inf


def test_combat_steps_at_its_own_times_whatever_the_warp(solar):
    out = []
    for dt in (3.0, 500.0):
        w = World(solar)
        w.combat = Recorder()
        w.combat.next = 25.0
        while w.t < 500.0:
            w.advance(min(w.t + dt, 500.0))
        out.append(w.combat.steps)
    assert out == [[25.0, 35.0, 45.0, 55.0]] * 2


def test_an_order_to_fire_wakes_combat_exactly_when_it_arrives(solar):
    w = World(solar)
    for a in (0, 120, 240):
        spawn_in_orbit(w, "Relay-G", f"R{a}", "Earth", 35793e3, 35793e3, anomaly=a)
    c = spawn_in_orbit(w, "Halberd", "H", "Earth", 2000e3, 2000e3)
    w.combat = Recorder()
    delay = w.transmit(c, {"engage": 9, "weapon": "Railgun dorsal", "shots": 2})
    w.advance(100.0)
    assert w.combat.steps[0] == delay and c.engagements == [[9, "Railgun dorsal", 2, delay]]

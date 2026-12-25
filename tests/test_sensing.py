"""Milestone 5: what can be detected, how well it is known, and how word gets around."""
import math

import numpy as np
import pytest

from orbital.constants import AU, C, DAY
from orbital.physics.attitude import rotate
from orbital.sensing import detect, links
from orbital.sensing.network import BEARING, TRACKED
from orbital.sim import damage, save
from orbital.sim.manoeuvre import Node
from orbital.sim.scenarios import spawn_in_orbit
from orbital.sim.world import World


@pytest.fixture
def world(solar):
    return World(solar)


def ship(w, design="Kestrel", alt=700e3, body="Earth", name=None, **kw):
    return spawn_in_orbit(w, design, name or design, body, alt, alt, **kw)


def relays(w):
    return [ship(w, "Relay-G", 35793e3, anomaly=a, name=f"R{a}") for a in (0, 120, 240)]


def run(w, t, step=600.0):
    while w.t < t:
        w.advance(min(w.t + step, t))


def error(w, contact, c):
    """(position error, its size in standard deviations)."""
    d = contact.r - c.barycentric(w.t)[0]
    return np.linalg.norm(d), math.sqrt(d @ np.linalg.solve(contact.P[:3, :3], d))


# --- signatures and detectors ---------------------------------------------------
def test_blackbody_band_fraction_matches_published_tables():
    assert detect.band_fraction(300.0, 8e-6, 12e-6) == pytest.approx(0.2637, abs=0.002)   # F(3600) - F(2400) um K
    assert detect.band_fraction(1000.0, 0.0, 2.898e-6) == pytest.approx(0.250, abs=0.003)  # below the Wien peak


def test_passive_sensors_follow_inverse_square_light():
    near, far = (detect.passive_snr(1000.0, R, 0.3, detect.INFRARED, 0.0, 0.15) for R in (1e8, 2e8))
    assert near / far == pytest.approx(4.0, rel=0.25)       # faint: limited by background
    near, far = (detect.passive_snr(1e9, R, 0.3, detect.INFRARED, 0.0, 0.15) for R in (1e6, 2e6))
    assert near / far == pytest.approx(2.0, rel=0.05)       # bright: limited by the signal's own noise


def test_radar_follows_the_fourth_power_law():
    a, b = (detect.radar_snr(5000.0, 2.3, 100.0, R, False, 0.0) for R in (1e6, 2e6))
    assert a / b == pytest.approx(16.0)


def test_radio_link_obeys_shannon_and_distance():
    near, far = (links.radio_rate(50.0, 0.8, 34.0, R, 40.0, 0.0) for R in (4e8, 1.5e11))
    assert near > far > 1e3
    noise = links.radio_rate(50.0, 0.8, 34.0, 1.5e11, 40.0, 1e-19)
    assert noise < 0.1 * far


# --- seeing -----------------------------------------------------------------------
def test_a_ship_behind_the_planet_is_not_seen(world):
    relays(world)
    ship(world, "Kestrel", 700e3)
    ship(world, "Halberd", 700e3, anomaly=180.0, side=1)
    for r in world.craft[:3]:  # relays carry no cameras, only the scout can see
        assert not any(p.kind in ("optical", "infrared") for p in r.design.parts)
    world.advance(1200.0)
    assert world.contacts(0) == []


def test_a_ship_in_view_is_detected_but_its_identity_is_not_given_away(world):
    relays(world)
    ship(world, "Kestrel", 700e3)
    foe = ship(world, "Halberd", 1500e3, anomaly=20.0, side=1, name="Secret Name")
    world.advance(120.0)
    c, = world.contacts(0)
    assert c.id == foe.id and c.status == BEARING and "Secret" not in c.label
    # Even a bearing is where the light came from, not where the ship is.
    d = foe.barycentric(world.t)[0] - c.origin
    assert c.direction @ d / np.linalg.norm(d) > 0.9


def test_repeated_looks_turn_a_bearing_into_an_orbit_with_honest_uncertainty(world):
    relays(world)
    ship(world, "Kestrel", 1500e3)
    foe = ship(world, "Halberd", 8000e3, anomaly=25.0, inclination=20.0, side=1)
    sizes, sigmas = [], []
    for t in np.arange(600.0, 3 * 3600.0, 300.0):
        world.advance(t)
        for c in world.contacts(0):
            if c.status == TRACKED:
                e, n = error(world, c, foe)
                sizes.append(c.sigma)
                sigmas.append(n)
    assert len(sizes) > 15
    assert np.min(sizes) < 0.2 * sizes[0]        # it gets better with more observations
    assert np.median(sigmas) < 3.5 and np.max(sigmas) < 8   # and the error bars can be trusted
    assert np.median(sigmas) > 0.2


@pytest.mark.parametrize("seed", range(4))
def test_error_bars_can_be_trusted_in_random_situations(solar, seed):
    """Includes ships near the Moon watched from Earth, where a wrong orbit can fit the first looks just as well."""
    rng, sigmas = np.random.default_rng(100 + seed), []
    for _ in range(3):
        w = World(solar)
        relays(w)
        for k in range(4):
            body, alt = ("Moon", rng.uniform(1e6, 6e6)) if k == 3 else ("Earth", rng.uniform(7e5, 3e7))
            ship(w, "Kestrel" if k < 2 else "Halberd", alt, body, side=int(k >= 2), inclination=rng.uniform(0, 180),
                 raan=rng.uniform(0, 360), anomaly=rng.uniform(0, 360))
        for t in range(1200, 9601, 1200):
            w.advance(float(t))
            sigmas += [error(w, c, w.craft_by_id(c.id))[1] for s in (0, 1) for c in w.contacts(s) if c.status == TRACKED]
    assert len(sigmas) > 40
    assert np.median(sigmas) < 2.0 and np.mean(np.array(sigmas) > 5) < 0.05


def test_a_contact_names_every_ship_that_sees_it(world):
    relays(world)
    a, b = ship(world, "Kestrel", 6000e3), ship(world, "Kestrel", 6000e3, anomaly=40.0)
    ship(world, "Halberd", 8000e3, anomaly=20.0, side=1)
    world.advance(120.0)
    c, = world.contacts(0)
    assert {i for i, _ in c.observers} == {a.id, b.id}
    assert all(kinds & (detect.OPTICAL_BIT | detect.INFRARED_BIT) for _, kinds in c.observers)


def test_saves_from_before_observers_were_recorded_still_load(world, tmp_path):
    import json
    relays(world)
    ship(world, "Kestrel", 1500e3)
    ship(world, "Halberd", 1500e3, anomaly=30.0, side=1)
    run(world, 3000.0)
    save.save(world, tmp_path / "s.json")
    d = json.loads((tmp_path / "s.json").read_text())
    for k in ("tracks", "past"):
        d["network"][k] = save._pack(save._unpack(d["network"][k])[..., :74])
    (tmp_path / "s.json").write_text(json.dumps(d))
    w = save.load(tmp_path / "s.json")
    assert len(w.contacts(0)) == 1
    run(w, 6000.0)
    assert w.contacts(0)[0].observers


def test_radar_gives_range_at_once_but_can_be_heard_much_farther_away(world):
    a = ship(world, "Halberd", 1000e3)
    ship(world, "Halberd", 1000e3, anomaly=4.0, side=1)
    a.configure(0.0, radar=True)
    relays(world)
    run(world, 600.0)
    c, = world.contacts(0)
    assert c.status == TRACKED and c.kinds & detect.RADAR_BIT
    see = detect.detection_range(a, world.craft[1], world.field, world.t)
    assert see["heard"] > 20 * see["radar"] > 0


def test_a_hidden_ship_stays_predicted_with_growing_uncertainty(world):
    relays(world)
    ship(world, "Kestrel", 1500e3)
    foe = ship(world, "Halberd", 1500e3, anomaly=30.0, side=1)
    run(world, 5400.0)
    c0, = world.contacts(0)
    assert c0.status == TRACKED
    world.craft[3].damage_part(world.t, next(i for i, p in enumerate(world.craft[3].design.parts) if p.kind == "computer"), 1.0)
    run(world, 5400.0 + 6 * 3600)
    c1, = world.contacts(0)
    assert c1.age > 5 * 3600 and c1.sigma > 2 * c0.sigma
    assert error(world, c1, foe)[1] < 8


def test_a_target_that_manoeuvres_is_noticed_and_found_again(world):
    relays(world)
    ship(world, "Kestrel", 6000e3)
    foe = ship(world, "Halberd", 8000e3, anomaly=25.0, side=1)
    foe.receive(0.0, [Node(6000.0, (300.0, 0, 0), world.home)])
    run(world, 5500.0)
    assert world.contacts(0)[0].status == TRACKED
    run(world, 12000.0)
    c, = world.contacts(0)
    assert c.t_manoeuvre > 5500.0
    e, n = error(world, c, foe)
    assert c.status == TRACKED and e < 100e3 and n < 8


def test_sensors_without_power_see_nothing(world):
    relays(world)
    k = ship(world, "Kestrel", 700e3)
    for i, p in enumerate(k.design.parts):
        if p.kind == "computer":
            k.damage_part(0.0, i, 1.0)
    ship(world, "Halberd", 1500e3, anomaly=20.0, side=1)
    world.advance(1200.0)
    assert world.contacts(0) == []


# --- sharing: the ambush from the design brief ----------------------------------------
def test_a_scout_guides_a_hidden_attacker_through_the_network(world):
    relays(world)
    ship(world, "Kestrel", 1500e3)
    foe = ship(world, "Halberd", 1500e3, anomaly=30.0, side=1)
    hidden = ship(world, "Halberd", 3000e3, body="Moon")
    run(world, 5400.0)
    seen_by_hq = world.contacts(0)
    known = world.contacts(0, node=hidden)
    assert seen_by_hq and known and known[0].id == foe.id
    # What the hidden ship holds is older by at least the light time from the scout.
    assert world.t - known[0].t_known_here >= 0
    assert known[0].delay > np.linalg.norm(hidden.barycentric(world.t)[0] - foe.barycentric(world.t)[0]) / C * 0.9
    assert error(world, known[0], foe)[1] < 8


# --- links ------------------------------------------------------------------------------
def test_no_contact_behind_the_moon_without_a_relay(world):
    pos = world.ephemeris.states(0.0)[0]
    moon = world.system.index("Moon")
    away = (pos[moon] - pos[world.home]) / np.linalg.norm(pos[moon] - pos[world.home])
    behind = None
    for nu in range(0, 360, 10):
        c = ship(world, "Kestrel", 300e3, "Moon", anomaly=nu)
        d = c.barycentric(0.0)[0] - pos[moon]
        if d @ away > 0.97 * np.linalg.norm(d):
            behind = c
            break
        world.remove_craft(c)
    assert behind is not None
    assert not math.isfinite(world.signal_delay(behind))
    world.transmit(behind, [Node(20000.0, (5.0, 0, 0), moon)])
    assert behind.inbox == [] and any("no link" in e.text for e in world.log)
    run(world, 6000.0)          # it comes round the limb and the waiting orders go up
    assert behind.nodes and any("orders received" in e.text for e in world.log)


def test_low_orbit_is_out_of_touch_most_of_the_time_unless_relayed(solar):
    def share(with_relays):
        w = World(solar)
        c = ship(w, "Dray", 420e3, inclination=51.6)
        if with_relays:
            relays(w)
        hit = 0
        for t in np.arange(0.0, 86400.0, 600.0):
            w.advance(t)
            hit += math.isfinite(w.signal_delay(c))
        return hit / 144
    assert share(False) < 0.35
    assert share(True) > 0.9


def test_signal_delay_is_the_light_time_along_the_route(world):
    c = ship(world, "Relay-G", 35793e3)
    for a in range(0, 360, 60):
        c = ship(world, "Relay-G", 35793e3, anomaly=a + 7)
    d = [world.signal_delay(c) for c in world.craft]
    direct = [x for x in d if x < 0.2]
    assert direct and min(direct) > 35786e3 / C


def test_laser_ignores_jamming_but_needs_a_steady_ship(world):
    a = ship(world, "Halberd", 3000e3)
    b = ship(world, "Halberd", 3000e3, anomaly=20.0)
    aside = ship(world, "Halberd", 3000e3, anomaly=10.0, side=1)
    in_line = ship(world, "Halberd", 3000e3, anomaly=-0.3, side=1)  # just behind a, as b looks at it
    net = world.network
    quiet = net.link(a, b)
    assert quiet.medium == "laser"
    in_line.configure(0.0, jammer=True)
    assert net.link(a, b) == quiet
    in_line.configure(0.0, jammer=False)
    a.damage_part(0.0, next(i for i, p in enumerate(a.design.parts) if p.kind == "laser"), 1.0)
    radio = net.link(a, b)
    assert radio.medium == "radio"
    aside.configure(0.0, jammer=True)      # a narrow beam shuts out a jammer to the side
    assert net.link(a, b).rate > 0.95 * radio.rate
    in_line.configure(0.0, jammer=True)    # but not one inside it
    assert net.link(a, b).rate < 0.8 * radio.rate


def test_a_ship_that_loses_its_radio_cannot_report_it(world):
    relays(world)
    c = ship(world, "Dray", 20000e3)
    world.advance(130.0)
    assert math.isfinite(world.report_delay(c))
    c.damage_part(world.t, next(i for i, p in enumerate(c.design.parts) if p.kind == "radio"), 1.0)
    world.advance(4000.0)
    assert not any("damaged" in e.text or "broken" in e.text for e in world.heard())
    assert np.all(world.view_of(c).systems.health == 1.0)


def test_radio_silence_still_hears_but_does_not_report(world):
    relays(world)
    c = ship(world, "Dray", 20000e3)
    world.advance(120.0)
    assert math.isfinite(world.signal_delay(c))
    world.command(c, silent=True)
    world.advance(300.0)
    assert c.silent and math.isfinite(world.signal_delay(c)) and not math.isfinite(world.report_delay(c))
    world.command(c, silent=False)
    world.advance(600.0)
    assert not c.silent and math.isfinite(world.report_delay(c))


# --- delayed knowledge of our own ships -------------------------------------------------------
def test_damage_at_mars_is_only_known_after_the_light_has_arrived(world):
    c = ship(world, "Kestrel", 17000e3, "Mars")
    world.advance(600.0)
    away = world.signal_delay(c)
    assert away > 180
    damage.strike(c, world.t, (0, 0, 0), (0, 1.0, 0.1), 5e-3, 8000.0)
    assert min(c.systems.health) < 1
    told = lambda: any("hit by" in e.text for e in world.heard())
    world.advance(600.0 + away - 20)
    assert not told() and np.all(world.view_of(c).systems.health == 1.0)
    world.advance(600.0 + away + 20)
    assert told() and world.view_of(c) is c


def test_command_cannot_tell_that_a_distant_radio_just_died(world):
    c = ship(world, "Kestrel", 17000e3, "Mars")
    world.advance(600.0)
    away = world.signal_delay(c)
    for i, p in enumerate(c.design.parts):
        if p.kind in ("radio", "laser"):
            c.damage_part(world.t, i, 1.0)
    assert world.signal_delay(c) == pytest.approx(away)
    world.transmit(c, [Node(20000.0, (5.0, 0, 0), world.system.index("Mars"))])
    world.advance(600.0 + away + 5)
    assert not c.nodes and any("orders lost" in e.text for e in world.log)
    assert not any("orders lost" in e.text for e in world.heard())


def test_enemy_events_are_never_announced(world):
    relays(world)
    foe = ship(world, "Kestrel", 700e3, side=1)
    foe.damage_part(0.0, 0, 0.5)
    world.advance(600.0)
    assert not [e for e in world.heard() if e.craft == foe.name]


# --- invariants -----------------------------------------------------------------------------------
def _duel(solar):
    w = World(solar)
    relays(w)
    ship(w, "Kestrel", 1500e3)
    foe = ship(w, "Halberd", 1500e3, anomaly=30.0, side=1)
    foe.receive(0.0, [Node(7000.0, (60.0, 0, 0), w.home)])
    far = ship(w, "Kestrel", 700e3, "Mars")
    w.transmit(far, [Node(9000.0, (3.0, 0, 0), solar.index("Mars"))])
    return w


def _digest(w):
    cs = w.contacts(0) + w.contacts(1)
    return np.concatenate([np.concatenate([c.r, c.v, c.P.ravel(), [c.t_seen, c.n]]) for c in cs]
                          + [c.state(w.t).r for c in w.craft]), [(k, e) for k, e in w._heard]


def test_warp_does_not_change_what_is_known(solar):
    out = []
    for dt in (47.0, 900.0, 12000.0):
        w = _duel(solar)
        run(w, 12000.0, dt)
        out.append(_digest(w))
    assert len(out[0][0]) > 100
    for x in out[1:]:
        assert np.array_equal(out[0][0], x[0]) and out[0][1] == x[1]


def test_saves_keep_tracks_and_reports_in_transit(solar, tmp_path):
    a = _duel(solar)
    run(a, 5000.0)
    damage.strike(a.craft[-1], a.t, (0, 0, 0), (0, 1.0, 0.1), 5e-3, 8000.0)
    a.command(a.craft[3], silent=True)
    save.save(a, tmp_path / "s.json")
    b = save.load(tmp_path / "s.json")
    for w in (a, b):
        run(w, 11000.0)
    x, y = _digest(a), _digest(b)
    assert np.array_equal(x[0], y[0]) and x[1] == y[1]

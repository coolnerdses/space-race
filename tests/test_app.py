"""Drives the real application in a hidden window."""
import time

import numpy as np
import pytest

glfw = pytest.importorskip("glfw")

from orbital.sim.scenarios import DESIGNS
from orbital.ui import app as app_module


class Driver:
    def __init__(self):
        self.app = app_module.App(visible=False)
        self.mouse = (-100.0, -100.0)
        original = self.app.ui.process_inputs

        def with_mouse():
            original()
            app_module.imgui.get_io().add_mouse_pos_event(*self.mouse)

        self.app.ui.process_inputs = with_mouse

    def run(self, frames=3, dt=1 / 60):
        for _ in range(frames):
            self.app.frame(dt)

    def settle(self):
        self.run(40)
        end = time.time() + 20
        self.run(1)
        while not self.app.predictor.idle and time.time() < end:
            time.sleep(0.01)
        self.run(2)
        assert self.app.predictor.errors == []

    def click(self, x, y):
        io = app_module.imgui.get_io()
        self.mouse = (float(x), float(y))
        self.run(2)
        for down in (True, False):
            io.add_mouse_button_event(0, down)
            self.run(1)
        self.run(1)
        self.mouse = (-100.0, -100.0)
        self.run(25)  # leave the double-click window


@pytest.fixture(scope="module")
def driver():
    try:
        d = Driver()
    except Exception as e:
        pytest.skip(f"no OpenGL window available: {e}")
    yield d
    d.app.close()


@pytest.fixture(autouse=True)
def fresh(driver):
    driver.app.new_game("established")
    driver.settle()


def craft(app, name):
    return next(c for c in app.world.craft if c.name == name)


def test_clicking_a_marker_selects_the_ship(driver):
    app = driver.app
    c = craft(app, "Halberd")
    x, y, z = app.cam.project(c.barycentric(app.world.t)[0][None])[0]
    driver.click(x, y)
    assert app.selected_craft is c


def test_clicking_the_orbit_places_a_node_there(driver):
    app = driver.app
    c = craft(app, "Halberd")
    app.select_craft(c)
    app.set_focus("craft", c.id)
    driver.settle()
    view = app.view_state()
    times, pts = view.paths[c.id]
    screen = app.cam.project(pts)
    ok = [k for k in range(len(times) // 8, len(times)) if 320 < screen[k, 0] < 1150 and 80 < screen[k, 1] < 760
          and all(np.hypot(*(screen[k, :2] - app.cam.project(p[None])[0, :2])) > 40 for p, _ in view.craft.values())
          and all(np.hypot(*(screen[k, :2] - app.cam.project(x.r[None])[0, :2])) > 40 for x in view.contacts.values() if x.status == 2)
          and np.hypot(*(screen[k, :2] - app.cam.project(view.pos[app.world.home][None])[0, :2])) > 260]
    k = ok[len(ok) // 2]
    driver.click(*screen[k, :2])
    assert len(app.draft) == 1
    p = app.cam.project(c.trajectory.field.ephemeris.states(app.world.t)[0][app.world.home][None])  # still on screen
    assert p[0, 2] > 0


def test_plan_transmit_burn_and_warp_through_the_interface(driver):
    app = driver.app
    c = craft(app, "Dray 1")
    app.select_craft(c)
    a0 = c.elements(app.world.t).a
    app.add_node(app.world.t + 1500, (150.0, 0, 0))
    driver.settle()
    promised = app.predictor.results[c.id].after
    app.transmit()
    assert app.draft is None
    app.time.set(1000)
    fastest_during_burn = 0.0
    for _ in range(4000):
        before = app.world.t
        driver.run(1)
        if c.phase == "burn":
            fastest_during_burn = max(fastest_during_burn, (app.world.t - before) * 60)
        if any("cut-off" in e.text for e in app.world.log):
            break
    el = c.elements(app.world.t)
    assert el.a - a0 > 200e3
    assert 1 <= fastest_during_burn < 100  # auto-slow kept the burn visible
    assert el.apoapsis == pytest.approx(promised.apoapsis, rel=2e-3)


def test_opening_menus_does_not_stop_time(driver):
    app = driver.app
    app.panels.show_spawn = app.panels.show_diag = True
    t = app.world.t
    driver.run(60)
    assert app.world.t - t == pytest.approx(1.0, rel=0.05)
    app.panels.show_spawn = app.panels.show_diag = False


def test_every_design_and_tab_can_be_displayed(driver):
    app = driver.app
    for name in DESIGNS:
        sp = dict(app.panels.spawn, name=f"T {name}", body=app.world.home, pe=900.0, ap=1200.0)
        assert app.panels._try_spawn(name, sp) == ""
        app.set_focus("craft", app.selected_craft.id)
        app.cam.target_distance = app.cam.distance = 200.0
        for tab in ("Orbit", "Manoeuvre", "Ship", "Systems", "Sensors", "Comms"):
            app.panels.force_tab = tab
            driver.run(2)
    app.target = ("body", app.world.system.index("Moon"))
    driver.settle()
    assert app.predictor.results[app.selected_craft.id].approach is not None


def test_impossible_spawns_are_refused(driver):
    app = driver.app
    base = dict(app.panels.spawn, name="", body=app.world.home)
    assert "surface" in app.panels._try_spawn("Dray", dict(base, pe=-10.0, ap=500.0))
    assert "Too high" in app.panels._try_spawn("Dray", dict(base, pe=500.0, ap=5e6))


def test_save_load_and_new_game(driver, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "SAVES", tmp_path)
    app = driver.app
    app.world.advance(5000.0)
    r = craft(app, "Halberd").state(5000.0).r
    app.save_game()
    app.new_game("blank")
    driver.run(5)
    assert app.world.craft == []
    app.load_game()
    driver.run(5)
    assert app.world.t >= 5000.0
    app.load_game()
    assert np.array_equal(craft(app, "Halberd").state(app.world.t).r, r)


def test_losing_the_focused_ship_is_handled(driver):
    app = driver.app
    c = craft(app, "Dray 1")
    app.select_craft(c)
    app.set_focus("craft", c.id)
    app.add_node(app.world.t + 900, (-600.0, 0, 0))
    app.transmit()
    app.time.auto = False
    app.time.set(1000)
    driver.run(500)
    app.time.auto = True
    assert c.destroyed and app.focus == ("body", app.world.home)


def test_generated_system_opens_in_the_application(driver):
    from orbital.sim.world import World
    from orbital.universe import procedural
    coords = next(s["coords"] for s in procedural.generate_region((0, 0, 0), 5)
                  if len(procedural.describe_system(s["coords"])["planets"]) >= 2)
    w = World(procedural.build_system(coords))
    w.procedural = list(coords)
    driver.app.set_world(w)
    assert driver.app.panels._try_spawn("Dray", dict(driver.app.panels.spawn, name="", body=w.home, pe=9000.0, ap=9000.0)) == ""
    driver.settle()
    assert w.craft[0].id in driver.app.predictor.results


def test_steering_choice_reaches_the_ship(driver):
    app = driver.app
    c = craft(app, "Dray 1")
    app.select_craft(c)
    app.add_node(app.world.t + 2000, (50.0, 0, 0))
    app.draft[0]["steer"] = "follow"
    app.panels.force_tab = "Manoeuvre"
    driver.settle()
    app.transmit()
    driver.run(60)  # the orders go up through a relay in high orbit
    assert c.plan.steer == "follow"


def test_a_test_hit_damages_the_chosen_part(driver):
    app = driver.app
    c = craft(app, "Halberd")
    app.select_craft(c)
    k = next(i for i, p in enumerate(c.design.parts) if p.name == "Radiator port")
    app.panels.systems.target = k
    app.panels.systems.fire(c)
    app.panels.force_tab = "Systems"
    driver.run(5)
    assert c.systems.health[k] < 1 and any("hit by" in e.text for e in app.world.log)


def test_an_unusable_save_is_reported_not_fatal(driver, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "SAVES", tmp_path)
    (tmp_path / "quicksave.json").write_text('{"version": 1}')
    driver.app.load_game()
    assert "version 1" in driver.app.notice


def track_everything(driver):
    """Give the sensors 40 minutes, then show the result."""
    driver.app.world.advance(2400.0)
    driver.settle()


def test_foreign_ships_appear_only_as_contacts(driver):
    app = driver.app
    track_everything(driver)
    view = app.view_state()
    assert all(c.side == 0 for c in view.craft)
    assert len(view.contacts) == 2
    markers = app.scene.draw(app.ctx.screen, app.cam, view)
    assert not any("Foreign" in m.name for m in markers)
    assert sum(m.kind == "contact" for m in markers) == 2
    app.reveal = True
    assert sum("Foreign" in m.name for m in app.scene.draw(app.ctx.screen, app.cam, app.view_state())) == 2
    driver.run(2)
    app.reveal = False


def test_a_contact_can_be_clicked_inspected_and_targeted(driver):
    app = driver.app
    track_everything(driver)
    foe = craft(app, "Foreign Kestrel")
    app.set_focus("contact", foe.id)
    driver.settle()
    x, y, _ = app.cam.project(app.view_state().contacts[foe.id].r[None])[0]
    driver.click(x, y)
    assert app.selected_contact == foe.id and app.selected_craft is None
    app.target = ("contact", foe.id)
    app.select_craft(craft(app, "Halberd"))
    app.panels.force_tab = "Orbit"
    driver.settle()
    assert app.predictor.results[app.selected_craft.id].approach is not None
    assert app.target == ("contact", foe.id)


def test_a_contact_known_only_by_direction_is_shown_without_a_position(driver):
    app = driver.app
    foe = craft(app, "Foreign Halberd")
    app.world.advance(60.0)
    driver.run(3)
    k = app.view_state().contacts[foe.id]
    assert k.status == 1 and not np.isfinite(k.r).any()
    app.select_contact(foe.id)
    app.target = ("contact", foe.id)
    app.set_focus("contact", foe.id)
    driver.run(3)
    assert app.focus[0] == "body"  # there is no place to look at


def test_switching_emitters_from_the_interface(driver):
    app = driver.app
    c = craft(app, "Halberd")
    app.select_craft(c)
    app.panels.force_tab = "Sensors"
    driver.run(3)
    app.panels.sensors.switch(c, radar=True)
    driver.run(60)
    assert c.is_on("radar")


def test_the_interface_shows_what_mission_control_believes(driver):
    app = driver.app
    app.world.advance(600.0)
    c = craft(app, "Kestrel Mars")
    app.select_craft(c)
    app.panels.systems.fire(c)
    driver.run(5)
    assert min(c.systems.health) < 1 and min(app.known(c).systems.health) == 1
    assert not any("hit by" in e.text for e in app.world.heard())


def test_a_selected_contact_shows_which_ships_see_it(driver):
    app = driver.app
    track_everything(driver)
    foe = craft(app, "Foreign Halberd")
    view = app.view_state()
    assert app.scene.sight_lines(view) == []          # nothing selected, no clutter
    app.select_contact(foe.id)
    driver.run(3)
    view = app.view_state()
    k = view.contacts[foe.id]
    lines = app.scene.sight_lines(view)
    assert k.observers and len(lines) == len(k.observers)
    for (start, end, fresh), (cid, kinds) in zip(lines, k.observers):
        assert np.allclose(start, view.craft[app.craft_by_id(cid)][0]) and np.allclose(end, k.r) and fresh and kinds
    app.select_body(app.world.home)
    app.set_focus("contact", foe.id)                  # focusing is enough, it need not be selected
    driver.run(3)
    assert app.scene.sight_lines(app.view_state())


def test_weapons_tab_shows_ammunition_and_damage(driver):
    app = driver.app
    c = craft(app, "Halberd")
    app.select_craft(c)
    tab = app.panels.weapons
    assert tab.magazines(c)["Slug"] == (120, 120)
    assert tab.damaged(c) == []
    c.damage_part(app.world.t, 0, 0.4)
    assert [name for name, *_ in tab.damaged(c)] == [c.design.parts[0].name]
    app.panels.force_tab = "Weapons"
    driver.settle()


def test_wreckage_is_not_shown_before_the_news_arrives(driver):
    from orbital.sim import damage
    app = driver.app
    c = craft(app, "Halberd")
    c.silent = True
    c._react(app.world.t)
    damage.strike(c, app.world.t, (3.0, 0, 0), (0, 1.0, 0.0), 40.0, 9000.0)
    assert len([x for x in app.world.craft if "wreck" in x.name]) == 1
    if app.known(c) is not c:
        assert not any("wreck" in x.name for x in app.fleet)


def test_a_trip_to_another_planet_becomes_a_draft_plan(driver, monkeypatch):
    from orbital.sim import transfer
    from orbital.sim.manoeuvre import AUTO, Node
    app = driver.app
    c = craft(app, "Ox 1")
    app.select_craft(c)
    app.panels.force_tab = "Manoeuvre"
    driver.settle()
    trips = app.panels.transfers
    mars = app.world.system.index("Mars")
    assert trips.target == mars and len(trips.windows(app.view_state(), c)) >= 1
    w = transfer.Window(9e6, 3e7, 3600.0, 800.0)
    trips.start(c, lambda copy, t: transfer.Plan(w, Node(9e6, (3600.0, 10.0, 0.0), 3, AUTO), 5e6, 3e7, 5000.0))
    driver.run(5)
    assert not trips.busy and app.drafts[c.id][0]["dv"] == [3600.0, 10.0, 0.0] and app.target == ("body", mars)

    def refuse(copy, t):
        raise transfer.NoTransfer("too far")
    del app.drafts[c.id]
    trips.start(c, refuse)
    driver.run(5)
    assert "too far" in trips.message and c.id not in app.drafts

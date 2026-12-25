"""Mission-control panels. Everything shown is read from the simulation."""
import math
import time

import numpy as np
from imgui_bundle import imgui, implot

from ..constants import AU, C, G0
from ..physics import kepler
from ..physics.atmosphere import density
from ..sim.manoeuvre import AUTO, FOLLOW, HOLD
from ..sim.scenarios import DESIGNS, SCENARIOS, spawn_in_orbit
from . import format as fmt
from .sensors_panel import CommsTab, ContactPanel, SensorsTab
from .systems_panel import SystemsTab
from .theme import AMBER, CYAN, DIM, GREEN, RED, VIOLET
from .transfer_panel import TransferPlanner
from .weapons_panel import WeaponsTab
from .widgets import bar, heading, rows

V2, F = imgui.ImVec2, imgui.WindowFlags_
FIXED = F.no_move | F.no_resize | F.no_collapse | F.no_saved_settings | F.no_bring_to_front_on_focus
HORIZONS = [("Auto", None), ("6 h", 6 * 3600.0), ("2 d", 2 * 86400.0), ("30 d", 30 * 86400.0), ("1 yr", 365 * 86400.0), ("2 yr", 730 * 86400.0)]
LEFT, RIGHT, TOP = 250, 400, 40
STEERING = [(AUTO, "steer: automatic"), (FOLLOW, "steer: follow the orbit"), (HOLD, "steer: fixed direction")]


class Panels:
    def __init__(self, app):
        self.app = app
        self.show_spawn = self.show_diag = False
        self.spawn = {"design": 0, "name": "", "body": None, "pe": 500.0, "ap": 500.0, "inc": 28.5, "raan": 0.0, "nu": 0.0, "side": 0}
        self.spawn_error = ""
        self._diag = None
        self.systems, self.sensors, self.comms, self.contact = SystemsTab(app), SensorsTab(app), CommsTab(app), ContactPanel(app)
        self.weapons, self.transfers = WeaponsTab(app), TransferPlanner(app)
        self.force_tab = None  # tab to bring forward on the next frame
        self.transfer_alt = 35786.0
        self.filter = ""

    def draw(self, view):
        self.scale = imgui.get_font_size() / 14.0
        size = imgui.get_io().display_size
        self.w, self.h = size.x, size.y
        self._top(view)
        self._objects()
        if self.app.selected_craft:
            self._craft(view)
        elif self.app.selected_body is not None:
            self._body(view)
        elif self.app.selected_contact is not None:
            self._contact(view)
        self._log()
        if self.show_spawn:
            self._spawn()
        if self.show_diag:
            self._diagnostics(view)

    def _place(self, x, y, w, h):
        imgui.set_next_window_pos(V2(x, y))
        imgui.set_next_window_size(V2(w, h))

    # --- top bar: time and game ------------------------------------------------
    def _top(self, view):
        app, tc, k = self.app, self.app.time, self.scale
        self._place(0, 0, self.w, TOP * k)
        imgui.begin("##top", None, FIXED | F.no_title_bar | F.no_scrollbar)
        if imgui.button("Game"):
            imgui.open_popup("game")
        self._game_menu()
        imgui.same_line()
        imgui.text_colored(CYAN, fmt.date(app.world.system.epoch_jd, view.t))
        imgui.same_line(0, 24)
        imgui.text_colored(DIM, "WARP")
        for level in tc.LEVELS:
            imgui.same_line()
            on = tc.requested == level
            if on:
                imgui.push_style_color(imgui.Col_.button, imgui.ImVec4(0.12, 0.42, 0.54, 1))
            if imgui.button(f"{level:,}x" if level < 1000 else f"{level // 1000}kx" if level < 1e6 else "1Mx"):
                tc.set(level)
            if on:
                imgui.pop_style_color()
        imgui.same_line()
        _, tc.auto = imgui.checkbox("auto-slow", tc.auto)
        imgui.set_item_tooltip("Slow to real time for burns, impacts and close encounters. Time never stops.")
        imgui.same_line()
        actual = app.actual_warp
        slowed = actual < 0.8 * tc.requested
        imgui.text_colored(AMBER if slowed else GREEN, f"running {actual:,.0f}x")
        if slowed:
            imgui.set_item_tooltip("Slowed for an upcoming event, or because the CPU cannot go faster without losing accuracy.")
        imgui.same_line(0, 24)
        if imgui.button("Spawn"):
            self.show_spawn = not self.show_spawn
        imgui.same_line()
        if imgui.button("View"):
            imgui.open_popup("viewmenu")
        self._view_menu()
        imgui.end()

    def _game_menu(self):
        app = self.app
        if not imgui.begin_popup("game"):
            return
        imgui.text_colored(DIM, "Start new (current game is lost unless saved)")
        for key, (title, _) in SCENARIOS.items():
            if imgui.menu_item_simple(title):
                app.new_game(key)
        imgui.separator()
        if imgui.menu_item_simple("Quick save", "F5"):
            app.save_game()
        if imgui.menu_item_simple("Quick load", "F9"):
            app.load_game()
        imgui.separator()
        for line in ("Left click: select   Double click: focus", "Drag: rotate   Middle or Shift+right drag: pan", "Wheel: zoom   F: focus selection   Tab: next craft",
                     ", and . : warp   / : real time", "Click the selected orbit to add a manoeuvre"):
            imgui.text_colored(DIM, line)
        imgui.end_popup()

    def _view_menu(self):
        app, sc = self.app, self.app.scene
        if not imgui.begin_popup("viewmenu"):
            return
        _, sc.show_orbits = imgui.checkbox("Orbits", sc.show_orbits)
        _, sc.show_small_orbits = imgui.checkbox("Asteroid and comet orbits", sc.show_small_orbits)
        _, sc.show_asteroids = imgui.checkbox("Asteroid population (real, two-body)", sc.show_asteroids)
        _, sc.show_soi = imgui.checkbox("Spheres of influence", sc.show_soi)
        _, sc.show_links = imgui.checkbox("Communication routes", sc.show_links)
        _, app.reveal = imgui.checkbox("SANDBOX: reveal true positions of foreign ships", app.reveal)
        _, self.show_diag = imgui.checkbox("Physics diagnostics", self.show_diag)
        imgui.end_popup()

    # --- object list ------------------------------------------------------------
    def _objects(self):
        app, s, k = self.app, self.app.world.system, self.scale
        self._place(0, TOP * k, LEFT * k, self.h - (TOP + 150) * k)
        imgui.begin("Objects", None, FIXED)
        imgui.set_next_item_width(-1)
        _, self.filter = imgui.input_text_with_hint("##filter", "filter", self.filter)
        want = self.filter.lower()
        if imgui.collapsing_header(f"Spacecraft ({sum(not app.known(c).destroyed for c in app.fleet)})", imgui.TreeNodeFlags_.default_open):
            for c in app.fleet:
                if want not in c.name.lower():
                    continue
                if app.known(c).destroyed:
                    imgui.text_colored(RED, f"  {c.name} (destroyed)")
                    continue
                hit, _ = imgui.selectable(f"  {c.name}##c{c.id}", c is app.selected_craft, imgui.SelectableFlags_.allow_double_click)
                if hit:
                    app.select_craft(c)
                    if imgui.is_mouse_double_clicked(0):
                        app.set_focus("craft", c.id)
            if not app.fleet:
                imgui.text_colored(DIM, "  none: use Spawn")
        if imgui.collapsing_header(f"Contacts ({len(app.contacts)})###contacts", imgui.TreeNodeFlags_.default_open):
            for k in app.contacts.values():
                if want not in k.label.lower():
                    continue
                imgui.push_style_color(imgui.Col_.text, RED if k.age < 900 else DIM)
                hit, _ = imgui.selectable(f"  {k.label}##k{k.id}", app.selected_contact == k.id, imgui.SelectableFlags_.allow_double_click)
                imgui.pop_style_color()
                if hit:
                    app.select_contact(k.id)
                    if imgui.is_mouse_double_clicked(0):
                        app.set_focus("contact", k.id)
            if not app.contacts:
                imgui.text_colored(DIM, "  nothing detected")
        if imgui.collapsing_header("Celestial bodies", imgui.TreeNodeFlags_.default_open):
            for i, b in enumerate(s.bodies):
                if want not in b.name.lower():
                    continue
                pad = "  " if s.parent[i] <= 0 else "      "
                hit, _ = imgui.selectable(f"{pad}{b.name}##b{i}", app.selected_body == i, imgui.SelectableFlags_.allow_double_click)
                if hit:
                    app.select_body(i)
                    if imgui.is_mouse_double_clicked(0):
                        app.set_focus("body", i)
        imgui.end()

    def _log(self):
        app, k = self.app, self.scale
        self._place(0, self.h - 150 * k, self.w - RIGHT * k, 150 * k)
        imgui.begin("Event log", None, FIXED)
        if time.perf_counter() < app.notice_until:
            imgui.text_colored(GREEN, app.notice)
        for e in app.world.heard()[-200:]:
            bad = any(w in e.text for w in ("destroyed", "rejected", "not enough", "late", "lost", "hit by", "damaged", "no link"))
            imgui.text_colored(DIM, fmt.date(app.world.system.epoch_jd, e.t)[:-4])
            imgui.same_line()
            imgui.text_colored(RED if bad else CYAN, e.craft)
            imgui.same_line()
            imgui.text(e.text)
        if imgui.get_scroll_y() >= imgui.get_scroll_max_y() - 30:
            imgui.set_scroll_here_y(1.0)
        imgui.end()

    def _buttons(self, kind, index):
        app = self.app
        if imgui.button("Focus"):
            app.set_focus(kind, index)
        imgui.same_line()
        if app.target == (kind, index):
            if imgui.button("Clear target"):
                app.target = None
        elif imgui.button("Set as target"):
            app.target = (kind, index)
        imgui.set_item_tooltip("Closest approach and relative velocity are shown for the selected spacecraft")

    # --- celestial body ----------------------------------------------------------
    def _body(self, view):
        app, i, k = self.app, self.app.selected_body, self.scale
        s = app.world.system
        b, p = s.bodies[i], int(s.parent[i])
        self._place(self.w - RIGHT * k, TOP * k, RIGHT * k, self.h - TOP * k)
        imgui.begin(f"{b.name}###inspector", None, FIXED)
        self._buttons("body", i)
        heading("PHYSICAL")
        kind = "dwarf planet" if b.kind == "dwarf" else b.kind
        pairs = [("Type", f"{kind}{', ' + b.note if b.note else ''}"), ("Mass", fmt.mass(b.mass)), ("GM", f"{b.gm:.6e} m³/s²"),
                 ("Mean radius", fmt.distance(b.radius)), ("Surface gravity", f"{b.surface_gravity:.4g} m/s²"),
                 ("Escape velocity", fmt.speed(kepler.escape_velocity(b.gm, b.radius)))]
        if b.spin_rate:
            pairs.append(("Rotation", fmt.duration(2 * math.pi / abs(b.spin_rate)) + (" retrograde" if b.spin_rate < 0 else "")))
        if b.j2:
            pairs.append(("Oblateness J2", f"{b.j2:.4e}"))
        rho = density(app.world.field.env, i, 0.0)
        pairs.append(("Drag model", f"{rho:.3g} kg/m³ at surface" + ("" if b.name == "Earth" else " (coarse)") if rho else "none"))
        rows("phys", pairs)
        if p >= 0:
            r, v = view.pos[i] - view.pos[p], view.vel[i] - view.vel[p]
            heading(f"ORBIT AROUND {s.names[p].upper()} (osculating)")
            self._elements(kepler.from_state(r, v, s.gm[p] + s.gm[i]), 0.0, "Distance at Pe", "Distance at Ap")
            rows("now", [("Distance now", fmt.distance(np.linalg.norm(r))), ("Speed", fmt.speed(np.linalg.norm(v))),
                         ("Sphere of influence", fmt.distance(s.soi[i]))])
        d = np.linalg.norm(view.pos[i] - view.pos[app.world.home])
        if i != app.world.home:
            heading(f"FROM {s.names[app.world.home].upper()}")
            rows("home", [("Distance", fmt.distance(d)), ("Signal delay", fmt.duration(d / C))])
        imgui.end()

    def _elements(self, el, radius, pe="Periapsis alt.", ap="Apoapsis alt."):
        deg = math.degrees
        rows("elements", [(pe, fmt.distance(el.periapsis - radius), RED if el.periapsis < radius else CYAN),
                          (ap, fmt.distance(el.apoapsis - radius), CYAN), ("Period", fmt.duration(el.period)),
                          ("Semi-major axis", fmt.distance(el.a)), ("Eccentricity", f"{el.e:.6f}"),
                          ("Incl. (ecliptic)", f"{deg(el.i):.3f}°"), ("Long. asc. node", f"{deg(el.raan):.3f}°"),
                          ("Arg. of periapsis", f"{deg(el.argp):.3f}°"), ("True anomaly", f"{deg(el.nu):.3f}°")])

    # --- spacecraft ---------------------------------------------------------------
    def _contact(self, view):
        app, k, cid = self.app, self.scale, self.app.selected_contact
        self._place(self.w - RIGHT * k, TOP * k, RIGHT * k, self.h - TOP * k)
        imgui.begin(f"{app.contacts[cid].label}###inspector", None, FIXED)
        self._buttons("contact", cid)
        self.contact.draw(view, app.contacts[cid], self._elements)
        imgui.end()

    def _craft(self, view):
        app, k = self.app, self.scale
        c = app.known(app.selected_craft)
        self._place(self.w - RIGHT * k, TOP * k, RIGHT * k, self.h - TOP * k)
        imgui.begin(f"{c.name}###inspector", None, FIXED)
        self._buttons("craft", c.id)
        phase = {"coast": ("COASTING", GREEN), "slew": ("TURNING", AMBER), "hold": ("HOLDING ATTITUDE", AMBER), "burn": ("BURNING", AMBER),
                 "recover": ("STOPPING A SPIN", AMBER)}[c.phase]
        if c.tumbling:
            phase = ("TUMBLING", RED)
        elif c.phase == "burn" and c.thrust_now == 0:
            phase = ("WAITING FOR POWER", AMBER)
        imgui.same_line(0, 20)
        imgui.text_colored(phase[1], phase[0])
        if not math.isfinite(app.world.report_delay(app.selected_craft)):
            imgui.text_colored(AMBER, "OUT OF CONTACT: shown as expected, not as reported")
        if imgui.begin_tab_bar("tabs"):
            for title, fn in (("Orbit", self._tab_orbit), ("Manoeuvre", self._tab_plan), ("Ship", self._tab_ship), ("Systems", self.systems.draw),
                              ("Sensors", self.sensors.draw), ("Comms", self.comms.draw), ("Weapons", self.weapons.draw)):
                flags = imgui.TabItemFlags_.set_selected if self.force_tab == title else 0
                if imgui.begin_tab_item("Plan###Manoeuvre" if title == "Manoeuvre" else title, None, flags)[0]:
                    fn(view, c)
                    imgui.end_tab_item()
            imgui.end_tab_bar()
            self.force_tab = None
        imgui.end()

    def _tab_orbit(self, view, c):
        app, s = self.app, self.app.world.system
        st = c.state(view.t)
        R = s.radius[st.ref]
        rn = np.linalg.norm(st.r)
        heading(f"AROUND {s.names[st.ref].upper()}")
        el = c.elements(view.t)
        rows("state", [("Altitude", fmt.distance(rn - R)), ("Speed", fmt.speed(np.linalg.norm(st.v))),
                       ("Escape speed here", fmt.speed(kepler.escape_velocity(s.gm[st.ref], rn)))])
        self._elements(el, R)
        rows("times", [("Time to Pe", fmt.duration(el.time_to_nu(0.0))), ("Time to Ap", fmt.duration(el.time_to_nu(math.pi)) if el.e < 1 else "--")])
        res = view.results.get(c.id)
        if app.target:
            kind, i = app.target
            name = s.names[i] if kind == "body" else app.contacts[i].label if kind == "contact" else app.craft_by_id(i).name
            heading(f"TARGET: {name.upper()}")
            here = view.craft.get(app.selected_craft)
            if view.target_state and here:
                dr, dv = here[0] - view.target_state[0], here[1] - view.target_state[1]
                out = [("Range", fmt.distance(np.linalg.norm(dr)), VIOLET), ("Relative speed", fmt.speed(np.linalg.norm(dv)), VIOLET),
                       ("Closing speed", fmt.speed(-(dr @ dv) / max(np.linalg.norm(dr), 1e-9)))]
                if res and res.approach and res.approach.t > view.t:
                    a = res.approach
                    out += [("Closest approach", fmt.distance(a.distance), VIOLET), ("   in", fmt.duration(a.t - view.t)), ("   at", fmt.speed(a.relative_speed))]
                rows("target", out)
            elif kind == "contact":
                imgui.text_colored(AMBER, "only its direction is known so far")
        heading("PREDICTION")
        k = next(i for i, h in enumerate(HORIZONS) if h[1] == app.horizon)
        imgui.set_next_item_width(110 * self.scale)
        hit, k = imgui.combo("look-ahead", k, [h[0] for h in HORIZONS])
        if hit:
            app.horizon = HORIZONS[k][1]
        frames = [None] + [i for i, b in enumerate(s.bodies) if b.kind in ("star", "planet") or b.name == "Moon"]
        imgui.set_next_item_width(110 * self.scale)
        hit, k = imgui.combo("seen from", frames.index(app.frame_choice), ["Auto"] + [s.names[i] for i in frames[1:]])
        if hit:
            app.frame_choice = frames[k]
        if res:
            self._altitude_plot(view, res, app.path_frame)

    def _altitude_plot(self, view, res, frame):
        p = res.prediction
        times, rel = p.path(frame, 3) if len(p.t) < 400 else p.path(frame, 1)
        alt = (np.linalg.norm(rel, axis=1) - self.app.world.system.radius[frame]) / 1e3
        hours = (times - view.t) / 3600
        if implot.begin_plot("##alt", V2(-1, 150 * self.scale), implot.Flags_.no_legend | implot.Flags_.no_mouse_text):
            implot.setup_axes("hours from now", f"alt. {self.app.world.system.names[frame]} (km)", implot.AxisFlags_.auto_fit, implot.AxisFlags_.auto_fit)
            implot.plot_line("alt", np.ascontiguousarray(hours), np.ascontiguousarray(alt))
            implot.end_plot()

    # --- manoeuvre planner -----------------------------------------------------------
    def _tab_plan(self, view, c):
        app, s = self.app, self.app.world.system
        if not c.design.engines:
            imgui.text_wrapped("This craft has no main engine and cannot change its orbit.")
            return
        waiting = sum(cid == c.id for cid, _ in app.world.outbox)
        if waiting:
            imgui.text_colored(AMBER, f"{waiting} order(s) waiting for contact")
        if c.phase != "coast" or c.nodes or c.inbox:
            heading("FLIGHT COMPUTER")
            if c.plan:
                p = c.plan
                rows("plan", [("Burn", f"{p.delta_v:.1f} m/s", GREEN), ("Turn starts in", fmt.duration(max(p.t_slew - view.t, 0))),
                              ("Ignition in", fmt.duration(max(p.t_ignition - view.t, 0))), ("Cut-off in", fmt.duration(p.t_cutoff - view.t) if math.isfinite(p.t_cutoff) else "waiting for power"),
                              ("Steering", "follows the orbit" if p.steer == FOLLOW else "fixed direction"), ("Manoeuvres stored", str(len(c.nodes)))])
            for t, nodes in c.inbox:
                imgui.text_colored(AMBER, f"Orders in transit: arrive in {fmt.duration(t - view.t)}")
            if c.phase == "coast" and app.draft is None and imgui.button("Send cancel order"):
                app.world.transmit(app.selected_craft, [])
        heading("NEW PLAN")
        el = c.elements(view.t)
        if imgui.button("At Pe"):
            app.add_node(view.t + el.time_to_nu(0.0))
        imgui.same_line()
        imgui.begin_disabled(el.e >= 1)
        if imgui.button("At Ap"):
            app.add_node(view.t + el.time_to_nu(math.pi))
        imgui.end_disabled()
        imgui.same_line()
        if imgui.button("In 10 min"):
            app.add_node(view.t + 600)
        imgui.text_colored(DIM, "or click the orbit line on the map")
        self._hohmann(view, c)
        self.transfers.draw(view, c)
        for i, n in enumerate(list(app.draft or ())):
            imgui.push_id(i)
            heading(f"NODE {i + 1}   T+{fmt.duration(n['t'] - view.t)}   ({s.names[n['ref']]})")
            for label, dt in (("-10m", -600), ("-1m", -60), ("-10s", -10), ("+10s", 10), ("+1m", 60), ("+10m", 600)):
                if imgui.small_button(label):
                    n["t"] = max(view.t + 1, n["t"] + dt)
                imgui.same_line()
            if el.e < 1:
                if imgui.small_button("+orbit"):
                    n["t"] += el.period
                imgui.same_line()
            imgui.new_line()
            remove = imgui.small_button("delete")
            for axis, (label, tip) in enumerate((("prograde", "+ along the velocity, - retrograde"), ("normal", "+ along orbit normal, - antinormal"),
                                                 ("radial", "+ outward, - inward"))):
                imgui.set_next_item_width(170 * self.scale)
                _, n["dv"][axis] = imgui.drag_float(label, n["dv"][axis], 0.5, 0, 0, "%.2f m/s")
                imgui.set_item_tooltip(tip + ". Drag, or double-click to type.")
                imgui.same_line()
                if imgui.small_button(f"0##{axis}"):
                    n["dv"][axis] = 0.0
            imgui.set_next_item_width(200 * self.scale)
            k = next(k for k, (key, _) in enumerate(STEERING) if key == n["steer"])
            _, k = imgui.combo("##steer", k, [label for _, label in STEERING])
            n["steer"] = STEERING[k][0]
            imgui.set_item_tooltip("Follow the orbit: keep the same angle to the path, e.g. always prograde. Needed for long burns.\n"
                                   "Fixed direction: keep pointing the same way in space. Fine for short burns.\n"
                                   "Automatic: follows the orbit when the burn covers more than 30° of it.")
            imgui.pop_id()
            if remove:
                app.draft.pop(i)
                if not app.draft:
                    del app.drafts[c.id]
                    return
        if app.draft is None:
            return
        self._plan_result(view, c)

    def _hohmann(self, view, c):
        """Convenience: fill in a two-burn transfer. The burns are then flown and judged by the real physics."""
        app, st = self.app, c.state(view.t)
        imgui.set_next_item_width(110 * self.scale)
        _, self.transfer_alt = imgui.input_float("km##alt", self.transfer_alt, 0, 0, "%.0f")
        imgui.same_line()
        el = c.elements(view.t)
        ok = el.e < 0.1 and self.transfer_alt > 50
        imgui.begin_disabled(not ok)
        if imgui.button("Plan circular transfer"):
            mu, r2 = el.mu, app.world.system.radius[st.ref] + self.transfer_alt * 1e3
            dv1, dv2, tof = kepler.hohmann(mu, el.a, r2)
            t = view.t + max(900.0, el.time_to_nu(0.0) if el.e > 0.005 else 0.0)
            app.drafts.pop(c.id, None)
            app.add_node(t, (dv1, 0, 0), st.ref)
            app.add_node(t + tof, (dv2, 0, 0), st.ref)
        imgui.end_disabled()
        imgui.set_item_tooltip("Ideal two-impulse (Hohmann) starting guess, from a near-circular orbit.\nLong burns lose efficiency, so check the predicted orbit and adjust.")

    def _plan_result(self, view, c):
        app, s, res = self.app, self.app.world.system, view.results.get(c.id)
        total = sum(math.sqrt(sum(x * x for x in n["dv"])) for n in app.draft)
        have = c.design.delta_v(c.propellant(view.t), float(c.stores.sum()))
        heading("PREDICTED RESULT")
        eng = c.engines_at(float(np.linalg.norm(view.craft[app.selected_craft][0] - view.pos[0]))) if app.selected_craft in view.craft else None
        out = [("Total delta-v", f"{total:,.1f} of {have:,.0f} m/s", RED if total > have else GREEN)]
        if eng:
            out.append(("Burn time (all)", fmt.duration(c.mass(view.t) / eng.mdot * (1 - math.exp(-total / eng.exhaust_velocity)))))
        rows("sum", out)
        if res and res.after:
            imgui.text_colored(DIM, f"Orbit after last burn, around {s.names[res.after_ref]}:")
            self._elements(res.after, s.radius[res.after_ref])
        if res:
            for _, text in res.messages:
                if any(w in text for w in ("rejected", "not enough", "late", "limited", "destroyed", "fixed for", "aborted")):
                    imgui.push_text_wrap_pos(0)
                    imgui.text_colored(RED, text)
                    imgui.pop_text_wrap_pos()
        delay = app.world.signal_delay(app.selected_craft)
        label = f"TRANSMIT ORDERS (arrive in {fmt.duration(delay)})" if math.isfinite(delay) else "NO LINK: SEND WHEN CONTACT RETURNS"
        imgui.begin_disabled(total == 0 or c.phase != "coast")
        if imgui.button(label, V2(-1, 30 * self.scale)):
            app.transmit()
        imgui.end_disabled()
        if app.draft is not None and imgui.button("Discard plan"):
            del app.drafts[c.id]

    # --- engineering --------------------------------------------------------------
    def _tab_ship(self, view, c):
        d, t = c.design, view.t
        tanks, full = c.propellant(t), d.full_tanks()
        m, com, I = d.mass_properties(c.loads_at(t) + c.stores)
        imgui.push_text_wrap_pos(0)
        imgui.text_colored(DIM, d.description)
        imgui.pop_text_wrap_pos()
        heading("MASS")
        rows("mass", [("Total", fmt.mass(m)), ("Dry", fmt.mass(d.dry_mass)), ("Ammunition", fmt.mass(float(c.stores.sum()))), ("Centre of mass (x)", f"{com[0]:.2f} m"),
                      ("Inertia (kg m²)", "  ".join(f"{I[i, i]:.2e}" for i in range(3)))])
        heading("PROPULSION")
        sun = float(np.linalg.norm(view.craft[self.app.selected_craft][0] - view.pos[0])) if self.app.selected_craft in view.craft else AU
        eng = c.engines_at(sun)
        if eng:
            thrust = c.thrust_now
            rows("prop", [("Engine", d.engines[0].name if len(d.engines) == 1 else f"{len(d.engines)} x {d.engines[0].name.rstrip(' 0123456789')}"), ("Type", d.engines[0].engine), ("Thrust available", f"{eng.thrust:,.2f} N"),
                          ("Thrust now", f"{thrust:,.2f} N", AMBER if thrust else DIM), ("Specific impulse", f"{eng.isp:.0f} s"),
                          ("Acceleration", f"{eng.thrust / m:.4g} m/s² ({eng.thrust / m / G0:.2g} g)"), ("Delta-v left", f"{d.delta_v(tanks, float(c.stores.sum())):,.0f} m/s", CYAN)])
        else:
            imgui.text_colored(DIM, "none" if not d.engines else "disabled, or not enough power to run")
        for name, cap in full.items():
            bar(tanks[name] / cap, f"{name}  {tanks[name]:,.0f} / {cap:,.0f} kg")
        heading("ATTITUDE")
        q = c.attitude(t)
        h = np.abs(c.wheel_h).max() / d.wheel_momentum if d.wheel_momentum else 0
        rows("att", [("Quaternion (wxyz)", " ".join(f"{x:+.3f}" for x in q)), ("Wheel torque", f"{d.wheel_torque:g} N m per axis"),
                     ("Thruster torque", f"{d.rcs.torque:g} N m per axis" if d.rcs else "none")])
        bar(h, f"wheel momentum {h:.0%}")

    # --- spawning ------------------------------------------------------------------
    def _spawn(self):
        app, sp, s, k = self.app, self.spawn, self.app.world.system, self.scale
        imgui.set_next_window_pos(V2(self.w / 2 - 210 * k, 90 * k), imgui.Cond_.appearing)
        imgui.set_next_window_size(V2(420 * k, 0))
        _, self.show_spawn = imgui.begin("Spawn spacecraft", True, F.no_resize | F.no_collapse)
        _, sp["side"] = imgui.combo("Side", sp["side"], ["Mine", "Foreign (hidden until detected)"])
        names = list(DESIGNS)
        _, sp["design"] = imgui.combo("Design", sp["design"], names)
        d = DESIGNS[names[sp["design"]]]
        imgui.push_text_wrap_pos(0)
        imgui.text_colored(DIM, d.description)
        imgui.pop_text_wrap_pos()
        full = d.full_tanks()
        ammo = float(d.full_magazines @ d.round_mass)
        imgui.text(f"{fmt.mass(d.wet_mass + ammo)}, delta-v {d.delta_v(full, ammo):,.0f} m/s")
        _, sp["name"] = imgui.input_text_with_hint("Name", d.name, sp["name"])
        if sp["body"] is None or sp["body"] >= len(s):
            sp["body"] = app.world.home
        _, sp["body"] = imgui.combo("Around", sp["body"], s.names)
        for key, label in (("pe", "Periapsis altitude, km"), ("ap", "Apoapsis altitude, km"), ("inc", "Inclination to equator, °"),
                           ("raan", "Ascending node, °"), ("nu", "True anomaly, °")):
            imgui.set_next_item_width(130 * k)
            _, sp[key] = imgui.input_float(label, sp[key], 0, 0, "%.2f")
        if imgui.button("Spawn here", V2(-1, 28 * k)):
            self.spawn_error = self._try_spawn(names[sp["design"]], sp)
        if self.spawn_error:
            imgui.text_colored(RED, self.spawn_error)
        imgui.end()

    def _try_spawn(self, design, sp):
        app, s = self.app, self.app.world.system
        i = sp["body"]
        lo, hi = min(sp["pe"], sp["ap"]) * 1e3, max(sp["pe"], sp["ap"]) * 1e3
        if lo <= 0:
            return "Altitudes must be above the surface."
        if s.radius[i] + hi > s.soi[i]:
            return f"Too high: {s.names[i]}'s sphere of influence ends at {fmt.distance(s.soi[i] - s.radius[i])} altitude."
        c = spawn_in_orbit(app.world, design, sp["name"].strip() or f"{design} {app.world._next_id}", s.names[i], lo, hi,
                           inclination=sp["inc"], raan=sp["raan"], anomaly=sp["nu"], side=sp["side"])
        if c.side == 0:
            app.select_craft(c)
        return ""

    # --- diagnostics -----------------------------------------------------------------
    def _diagnostics(self, view):
        app, eph, k = self.app, self.app.world.ephemeris, self.scale
        imgui.set_next_window_pos(V2((LEFT + 20) * k, 60 * k), imgui.Cond_.appearing)
        imgui.set_next_window_size(V2(430 * k, 0))
        _, self.show_diag = imgui.begin("Physics diagnostics", True, F.no_resize)
        now = time.perf_counter()
        if self._diag is None or self._diag[0] is not eph or now - self._diag[2] > 1.0:
            base = self._diag[1] if self._diag and self._diag[0] is eph else (view.t, eph.invariants(view.t))
            self._diag = (eph, base, now, eph.invariants(view.t))
        _, (t0, a), _, b = self._diag
        rows("cons", [("Measured since", f"{fmt.duration(view.t - t0)} ago"), ("Energy drift", f"{b.energy / a.energy - 1:+.2e} (relative)"),
                      ("Momentum drift", f"{np.linalg.norm(b.momentum - a.momentum) / eph.momentum_scale(view.t):.2e} (relative)"),
                      ("Angular mom. drift", f"{np.linalg.norm(b.angular_momentum - a.angular_momentum) / np.linalg.norm(a.angular_momentum):.2e} (relative)"),
                      ("Celestial step", f"{eph.step:.0f} s, PEFRL 4th order"),
                      ("Ephemeris stored", f"{(eph.t_end - eph.t_start) / 86400:,.0f} d, {eph.view.nodes.nbytes / 1e6:.0f} MB"),
                      ("Simulation time/frame", f"{app.sim_ms:.2f} ms"), ("Frame rate", f"{app.fps:.0f} fps")])
        c = app.selected_craft
        if c:
            S = c.trajectory.S
            rows("step", [("Selected ship step", fmt.duration(S[10] - S[0])), ("Path points", str(len(view.results[c.id].prediction.t)) if c.id in view.results else "--")])
        for e in app.predictor.errors[-3:]:
            imgui.text_colored(RED, f"prediction error: {e}")
        imgui.end()

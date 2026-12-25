"""Sensors, communications and contacts: what is known, how well, and how it got here."""
import math
import time

import numpy as np
from imgui_bundle import imgui

from ..physics import kepler
from ..sensing import columns as K
from ..sensing import detect
from ..sensing.links import MEDIA
from ..sensing.network import TRACKED
from ..spacecraft.systems import OFF, OK, REASONS
from . import format as fmt
from .theme import AMBER, CYAN, DIM, GREEN, RED
from .widgets import heading, rows

SENSORS = ("optical", "infrared", "radar", "listener")
BITS = ((detect.OPTICAL_BIT, "optical"), (detect.INFRARED_BIT, "infrared"), (detect.RADAR_BIT, "radar"), (detect.RADIO_BIT, "radio emissions"))


def note(text, color=DIM):
    imgui.push_text_wrap_pos(0)
    imgui.text_colored(color, text)
    imgui.pop_text_wrap_pos()


def data_rate(r):
    for unit, size in (("Gbit/s", 1e9), ("Mbit/s", 1e6), ("kbit/s", 1e3)):
        if r >= size:
            return f"{r / size:,.1f} {unit}"
    return f"{r:,.0f} bit/s"


class SensorsTab:
    def __init__(self, app):
        self.app, self._ranges = app, None

    def switch(self, craft, **settings):
        self.app.world.command(craft, **settings)

    def draw(self, view, c):
        real, parts = self.app.selected_craft, c.design.parts
        heading("EMITTERS")
        kinds = {p.kind for p in parts}
        for kind in ("radar", "jammer"):
            if kind in kinds:
                on = c.is_on(kind)
                imgui.text_colored(AMBER if on else DIM, f"{kind:<8}{'ON ' if on else 'off'}")
                imgui.same_line()
                if imgui.small_button(f"order {'off' if on else 'on'}##{kind}"):
                    self.switch(real, **{kind: not on})
        imgui.text_colored(DIM if c.silent else AMBER, f"{'radio':<8}{'silent' if c.silent else 'transmitting'}")
        imgui.same_line()
        if imgui.small_button("order radio on" if c.silent else "order radio silence"):
            self.switch(real, silent=not c.silent)
        imgui.set_item_tooltip("A silent ship still receives orders, but reports nothing by radio. Laser links stay open.")
        heading("SENSORS")
        out = [(p, w) for p, w in zip(parts, c.systems.why) if p.kind in SENSORS]
        for p, w in out:
            imgui.text_colored(GREEN if w == OK else DIM if w == OFF else RED,
                               f"{p.name:<24}{p.aperture:>5g} m  {'working' if w == OK else REASONS[w]}")
        if not out:
            imgui.text_colored(DIM, "none")
        now = time.perf_counter()
        key = (c.id, c.revision)
        if self._ranges is None or self._ranges[0] != key or now - self._ranges[1] > 1.0:
            self._ranges = key, now, detect.detection_range(c, c, c.field, view.t), c.signature(view.t)
        _, _, reach, row = self._ranges
        heading("COULD DETECT A SHIP LIKE ITSELF AT")
        rows("reach", [(label, fmt.distance(reach[key]) if reach[key] else "--", CYAN)
                       for key, label in (("optical", "Optical"), ("infrared", "Infrared"), ("radar", "Radar"), ("radio", "By its radio noise"))])
        heading("HOW VISIBLE THIS SHIP IS")
        rows("seen", [("Infrared, hull", f"{row[K.IR_BODY]:,.0f} W/sr"), ("Infrared, exhaust", f"{row[K.IR_PLUME]:,.0f} W/sr"),
                      ("Radio heard from", fmt.distance(reach["heard"]) if reach["heard"] > 1 else "--", AMBER)])
        note("Ranges assume a search against empty sky, in the light this ship is in now (a ship in shadow cannot be seen optically). A planet behind the target, the Sun nearby or "
             "jamming shortens them; a target already being followed can be held farther out.")


class CommsTab:
    def __init__(self, app):
        self.app = app

    def draw(self, view, c):
        w, real, p = self.app.world, self.app.selected_craft, view.links
        up, down = w.signal_delay(real), w.report_delay(real)
        heading("COMMAND LINK")
        last = w.contact.get(c.id)
        age = down if math.isfinite(down) else view.t - last[0] if last and math.isfinite(last[0]) else math.inf
        rows("link", [("Orders reach it in", fmt.duration(up) if math.isfinite(up) else "NO LINK", CYAN if math.isfinite(up) else RED),
                      ("Reports reach us in", fmt.duration(down) if math.isfinite(down) else "NO LINK", CYAN if math.isfinite(down) else RED),
                      ("Telemetry age", fmt.duration(age) if math.isfinite(age) else "never heard from"), ("Orders in transit", str(len(c.inbox))),
                      ("Waiting for contact", str(sum(cid == c.id for cid, _ in w.outbox)))])
        me = p.ids.index(c.id)
        route = p.route(p.commands[0], me)
        heading("ROUTE FROM MISSION CONTROL")
        if route:
            for a, b in zip(route[:-1], route[1:]):
                imgui.text(f"{p.names[a]} > {p.names[b]}")
                imgui.text_colored(DIM, f"    {MEDIA[p.medium[a, b]]}, {data_rate(p.rate[a, b])}, {fmt.duration(p.direct[a, b])}")
        else:
            note("No usable path: every ground station and relay is out of sight, too far, jammed or silent. "
                 "Orders wait at mission control until contact returns.", AMBER)
        heading("DIRECT LINKS FROM THIS SHIP")
        out = [(p.names[j], f"{MEDIA[p.medium[me, j]]}  {data_rate(p.rate[me, j])}") for j in range(len(p.names)) if p.medium[me, j]]
        rows("direct", out) if out else imgui.text_colored(DIM, "none")
        known = w.contacts(0, node=real)
        heading("CONTACT PICTURE HELD ABOARD")
        rows("aboard", [(k.label, f"{fmt.duration(k.age)} old" + ("" if k.status == TRACKED else ", bearing only")) for k in known]) if known \
            else imgui.text_colored(DIM, "nothing received")


class ContactPanel:
    def __init__(self, app):
        self.app = app

    def draw(self, view, k, elements):
        s = self.app.world.system
        heading("OBSERVATION")
        out = [("Status", "tracked" if k.status == TRACKED else "bearing only", GREEN if k.status == TRACKED else AMBER),
               ("Seen", f"{fmt.duration(k.age)} ago", GREEN if k.age < 900 else AMBER), ("Report took", fmt.duration(k.delay)),
               ("Observations", f"{k.n:,}"), ("First seen", f"{fmt.duration(view.t - k.first)} ago")]
        if k.intensity:
            out.append(("Infrared", f"{k.intensity:,.0f} W/sr"))
        rows("seen", out)
        heading("SEEN BY" if k.age < 900 else "LAST SEEN BY")
        for cid, kinds in k.observers:
            ship = self.app.craft_by_id(cid)
            if ship is None:
                continue
            if imgui.small_button(f"{ship.name}##by{cid}"):
                self.app.select_craft(ship)
            imgui.same_line()
            imgui.text_colored(DIM, ", ".join(name for bit, name in BITS if kinds & bit))
        if k.t_manoeuvre > 0:
            note(f"Moved unexpectedly {fmt.duration(view.t - k.t_manoeuvre)} ago: a burn, or a bad early estimate.", AMBER)
        if k.status != TRACKED:
            note("One direction gives no distance. The line on the map shows where to look; repeated looks from a moving ship, "
                 "a second observer or radar will turn it into an orbit.")
            return
        heading("ESTIMATED STATE")
        speed = math.sqrt(max(np.linalg.eigvalsh(k.P[3:, 3:])[-1], 0.0))
        rows("error", [("Position, 3 sigma", fmt.distance(3 * k.sigma), AMBER), ("Velocity, 3 sigma", f"{3 * speed:,.3g} m/s", AMBER),
                       (f"Altitude, {s.names[k.ref]}", fmt.distance(np.linalg.norm(k.relative[:3]) - s.radius[k.ref])),
                       ("Speed", fmt.speed(np.linalg.norm(k.relative[3:])))])
        heading(f"ESTIMATED ORBIT AROUND {s.names[k.ref].upper()}")
        elements(kepler.from_state(k.relative[:3], k.relative[3:], s.gm[k.ref]), s.radius[k.ref])
        note("An estimate from sensors, assuming it does not manoeuvre. The ellipsoid on the map is the 3 sigma error region.")

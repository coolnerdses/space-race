"""Weapons, ammunition, known contacts and damage aboard one ship."""
import numpy as np
from imgui_bundle import imgui

from ..sensing.network import TRACKED
from ..spacecraft.systems import OK, REASONS
from . import format as fmt
from .sensors_panel import note
from .theme import AMBER, CYAN, DIM, GREEN, RED
from .widgets import bar, heading, rows

WEAPONS = ("railgun", "gun", "launcher", "beam")


class WeaponsTab:
    def __init__(self, app):
        self.app = app

    def magazines(self, c):
        """Ammunition by type: name -> (rounds left, rounds when full)."""
        out = {}
        for p, n in zip(c.design.parts, c.ammo):
            if p.shot:
                have, full = out.get(p.shot, (0, 0))
                out[p.shot] = have + int(n), full + p.rounds
        return out

    def damaged(self, c):
        """(part name, health, state) of every part that has been hurt, worst first."""
        s = c.systems
        return sorted(((p.name, float(h), REASONS[w]) for p, h, w in zip(c.design.parts, s.health, s.why) if h < 1), key=lambda x: x[1])

    def draw(self, view, c):
        s = c.systems
        note("Weapons cannot be fired yet: aiming and guidance are not built.", AMBER)
        heading("WEAPONS")
        fitted = [(p, i) for i, p in enumerate(c.design.parts) if p.kind in WEAPONS]
        for p, i in fitted:
            ok = s.why[i] == OK
            imgui.text_colored(GREEN if ok else RED, f"{p.name:<27}{'working' if ok else REASONS[s.why[i]]}, {s.T[i] - 273.15:,.0f} °C")
        if not fitted:
            imgui.text_colored(DIM, "none")
        if fitted:
            heading("AMMUNITION")
            for name, (have, full) in self.magazines(c).items():
                bar(have / full, f"{name}  {have:,} / {full:,}")
            if s.battery_capacity:
                bar(s.charge_fraction, f"stored energy  {s.charge / 1e6:,.0f} / {s.battery_capacity / 1e6:,.0f} MJ")
        heading("KNOWN CONTACTS")
        here = view.craft.get(self.app.selected_craft)
        tracked = [k for k in view.contacts.values() if k.status == TRACKED] if here else []
        for k in sorted(tracked, key=lambda k: np.linalg.norm(k.r - here[0])):
            d, v = k.r - here[0], k.v - here[1]
            R = float(np.linalg.norm(d))
            if imgui.small_button(f"{k.label}##w{k.id}"):
                self.app.select_contact(k.id)
            closing = -float(d @ v) / max(R, 1.0)
            size = f", {k.area:,.1f} m² on radar" if k.area else ""
            note(f"{fmt.distance(R)}, {'closing' if closing > 0 else 'opening'} at {fmt.speed(abs(closing))}{size}, "
                 f"± {fmt.distance(3 * k.sigma)}")
        if not tracked:
            imgui.text_colored(DIM, "none with a known position")
        heading("DAMAGE REPORT")
        hurt = self.damaged(c)
        rows("damage", [(name, f"{h:.0%} left, {state}", RED if h < 0.5 else AMBER) for name, h, state in hurt]) if hurt \
            else imgui.text_colored(CYAN, "no damage reported")

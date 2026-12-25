"""Engineering telemetry: power, heat and the condition of every part."""
from imgui_bundle import imgui

from ..sim import damage
from ..spacecraft.systems import BROKEN, OK, REASONS
from . import format as fmt
from .theme import AMBER, DIM, GREEN, RED
from .widgets import V2, bar, heading, rows

SHORT = {BROKEN: "BROKEN"}


def watts(w):
    return f"{w:,.0f} W" if abs(w) < 1e4 else f"{w / 1e3:,.1f} kW"


class SystemsTab:
    def __init__(self, app):
        self.app = app
        self.target, self.grams, self.speed = 0, 100.0, 8.0

    def draw(self, view, c):
        s, parts = c.systems, c.design.parts
        generation, consumption, battery = s.power()
        heading("ELECTRICAL")
        light = "full sunlight" if s.light > 0.999 else "in shadow" if s.light < 0.001 else f"{s.light:.0%} sunlight"
        flow = "idle" if abs(battery) < 0.5 else f"charging at {watts(battery)}" if battery > 0 else f"draining at {watts(-battery)}"
        out = [("Sunlight", light, GREEN if s.light > 0.5 else AMBER), ("Generation available", watts(generation)),
               ("Consumption", watts(consumption)), ("Battery", flow, AMBER if battery < -0.5 else GREEN)]
        if battery < -0.5:
            out.append(("Battery lasts", fmt.duration(s.charge / -battery), AMBER))
        if any(p.electric for p in parts):
            out.append(("Engine throttle", f"{s.throttle:.0%}", GREEN if s.throttle > 0 else RED))
        rows("elec", out)
        if s.battery_capacity:
            bar(s.charge_fraction, f"battery {s.charge / 3.6e6:,.1f} / {s.battery_capacity / 3.6e6:,.1f} kWh")
        heading("PARTS")
        if imgui.begin_table("parts", 4, imgui.TableFlags_.sizing_stretch_prop | imgui.TableFlags_.row_bg):
            for name, weight in (("part", 2.6), ("temp.", 0.9), ("health", 0.8), ("status", 1.1)):
                imgui.table_setup_column(name, imgui.TableColumnFlags_.width_stretch, weight)
            imgui.table_headers_row()
            for i, p in enumerate(parts):
                limit, T, health, why = s.L.limits[i], s.T[i], s.health[i], s.why[i]
                imgui.table_next_row()
                imgui.table_next_column()
                imgui.text(p.name)
                if imgui.is_item_hovered():
                    works = f"works from {limit[0] - 273:.0f} to {limit[1] - 273:.0f} °C, " if limit[1] < 1e8 else ""
                    load = f"\nuses {watts(p.load)}" if p.load else ""
                    imgui.set_tooltip(f"{p.kind}, {fmt.mass(p.mass)} dry\n{works}damaged above {limit[2] - 273:.0f} °C{load}")
                imgui.table_next_column()
                near = T > limit[2] or T > limit[1] - 15 or T < limit[0] + 5
                imgui.text_colored(AMBER if near and limit[1] < 1e8 else DIM, f"{T - 273.15:,.0f} °C")
                imgui.table_next_column()
                imgui.text_colored(GREEN if health > 0.99 else AMBER if health >= 0.5 else RED, f"{health:.0%}")
                imgui.table_next_column()
                if c.leak[i] > 0:
                    imgui.text_colored(RED, "leaking")
                else:
                    imgui.text_colored(DIM if why == OK else RED, SHORT.get(why, "ok" if why == OK else REASONS[why]))
            imgui.end_table()
        self._test_hit(c)
        imgui.push_text_wrap_pos(0)
        imgui.text_colored(DIM, "Temperatures are one value per part. Damage from hits is a simplified energy model. "
                                "Shown as mission control believes it to be: "
                                "surprises such as hits appear only when the ship's report arrives.")
        imgui.pop_text_wrap_pos()

    def _test_hit(self, c):
        heading("SANDBOX: TEST A HIT")
        names = [p.name for p in c.design.parts]
        self.target = min(self.target, len(names) - 1)
        imgui.set_next_item_width(-1)
        _, self.target = imgui.combo("##aim", self.target, names)
        width = 6 * imgui.get_font_size()
        imgui.set_next_item_width(width)
        _, self.grams = imgui.input_float("g", self.grams, 0, 0, "%g")
        imgui.same_line()
        imgui.set_next_item_width(width)
        _, self.speed = imgui.input_float("km/s", self.speed, 0, 0, "%g")
        imgui.same_line()
        if imgui.button("Fire", V2(-1, 0)):
            self.fire(c)

    def fire(self, c):
        """Not a weapon: strikes the ship directly, from its side, through the middle of the chosen part."""
        damage.strike(c, self.app.world.t, c.design.parts[self.target].pos, (0.0, 0.15, 1.0),
                      min(max(self.grams, 0.001), 1e6) / 1000, min(max(self.speed, 0.1), 100.0) * 1000)

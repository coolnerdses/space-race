"""Interplanetary trips: pick a planet, see the launch windows, get a burn worked out."""
import threading

from imgui_bundle import imgui

from ..constants import DAY
from ..sim import transfer
from . import format as fmt
from .sensors_panel import note
from .theme import AMBER, CYAN, DIM, GREEN, RED
from .widgets import heading


class TransferPlanner:
    def __init__(self, app):
        self.app = app
        self.target = None       # body index
        self.message, self.color = "", DIM
        self._windows = None     # (key, time, windows)
        self._job = None         # (world, craft id, thread, answer) while a burn is being worked out

    @property
    def busy(self):
        return self._job is not None

    def places(self, ref):
        s = self.app.world.system
        return [i for i in range(1, len(s)) if s.parent[i] == 0 and i != ref]

    def windows(self, view, c):
        """Launch windows from the planet the ship orbits. Recomputed as time passes."""
        s, st = self.app.world.system, c.state(view.t)
        key = (id(self.app.world), st.ref, self.target)
        if self._windows is None or self._windows[0] != key or not 0 <= view.t - self._windows[1] < DAY:
            try:
                found = transfer.windows(s, view.pos, view.vel, view.t, st.ref, self.target, max(c.elements(view.t).a, s.radius[st.ref]))
            except transfer.NoTransfer:
                found = []
            self._windows = key, view.t, found
        return self._windows[2]

    def start(self, c, work):
        """Work out a burn for ship `c` in the background: `work(copy, time)` returns a transfer.Plan."""
        copy, t, answer = c.copy(), self.app.world.t, []

        def run():
            try:
                answer.append(work(copy, t))
            except transfer.NoTransfer as e:
                answer.append(e)
            except Exception as e:  # never lose the game over a plan, and never hide the problem
                self.app.predictor.errors.append(f"{type(e).__name__}: {e}")
                answer.append(e)
        thread = threading.Thread(target=run, daemon=True, name="transfer")
        self._job = self.app.world, c.id, thread, answer, self.target
        self.message, self.color = "Working out the burn. This takes 5 to 15 seconds...", CYAN
        thread.start()

    def collect(self):
        """Turn a finished answer into an ordinary draft plan."""
        if self._job is None or not self._job[3]:
            return
        (world, cid, _, answer, target), self._job = self._job, None
        app, got = self.app, answer[0]
        ship = app.craft_by_id(cid)
        if world is not app.world or ship is None:
            self.message = ""
        elif isinstance(got, Exception):
            self.message, self.color = f"No plan: {got}.", RED
        elif got.node.t < world.t + 60 or not app.known(ship).idle:
            self.message, self.color = "Too much time passed while planning. Slow time down and try again.", AMBER
        else:
            n = got.node
            app.drafts[cid] = [{"t": n.t, "dv": list(n.dv), "ref": n.ref, "steer": n.steer}]
            if app.selected_craft is ship:
                app.target = ("body", target)
            self.message, self.color = f"Burn of {n.magnitude:,.0f} m/s planned below. It passes {world.system.names[target]} at " \
                                       f"{fmt.distance(got.distance - world.system.radius[target])} altitude, {fmt.duration(got.t_closest - world.t)} " \
                                       "from now. Check it, then transmit.", GREEN

    def draw(self, view, c):
        self.collect()
        app, s, ref = self.app, self.app.world.system, c.state(view.t).ref
        heading("GO TO ANOTHER PLANET")
        if ref != 0 and s.parent[ref] != 0:
            return imgui.text_colored(DIM, f"Leave {s.names[ref]} for orbit around its planet first.")
        places = self.places(ref)
        if not places:
            return
        if self.target not in places:
            self.target = next((i for i in places if s.names[i] == "Mars"), places[0])
        k = places.index(self.target)
        imgui.set_next_item_width(-1)
        _, k = imgui.combo("##where", k, [s.names[i] for i in places])
        self.target = places[k]
        imgui.begin_disabled(self.busy or not c.idle)
        if ref == 0:
            self._correction(view, c)
        else:
            self._departures(view, c)
        imgui.end_disabled()
        if self.message:
            note(self.message, self.color)

    def _departures(self, view, c):
        found = [w for w in self.windows(view, c) if w.arrive > view.t][:3]
        for i, w in enumerate(found):
            early = w.depart - view.t > transfer.PLAN_AHEAD
            days = max(0.0, (w.depart - view.t) / DAY)
            imgui.text(f"leave in {days:,.0f} days, fly {(w.arrive - w.depart) / DAY:,.0f} days")
            imgui.text_colored(DIM, f"  leave {w.dv_depart:,.0f} m/s, capture {w.dv_arrive:,.0f} m/s")
            imgui.same_line()
            imgui.begin_disabled(early)
            if imgui.small_button(f"plan burn##{i}"):
                target = self.target
                self.start(c, lambda copy, t, w=w: transfer.plan(copy, t, target, w))
            imgui.end_disabled()
        if not found:
            imgui.text_colored(DIM, "no launch window found")
        note(f"Costs are for the best possible orbit; yours may need more. A burn can be planned from {transfer.PLAN_AHEAD / DAY:.0f} days before its window.")

    def _correction(self, view, c):
        res = view.results.get(c.id)
        a = res.approach if res and self.app.target == ("body", self.target) else None
        if a is None:
            if imgui.button(f"Set {self.app.world.system.names[self.target]} as target"):
                self.app.target = ("body", self.target)
            return
        imgui.text(f"now passes at {fmt.distance(a.distance)}, in {fmt.duration(a.t - view.t)}")
        if imgui.button("Plan course correction"):
            target = self.target
            self.start(c, lambda copy, t: transfer.correct(copy, t, t + DAY, target, a.t))
        note("A small burn one day from now that brings the ship close to the planet at the same date.")

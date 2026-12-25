"""Application shell: window, main loop, selection and input. Physics lives in orbital.sim."""
import math
import sys
import time
from pathlib import Path
from typing import NamedTuple

import glfw
import moderngl
import numpy as np
from imgui_bundle import imgui, implot
from imgui_bundle.python_backends.glfw_backend import GlfwRenderer

from ..physics import kepler
from ..render.camera import Camera
from ..render.gl import Renderer
from ..render.scene import Scene
from ..sim import save, scenarios
from ..sensing.network import TRACKED
from ..sim.manoeuvre import AUTO, Node
from ..sim.prediction import coast
from ..sim.predictor import Predictor, Request
from ..sim.timecontrol import TimeControl
from ..sim.world import World
from ..universe import procedural
from ..universe.smallbodies import AsteroidField
from . import overlay, panels, theme

SAVES = Path.home() / ".orbital" / "saves"
SIM_BUDGET = 0.012       # s of simulation work allowed per frame before warp is cut back
CONTACT_REFRESH = 2.0    # real s between redrawing a contact's predicted path
ENCOUNTER_RANGE = 1e6    # m: slow down for ship-to-ship passes closer than this


class ViewState(NamedTuple):
    """Everything the renderer may know about one instant."""
    t: float
    pos: np.ndarray
    vel: np.ndarray
    craft: dict          # Craft -> (barycentric position, velocity)
    selected: object
    target_state: tuple | None
    results: dict
    paths: dict          # craft id -> (times, world points)
    focus_body: int
    contacts: dict       # id -> Contact, as mission control knows them
    contact_paths: dict  # id -> world points
    links: object        # sensing.network.Links
    watched: set         # ids of contacts that are selected or focused
    known: object        # craft -> the ship as mission control believes it to be
    truth: list          # (name, position) of foreign ships, only when the player asks to see the truth


class App:
    def __init__(self, scenario="established", visible=True, size=(1600, 950), procedural_coords=None):
        if not glfw.init():
            raise RuntimeError("could not initialise GLFW")
        for hint, value in ((glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3), (glfw.SAMPLES, 4),
                            (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE), (glfw.VISIBLE, visible), (glfw.DEPTH_BITS, 24)):
            glfw.window_hint(hint, value)
        self.window = glfw.create_window(*size, "ORBITAL", None, None)
        if not self.window:
            raise RuntimeError("could not create an OpenGL 3.3 window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1 if visible else 0)
        imgui.create_context()
        implot.create_context()
        imgui.get_io().set_ini_filename("")
        self.ui = GlfwRenderer(self.window)
        theme.apply(glfw.get_window_content_scale(self.window)[0])
        self.ctx = moderngl.create_context()
        self.renderer = Renderer(self.ctx)
        self.cam, self.time, self.predictor = Camera(), TimeControl(), Predictor()
        self.panels = panels.Panels(self)
        self.fps, self.sim_ms, self.actual_warp = 60.0, 0.0, 1.0
        self.notice, self.notice_until = "", 0.0
        if procedural_coords:
            w = World(procedural.build_system(procedural_coords))
            w.procedural = list(procedural_coords)
            self.set_world(w)
        else:
            self.new_game(scenario)

    # --- worlds ---------------------------------------------------------------
    def set_world(self, world):
        self.predictor.reset()
        self.world = world
        asteroids = None
        if getattr(world, "procedural", None) is None:
            asteroids = AsteroidField(world.system.epoch_jd, world.system.gm[0], exclude=world.system.names)
        self.scene = Scene(self.renderer, world, asteroids)
        self.selected_craft, self.selected_body, self.selected_contact, self.target = None, world.home, None, None
        self.reveal, self.contacts, self._contact_paths = False, {}, {}
        self.drafts, self._requested = {}, {}
        self.horizon, self.frame_choice = None, None
        self.focus = ("body", world.home)
        self.cam.pan = np.zeros(3)
        self.cam.distance = self.cam.target_distance = world.system.radius[world.home] * 9
        self.time.set(1)

    def new_game(self, key):
        self.set_world(scenarios.build(key))

    def save_game(self, name="quicksave"):
        save.save(self.world, SAVES / f"{name}.json")
        self.say(f"Saved to {SAVES / (name + '.json')}")

    def load_game(self, name="quicksave"):
        path = SAVES / f"{name}.json"
        if not path.exists():
            return self.say("No quicksave found")
        try:
            world = save.load(path)
        except ValueError as e:  # for example a save from an older version
            return self.say(f"Cannot load: {e}")
        self.set_world(world)
        self.say("Game loaded")

    def say(self, text):
        self.notice, self.notice_until = text, time.perf_counter() + 5

    # --- selection -------------------------------------------------------------
    def craft_by_id(self, cid):
        return next((c for c in self.world.craft if c.id == cid), None)

    def select_craft(self, craft):
        self.selected_craft, self.selected_body, self.selected_contact = craft, None, None
        if self.target == ("craft", craft.id):
            self.target = None

    def select_body(self, i):
        self.selected_craft, self.selected_body, self.selected_contact = None, i, None

    def select_contact(self, cid):
        self.selected_craft, self.selected_body, self.selected_contact = None, None, cid

    def select(self, kind, index):
        if kind == "craft":
            self.select_craft(self.craft_by_id(index))
        else:
            {"body": self.select_body, "contact": self.select_contact}[kind](index)

    @property
    def fleet(self):
        """The player's own ships, and wreckage of them that has been reported."""
        ships = {c.id: c for c in self.world.craft if c.side == 0}
        return [c for c in ships.values() if c.parent not in ships or self.known(ships[c.parent]) is ships[c.parent]]

    def known(self, craft):
        """A ship as mission control believes it to be. Everything on screen uses this, never the ship itself."""
        return self.world.view_of(craft)

    def focus_position(self, focus=None):
        kind, i = focus or self.focus
        if kind == "craft":
            c = self.craft_by_id(i)
            if c and not self.known(c).destroyed:
                return self.known(c).barycentric(self.world.t)[0]
            self.focus = ("body", self.known(c).destroyed_by if c else self.world.home)
            kind, i = self.focus
        if kind == "contact":
            k = self.contacts.get(i)
            if k and k.status == TRACKED:
                return k.r
            self.focus = ("body", self.world.home)
            kind, i = self.focus
        return self.world.ephemeris.states(self.world.t)[0][i]

    def set_focus(self, kind, i):
        old = self.focus_position()
        self.focus = (kind, i)
        self.cam.refocus(old, self.focus_position())
        if kind == "body":
            r = self.world.system.radius[i]
            self.cam.min_distance = r * 1.05
            self.cam.target_distance = r * 5
        else:
            self.cam.min_distance = 15.0
            if kind == "craft":
                r = self.known(self.craft_by_id(i)).state(self.world.t).r
            elif self.focus[0] == "contact":
                r = self.contacts[i].relative[:3]
            else:
                r = [self.world.system.radius[self.world.home] * 2.5]
            self.cam.target_distance = 3.5 * float(np.linalg.norm(r))

    @property
    def draft(self):
        """Manoeuvres being planned for the selected craft but not transmitted yet."""
        return self.drafts.get(self.selected_craft.id) if self.selected_craft else None

    def add_node(self, t, dv=(0.0, 0.0, 0.0), ref=None):
        c = self.selected_craft
        nodes = self.drafts.setdefault(c.id, [])
        if ref is None:
            res = self.predictor.results.get(c.id)
            ref = self.known(c).state(self.world.t).ref
            if res:
                k = min(np.searchsorted(res.prediction.t, t), len(res.prediction.ref) - 1)
                ref = int(res.prediction.ref[k])
        nodes.append({"t": float(t), "dv": list(dv), "ref": ref, "steer": AUTO})
        nodes.sort(key=lambda n: n["t"])

    def draft_nodes(self, cid):
        d = self.drafts.get(cid)
        return None if d is None else [Node(n["t"], tuple(n["dv"]), n["ref"], n["steer"]) for n in d if any(n["dv"])]

    def transmit(self):
        c = self.selected_craft
        self.world.transmit(c, self.draft_nodes(c.id) or [])
        del self.drafts[c.id]

    # --- simulation --------------------------------------------------------------
    def warp_events(self):
        t, out = self.world.t, self.world.next_events()
        for cid, r in self.predictor.results.items():
            c = self.craft_by_id(cid)
            if c is None or self.known(c).destroyed:
                continue
            if r.prediction.impact:
                out.append(r.prediction.impact[0])
            if r.approach and r.target_prediction and r.approach.distance < ENCOUNTER_RANGE and r.approach.t > t:
                out.append(r.approach.t)
        for d in self.drafts.values():
            out += [n["t"] - 120.0 for n in d]  # do not overshoot a manoeuvre that is still being planned
        return out

    def step_simulation(self, dt):
        """Advance the world. Slicing only bounds the frame time; it cannot change the physics."""
        w, start = self.world, time.perf_counter()
        t0, slices = w.t, 1 if self.time.requested <= 1000 else 4 if self.time.requested <= 1e5 else 12
        for _ in range(slices):
            w.advance(w.t + dt / slices * self.time.effective(w.t, self.warp_events()))
            if time.perf_counter() - start > SIM_BUDGET:
                break
        self.sim_ms = (time.perf_counter() - start) * 1e3
        self.actual_warp += 0.15 * ((w.t - t0) / dt - self.actual_warp)
        for cid, nodes in list(self.drafts.items()):
            self.drafts[cid] = [n for n in nodes if n["t"] > w.t]
            c = self.craft_by_id(cid)
            if not self.drafts[cid] or c is None or self.known(c).destroyed:
                del self.drafts[cid]

    def _target_request(self, craft):
        if self.target is None or craft is not self.selected_craft:
            return None, None
        kind, i = self.target
        if kind == "body":
            return i, ("body", i)
        if kind == "contact":
            k = self.contacts.get(i)
            return (k, ("contact", i, k.t_seen)) if k and k.status == TRACKED else (None, None)
        other = self.craft_by_id(i)
        if other is None or self.known(other).destroyed or other is craft:
            return None, None
        other = self.known(other)
        return (i, other.copy()), ("craft", i, id(other), other.revision)

    def request_predictions(self):
        now, t = time.perf_counter(), self.world.t
        for c in self.fleet:
            believed = self.known(c)
            if believed.destroyed:
                self.predictor.results.pop(c.id, None)
                continue
            chosen = c is self.selected_craft
            nodes, horizon = self.draft_nodes(c.id), self.horizon if chosen else None
            target, target_key = self._target_request(c)
            key = (believed.revision, len(c.beliefs), tuple((n.t, n.dv, n.ref, n.steer) for n in nodes) if nodes is not None else None, horizon, target_key)
            r, (last_key, last_time) = self.predictor.results.get(c.id), self._requested.get(c.id, (None, 0.0))
            stale = r is None or t > r.prediction.t[0] + 0.3 * (r.prediction.t_end - r.prediction.t[0])
            if (key != last_key and now - last_time > (0.03 if chosen else 0)) or (stale and now - last_time > (0.25 if chosen else 1.0)):
                self._requested[c.id] = key, now
                self.predictor.submit(c.id, Request(key, believed.copy(), t, nodes, horizon, target), urgent=chosen)

    # --- frame -----------------------------------------------------------------
    def view_state(self):
        w = self.world
        pos, vel = w.ephemeris.states(w.t)
        craft = {}
        for c in self.fleet:
            if not self.known(c).destroyed:
                s = self.known(c).state(w.t)
                craft[c] = s.r + pos[s.ref], s.v + vel[s.ref]
        results = {cid: r for cid, r in self.predictor.results.items() if r.prediction.t_end > w.t}
        self.path_frame = self.frame_choice
        if self.path_frame is None:
            c = self.selected_craft
            self.path_frame = self.known(c).state(w.t).ref if c and not self.known(c).destroyed else w.home
        paths = {}
        for c, (p, _) in craft.items():
            if c.id in results:
                frame = self.path_frame if c is self.selected_craft or self.frame_choice is not None else self.known(c).state(w.t).ref
                paths[c.id] = self.scene.path_points(results[c.id], frame, w.t, pos, p)
        target = None
        if self.target:
            kind, i = self.target
            c = self.craft_by_id(i) if kind == "craft" else None
            k = self.contacts.get(i) if kind == "contact" else None
            target = (pos[i], vel[i]) if kind == "body" else craft.get(c) if c else (k.r, k.v) if k and k.status == TRACKED else None
            if target is None and k is None:
                self.target = None
        truth = [(c.name, c.barycentric(w.t)[0]) for c in w.craft if c.side != 0 and not c.destroyed] if self.reveal else []
        watched = {self.selected_contact, self.focus[1] if self.focus[0] == "contact" else None} & set(self.contacts)
        focus_body = self.focus[1] if self.focus[0] == "body" else -1
        return ViewState(w.t, pos, vel, craft, self.selected_craft, target, results, paths, focus_body, self.contacts, self._paths_of_contacts(pos),
                         w.network.links(believed=True), watched, self.known, truth)

    def _paths_of_contacts(self, pos):
        """Predicted paths of tracked contacts about their present body. At most one is recomputed per frame."""
        now, out, w = time.perf_counter(), {}, self.world
        for cid, k in self.contacts.items():
            if k.status != TRACKED:
                continue
            done, ref, times, rel = self._contact_paths.get(cid, (0.0, -1, None, None))
            if not out.get("busy") and now - done > CONTACT_REFRESH or ref != k.ref:
                el = kepler.from_state(k.relative[:3], k.relative[3:], w.system.gm[k.ref])
                span = min(el.period * 1.02 if el.e < 1 else math.inf, 30 * 86400.0)
                times, rel = coast(w.field, w.t, k.ref, k.relative[:3], k.relative[3:], span).path(k.ref)
                self._contact_paths[cid], ref = (now, k.ref, times, rel), k.ref
                out["busy"] = True
            j = np.searchsorted(times, w.t, side="right")
            out[cid] = np.concatenate([k.r[None], rel[j:] + pos[ref]])
        out.pop("busy", None)
        return out

    def handle_input(self):
        io = imgui.get_io()
        if not io.want_capture_mouse:
            if io.mouse_wheel:
                self.cam.zoom(io.mouse_wheel)
            d = io.mouse_delta
            if imgui.is_mouse_dragging(2) or (io.key_shift and imgui.is_mouse_dragging(1)):
                self.cam.drag(d.x, d.y)
            elif imgui.is_mouse_dragging(1) or imgui.is_mouse_dragging(0):
                self.cam.rotate(d.x, d.y)
        if io.want_text_input:
            return
        K = imgui.Key
        pressed = lambda k: imgui.is_key_pressed(k, False)
        if pressed(K.period):
            self.time.step(1)
        if pressed(K.comma):
            self.time.step(-1)
        if pressed(K.slash):
            self.time.set(1)
        if pressed(K.f):
            if self.selected_craft:
                self.set_focus("craft", self.selected_craft.id)
            elif self.selected_body is not None:
                self.set_focus("body", self.selected_body)
            elif self.selected_contact is not None:
                self.set_focus("contact", self.selected_contact)
        if pressed(K.tab) and self.world.craft:
            alive = [c for c in self.fleet if not self.known(c).destroyed]
            if alive:
                k = alive.index(self.selected_craft) + 1 if self.selected_craft in alive else 0
                self.select_craft(alive[k % len(alive)])
        if pressed(K.f5):
            self.save_game()
        if pressed(K.f9):
            self.load_game()

    def frame(self, dt):
        """One displayed frame covering `dt` seconds of real time."""
        glfw.poll_events()
        self.ui.process_inputs()
        imgui.new_frame()
        self.handle_input()
        self.step_simulation(max(dt, 1e-4))
        self.contacts = {k.id: k for k in self.world.contacts(0)}
        if self.selected_craft and self.known(self.selected_craft).destroyed:
            self.select_body(self.known(self.selected_craft).destroyed_by)
        if self.selected_contact is not None and self.selected_contact not in self.contacts:
            self.select_body(self.world.home)
        self.request_predictions()
        view = self.view_state()
        self.cam.update(dt)
        self.cam.set_view(self.focus_position(), None, *glfw.get_framebuffer_size(self.window))
        markers = self.scene.draw(self.ctx.screen, self.cam, view)
        overlay.draw(self, view, markers)
        self.panels.draw(view)
        imgui.render()
        self.ctx.screen.use()
        self.ui.render(imgui.get_draw_data())
        self.fps += 0.05 * (1 / max(dt, 1e-4) - self.fps)

    def run(self):
        last = time.perf_counter()
        while not glfw.window_should_close(self.window):
            now = time.perf_counter()
            # Real time keeps counting even if a frame was slow; only absurd gaps are capped.
            self.frame(min(now - last, 0.25))
            last = now
            glfw.swap_buffers(self.window)
        self.close()

    def close(self):
        self.ui.shutdown()
        glfw.terminate()


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="orbital", description="ORBITAL: realistic orbital warfare simulator (foundation)")
    p.add_argument("--scenario", choices=list(scenarios.SCENARIOS), default="established")
    p.add_argument("--procedural", metavar="X,Y,Z", help="open a generated star system instead, e.g. 0,-1,3")
    a = p.parse_args(argv)
    coords = tuple(int(x) for x in a.procedural.split(",")) if a.procedural else None
    print("Preparing physics (the first start compiles it, up to a minute)...", flush=True)
    App(a.scenario, procedural_coords=coords).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

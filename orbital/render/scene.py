"""Turns simulation state into drawing calls. Contains no physics of its own."""
import math
from typing import NamedTuple

import numpy as np

from ..physics import kepler
from ..physics.attitude import rotate
from ..sensing.links import LASER, RADIO
from ..sensing.network import TRACKED
from ..universe.bodies import body_axes

COLORS = {
    "Sun": (1.0, 0.86, 0.55), "Mercury": (0.55, 0.52, 0.5), "Venus": (0.85, 0.75, 0.5), "Earth": (0.2, 0.42, 0.72),
    "Moon": (0.55, 0.55, 0.56), "Mars": (0.72, 0.36, 0.2), "Jupiter": (0.75, 0.62, 0.48), "Saturn": (0.8, 0.72, 0.5),
    "Uranus": (0.5, 0.75, 0.8), "Neptune": (0.28, 0.42, 0.85), "Pluto": (0.65, 0.55, 0.47), "Io": (0.8, 0.75, 0.35),
    "Europa": (0.7, 0.66, 0.58), "Titan": (0.78, 0.6, 0.28), "Triton": (0.65, 0.62, 0.62),
}
KIND_COLORS = {"star": (1, 0.9, 0.7), "planet": (0.6, 0.55, 0.5), "moon": (0.55, 0.55, 0.55), "dwarf": (0.6, 0.55, 0.5),
               "asteroid": (0.5, 0.46, 0.42), "comet": (0.45, 0.6, 0.62)}
SATURN_RINGS = [(74658e3, 91975e3, 0.12), (91975e3, 117507e3, 0.34), (122340e3, 136780e3, 0.24)]  # C, B, A
RED = (1.0, 0.42, 0.35)
CYAN, AMBER, VIOLET, GREEN, GREY = (0.3, 0.85, 1.0), (1.0, 0.62, 0.15), (0.75, 0.5, 1.0), (0.35, 0.95, 0.5), (0.45, 0.6, 0.7)


class Marker(NamedTuple):
    kind: str        # body | craft | contact | truth
    index: int       # body index or craft id
    name: str
    x: float
    y: float
    depth: float
    radius_px: float
    hidden: bool     # behind a planet
    level: int       # 0 star/planet, 1 moon, 2 small body


def polyline(cam, points, color, alpha, dashed=False):
    """Connected world-space points to line-list rows. `alpha` may be per point. Dashed: (n, 2, 3) separate strokes."""
    if dashed:
        return np.concatenate([polyline(cam, p, color, alpha) for p in points])
    n = len(points)
    if n < 2:
        return np.empty((0, 7))
    rows = np.empty((n, 7))
    rows[:, :3], rows[:, 3:6], rows[:, 6] = cam.view(points), color, alpha
    return np.stack([rows[:-1], rows[1:]], 1).reshape(-1, 7)


class Scene:
    def __init__(self, renderer, world, asteroids=None):
        self.r, self.world, self.asteroids = renderer, world, asteroids
        self._orbits, self._field_points, self._field_time = {}, None, -math.inf
        s = world.system
        self.children = [[j for j in range(len(s)) if s.parent[j] == i] for i in range(len(s))]
        self.show_orbits = self.show_asteroids = self.show_small_orbits = True
        self.show_soi, self.show_links = False, True

    def color(self, i):
        b = self.world.system.bodies[i]
        return COLORS.get(b.name, KIND_COLORS[b.kind])

    # --- celestial ----------------------------------------------------------
    def _orbit(self, i, pos, vel, t, exact):
        """Osculating conic of body i about its parent, recomputed as it moves along."""
        cached = self._orbits.get(i)
        if cached and (not exact and abs(t - cached[0]) < cached[1]):
            return cached[2]
        s = self.world.system
        p = s.parent[i]
        group = [i] + self.children[i]  # a planet and its moons orbit the Sun as one
        w = s.gm[group] / s.gm[group].sum()
        el = kepler.from_state(w @ pos[group] - pos[p], w @ vel[group] - vel[p], s.gm[p] + s.gm[group].sum())
        pts = kepler.orbit_points(el, 257, r_max=2e13)
        self._orbits[i] = (t, el.period / 2000 if el.e < 1 else 86400.0, pts)
        return pts

    def _bodies(self, cam, pos, vel, t, focus):
        s, lines, markers = self.world.system, [], []
        screen = cam.project(pos)
        dist = np.linalg.norm(pos - cam.pos, axis=1)
        px = s.radius / dist * cam.focal
        big = [i for i in np.argsort(-dist) if px[i] > 0.7]
        for i in big:
            b = s.bodies[i]
            axes = body_axes(b, t, s.epoch_jd)
            to_view = np.array([cam.right, cam.up, cam.forward])
            sun = pos[0] - pos[i] if i else np.array([0, 0, 1.0])
            self.r.draw_sphere(cam.view(pos[i:i + 1])[0], s.radius[i], self.color(i), to_view @ (sun / np.linalg.norm(sun)),
                               axes @ to_view.T, emissive=b.kind == "star")
            if b.name == "Saturn":
                a = np.linspace(0, 2 * math.pi, 181)
                ring = np.cos(a)[:, None] * axes[0] + np.sin(a)[:, None] * axes[1]
                for lo, hi, alpha in SATURN_RINGS:
                    lines += [polyline(cam, pos[i] + r * ring, (0.85, 0.78, 0.6), alpha) for r in np.linspace(lo, hi, 9)]
        for i, b in enumerate(s.bodies):
            p, small = s.parent[i], b.kind in ("asteroid", "comet")
            if p >= 0 and self.show_orbits and (self.show_small_orbits or not small or i == focus):
                size = np.linalg.norm(pos[i] - pos[p]) / np.linalg.norm(pos[p] - cam.pos) * cam.focal
                if size > 14:
                    alpha = (0.2 if small else 0.45) * min(1.0, (size - 14) / 40)
                    if p == 0 and i != focus:  # solar orbits fade out in close-up views
                        alpha *= min(1.0, cam.distance / 2e10)
                    if alpha < 0.01:
                        continue
                    c = np.array(self.color(i)) * 0.6 + 0.25
                    lines.append(polyline(cam, pos[p] + self._orbit(i, pos, vel, t, i == focus), c, alpha))
            if self.show_soi and p >= 0 and s.soi[i] / dist[i] * cam.focal > 10:
                a = np.linspace(0, 2 * math.pi, 97)
                circle = np.cos(a)[:, None] * cam.right + np.sin(a)[:, None] * cam.up
                lines.append(polyline(cam, pos[i] + s.soi[i] * circle, GREY, 0.3))
            level = 2 if small or b.kind == "dwarf" else 1 if b.kind == "moon" else 0
            markers.append(Marker("body", i, b.name, *screen[i], px[i], self._occluded(cam, pos, pos[i], i), level))
        return lines, markers

    def _occluded(self, cam, pos, point, skip=-1):
        d = point - cam.pos
        L = np.linalg.norm(d)
        d = d / L
        rel = pos - cam.pos
        along = rel @ d
        off = np.linalg.norm(rel - along[:, None] * d, axis=1)
        hit = (along > 0) & (along < L) & (off < self.world.system.radius)
        if skip >= 0:
            hit[skip] = False
        return bool(hit.any())

    def _asteroid_points(self, cam, pos, t):
        if abs(t - self._field_time) > 6 * 3600:
            self._field_points, self._field_time = self.asteroids.positions(t), t
        n = len(self.asteroids)
        rows = np.empty((n, 7))
        rows[:, :3] = cam.view(self._field_points + pos[0])
        rows[:, 3:6] = np.where(self.asteroids.near_earth[:, None], (0.9, 0.5, 0.35), (0.5, 0.52, 0.5))
        rows[:, 6] = 0.55
        return rows

    # --- spacecraft -----------------------------------------------------------
    def path_points(self, result, frame, t, pos, here):
        """Predicted path as seen from body `frame`: (times, world points), starting at the ship."""
        cache = getattr(result.prediction, "_path_cache", None)
        if cache is None or cache[0] != frame:
            cache = (frame, *result.prediction.path(frame))
            result.prediction._path_cache = cache
        _, times, rel = cache
        k = np.searchsorted(times, t, side="right")
        return np.concatenate([[t], times[k:]]), np.concatenate([[here], rel[k:] + pos[frame]])

    def _path_lines(self, cam, result, times, pts, selected):
        base = CYAN if selected else GREY
        alpha = np.linspace(0.95 if selected else 0.4, 0.3 if selected else 0.12, len(pts))
        lines = [polyline(cam, pts, base, alpha)]
        for a, b in result.prediction.burns if selected else ():
            m = (times >= a) & (times <= b)
            if m.sum() > 1:
                lines.append(polyline(cam, pts[m], AMBER, 1.0))
        return lines

    def _wireframe(self, cam, craft, where, t):
        """The ship's actual parts, at true size and attitude."""
        q = craft.attitude(t)
        R = np.array([rotate(q, e) for e in np.eye(3)])  # rows: body axes in world space
        tint = {"tank": (0.75, 0.75, 0.8), "engine": AMBER, "solar": (0.35, 0.5, 1.0), "radiator": (1.0, 0.45, 0.4),
                "antenna": GREEN, "reactor": (1.0, 0.8, 0.2)}
        out = []
        a = np.linspace(0, 2 * math.pi, 17)
        for p, health in zip(craft.design.parts, craft.systems.health):
            color = tint.get(p.kind, (0.8, 0.88, 0.95)) if health > 0 else (0.45, 0.12, 0.1)  # wrecked
            x, y, z = np.array(p.size) / 2
            if p.shape == "cylinder":
                ring = np.stack([np.zeros(17), y * np.cos(a), y * np.sin(a)], 1)
                shapes = [ring + (x, 0, 0), ring - (x, 0, 0)] + [np.array([ring[k] + (x, 0, 0), ring[k] - (x, 0, 0)]) for k in (0, 4, 8, 12)]
            else:
                face = np.array([[0, -y, -z], [0, y, -z], [0, y, z], [0, -y, z], [0, -y, -z]])
                shapes = [face + (x, 0, 0), face - (x, 0, 0)] + [np.array([c + (x, 0, 0), c - (x, 0, 0)]) for c in face[:4]]
            for sh in shapes:
                out.append(polyline(cam, where + (sh + p.pos) @ R, color, 0.9))
        return out

    def draw(self, target, cam, view):
        """`view` is a ViewState (see ui/app.py). Returns markers for labels and picking."""
        t, pos, vel = view.t, view.pos, view.vel
        self.r.begin(target, cam)
        lines, markers = self._bodies(cam, pos, vel, t, view.focus_body)
        if self.asteroids and self.show_asteroids and cam.distance > 2e10:
            self.r.draw_points(self._asteroid_points(cam, pos, t), 2.0)
        for c, (cp, cv) in view.craft.items():
            selected = c is view.selected
            sx, sy, sz = cam.project(cp[None])[0]
            markers.append(Marker("craft", c.id, c.name, sx, sy, sz, 0.0, self._occluded(cam, pos, cp), 0 if selected else 1))
            result = view.results.get(c.id)
            near = np.linalg.norm(cp - cam.pos)
            if result and result.prediction.t_end > t:
                times, pts = view.paths[c.id]
                lines += self._path_lines(cam, result, times, pts, selected)
            elif near < 1e13:  # prediction not ready: the osculating orbit is the best current estimate
                known = view.known(c)
                s = known.state(t)
                pts = kepler.orbit_points(known.elements(t), 129, r_max=1e12)
                lines.append(polyline(cam, pos[s.ref] + pts, GREY, 0.3))
            if near < 3e4:
                lines += self._wireframe(cam, view.known(c), cp, t)
            if selected:
                lines += self._vectors(cam, view.known(c), cp, cv, view)
        for k in view.contacts.values():
            markers.append(self._contact(cam, k, view, lines, pos))
        for name, p in view.truth:
            markers.append(Marker("truth", -1, f"TRUE: {name}", *cam.project(p[None])[0], 0.0, self._occluded(cam, pos, p), 1))
        for start, end, fresh in self.sight_lines(view):
            lines.append(polyline(cam, np.linspace(start, end, 65)[:-1].reshape(-1, 2, 3), AMBER, 0.9 if fresh else 0.3, dashed=True))
        if self.show_links:
            lines += self._links(cam, view)
        if lines:
            self.r.draw_lines(np.concatenate(lines))
        return markers

    def _contact(self, cam, k, view, lines, pos):
        """A foreign ship as estimated: three-sigma error ellipsoid and path, or only a line of bearing."""
        old = f" ({k.age / 60:.0f} min old)" if k.age > 900 else ""
        if k.status != TRACKED:
            reach = np.geomspace(1e3, 4e9, 40)
            lines.append(polyline(cam, k.origin + reach[:, None] * k.direction, RED, np.linspace(0.8, 0.05, 40)))
            p = k.origin + k.direction * 0.4 * cam.distance  # where along the line it is, nobody knows
            return Marker("contact", k.id, f"{k.label}: bearing only{old}", *cam.project(p[None])[0], 0.0, False, 1)
        if k.id in view.contact_paths:
            pts = view.contact_paths[k.id]
            lines.append(polyline(cam, pts, RED, np.linspace(0.7, 0.15, len(pts))))
        w, axes = np.linalg.eigh(k.P[:3, :3])
        size = 3 * np.sqrt(np.maximum(w, 0.0))
        if size[2] / max(np.linalg.norm(k.r - cam.pos), 1.0) * cam.focal > 4:
            a = np.linspace(0, 2 * math.pi, 49)
            for i, j in ((0, 1), (0, 2), (1, 2)):
                ring = np.cos(a)[:, None] * size[i] * axes[:, i] + np.sin(a)[:, None] * size[j] * axes[:, j]
                lines.append(polyline(cam, k.r + ring, RED, 0.55))
        return Marker("contact", k.id, k.label + old, *cam.project(k.r[None])[0], 0.0, self._occluded(cam, pos, k.r), 1)

    @staticmethod
    def sight_lines(view):
        """(ship, contact, seen recently) for every ship that last saw a selected or focused contact."""
        ships = {c.id: p for c, (p, _) in view.craft.items()}
        return [(ships[i], k.r, k.age < 900) for k in (view.contacts[c] for c in view.watched) if k.status == TRACKED
                for i, _ in k.observers if i in ships]

    def _links(self, cam, view):
        """Routes from the selected ship, or faintly from every ship, to mission control."""
        p, out, seen = view.links, [], set()
        for c in view.craft:
            chosen = c is view.selected
            if view.selected is not None and not chosen:
                continue
            route = p.route(p.commands[0], p.ids.index(c.id)) or []
            for a, b in zip(route[:-1], route[1:]):
                if (a, b) in seen or p.medium[a, b] not in (RADIO, LASER):
                    continue
                seen.add((a, b))
                out.append(polyline(cam, p.positions[[a, b]], VIOLET if p.medium[a, b] == LASER else GREEN, 0.7 if chosen else 0.18))
        return out

    def _vectors(self, cam, craft, cp, cv, view):
        """Direction indicators of fixed on-screen length."""
        L = 70 * np.linalg.norm(cp - cam.pos) / cam.focal
        s = craft.state(view.t)
        arrows = [(s.v, GREEN), (rotate(craft.attitude(view.t), np.array([1.0, 0, 0])), (1, 1, 1))]
        if view.target_state is not None:
            arrows.append((cv - view.target_state[1], VIOLET))
        out = []
        for d, color in arrows:
            n = np.linalg.norm(d)
            if n > 1e-9:
                out.append(polyline(cam, np.array([cp, cp + d / n * L]), color, 0.9))
        return out

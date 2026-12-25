"""Labels, markers and mouse picking drawn over the 3D map."""
import math

import numpy as np
from imgui_bundle import imgui

from . import format as fmt
from .theme import AMBER, CYAN, DIM, GREEN, RED, TEXT, VIOLET, u32

V2 = imgui.ImVec2
PICK = 14.0  # px


def _visible_markers(app, markers):
    """Drop labels that would pile up: moons next to their planet, small bodies next to anything bigger."""
    kept = []
    order = sorted(markers, key=lambda m: (m.kind == "body", m.level))
    for m in order:
        if m.depth <= 0 or not (-50 < m.x < app.cam.width + 50 and -50 < m.y < app.cam.height + 50):
            continue
        chosen = _is_chosen(app, m)
        if m.kind != "body" and not chosen and any(
                b.kind == "body" and b.radius_px < 4 and math.hypot(b.x - m.x, b.y - m.y) < 22 for b in markers):
            continue  # zoomed far out: the planet's own marker stands for everything around it
        crowd = [k for k in kept if k.kind == m.kind and math.hypot(k.x - m.x, k.y - m.y) < 22]
        if crowd and not chosen:
            continue
        kept.append(m)
    return kept


def _is_chosen(app, m):
    me = (m.kind, m.index)
    return me == app.target or (m.kind == "craft" and app.selected_craft and app.selected_craft.id == m.index) or \
        (m.kind == "body" and app.selected_body == m.index) or \
        (m.kind == "contact" and app.selected_contact == m.index)


def draw(app, view, markers):
    d, cam = imgui.get_background_draw_list(), app.cam
    mouse, free = imgui.get_mouse_pos(), not imgui.get_io().want_capture_mouse
    shown = _visible_markers(app, markers)
    labels = []
    for m in shown:
        # Keep every marker, but do not print names on top of each other.
        clear = _is_chosen(app, m) or not any(abs(m.y - y) < 14 and -8 * len(m.name) < x - m.x < 8 * n for x, y, n in labels)
        if clear:
            labels.append((m.x, m.y, len(m.name) + 2))
        _marker(app, d, m, m.name if clear else "")
    hover = None
    if free:
        near = [(math.hypot(m.x - mouse.x, m.y - mouse.y), m.kind == "body", m) for m in shown if m.kind != "truth"]
        near = [x for x in near if x[0] < max(PICK, min(x[2].radius_px, 400))]
        hover = min(near, key=lambda x: (x[0] > PICK, x[1], x[0]))[2] if near else None
        click = imgui.is_mouse_released(0) and imgui.get_io().mouse_drag_max_distance_sqr[0] < 16
        if hover:
            d.add_circle(V2(hover.x, hover.y), 13, u32(TEXT, 0.8), 0, 1.5)
            if imgui.is_mouse_double_clicked(0):
                app.set_focus(hover.kind, hover.index)
            elif click:
                app.select(hover.kind, hover.index)
    c = app.selected_craft
    if c is None or c.id not in view.paths:
        return
    times, pts = view.paths[c.id]
    result = view.results[c.id]
    screen = cam.project(pts)
    if free and not hover:
        _node_hover(app, d, times, screen, mouse, imgui.is_mouse_released(0) and imgui.get_io().mouse_drag_max_distance_sqr[0] < 16)
    _apsides(app, d, view, result, times, pts, screen)
    for n in app.draft or ():
        _tag(d, _at(times, screen, n["t"]), f"NODE {math.sqrt(sum(x * x for x in n['dv'])):.1f} m/s", AMBER)
    for n in app.known(c).nodes:
        _tag(d, _at(times, screen, n.t), f"NODE {n.magnitude:.1f} m/s", GREEN)
    if result.prediction.impact:
        body = app.world.system.names[result.prediction.impact[1]]
        _tag(d, screen[-1], f"IMPACT {body} in {fmt.duration(result.prediction.impact[0] - view.t)}", imgui.ImVec4(1, 0.35, 0.3, 1))
    a = result.approach
    if a and a.t > view.t:
        where = _at(times, screen, a.t)
        _tag(d, where, f"CLOSEST {fmt.distance(a.distance)}  {fmt.speed(a.relative_speed)}  in {fmt.duration(a.t - view.t)}", VIOLET, below=True)
        frame = app.path_frame
        eph = app.world.ephemeris
        if result.target_prediction:
            q = result.target_prediction.sample([a.t])[0][0]
        else:
            q = eph.track(app.target[1], [a.t])[0] if app.target and app.target[0] == "body" else None
        if q is not None:
            s = cam.project((q - eph.track(frame, [a.t])[0] + view.pos[frame])[None])[0]
            if s[2] > 0:
                d.add_circle(V2(s[0], s[1]), 6, u32(VIOLET, 0.9), 0, 1.5)
                if where is not None and where[2] > 0:
                    d.add_line(V2(where[0], where[1]), V2(s[0], s[1]), u32(VIOLET, 0.4))


def _marker(app, d, m, name):
    chosen, alpha = _is_chosen(app, m), 0.35 if m.hidden else 1.0
    p = V2(m.x, m.y)
    if m.kind == "craft":
        color = CYAN if chosen and ("craft", m.index) != app.target else VIOLET if chosen else TEXT
        s = 6 if chosen else 4.5
        d.add_quad(V2(m.x, m.y - s), V2(m.x + s, m.y), V2(m.x, m.y + s), V2(m.x - s, m.y), u32(color, alpha), 1.6)
        d.add_text(V2(m.x + 10, m.y - 8), u32(color, alpha * 0.95), name)
        return
    if m.kind in ("contact", "truth"):
        color = VIOLET if _is_target(app, m) else RED if m.kind == "contact" else AMBER
        s = 6 if chosen else 4.5
        if m.kind == "contact":
            d.add_rect(V2(m.x - s, m.y - s), V2(m.x + s, m.y + s), u32(color, alpha), 0.0, 1.6)
        else:
            d.add_circle(p, 3, u32(color, alpha), 0, 1.0)
        d.add_text(V2(m.x + 10, m.y - 8), u32(color, alpha * 0.95), name)
        return
    if m.radius_px > app.cam.height:
        return  # the camera is right next to it
    color = VIOLET if (m.kind, m.index) == app.target else CYAN if chosen else TEXT if m.level == 0 else DIM
    if m.radius_px < 3:
        d.add_circle_filled(p, 3.2 if m.level == 0 else 2.2, u32(app.scene.color(m.index), alpha))
        d.add_circle(p, 5.5 if m.level == 0 else 4, u32(color, 0.5 * alpha), 0, 1.0)
    d.add_text(V2(m.x + max(m.radius_px * 0.72, 5) + 5, m.y - max(m.radius_px * 0.72, 5) - 12), u32(color, alpha), name)


def _is_target(app, m):
    return (m.kind, m.index) == app.target


def _at(times, screen, t):
    if not times[0] <= t <= times[-1]:
        return None
    k = min(max(np.searchsorted(times, t), 1), len(times) - 1)
    f = (t - times[k - 1]) / max(times[k] - times[k - 1], 1e-9)
    return screen[k - 1] + f * (screen[k] - screen[k - 1])


def _tag(d, s, text, color, below=False):
    if s is None or s[2] <= 0:
        return
    d.add_circle_filled(V2(s[0], s[1]), 4, u32(color))
    d.add_text(V2(s[0] + 9, s[1] + (6 if below else -18)), u32(color), text)


def _node_hover(app, d, times, screen, mouse, click):
    """Hover the selected orbit to see a time; click to place a manoeuvre node there."""
    if len(screen) < 2 or app.known(app.selected_craft).phase != "coast":
        return
    a, b = screen[:-1], screen[1:]
    ab = b[:, :2] - a[:, :2]
    m = np.array([mouse.x, mouse.y])
    f = np.clip(((m - a[:, :2]) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-9), 0, 1)
    dist = np.linalg.norm(a[:, :2] + f[:, None] * ab - m, axis=1)
    dist[(a[:, 2] <= 0) | (b[:, 2] <= 0)] = np.inf
    k = int(np.argmin(dist))
    if dist[k] > 9:
        return
    t = times[k] + f[k] * (times[k + 1] - times[k])
    p = a[k, :2] + f[k] * ab[k]
    d.add_circle(V2(*p), 6, u32(AMBER), 0, 2)
    d.add_text(V2(p[0] + 11, p[1] - 18), u32(AMBER), f"click: add node at T+{fmt.duration(t - app.world.t)}")
    if click:
        app.add_node(t)


def _apsides(app, d, view, result, times, pts, screen):
    """Mark the closest and farthest points actually reached along the predicted path."""
    i = app.path_frame
    r = np.linalg.norm(pts - view.pos[i], axis=1)
    if len(r) < 5:
        return
    inner = np.arange(1, len(r) - 1)
    lows = inner[(r[inner] < r[inner - 1]) & (r[inner] <= r[inner + 1])]
    highs = inner[(r[inner] > r[inner - 1]) & (r[inner] >= r[inner + 1])]
    if len(highs) + len(lows) > 6 or r.max() - r.min() < 2e-3 * r.max():
        return  # nearly circular: markers would only show J2 ripple
    R = app.world.system.radius[i]
    for label, ks, color in (("Pe", lows, CYAN), ("Ap", highs, CYAN)):
        if len(ks):
            k = ks[-1]
            _tag(d, screen[k], f"{label} {fmt.distance(r[k] - R)}", color, below=label == "Pe")

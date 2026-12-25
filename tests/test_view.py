"""Camera maths, and the rule that the simulation never depends on the display."""
import ast
from pathlib import Path

import numpy as np
import pytest

from orbital.render.camera import Camera

ROOT = Path(__file__).resolve().parents[1] / "orbital"


@pytest.mark.parametrize("package", ["physics", "universe", "spacecraft", "sim"])
def test_simulation_never_imports_the_display(package):
    for path in (ROOT / package).glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for n in names:
                assert not any(x in n.split(".") for x in ("render", "ui", "moderngl", "glfw", "imgui_bundle")), path


def test_focus_point_projects_to_the_screen_centre_even_far_from_the_origin():
    cam = Camera()
    focus = np.array([4.5e12, -3e12, 1e11])
    cam.set_view(focus, 1e4, 1600, 900)
    x, y, z = cam.project(focus[None])[0]
    assert (x, y) == pytest.approx((800, 450), abs=1e-3)
    assert z == pytest.approx(1e4, rel=1e-6)


def test_projection_size_matches_the_true_angular_size():
    cam = Camera()
    cam.set_view(np.zeros(3), 1e8, 1000, 1000)
    edge = cam.project((cam.right * 1e7)[None])[0]
    assert edge[0] - 500 == pytest.approx(cam.focal * 0.1, rel=1e-9)


def test_points_behind_the_camera_are_flagged():
    cam = Camera()
    cam.set_view(np.zeros(3), 1e8, 1000, 1000)
    assert cam.project((cam.pos - cam.forward)[None])[0, 2] < 0


def test_changing_focus_moves_smoothly():
    cam = Camera()
    cam.set_view(np.zeros(3), 1e8, 1000, 1000)
    before = cam.pos.copy()
    cam.refocus(np.zeros(3), np.array([1e9, 0, 0]))
    cam.set_view(np.array([1e9, 0, 0]), None, 1000, 1000)
    assert np.allclose(cam.pos, before)
    for _ in range(600):
        cam.update(1 / 60)
    cam.set_view(np.array([1e9, 0, 0]), None, 1000, 1000)
    assert np.linalg.norm(cam.pos - [1e9, 0, 0]) == pytest.approx(1e8, rel=1e-3)

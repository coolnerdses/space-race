"""Render the real application off-screen and save PNGs, for checking the display.

usage: python tools/screenshot.py OUTDIR
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from OpenGL import GL as gl
from PIL import Image

from orbital.ui.app import App


def shot(app, path):
    w, h = app.cam_size()
    raw = gl.glReadPixels(0, 0, w, h, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
    img = Image.frombytes("RGB", (w, h), raw)
    img.transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(path)


def settle(app, frames=60, dt=1 / 60):
    for _ in range(frames):
        app.frame(dt)
    end = time.time() + 20
    while not app.predictor.idle and time.time() < end:
        time.sleep(0.02)
    app.frame(dt), app.frame(dt)


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    app = App(visible=False)
    app.cam_size = lambda: (app.cam.width, app.cam.height)
    names = app.world.system.names
    settle(app)
    shot(app, out / "1_earth.png")

    halberd = next(c for c in app.world.craft if c.name == "Halberd")
    app.select_craft(halberd)
    app.set_focus("craft", halberd.id)
    app.add_node(app.world.t + 2400, (900.0, 0, 0))
    app.panels.force_tab = "Manoeuvre"
    settle(app)
    shot(app, out / "2_planner.png")
    del app.drafts[halberd.id]
    settle(app)
    shot(app, out / "11_transfer.png")

    app.cam.target_distance = 130
    app.panels.force_tab = "Ship"
    settle(app)
    shot(app, out / "3_ship.png")

    app.panels.force_tab = "Systems"
    settle(app)
    shot(app, out / "6_systems.png")

    app.select_body(0)
    app.set_focus("body", 0)
    app.cam.target_distance = 1.6e12
    settle(app)
    shot(app, out / "4_system.png")

    app.world.advance(app.world.t + 3000)
    foe = next(c for c in app.world.craft if c.name == "Foreign Halberd")
    app.select_contact(foe.id)
    app.set_focus("body", names.index("Moon"))
    app.cam.target_distance = 1.1e9
    settle(app)
    shot(app, out / "7_contact.png")

    for tab, name in (("Sensors", "8_sensors"), ("Comms", "9_comms"), ("Weapons", "10_weapons")):
        app.select_craft(halberd)
        app.set_focus("body", app.world.home)
        app.cam.target_distance = 1.3e8
        app.panels.force_tab = tab
        settle(app)
        shot(app, out / f"{name}.png")

    j = names.index("Saturn")
    app.select_body(j)
    app.set_focus("body", j)
    app.cam.target_distance = 1.6e9
    settle(app)
    shot(app, out / "5_saturn.png")
    print("fps figure is not meaningful off-screen; sim ms", round(app.sim_ms, 2), "errors", app.predictor.errors)
    app.close()


if __name__ == "__main__":
    main(sys.argv[1])

"""Measure achieved time warp and frame cost in the real application (hidden window)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from orbital.ui.app import App

app = App(visible=False)
app.select_craft(app.world.craft[3])
print(f"{len(app.world.craft)} ships, {len(app.world.system)} N-body bodies")
print(f"{'asked':>9} {'achieved':>9} {'median ms':>10} {'95% ms':>8} {'worst ms':>9}")
for warp in (1, 1000, 10000, 100000, 1000000):
    app.time.set(warp)
    for _ in range(30):
        app.frame(1 / 60)
    t0, start, last, cost = app.world.t, time.perf_counter(), time.perf_counter(), []
    while time.perf_counter() - start < 5:
        a = time.perf_counter()
        app.frame(a - last)
        last = a
        cost.append(time.perf_counter() - a)
        time.sleep(max(0.0, 1 / 60 - cost[-1]))
    c = np.array(cost) * 1e3
    print(f"{warp:>8}x {(app.world.t - t0) / (time.perf_counter() - start):>8.0f}x {np.median(c):>10.2f} {np.percentile(c, 95):>8.2f} {c.max():>9.2f}")
print("prediction errors:", app.predictor.errors)
app.close()

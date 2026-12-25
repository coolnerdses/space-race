# ORBITAL: project rules

Realistic orbital-warfare simulator. **Build an orbital mechanics simulator where
combat is the ultimate application of the physics.** Read this file at the start
of every session; see `ROADMAP.md` for status and `docs/PHYSICS.md` for the maths.

## Non-negotiable rules

**Scientific integrity**
- Never fake orbital physics, or use arbitrary movement where a physical solution is required.
- Every physical system has automated tests, against analytic solutions or JPL reference data where possible.
- Document all approximations, assumptions and limitations in `docs/PHYSICS.md`.
- Clearly distinguish accurate models from simplified ones, in docs and in the UI.
- Never silently introduce physically incorrect behaviour for convenience.
- The simulation never pauses. Menus and planning do not stop time.
- No fictional propulsion. No omniscient sensors, instant comms or generic health bars.

**Architecture**
- `orbital/sim`, `physics`, `spacecraft`, `universe` never import from `render` or `ui`.
- The simulation is the only source of physical truth. Rendering displays its results and never computes physics.
- Drawn trajectories come from the same propagator that flies the ship.
- Modular files, no monoliths, no unnecessary dependencies or abstractions.
- No networking or multiplayer yet.

**Development integrity**
- Never silently remove working functionality; understand and document before replacing.
- Test new systems before calling them complete. Fix regressions you introduce.
- Profile before optimising.
- Keep the game runnable after every milestone.
- Never claim a feature works when it is a placeholder.

**Documentation**
- Keep `ROADMAP.md` accurate (implemented / partial / planned / known limitations).
- Record architectural decisions below. Docs must never contradict the code.

## Commands
- Play: `run.bat` (creates `%USERPROFILE%\.orbital\venv` on first use), or `python -m orbital`
- Test: `%USERPROFILE%\.orbital\venv\Scripts\python -m pytest`
- Check the display off-screen: `python tools/screenshot.py OUTDIR`; measure speed: `python tools/benchmark.py`
- Refresh JPL data (needs network): `python tools/fetch_data.py`

## Conventions
- SI units (m, s, kg, rad) everywhere in the simulation. Convert only for display.
- Frame: ICRF ecliptic J2000, origin at the Solar System Barycentre, right-handed, +Z ecliptic north.
- Time: `t` = TDB seconds since the data epoch (2027-01-01 00:00 TDB).
- Quaternions are `[w, x, y, z]`, body to inertial. Ship body axes: +X is the thrust direction.
- Node delta-v components: `[prograde, normal, radial-out]` relative to a named reference body.

## Architectural decisions
1. **Python + Numba + ModernGL + Dear ImGui.** Same language as the original repo; Numba compiles the physics kernels.
2. **Spacecraft are test particles.** They feel gravity but do not exert it, so celestial motion can be computed ahead once and shared by simulation and prediction.
3. **Celestial motion: fixed-step symplectic integration** of all bodies, stored as Hermite nodes (`physics/ephemeris.py`).
4. **Spacecraft: adaptive DOP853.** Each ship keeps its own natural step sequence; asking for a state at time `t` never alters it. Results are therefore bit-identical at every time-warp setting.
5. **No gravity cut-offs.** All 42 bodies are summed for every ship. Benchmarked at 100,000x warp with 13 ships in 15 ms frames, so truncation is not needed yet (`tools/benchmark.py`).
6. **The venv lives in the user's home folder** because Numba DLLs fail to load from very long paths.
7. **Ship systems run on their own 60 s clock inside the compiled flight loop** (`spacecraft/systems.py`), never per frame,
   and flight is a chain of constant-thrust segments (`Craft._segment`). Anything that changes thrust, flow or mass must
   start a new segment at its exact time; this keeps every warp setting bit-identical and predictions equal to flight.
8. **Sensing runs on its own global 60 s clock** (`orbital/sensing/`). Ships record how they look while flying (`_sample`);
   `Network.process` then works through the ticks. All noise comes from hashes, never a random stream, so warp, slicing and
   saves cannot change results.
9. **The UI may show only what mission control knows:** `App.known(craft)` / `World.view_of` for own ships, `World.contacts` for
   foreign ones, `World.heard()` for events. `World.log` and foreign `craft` objects are the truth: never display them,
   except under the "reveal" sandbox switch. Anything unforeseeable that happens to a ship must call `Craft._surprise` first.
10. **Compiled code is cached per source version** (`orbital/__init__.py`). Numba does not notice edits in *called* files, so
    never point several versions at one cache folder.
11. **Combat plugs in from `orbital/combat/battle.py`**, which does not exist yet. `World` finds it, steps it at its own exact times and
    saves it. The contract is `docs/COMBAT_SPEC.md`; `tests/test_combat.py` fails to import until it is written.
12. **Original multiplayer prototype kept in `legacy/`**, unused. Its seeded generation lives on in `universe/procedural.py`.

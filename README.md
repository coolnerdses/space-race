# ORBITAL

A scientifically grounded orbital mechanics simulator, being built into an orbital
warfare game. The Solar System is real (NASA/JPL data for 1 January 2027), every body
attracts every other, and ships fly by integrating the forces on them.

**Status:** foundation. You can explore the Solar System, spawn ships, plan and fly real
burns, and warp time. Ships have batteries, heat, failing parts and damage. Foreign ships appear only
when your sensors find them, and orders and reports travel at light speed through relays. Warships carry
weapons and ammunition, but nothing can be fired yet. See
[ROADMAP.md](ROADMAP.md).

## Play

Windows, Python 3.11+, any OpenGL 3.3 graphics card: double-click `run.bat`. The first run
downloads the libraries into `%USERPROFILE%\.orbital\venv`.

1. Click **Halberd** in the list and press **F** to focus it.
2. Open **Plan**, then click the orbit line, or press **In 10 min**.
3. Drag **prograde** and watch the predicted orbit. Press **Transmit orders**.
4. Pick a warp speed. Time slows by itself for the turn and the burn. It never stops.

Red markers are contacts: estimates, with an error region. Click one to see how well it is known
and which ships see it (dashed lines). On a ship,
**Sensors** switches radar, jammer and radio; **Comms** shows its route to mission control.

`run.bat --scenario blank` starts empty. `run.bat --procedural=3,0,1` opens a generated star system.

## Develop

Rules: [CLAUDE.md](CLAUDE.md). Physics and its limits: [docs/PHYSICS.md](docs/PHYSICS.md).
Tests: `pip install -r requirements-dev.txt`, then `python -m pytest`, inside that environment.

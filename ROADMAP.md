# Roadmap

"Done" means implemented **and** tested. Anything simplified is described in `docs/PHYSICS.md`.

## Milestones
- [x] **1. Audit and foundation:** navigable 3D Solar System, selectable bodies, calculated orbits
- [x] **2. Orbital mechanics:** N-body gravity, JPL data, elements, manoeuvre nodes, validation
- [x] **3. Spacecraft:** mass properties from parts, propulsion, attitude, propellant, 7 designs, inspector
- [x] **4. Engineering:** electrical, thermal, component state, telemetry, damage
- [x] **5. Sensors and communications:** infrared, optical, radar, radio listening; tracks with error bars; radio and laser links, relays, delayed reports; jamming
- [ ] **6. Combat:** *Partly done.* Weapon parts, ammunition, wreckage and the Weapons tab exist; nothing can be fired yet. The missing module is specified in `docs/COMBAT_SPEC.md`
- [ ] **7. Sandbox and refinement:** partly done (interplanetary transfer planner, both scenarios, warp with auto-slow, save/load, profiling)

## Partly implemented
| System | Works | Missing |
|---|---|---|
| Weapons | parts and munitions as data, ammunition mass, stored missiles that explode, contact size from radar, Weapons tab | aiming, firing, guidance, hits by weapons in flight, point defence, decoys, lasers, return fire. `tests/test_combat.py` describes them and cannot run yet. Recoil, faster sensor looks and missile steering are in the code but unused and untested |
| Damage | hits, leaks, explosions, spin, cascading failures, ships breaking in two | fragments, spall, repair. No weapon causes hits yet; the Systems tab has a test tool |
| Sensing and links | see milestone 5 | shared bandwidth, limited pointing, decoys, sharing between ships cut off from command, sensor aiming |
| Foreign ships | can be spawned, seen and tracked; they detect you too | any decisions: they only follow their orbits |
| Collisions | ship with celestial body | ship with ship, asteroid population |
| Asteroid population | 2,154 real objects, displayed | collisions, cover, sensor effects |
| Encounters | closest approach, launch windows, planned departures and course corrections to other planets | rendezvous planning, automatic capture burns, swing-bys, trips starting from a moon |
| Propulsion | chemical, nuclear thermal, ion, Hall | solar sail, Orion-type pulse |
| Generated systems | run in the real physics (`--procedural`) | no in-game star map |

## Known limitations
- Phobos, Deimos and Saturn's inner moons drift from their true positions (missing gravity terms).
- The start date is fixed at 1 January 2027. Other dates need `tools/fetch_data.py`.
- Docking adapters do nothing yet.
- After a long gap in observation a track's error bars can be too small (about 0.6% of samples).
- Working out the orbit of a hard-to-pin-down target can stall one frame for up to 0.4 s.
- The first start after an update compiles the physics, about a minute.
- Heat and damage constants are engineering estimates (see `docs/PHYSICS.md`).
- A burn planned very far ahead for a high orbit can take a few seconds to predict (200 days: about 2 s).
- Saves from before milestone 5 cannot be loaded, nor older saves with a Halberd or Harbour, whose designs have changed.
- At 1,000,000x with 13 ships the CPU limits warp to about 160,000x.
- Lagrange points are not marked, although the gravity that creates them is simulated.

## Known bugs
None open.

## Planned
1. Rest of milestone 6: kinetics, missiles, lasers, point defence, decoys
2. Decisions for foreign ships
3. Rendezvous and capture burn planning
4. Logistics, docking, ship builder, campaigns

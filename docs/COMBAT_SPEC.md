# Combat module: what to write

This is the contract between your combat code and the rest of the game: what goes in, what must come out, and how to
check it. How the results are calculated is up to you.

Create these files. The game finds them by itself; until `battle.py` exists it runs exactly as it does now.

```
orbital/combat/__init__.py    empty
orbital/combat/aim.py         pure functions about shooting
orbital/combat/beams.py       pure functions about lasers
orbital/combat/battle.py      class Combat: the only file that changes the world
```

## Units and rules

- SI everywhere: metres, seconds, kilograms, joules, kelvin, radians. Time `t` is `world.t`.
- Positions and velocities are numpy arrays of 3 numbers. "Barycentric" means relative to the Solar System's centre.
- **Same inputs, same result.** Never use `random` or the clock: warp speed and save/load must not change a battle.
  For chance, use `sensing.network._normal(seed, a, b, c)`, a normal random number that depends only on its arguments.
- A ship may only use what its side knows (`world.contacts`), never the enemy craft object. Only step 3 of `step()`,
  deciding what was really hit, uses true positions.

## 1. `aim.py`

| Function | Inputs | Output |
|---|---|---|
| `exact_track(field, craft, t)` | `field`: `world.field`; `craft`: a ship; `t`: s | a track (below) with no error. For tests only |
| `gun(field, trk, ship, t, speed, longest=300)` | `trk`: target's track or None; `ship`: the shooter; `speed`: muzzle speed m/s; `longest`: longest flight allowed, s | `Shot`, or `None` if there is no possible shot |
| `expected_hits(count, area, spread, error)` | rounds fired; target area m²; scatter at the target m; track error at the target m | average number of hits, 0 to `count` |

`Shot` is a NamedTuple:

| Field | Meaning |
|---|---|
| `dv` | velocity to give the round relative to the ship, 3 numbers, length = `speed` |
| `flight` | s until it arrives |
| `sigma` | m, how uncertain the target's position is by then |

A **track** is one row of `world.network.tracks[side, target_id]`, indexed with names from `sensing/tracking.py`:
`STATUS` (2 = position known), `TIME`, `REF` (body index), `Y:Y+6` (position and velocity relative to that body),
`P:P+36` (6x6 error covariance), `AREA` (m² on radar).

## 2. `beams.py`

| Function | Inputs | Output |
|---|---|---|
| `spot(aperture, distance)` | mirror diameter m; distance m | spot diameter at the target, m |
| `on_target(aperture, distance, radius, error)` | as above; target radius m; pointing error m | share of the beam that lands on it, 0 to 1 |

## 3. `battle.py`: class `Combat`

| Member | Inputs | Output / effect |
|---|---|---|
| `Combat(world)` | the world | nothing happening yet |
| `next` | (attribute) | time of the next `step`, or `math.inf` when nothing is going on |
| `step(t)` | the time, equal to `world.t` | none. Does everything listed below |
| `track(ship, target_id)` | shooter; contact id | the track that ship can use, or `None` |
| `order(ship, target_id, weapon, shots)` | weapon = part name, e.g. `"Railgun dorsal"` | none. Same effect as an order arriving at the ship |
| `fire(ship, i, direction, t)` | part index; unit vector, barycentric axes | the new `Craft` that was fired |
| `launch(ship, weapon, target_id, t)` | as above | the new missile `Craft` |
| `to_dict()` / `load(d)` | - / what `to_dict` gave | plain lists, numbers and text only, for save files |

**The world calls `step(t)`** at the exact time in `next`, and whenever an order to fire reaches a ship. While
anything is flying or engaged, set `next` a fixed interval ahead (the tests assume 1 s). Each step should, in this order:

1. **Look:** `world.network.quick(t)` refreshes tracks between the normal 60 s looks. Use it every 2 s, not when `t` is a multiple of 60.
2. **Handle orders:** each ship's `ship.engagements` is a list of `[target_id, weapon_name, shots_left, t_ordered]`. Fire when possible,
   count down, drop finished ones.
3. **Decide hits:** which shots met something since the last step, then apply the damage (section 4).
4. **Move missiles:** set each missile's thrust for the coming second.
5. **Defend:** ships with `ship.defend == True` may answer threats. Foreign ships (`side != 0`) may shoot back only after being threatened.
6. **Clean up:** remove spent rounds, then set `next`.

## 4. What already exists for you to call

| Call | Inputs | Effect |
|---|---|---|
| `world.add_craft(name, find_design(shot), state, side=s)` | `state`: `physics.propagator.State(ref, r, v, 0.0)`, relative to body `ref` | creates a round that flies with real gravity and shows up on sensors. Then set `parent`, `count` (rounds in the salvo), `scatter`, `target` |
| `ship.expend(t, i, rounds, impulse, energy, heat)` | part index; rounds used; N s (3 numbers); J from the battery; J of heat | uses ammunition, applies recoil and heat. *Not tested yet* |
| `missile.steer(t, direction, duration)` | unit vector; s | points it and runs its motor. *Not tested yet* |
| `damage.strike_many(craft, t, points, direction, mass, speed)` | points and direction in the target's own axes; kg; m/s | damages whatever parts lie on those lines. Returns `[(part index, J)]`. Breaking up and explosions follow by themselves |
| `ship.systems.add_heat(i, joules)` | part index | heats a part: how a laser does harm |
| `world.remove_craft(c)`, `world.network.forget(c.id)` | | removes a spent round and its track. Use both |
| `craft.barycentric(t)`, `craft.attitude(t)` | time | (position, velocity); quaternion. `attitude.rotate(q, v)` turns ship axes to barycentric ones |
| `world.record_event(t, ship, text)` | | writes to the event log |

**Weapon numbers** are on the part, `p = ship.design.parts[i]` (all from `data/spacecraft.json`):

| Field | Meaning |
|---|---|
| `p.kind` | `railgun`, `gun`, `launcher` or `beam` |
| `p.shot` | design name of what it fires; look it up with `find_design` |
| `p.burst`, `p.cycle` | rounds per salvo; s between salvos |
| `p.muzzle`, `p.spread` | m/s; rad of scatter |
| `p.efficiency`, `p.power`, `p.aperture` | share of energy used well; W (beam); m (beam) |

`ship.rounds(i)` is the ammunition left, `ship.ready[i]` is yours for "can fire again at", and
`ship.systems.why[i] == 0` means the part works.

## 5. Suggested order, and how to check it

Run one test at a time: `%USERPROFILE%\.orbital\venv\Scripts\python -m pytest tests/test_combat.py -k NAME`

| Build | Then this should pass (`NAME`) |
|---|---|
| `beams.py` (easiest) and an empty `aim.py` | `spot_grows` |
| `expected_hits` | `scatter_makes` |
| `exact_track`, `gun` | `through_the_planet` |
| `Combat` with `next`, `track`, `fire`, clean-up | `an_aimed_shot`, `firing_costs`, `spent_shots` |
| hits, `order` | `a_projectile_takes` |
| `launch`, moving missiles | `guided_missile`, `without_fuel` |
| laser | `laser_heats` |
| defence and shooting back | `point_defence`, `do_not_start_fights`, `shoot_down`, `decoys` |
| saving | `survives_saving`, `warp_does_not` |

`beams.py` and `aim.py` must both exist before any of these tests can start, because the test file imports them. These tests
have never run against a working combat module, so a number in one may need adjusting: judge a failure before trusting it.

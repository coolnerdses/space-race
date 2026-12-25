# Physics models, assumptions and limits

SI units. Frame: ICRF ecliptic J2000 with the origin at the Solar System Barycentre.
Time `t`: TDB seconds from 2027-01-01 00:00.

## Accuracy at a glance

| Model | Level | Checked against |
|---|---|---|
| Gravity between 42 bodies, with J2 | accurate | JPL Horizons |
| Ship translation | accurate | analytic two-body, rocket equation, SciPy |
| Finite burns, propellant use | accurate, thrust fixed in space or in the orbital frame | SciPy, rocket equation, Edelbaum spiral |
| Rigid-body attitude, wheels, thrusters | accurate for a rigid ship | conservation laws |
| Earth drag | engineering model | published table, decay theory |
| Venus and Mars drag | **coarse** | none |
| Asteroid population (2,154 objects) | **simplified** two-body | JPL state vectors at the epoch |
| Eclipses | accurate for airless spherical bodies | geometry |
| Electrical and thermal systems | engineering model, one temperature per part | energy balance to 1e-6 |
| Damage from hits, explosions, leaks | **simplified** | momentum conservation only |
| Detection by infrared, light, radar, radio | engineering model with estimated hardware constants | Planck tables, inverse-square and fourth-power laws |
| Tracking | accurate for the stated errors, except after long gaps | error bars against true positions, random situations |
| Radio and laser links | engineering model | Shannon limit, light time, geometry |

## Gravity (`physics/gravity.py`)

    a = -GM r/r^3 - (GM k/r^5) [(1 - 5 z^2/r^2) r + 2 z p],   k = 3/2 J2 R^2,  z = r.p

`p` is the pole of the oblate body. Each force has an equal and opposite reaction, so momentum
is conserved. Every body acts on every ship; nothing is cut off by distance.

Neglected: higher harmonics (J3, J4, C22...), relativity (Mercury: about 0.43 arcsec/yr), tides,
solar radiation pressure, pole precession, ship gravity, and bodies not in the catalogue.

## Celestial motion (`physics/ephemeris.py`)

PEFRL, a 4th-order symplectic scheme (Omelyan, Mryglod & Folk 2002), at a fixed 300 s step.
States are stored at per-body intervals and interpolated with quintic Hermite polynomials
(tested below 1 cm). Position error against JPL Horizons, km:

| Body | 30 days | 365 days | | Body | 30 days | 365 days |
|---|---|---|---|---|---|---|
| Mercury | 11 | 97 | | Io | 94 | 1,073 |
| Venus | 1.7 | 99 | | Europa | 10 | 246 |
| Earth | 0.6 | 61 | | Ganymede | 0.7 | 5 |
| Moon | 0.9 | 58 | | Titan | 0.5 | 23 |
| Mars | 0.1 | 30 | | Mimas | 1,452 | 17,441 |
| Jupiter | 0.1 | 1.6 | | Phobos | 303 | 3,639 |
| Saturn | 0.1 | 0.9 | | Deimos | 186 | 2,234 |
| Neptune | 7 | 89 | | Pluto | 139 | 1,716 |

Halving the step moves Phobos by 2 km in 30 days and everything else by under 0.2 km, so the
remaining error comes from the force model, not the integrator.
* **Phobos, Deimos:** Mars' equatorial C22/S22 terms are missing. Tested: adding them cuts the
  10-day error from 98 to 16 km and from 68 to 6 km.
* **Mimas and other inner moons of Saturn and Jupiter:** probably the missing J4 term. The size
  fits, but this has not been tested.

## Ships (`physics/propagator.py`)

Position is integrated relative to the dominant body (for precision only):

    r'' = g(ship) - g(reference) + thrust/m + drag/m,    m' = -mdot

* DOP853 (Hairer, Norsett & Wanner), relative tolerance 1e-13. A step may cover at most 0.3 of
  distance/speed to any body, so a ship cannot step over a planet.
* Timing error in a two-body orbit after 1,000 revolutions: 0.08 ms (circular), 15 ms (e = 0.9).
* **Time warp:** a ship follows its own step sequence, and reading its state never alters it. The
  tests require bit-identical results however time is sliced. If the CPU cannot keep up, warp drops.
* Ships are test particles: they do not attract planets or each other.
* Bodies are spheres of mean radius for impacts and altitude (Earth's true surface differs by up to
  about 14 km). **Ships do not collide with each other yet.**

## Burns (`sim/manoeuvre.py`)

A node becomes a finite burn centred on the node by delta-v:

    T_burn = (m0/mdot)(1 - exp(-dv/ve)),   ve = Isp g0

Steering is a choice per node:
* **Follow the orbit:** thrust stays fixed in the [prograde, normal, radial-out] axes, evaluated at every
  integration stage. The ship turns with the orbit.
* **Fixed direction:** thrust stays fixed in space. Over many revolutions it mostly cancels itself, and the
  ship warns about this.
* **Automatic** (default) follows the orbit when the burn sweeps more than 30 degrees of it.

Check: a 300 m/s, 19-day ion spiral from 60,000 km altitude reaches a = mu/(v0 - dv)^2 within 1%, with e < 0.03.

Thrust is constant within a flight segment. A new segment starts at the exact time of any ignition, eclipse,
throttle change, failure or leak, and the burn lasts until the delta-v is delivered. A solar-electric burn
waits through eclipses, and is abandoned after a day without power.

Prediction flies a copy of the ship through the same code, so the drawn path is the path flown.
Simplifications: thrust passes through the centre of mass; it starts and stops instantly at full
level; thruster propellant mass is removed when a turn ends. A burn is centred on its node assuming
full sunlight, so eclipses push its middle later. While following the orbit the ship is assumed to point
perfectly: the momentum needed to turn with the orbit is checked against the wheels, or charged to the
thrusters, using the orbital rate at ignition.

## Attitude (`physics/attitude.py`)

    I w' = T_wheel + T_rcs - w x (I w + h),   h' = -T_wheel

RK4 at 0.1 s with a rate-limited controller. Wheels are used first; thrusters take over when wheels
saturate and spend propellant. Inertia comes from the parts and the current propellant. Flexing,
sloshing and external torques are neglected.

A knock leaves a real spin. The ship stops it with wheels and thrusters if it can, and otherwise tumbles
freely with constant angular momentum. During a burn, a knock below 20% of wheel capacity is
absorbed without a visible wobble.

## Sunlight (`physics/shadow.py`)

The visible part of the Sun's disc, including penumbra and annular eclipses, from overlap of circles. Bodies
have no atmosphere (no refraction). Only the reference body, its parent and nearby moons cast shadows.

## Power and heat (`spacecraft/systems.py`)

Updated every 60 s of ship time inside the flight loop, and exactly at every event. Thrust can therefore react
to an eclipse up to 60 s late. All of the numbers below are engineering estimates, not data for real hardware.

**Power.** Arrays give area x efficiency x 1361 W/m^2 x (1 AU/d)^2 x sunlight, and always face the Sun without
shading each other. Reactors run at constant thermal power, and burn off what nobody uses. The battery stores 95% of
what it receives and needs at least 2 h to fill. When generation is short, loads are cut by battery charge: payload and
crew modules below 40%, radio 20%, wheels 10%, flight computer when empty. Electric engines use only surplus
generation, in 1% steps, and stop below 10%.

**Heat.** One temperature per part, 900 J/kg/K:

    C dT/dt = sunlight + loads + losses + coolant + conduction - eps sigma A T^4

solved with a linearly implicit step that conserves energy to rounding. Coolant loops link parts to radiators; the
electronics loop throttles itself between 278 and 288 K, and a reactor has its own hot loop. Insulated
parts have an effective emissivity of 0.03. Rockets keep 0.1% of jet power as heat.

Each kind of part has a working range and a damage temperature (`LIMITS`). Outside the range it switches off. An
overheated reactor restarts only when 200 K cooler and with a radiator left.

Neglected: planetshine and albedo, orientation of radiators and bodies to the Sun, propellant heat capacity,
cryogenic boil-off, reactor decay heat, radiation dose, crew effects of losing life support, coolant loss.

## Damage (`sim/damage.py`) - SIMPLIFIED

A projectile follows a straight line through the parts and slows by sweeping up mass:
`v' = v m/(m + rho A L)`. The energy lost in a part damages it (20 kJ per kg of dry mass wrecks it) and 30% heats it;
the momentum lost pushes and turns the ship. Machines stop below 50% health; arrays, radiators and
batteries lose capacity in proportion. Tanks leak in proportion to damage without a net push. A wrecked
tank that holds both fuel and oxidiser explodes with 1% of its chemical energy, spread over its neighbours by
solid angle. The constants are chosen for plausible results, not fitted to test data. Fragments and spall are not
modelled, and armour is only mass in the way. Stored missiles explode by the same rule as tanks; shell propellant does not.

**Breaking up:** when a hit wrecks the main structure, the ship parts at its middle. The end without the flight computer
becomes an object of its own, with its own mass, heat and propellant, flown by the same propagator. The pieces drift apart at
0.5 m/s with total momentum and centre of mass conserved. Cut off from power and control, wreckage does nothing but
drift, cool and reflect. SIMPLIFIED: one cut at a fixed place, each piece keeps the old rotation rate, and overheating or
other damage that is not a hit never breaks a ship.

## Atmosphere (`physics/atmosphere.py`)

`a = -1/2 rho (Cd A/m) |v| v`, in air rotating with the planet. Earth: exponential table from Vallado,
0 to 1,000 km, mean solar activity. Venus and Mars: rough anchor points. Gas giants and Titan: none.
There is no aerodynamic heating.

## Interplanetary transfers (`sim/transfer.py`)

**Launch windows are a sketch:** planets on fixed ellipses, instant burns, less than one turn about the Sun (Lambert's problem by
universal variables), leaving from a circular orbit in the best plane. Capture cost is for barely being held, at 500 km.
**Burns are not:** the sketch is only a first guess. It is corrected with the ship's real prediction (finite thrust,
all bodies) until the ship passes the target at about 1.5 radii from its centre. Tested: a separate prediction of the whole
flight matches the plan within 1 km for three ships going to Mars. No swing-bys, multi-burn departures or arrival burns are planned.
A burn can be planned from 100 days before its window; a low orbit cannot be foretold for years.

## Transfers, orbits and interface aids

Osculating elements, body orbit lines and the "circular transfer" button use two-body formulae. They
are readouts and starting guesses, and never move a ship. A planet's orbit line is that of the planet
and its moons together, so Earth sits up to 4,700 km off its line.

## Detection (`sensing/detect.py`)
Every 60 s each ship writes down how it looks (temperatures, areas, plume, sunlight, transmitters) and what
equipment works. Whether anyone sees it follows from signal against noise. There are no fixed ranges.

- **Infrared, 4-12 um:** each part radiates as a grey body at its own temperature; the band share is the Planck
  integral. A burn adds a share of jet power. Bigger or hotter radiators therefore make a ship easier to find.
- **Optical:** reflected sunlight. Hull: diffuse sphere with albedo 0.3 and the silhouette seen from that side.
  Solar arrays: flat, albedo 0.08. Nothing in a planet's shadow is visible this way.
- **Telescopes** count photons through their aperture against zodiacal light, or the planet behind the target
  (including uneven background that no exposure removes), and cannot look near the Sun. Searching the whole sky leaves
  little time per direction, so a target already being followed can be held farther out than it can be found.
- **Radar:** the radar equation (fourth-power law), giving range and range rate. Off unless ordered.
- **Radio listener:** hears radars, radios and jammers one way, so a radar is heard far beyond its own reach.
- Bodies block the view (as spheres). Targets are seen where they were when the light left them.
- The design is recognised only when a telescope resolves about ten elements across the hull.

Estimates, not sourced data: optics efficiency, clutter, sky brightness, plume fractions, albedos, noise temperatures,
radar losses, 5 microradian pointing accuracy. No glints, no polarisation, no decoys, no radar-absorbing shapes; radar
cross-section equals the silhouette. Exhaust does not hide or reveal anything outside the infrared band.

## Tracking (`sensing/tracking.py`)
Observations carry random error from a generator keyed by observer, target and time, so results never depend on warp.

1. **Bearing only.** One camera gives a direction, not a distance.
2. **Fit.** Least squares over 28 trial ranges, plus extra ones near any planet or moon along the line of sight.
   A position is reported only if range is known to 5%, no clearly different orbit fits about as well, and two fits in
   a row agree. The fit repeats until range is known to 0.5%.
3. **Filter.** An extended Kalman filter in the same gravity as the ships, allowing 1e-4 m/s2 of unexplained
   acceleration. Looks that do not fit mean a manoeuvre: errors are widened, or the track starts again.

Unseen targets are predicted forward and their error grows. Contacts are looked at every 60 s when new and every 600 s
when settled, by at most the three best observers.

**How honest are the error bars?** In about 100 random situations (8,500 samples, targets that did not burn) half the
errors were below 1.2 sigma and 95% below 2.4 sigma (theory: 1.5 and 2.8). About 0.6% exceeded 8 sigma: nearly all after
long gaps in observation, where the real error region is curved and an ellipsoid cannot describe it.

## Communications (`sensing/links.py`, `sensing/network.py`)
- **Mission control** is three ground stations at the real deep-space sites (Goldstone, Madrid, Canberra) on the rotating
  Earth, each needing the ship 5 degrees above the horizon. A foreign side is commanded from its first working ship.
- **Radio:** Shannon capacity from transmitter power, dish gains, distance, receiver noise and jamming. A jammer inside
  the narrow beam hurts; one off to the side barely does. A tumbling ship has only its simple antennas.
- **Laser:** spreading by diffraction and 2 microradian jitter, both ends steady, not near the Sun. It cannot be jammed or
  overheard. There are no laser ground stations.
- **Routing:** the quickest chain of working links. Delay is light time plus the time to send 2,000 bits per hop.
- **Orders** leave when a route exists, otherwise they wait. A radio-silent ship hears orders but reports nothing by radio.
- **Reports:** events, damage and contacts reach mission control only after travelling. Until then the interface shows what
  mission control expects: a copy of the ship flown from before the surprise.
- **Contacts** are combined at command and sent back out; a ship without contact keeps its last received picture.

Simplifications: every ship can point its dish and laser at any number of partners at once; links do not share bandwidth;
queued data has no size beyond the message; routes are checked every 60 s; ships do not pool observations among themselves
while cut off from command; interference exists only as deliberate jamming; no atmosphere or weather on radio links.

## Generated star systems (`universe/procedural.py`)

Masses follow from radius and assumed density by planet type. Orbits closer than 10 mutual Hill radii
are dropped. The ranges are plausible, not a planet-formation model.

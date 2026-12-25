"""Spacecraft designs: a list of physical parts from which everything else is derived.

There are no ship classes. Mass, centre of mass, inertia, thrust, power and
delta-v all follow from the parts, so a future ship builder only has to
produce a list of parts.
"""
import json
import math
from dataclasses import dataclass, fields
from functools import cached_property, lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..constants import AU, G0, SOLAR_CONSTANT

DATA = Path(__file__).resolve().parents[2] / "data" / "spacecraft.json"
MUNITIONS = DATA.with_name("munitions.json")
RCS = "Hydrazine"  # attitude-control propellant


@dataclass(frozen=True)
class Part:
    name: str
    kind: str                      # structure | tank | engine | solar | reactor | battery | computer | radio | wheels | rcs | module | radiator | antenna
                                   # | optical | infrared | radar | listener | laser (communications) | jammer
                                   # | railgun | gun | launcher | beam (laser weapon) | armour | slug
    mass: float                    # dry mass, kg
    pos: tuple                     # centre in body axes, m (+X = thrust direction)
    size: tuple                    # full extent along x, y, z, m
    shape: str = "box"             # box | cylinder (axis along X)
    propellant: str = ""
    capacity: float = 0.0          # kg
    thrust: float = 0.0            # N, vacuum
    isp: float = 0.0               # s
    engine: str = ""               # chemical | nuclear thermal | ion | hall
    power: float = 0.0             # W: engine demand, or reactor output
    area: float = 0.0              # m^2, solar array face or total emitting surface of a radiator
    efficiency: float = 0.0        # solar cell, reactor converter, or electric thruster (jet power / input)
    load: float = 0.0              # W, continuous electrical consumption
    energy: float = 0.0            # J, battery capacity
    aperture: float = 0.0          # m, diameter of a telescope, dish or radar
    tx_power: float = 0.0          # W radiated by a radio, radar, laser terminal or jammer
    loop: str = "cool"             # coolant loop a radiator serves: cool (electronics) | hot (reactor)
    torque: float = 0.0            # N m per axis (wheels, rcs)
    momentum: float = 0.0          # N m s per axis (wheels)
    arm: float = 1.0               # m, thruster lever arm
    shot: str = ""                 # what a weapon fires: the name of a design in munitions.json
    rounds: int = 0                # carried when full
    burst: int = 1                 # rounds per salvo
    cycle: float = 0.0             # s between salvos
    muzzle: float = 0.0            # m/s relative to the ship
    spread: float = 0.0            # rad, one-sigma scatter of each round

    def inertia(self, m):
        x, y, z = self.size
        if self.shape == "cylinder":
            r = y / 2
            t = m * (3 * r * r + x * x) / 12
            return np.diag([m * r * r / 2, t, t])
        return m / 12 * np.diag([y * y + z * z, x * x + z * z, x * x + y * y])

    @property
    def electric(self):
        return self.kind == "engine" and self.power > 0

    @property
    def surface(self):
        x, y, z = self.size
        if self.shape == "cylinder":
            return math.pi * y * (x + y / 2)
        return 2 * (x * y + y * z + z * x)

    @property
    def volume(self):
        x, y, z = self.size
        return x * y * z * (math.pi / 4 if self.shape == "cylinder" else 1.0)


class Propulsion(NamedTuple):
    propellant: str
    thrust: float
    isp: float
    throttle: float  # below 1 when electric power is short

    @property
    def exhaust_velocity(self):
        return self.isp * G0

    @property
    def mdot(self):
        return self.thrust / self.exhaust_velocity


@dataclass(frozen=True)
class Design:
    name: str
    description: str
    parts: tuple
    cd_area: float = 10.0    # drag coefficient times mean area, m^2
    munition: bool = False   # fired by a weapon: a shell, missile, decoy or cloud of fragments
    start_T: float = 285.0   # K when it leaves the weapon
    fragments: tuple = ()    # (number, kg each, sideways m/s) if it bursts just before passing its target

    def _kind(self, kind):
        return [p for p in self.parts if p.kind == kind]

    @cached_property
    def engines(self):
        return self._kind("engine")

    @cached_property
    def dry_mass(self):
        return sum(p.mass for p in self.parts)

    @cached_property
    def bus_power(self):
        """W, continuous electrical load of everything except the engines."""
        return sum(p.load for p in self.parts)

    @cached_property
    def wheel_torque(self):
        return sum(p.torque for p in self._kind("wheels"))

    @cached_property
    def wheel_momentum(self):
        return sum(p.momentum for p in self._kind("wheels"))

    @cached_property
    def rcs(self):
        r = self._kind("rcs")
        return r[0] if r else None

    @cached_property
    def round_mass(self):
        """kg of one round in each weapon, one entry per part."""
        return np.array([find_design(p.shot).wet_mass if p.shot else 0.0 for p in self.parts])

    @cached_property
    def full_magazines(self):
        return np.array([p.rounds for p in self.parts], dtype=np.int64)

    @cached_property
    def wet_mass(self):
        return self.dry_mass + sum(p.capacity for p in self.parts)

    def full_tanks(self):
        out = {}
        for p in self.parts:
            if p.capacity:
                out[p.propellant] = out.get(p.propellant, 0.0) + p.capacity
        return out

    def spread(self, propellant):
        """Propellant in each part, kg, when each kind is shared evenly between its tanks."""
        full = self.full_tanks()
        return np.array([p.capacity * propellant.get(p.propellant, 0.0) / full[p.propellant] if p.capacity else 0.0
                         for p in self.parts])

    def mass_properties(self, propellant):
        """(mass, centre of mass, inertia tensor about it) for a propellant load.

        The load is either totals by propellant or an array with one entry per part. Its
        inertia is that of a solid of the tank's shape. Sloshing is not modelled.
        """
        inside = self.spread(propellant) if isinstance(propellant, dict) else propellant
        loads = [p.mass + float(x) for p, x in zip(self.parts, inside)]
        m = sum(loads)
        pos = np.array([p.pos for p in self.parts], float)
        com = np.array(loads) @ pos / m
        I = np.zeros((3, 3))
        for p, mass, r in zip(self.parts, loads, pos - com):
            I += p.inertia(mass) + mass * (r @ r * np.eye(3) - np.outer(r, r))
        return m, com, I

    def generation(self, sun_distance, health=None):
        """Electrical power in full sunlight, W. Arrays are assumed Sun-pointing."""
        h = np.ones(len(self.parts)) if health is None else health
        flux = SOLAR_CONSTANT * (AU / sun_distance) ** 2
        return float(sum(x * (p.area * p.efficiency * flux if p.kind == "solar" else p.power)
                         for p, x in zip(self.parts, h) if p.kind in ("solar", "reactor")))

    def propulsion(self, sun_distance, health=None, working=None):
        """Combined working main engines in full sunlight, or None. Electric thrust is throttled to the spare power."""
        engines = [p for i, p in enumerate(self.parts) if p.kind == "engine" and (working is None or working[i])]
        if not engines:
            return None
        demand = sum(e.power for e in engines)
        spare = max(0.0, self.generation(sun_distance, health) - self.bus_power)
        throttle = min(1.0, spare / demand) if demand else 1.0
        thrust = sum(e.thrust for e in engines)
        flow = sum(e.thrust / e.isp for e in engines)
        return Propulsion(self.engines[0].propellant, thrust * throttle, thrust / flow, throttle) if throttle > 0 else None

    def delta_v(self, propellant, carried=0.0):
        """m/s left with a propellant load, while also carrying `carried` kg such as ammunition."""
        if not self.engines:
            return 0.0
        m = self.mass_properties(propellant)[0] + carried
        thrust = sum(e.thrust for e in self.engines)
        isp = thrust / sum(e.thrust / e.isp for e in self.engines)
        return isp * G0 * math.log(m / (m - propellant.get(self.engines[0].propellant, 0.0)))


def load_designs(path=DATA):
    names = {f.name for f in fields(Part)}
    out = {}
    for d in json.loads(Path(path).read_text()):
        parts = []
        for p in d.pop("parts"):
            unknown = set(p) - names
            if unknown:
                raise ValueError(f"{d['name']}/{p['name']}: unknown fields {unknown}")
            parts.append(Part(**{k: tuple(v) if isinstance(v, list) else v for k, v in p.items()}))
        d = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
        out[d["name"]] = Design(parts=tuple(parts), **d)
    return out


@lru_cache(maxsize=None)
def _catalogue():
    return {**load_designs(), **load_designs(MUNITIONS)}


def find_design(name):
    """A spacecraft or munition by name."""
    return _catalogue()[name]

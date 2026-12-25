"""What a hypervelocity projectile does to a ship: no hit points, only parts in its way.

SIMPLIFIED engineering model (docs/PHYSICS.md). The projectile is followed in a straight line
through the parts, slowed by the mass it sweeps up. The energy it loses in a part damages and heats
that part, and the momentum it loses pushes and turns the ship. Debris thrown out is added by combat/battle.py.
"""
import math

import numpy as np

from ..physics.attitude import rotate
from ..spacecraft.design import find_design

TOUGHNESS = 2e4          # J per kg of dry mass that wrecks a part
HEATING = 0.3            # share of the deposited energy left as heat in the part
PROJECTILE_DENSITY = 7800.0
EXPLOSIVE = {"LOX/LH2": 13e6, "MMH/NTO": 6e6}  # J/kg if fuel and oxidiser react
YIELD = 0.01             # share of that released as blast; most of the propellant is thrown clear unburned


def path_through(part, point, direction):
    """(entry, exit) distances of a line through a part's volume, or None."""
    p, d, half = np.asarray(point, float) - part.pos, direction, np.asarray(part.size, float) / 2
    lo, hi = -math.inf, math.inf
    for k in ((0,) if part.shape == "cylinder" else (0, 1, 2)):
        if abs(d[k]) < 1e-12:
            if abs(p[k]) > half[k]:
                return None
            continue
        a, b = sorted(((-half[k] - p[k]) / d[k], (half[k] - p[k]) / d[k]))
        lo, hi = max(lo, a), min(hi, b)
    if part.shape == "cylinder":
        a, b, c = d[1] ** 2 + d[2] ** 2, p[1] * d[1] + p[2] * d[2], p[1] ** 2 + p[2] ** 2 - half[1] ** 2
        if a < 1e-12:
            if c > 0:
                return None
        else:
            disc = b * b - a * c
            if disc <= 0:
                return None
            root = math.sqrt(disc)
            lo, hi = max(lo, (-b - root) / a), min(hi, (-b + root) / a)
    return (lo, hi) if hi > lo else None


def strike(craft, t, point, direction, mass, speed):
    """Fire a projectile along the line through `point` (body axes, m). Returns [(part index, energy J)] in order."""
    return strike_many(craft, t, [point], direction, mass, speed)


def strike_many(craft, t, points, direction, mass, speed):
    """Equal projectiles on parallel lines, arriving together. Returns [(part index, energy J)], summed over them."""
    parts = craft.design.parts
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    loads, q = craft.loads_at(t) + craft.stores, craft.attitude(t)
    com = craft.design.mass_properties(loads)[1]
    area = math.pi / 4 * (6 * mass / (math.pi * PROJECTILE_DENSITY)) ** (2 / 3)
    energies, impulse, moment, landed = {}, np.zeros(3), np.zeros(3), 0
    for point in points:
        crossed, v = sorted((span, i) for i, p in enumerate(parts) if (span := path_through(p, point, d))), speed
        landed += bool(crossed)
        for (a, b), i in crossed:
            if craft.systems.health[i] <= 0:
                continue
            swept = (parts[i].mass + loads[i]) / parts[i].volume * area * (b - a)
            after = v * mass / (mass + swept)
            kick = mass * (v - after) * d
            impulse += kick
            moment += np.cross(np.asarray(point) + (a + b) / 2 * d - com, kick)
            energies[i] = energies.get(i, 0.0) + 0.5 * mass * (v * v - after * after)
            v = after
            if v < 100.0:
                break
    if not landed:
        craft.log(t, craft, "projectile missed")
        return []
    hits = list(energies.items())
    if not hits:
        return []
    craft._surprise(t)
    size = f"{mass * 1000:,.0f} g" if mass < 10 else f"{mass:,.0f} kg"
    most = max(energies.values())
    craft.log(t, craft, f"hit by {f'{landed} x ' if landed > 1 else ''}{size} at {speed / 1000:.1f} km/s: "
                        + ", ".join(parts[i].name for i, e in hits if e > 1e-3 * most))
    craft.push(t, rotate(q, impulse), moment)
    _harm(craft, t, hits)
    return hits


def _explosive(craft, t, i):
    """Energy, J, that part i could release if what it holds went off."""
    part = craft.design.parts[i]
    if part.shot and craft.ammo[i] > 0:
        shot = find_design(part.shot)
        return float(craft.ammo[i] * sum(EXPLOSIVE.get(p.propellant, 0.0) * p.capacity for p in shot.parts))
    return EXPLOSIVE.get(part.propellant, 0.0) * float(craft.loads_at(t)[i])


def _harm(craft, t, energies):
    """Damage parts by absorbed energy. Tanks of fuel and oxidiser, and stored missiles, may explode and harm their neighbours."""
    parts, queue = craft.design.parts, list(energies)
    frame = craft.systems.L.frame
    held = parts[frame].kind == "structure" and craft.systems.health[frame] > 0
    while queue:
        i, energy = queue.pop(0)
        if craft.systems.health[i] <= 0:
            continue
        part, stored = parts[i], _explosive(craft, t, i)
        craft.damage_part(t, i, energy / (TOUGHNESS * part.mass), heat=HEATING * energy)
        if craft.systems.health[i] <= 0 and stored > 0:
            craft.lose_contents(t, i)
            blast = YIELD * stored
            craft.log(t, craft, f"{part.name} exploded")
            for k, other in enumerate(parts):
                if k != i and craft.systems.health[k] > 0:
                    gap = float(np.linalg.norm(np.subtract(other.pos, part.pos)))
                    queue.append((k, blast * min(0.5, other.surface / 4 / (4 * math.pi * max(gap, 0.5) ** 2))))
    if held and craft.systems.health[frame] <= 0 and craft.on_break:
        craft.on_break(craft, t)

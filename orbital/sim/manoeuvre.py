"""Manoeuvre nodes and the burn plans derived from them.

A node asks for a velocity change at an instant. The flight computer turns that
into a finite burn centred so that half the delta-v is delivered by the node
time. The resulting orbit is whatever the thrust produces; it is never set directly.

Two ways to steer:
  HOLD    keep pointing the same way in space. Right for short burns.
  FOLLOW  keep the same angle to the orbit (e.g. always prograde), turning with it.
          Needed for long low-thrust burns: a fixed direction would spend part of
          every revolution pushing backwards.
AUTO follows the orbit when the burn would sweep more than AUTO_SWEEP of it.
"""
import math
from dataclasses import asdict, dataclass

import numpy as np

from ..constants import G0
from ..physics import attitude
from ..physics.kepler import local_axes

SLEW_MARGIN = 30.0  # s between finishing the turn and ignition
AUTO, HOLD, FOLLOW = "auto", "hold", "follow"
AUTO_SWEEP, WARN_SWEEP = math.radians(30), math.radians(90)
X_AXIS = np.array([1.0, 0.0, 0.0])


@dataclass(frozen=True)
class Node:
    t: float
    dv: tuple    # [prograde, normal, radial-out] relative to `ref`, m/s
    ref: int     # index of the reference body
    steer: str = AUTO

    @property
    def magnitude(self):
        return math.sqrt(sum(x * x for x in self.dv))


@dataclass
class BurnPlan:
    node: Node
    steer: str               # HOLD or FOLLOW
    t_slew: float
    t_settle: float
    t_ignition: float
    t_cutoff: float          # expected; infinite while the engines wait for power
    direction: np.ndarray    # inertial (HOLD) or in the orbital axes of node.ref (FOLLOW)
    thrust: float            # N, expected
    mdot: float
    delta_v: float
    q_end: np.ndarray        # attitude at ignition
    q_orbit: np.ndarray      # attitude relative to the orbital axes (FOLLOW)
    wheel_end: np.ndarray
    rcs_used: float
    history: np.ndarray

    def to_dict(self):
        d = asdict(self)
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in d.items()}

    @classmethod
    def from_dict(cls, d):
        n = d["node"]
        d = dict(d, node=Node(n["t"], tuple(n["dv"]), n["ref"], n["steer"]))
        for k in ("direction", "q_end", "q_orbit", "wheel_end", "history"):
            d[k] = np.array(d[k], float)
        return cls(**d)


class PlanRejected(Exception):
    pass


def _relative(craft, trajectory, t, body):
    r, v = trajectory.barycentric(t)
    pos, vel = craft.field.ephemeris.states(t)
    return r - pos[body], v - vel[body], float(np.linalg.norm(r - pos[0]))


def plan_burn(craft, node, now):
    """Work out the turn and burn for a coasting craft. Raises PlanRejected if impossible.

    Returns (plan, warnings). Fully deterministic, so prediction and flight agree exactly.
    """
    if node.magnitude < 1e-6:
        raise PlanRejected("node has no delta-v")
    if not craft.design.engines:
        raise PlanRejected("this craft has no propulsion")
    if node.t < now:
        raise PlanRejected("order arrived too late for its node")
    if not craft.systems.has("computer"):
        raise PlanRejected("the flight computer is not running")
    wheel_torque, wheel_capacity, rcs_torque = craft.actuators()
    if craft.tumbling or max(wheel_torque, rcs_torque) <= 0:
        raise PlanRejected("no attitude control")
    coast = craft.trajectory.copy()
    coast.advance(node.t)
    if coast.impact_body is not None:
        raise PlanRejected("the craft hits something before the node")
    r, v, sun = _relative(craft, coast, node.t, node.ref)
    engine = craft.engines_at(sun)
    if engine is None:
        raise PlanRejected("engines disabled or not enough electrical power for them")

    warnings = []
    loads, rcs = craft.loads_at(now), craft.design.rcs
    mass = craft.design.dry_mass + float(loads.sum()) + float(craft.stores.sum())
    inertia = craft.design.mass_properties(loads + craft.stores)[2]
    rcs_left = craft.sum_of(loads, "Hydrazine") if rcs_torque > 0 else 0.0
    ve, available = engine.exhaust_velocity, craft.sum_of(loads, engine.propellant)
    want = node.magnitude

    def burn(m):
        dv = min(want, ve * math.log(m / (m - available))) if m > available else want
        flow = m / engine.mdot
        return dv, flow * (1 - math.exp(-dv / ve)), flow * (1 - math.exp(-dv / 2 / ve))

    def turn_to(direction):
        turn = attitude.slew(craft.q, craft.wheel_h, inertia, attitude.pointing(craft.q, direction),
                             wheel_torque, wheel_capacity, rcs_torque)
        if not turn.settled:
            raise PlanRejected("cannot turn to the burn attitude")
        used = turn.rcs_impulse / (rcs.arm * rcs.isp * G0) if rcs else 0.0
        if used > rcs_left:
            raise PlanRejected("not enough attitude-control propellant")
        return turn, used

    dv, duration, lead = burn(mass)
    if dv <= 0:
        raise PlanRejected("main tanks have no propellant")
    unit = np.array(node.dv) / node.magnitude
    sweep = np.linalg.norm(np.cross(r, v)) / (r @ r) * duration
    steer = node.steer if node.steer != AUTO else FOLLOW if sweep > AUTO_SWEEP else HOLD
    q_orbit = np.array([1.0, 0, 0, 0])

    if steer == HOLD:
        if sweep > WARN_SWEEP:
            warnings.append(f"direction is fixed for {sweep / (2 * math.pi):.1f} orbits: thrust will oppose the motion part of the time")
        turn, rcs_used = turn_to(unit @ local_axes(r, v))
        direction = attitude.rotate(turn.q, X_AXIS)  # where the ship really points
        t_ignition = node.t - lead
        t_slew = max(now, t_ignition - SLEW_MARGIN - turn.duration)
    else:
        # The turn must end where the orbit will be at ignition, which may slip if there is little time.
        t_ignition = max(now, node.t - lead)
        for _ in range(4):
            path = craft.trajectory.copy()
            path.advance(t_ignition)
            if path.impact_body is not None:
                raise PlanRejected("the craft hits something before ignition")
            r, v, _ = _relative(craft, path, t_ignition, node.ref)
            axes = local_axes(r, v)
            turn, rcs_used = turn_to(unit @ axes)
            t_slew = max(now, node.t - lead - SLEW_MARGIN - turn.duration)
            ready = max(t_slew + turn.duration, node.t - lead)
            if abs(ready - t_ignition) < 0.5:
                break
            t_ignition = ready
        direction = unit
        q_orbit = attitude.quat_mul(attitude.conjugate(attitude.from_axes(axes)), turn.q)
        # Turning with the orbit needs angular momentum: from the wheels if they have room, else from thrusters.
        spin = attitude.rotate(attitude.conjugate(turn.q), axes[1] * np.linalg.norm(np.cross(r, v)) / (r @ r))
        momentum = inertia @ spin
        if wheel_torque <= 0 or np.abs(turn.wheel_momentum).max() + np.abs(momentum).max() > 0.9 * wheel_capacity:
            rcs_used += 2 * float(np.linalg.norm(momentum)) / (rcs.arm * rcs.isp * G0) if rcs else math.inf
            if rcs_used > rcs_left:
                raise PlanRejected("not enough attitude control to turn with the orbit")
    t_settle = t_slew + turn.duration
    dv, duration, _ = burn(mass - rcs_used)
    if dv < want:
        warnings.append(f"not enough propellant: {dv:.0f} of {want:.0f} m/s possible")
    late = max(t_settle, t_ignition) - (node.t - lead)
    if late > 0:
        warnings.append(f"burn starts {f'{late:.0f} s' if late < 7200 else f'{late / 3600:.1f} h'} late: the node is too soon to turn and centre the burn on it")
    t_ignition = max(t_ignition, t_settle)
    if engine.throttle < 1:
        warnings.append(f"engines limited to {engine.throttle:.0%} by electrical power")
    return BurnPlan(node, steer, t_slew, t_settle, t_ignition, t_ignition + duration, direction, engine.thrust, engine.mdot,
                    dv, turn.q, q_orbit, turn.wheel_momentum, rcs_used, turn.history), warnings

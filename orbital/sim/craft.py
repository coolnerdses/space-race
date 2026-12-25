"""A spacecraft in flight: trajectory, attitude, consumables, systems and its flight computer.

Flight is a chain of segments with constant thrust and mass flow. Anything that changes either
(ignition, an eclipse, a failed engine, a leak, a hit) ends one segment and starts the next at
that exact time.
"""
import math
from dataclasses import replace

import numpy as np

from ..constants import G0
from ..physics import attitude, kepler
from ..physics.propagator import Trajectory
from ..sensing import columns as K
from ..spacecraft.systems import BROKEN, OFF, OK, REASONS, Systems
from .manoeuvre import FOLLOW, PlanRejected, plan_burn

COAST, SLEW, HOLD, BURN, RECOVER = "coast", "slew", "hold", "burn", "recover"
WAIT_FOR_POWER = 86400.0   # s an electric burn waits without thrust before it is abandoned
LEAK = 17.0                # kg/s from a tank that has lost all its health
HOLED = 0.01               # damage below this does not puncture a tank
ABSORB = 0.2               # wheels soak up a knock below this share of their capacity without breaking off a burn
PARTING = 0.5              # m/s at which pieces of a broken ship drift apart
ZERO = np.zeros(3)


class Craft:
    def __init__(self, cid, name, design, field, t, state, propellant=None, q=(1.0, 0.0, 0.0, 0.0), log=None, side=0):
        self.id, self.name, self.design, self.field = cid, name, design, field
        self.loads = design.spread(design.full_tanks() if propellant is None else propellant)  # kg in each part at t_seg
        self.leak, self.draw = np.zeros(len(self.loads)), np.zeros(len(self.loads))            # kg/s
        self.q, self.wheel_h = np.array(q, float), np.zeros(3)
        self.phase, self.plan, self.nodes, self.inbox = COAST, None, [], []
        self.queued = None              # orders held until the current burn is over
        self.turn = None                # (start, end, SlewResult) while recovering from a spin
        self.free = None                # (t, q, w, inertia, step) while tumbling
        self.t_destroyed, self.destroyed_by = math.inf, None
        self.revision = 0               # changes whenever the future path may have changed
        self.path_only = False          # prediction copies skip systems that can no longer affect the path
        self.t_now = self.t_idle = t    # latest time reached; when the last manoeuvre ended
        self.thrust_now = self.mdot = self.dv_delivered = 0.0
        self.t_give_up = math.inf
        self.side, self.silent = side, False
        self.live = True                # False for copies: they are thoughts, not ships
        self.sense = np.array([math.ceil(t / K.SENSE) * K.SENSE, 0.0])  # next look, rows waiting
        self._buffer, self._samples = np.empty((64, K.SIZE)), []
        self.beliefs = []               # [time, copy as it was, when command learns otherwise] after a surprise
        self.mutes = []                 # [from, until] spells when it could not have reported anything
        self.log = log or (lambda t, craft, text: None)
        self.on_break = None            # called with (craft, time) when its main structure gives way
        # Weapons
        self.ammo = design.full_magazines.copy()       # rounds in each part
        self.ready = np.full(len(self.loads), -math.inf)  # when each weapon can fire again
        self.engagements = []           # [target id, weapon name, shots left, when ordered]
        self.defend = True              # may defend itself without orders
        self.t_return = -math.inf       # when a foreign ship last decided to shoot back
        # Only for things that were fired
        self.parent, self.t_born, self.count = 0, t, 1
        self.scatter = 0.0              # m/s, one-sigma sideways speed of the rounds of a salvo
        self.target, self.track = 0, None   # id aimed at, and what a missile believes about it
        self.boost = 0.0                # m/s a missile still means to spend on getting there
        self.steering, self.t_off = None, math.inf  # missile thrust direction, and when the motor stops
        self.t_hit = math.inf           # when it should reach its target
        self.t_seg, self.m_seg = t, design.dry_mass + float(self.loads.sum()) + float(self.stores.sum())
        self.trajectory = Trajectory(field, t, state.ref, state.r, state.v, self.m_seg, cd_area=design.cd_area)
        self.systems = Systems(design, t)
        self.systems.sync(field, t, self.state(t))
        self._seen = self.systems.why.copy()

    def copy(self):
        """Independent duplicate for prediction. Its events are not logged."""
        c = object.__new__(Craft)
        c.__dict__.update(self.__dict__)  # arrays held here are replaced, never modified in place
        c.trajectory, c.systems = self.trajectory.copy(), self.systems.copy()
        c.live, c.sense, c._samples, c.beliefs = False, np.array([math.inf, 0.0]), [], []
        c.mutes, c.on_break = [], None
        c.nodes, c.inbox, c.log = list(self.nodes), list(self.inbox), lambda t, craft, text: None
        return c

    # --- state queries -----------------------------------------------------
    @property
    def destroyed(self):
        return self.destroyed_by is not None

    @property
    def tumbling(self):
        return self.free is not None

    def state(self, t):
        return self.trajectory.state_at(t)

    def barycentric(self, t):
        return self.trajectory.barycentric(t)

    def mass(self, t):
        return self.state(t).mass

    def loads_at(self, t):
        return np.maximum(0.0, self.loads - self.draw * (t - self.t_seg))

    @property
    def stores(self):
        """kg of ammunition in each part."""
        return self.ammo * self.design.round_mass

    def rounds(self, i):
        return int(self.ammo[i])

    def rounds_of(self, shot):
        """Rounds left of one kind of ammunition."""
        return int(sum(n for p, n in zip(self.design.parts, self.ammo) if p.shot == shot))

    def sum_of(self, loads, propellant):
        return float(sum(x for p, x in zip(self.design.parts, loads) if p.propellant == propellant and p.kind == "tank"))

    def propellant(self, t):
        loads = self.loads_at(t)
        return {k: self.sum_of(loads, k) for k in self.design.full_tanks()}

    def inertia(self, t):
        return self.design.mass_properties(self.loads_at(t) + self.stores)[2]

    def elements(self, t):
        s = self.state(t)
        return kepler.from_state(s.r, s.v, self.field.system.gm[s.ref])

    def systems_age(self, t):
        """Seconds since the electrical and thermal state was last updated."""
        return t - float(self.systems.X[0])

    def attitude(self, t):
        if self.phase == SLEW:
            return _replay(self.plan.history, self.plan.q_end, t - self.plan.t_slew)
        if self.phase == RECOVER:
            return _replay(self.turn[2].history, self.turn[2].q, t - self.turn[0])
        if self.phase == BURN and self.plan.steer == FOLLOW:
            r, v = self.barycentric(t)
            pos, vel = self.field.ephemeris.states(t)
            k = self.plan.node.ref
            q = attitude.quat_mul(attitude.from_axes(kepler.local_axes(r - pos[k], v - vel[k])), self.plan.q_orbit)
            return q / np.linalg.norm(q)
        if self.free:
            return self._tumble(t)[0]
        return self.q

    @property
    def spin(self):
        """Rotation rate in body axes, rad/s, when out of control or recovering; zero in normal flight."""
        if self.free:
            return self._tumble(self.t_now)[1]
        return self._turn_rate(self.t_now) if self.phase == RECOVER else ZERO

    def _turn_rate(self, t):
        a, b = self.attitude(t - 0.5), self.attitude(t + 0.5)
        d = attitude.quat_mul(attitude.conjugate(a), b)
        return 2 * d[1:] * (1 if d[0] >= 0 else -1)

    def _tumble(self, t):
        t0, q, w, I, dt = self.free
        n = int((t - t0) / dt)
        Iinv = np.linalg.inv(I)
        q, w = attitude.tumble(q, w, self.wheel_h, I, Iinv, dt, n)
        return attitude.tumble(q, w, self.wheel_h, I, Iinv, t - t0 - n * dt, 1)

    def _aim(self):
        """Which way the hull points, for sensing: [axis, frame, silent]. Brief turns count as the starting attitude."""
        out = np.empty(5)
        out[4] = float(self.silent)
        if self.free or self.phase == RECOVER:
            out[:4] = 0.0, 0.0, 0.0, -2.0
        elif self.phase == BURN:
            out[:3], out[3] = self.plan.direction, self.plan.node.ref if self.plan.steer == FOLLOW else -1
        else:
            out[:3], out[3] = attitude.rotate(self.q, np.array([1.0, 0.0, 0.0])), -1
        return out

    def signature(self, t):
        """How the ship looks and what it can use right now (see sensing/columns.py)."""
        return self._salvo(self.systems.sample(self.field, t, self.state(t), self._aim()))

    def _salvo(self, rows):
        """A burst of rounds looks like one round, many times over."""
        if self.count != 1:
            rows[..., [K.IR_BODY, K.FRONT, K.SIDE]] *= self.count
        return rows

    def take_samples(self):
        """Signature rows recorded since the last call."""
        rows, self._samples = self._samples, []
        return np.concatenate(rows) if rows else np.empty((0, K.SIZE))

    def _surprise(self, t):
        """Something command could not foresee: remember what it still believes until the news gets there."""
        if self.live and self.side == 0 and not (self.beliefs and self.beliefs[-1][0] == t):
            self.beliefs.append([t, self.copy(), None])

    # --- what still works ----------------------------------------------------
    def actuators(self):
        """(wheel torque, wheel capacity, thruster torque) available for turning."""
        d, s = self.design, self.systems
        if not s.has("computer"):
            return 0.0, 0.0, 0.0
        wheels = s.has("wheels")
        rcs = d.rcs is not None and s.has("rcs") and self.sum_of(self.loads, "Hydrazine") > 0
        return d.wheel_torque * wheels, d.wheel_momentum * wheels, d.rcs.torque if rcs else 0.0

    def engines_at(self, sun_distance):
        """Expected propulsion in sunlight at a distance from the Sun, or None."""
        return self.design.propulsion(sun_distance, self.systems.health, self.systems.why == OK)

    def _engine_flow(self):
        """(thrust, mass flow) of the working engines at the present throttle."""
        thrust = flow = 0.0
        for p, why in zip(self.design.parts, self.systems.why):
            if p.kind == "engine" and why == OK:
                f = p.thrust * (self.systems.throttle if p.electric else 1.0)
                thrust, flow = thrust + f, flow + f / (p.isp * G0)
        return thrust, flow

    # --- orders ------------------------------------------------------------
    def receive(self, t, nodes):
        """Orders physically reach the spacecraft."""
        if not self._hears(t):
            return
        if self.phase != COAST:
            self.queued = list(nodes)
            self.log(t, self, "new orders held until the current manoeuvre ends")
            return
        self.nodes = sorted(nodes, key=lambda n: n.t)
        self.log(t, self, f"orders received: {len(nodes)} manoeuvre(s)" if nodes else "orders received: cancel manoeuvres")
        self._next_plan(t)

    def _laser(self):
        return not self.free and any(p.kind == "laser" and w == OK for p, w in zip(self.design.parts, self.systems.why))

    def _note_voice(self, t):
        """Keep track of when the ship is unable to transmit, whatever the geometry."""
        s = self.systems
        able = s.has("computer") and (s.has("radio") and not self.silent or self._laser())
        muted = bool(self.mutes) and self.mutes[-1][1] == math.inf
        if self.live and able == muted:
            self.mutes = self.mutes[:-1] + [[self.mutes[-1][0], t]] if muted else self.mutes[-20:] + [[t, math.inf]]

    def _hears(self, t):
        s = self.systems
        for part, ok in (("radio", s.has("radio") or self._laser()), ("computer", s.has("computer"))):
            if not ok:
                self.log(t, self, f"orders lost: the {part} is not working")
                return False
        return True

    def configure(self, t, radar=None, jammer=None, silent=None, defend=None, cease=False):
        """Switch emitters on or off, and set what the ship may do by itself."""
        self._sync(t)
        for kind, on in (("radar", radar), ("jammer", jammer)):
            if on is not None and any(p.kind == kind for p in self.design.parts):
                self.systems.switch = np.array([int(on) if p.kind == kind else x for p, x in zip(self.design.parts, self.systems.switch)])
                self.log(t, self, f"{kind} {'on' if on else 'off'}")
        if silent is not None:
            self.silent = bool(silent)
            self.log(t, self, "radio silence" if silent else "radio transmitting again")
        if defend is not None:
            self.defend = bool(defend)
            self.log(t, self, "will defend itself" if defend else "will not defend itself")
        if cease:
            self.engagements = []
            self.log(t, self, "ceasing fire")
        self.revision += 1
        self._sync(t)
        self._react(t)

    def engage(self, t, target, weapon, shots):
        """Accept an order to fire on a contact. Fire control carries it out (combat/battle.py)."""
        if any(p.name == weapon and p.shot or p.name == weapon and p.kind == "beam" for p in self.design.parts):
            self.engagements = self.engagements + [[int(target), weapon, int(shots), t]]
            self.log(t, self, f"ordered to engage contact {target}: {weapon}")
        else:
            self.log(t, self, f"cannot engage: no weapon called {weapon}")

    def is_on(self, kind):
        return any(p.kind == kind and x for p, x in zip(self.design.parts, self.systems.switch))

    def _next_plan(self, t):
        self.plan = None
        self.revision += 1
        if self.queued is not None:
            self.nodes, self.queued = sorted(self.queued, key=lambda n: n.t), None
        while self.nodes and self.plan is None:
            try:
                self.plan, warnings = plan_burn(self, self.nodes[0], t)
                for w in warnings:
                    self.log(t, self, w)
            except PlanRejected as e:
                self.log(t, self, f"manoeuvre rejected: {e}")
                self.nodes.pop(0)

    # --- timeline ----------------------------------------------------------
    def next_event(self):
        """(time, handler) of the next scheduled change to this craft."""
        events = []
        if self.inbox:
            events.append((self.inbox[0][0], self._on_message))
        if self.phase == RECOVER:
            events.append((self.turn[1], self._on_recovered))
        elif self.plan:
            p = self.plan
            events.append({COAST: (p.t_slew, self._on_slew), SLEW: (p.t_settle, self._on_settled),
                           HOLD: (p.t_ignition, self._on_ignition), BURN: (p.t_cutoff, self._on_cutoff)}[self.phase])
            if self.phase == BURN:
                events.append((self.t_give_up, self._on_give_up))
        if self.steering is not None:
            events.append((self.t_off, self._on_motor_off))
        if self.draw.any():
            k = self.draw > 0  # the microsecond lets a burn that empties the tanks end as a normal cut-off
            events.append((self.t_seg + float((self.loads[k] / self.draw[k]).min()) + 1e-6, self._on_tank_empty))
        return min(events, key=lambda e: e[0], default=(math.inf, None))

    @property
    def idle(self):
        """Nothing is scheduled, so only a new order or a hit can change the path."""
        return self.phase == COAST and not (self.plan or self.nodes or self.inbox or self.draw.any())

    def advance(self, t, record=None):
        """Fly to time `t`, handling every event on the way at its exact time."""
        while not self.destroyed:
            te, handler = self.next_event()
            stop = min(te, t)
            before = self.trajectory.copy() if record else None
            if self.path_only and self.idle:
                self.trajectory.advance(stop)
                reached, changed = stop, False
            else:
                reached, changed = self.systems.fly(self.trajectory, stop, self._aim(), self.sense, self._buffer)
                if self.sense[1]:
                    self._samples.append(self._salvo(self._buffer[:int(self.sense[1])].copy()))
                    self.sense[1] = 0.0
            if record:
                record(before.record(reached))
            self.t_now = max(self.t_now, reached)
            if self.trajectory.impact_body is not None:
                self._on_impact()
                return
            if changed:
                self._react(reached)
            elif reached < stop:
                continue
            elif te > t:
                return
            else:
                handler(te)

    def _segment(self, t, dv=ZERO, dr=ZERO):
        """Start a new flight segment at `t` with whatever thrust and flows now apply, after a velocity change `dv`.

        `dr` moves the tracked point, which is needed only when the centre of mass jumps because the ship broke up.
        """
        s = self.state(t)
        if self.thrust_now > 0:  # integral of F/m over the segment that ends here
            m1 = self.m_seg - self.mdot * (t - self.t_seg)
            self.dv_delivered += self.thrust_now / self.mdot * math.log(self.m_seg / m1)
        self.loads, self.t_seg = self.loads_at(t), t
        self.leak = np.where(self.loads > 0, self.leak, 0.0)
        self.m_seg = m = self.design.dry_mass + float(self.loads.sum()) + float(self.stores.sum())
        self.thrust_now, flow, kw, commanded = 0.0, 0.0, {}, False
        self.draw = self.leak.copy()
        steered = self.steering is not None
        if self.phase == BURN or steered:
            fuel = self.design.engines[0].propellant
            tanks = np.array([x if q.propellant == fuel else 0.0 for q, x in zip(self.design.parts, self.loads)])
            if tanks.sum() > 0:
                commanded = True  # even at zero throttle, so that returning power relights the engines
                self.thrust_now, flow = self._engine_flow()
                self.draw = self.draw + flow * tanks / tanks.sum()
            p = self.plan
            kw = {"thrust": self.thrust_now * (self.steering if steered else p.direction),
                  "frame": p.node.ref if not steered and p.steer == FOLLOW else -1}
        self.mdot = float(self.draw.sum())
        self.systems.set_burning(commanded)
        self.trajectory = Trajectory(self.field, t, s.ref, s.r + dr, s.v + dv, m, mdot=self.mdot, cd_area=self.design.cd_area, **kw)
        if self.phase == BURN:
            if self.thrust_now > 0:
                ve, left = self.thrust_now / self.mdot, max(0.0, self.plan.delta_v - self.dv_delivered)
                end, self.t_give_up = t + m / self.mdot * (1 - math.exp(-left / ve)), math.inf
            else:
                end, self.t_give_up = math.inf, min(self.t_give_up, t + WAIT_FOR_POWER)
            self.plan = replace(self.plan, t_cutoff=end)
        self.revision += 1

    def _sync(self, t):
        self.systems.sync(self.field, t, self.state(t))

    # --- normal events -------------------------------------------------------
    def _on_message(self, t):
        order = self.inbox.pop(0)[1]
        if isinstance(order, dict):
            if self._hears(t):
                self.engage(t, order["engage"], order["weapon"], order["shots"]) if "engage" in order else self.configure(t, **order)
        else:
            self.receive(t, order)

    def steer(self, t, direction, duration):
        """Point a missile and run its motor for `duration` s. It turns within one guidance step."""
        d = np.asarray(direction, float)
        self.q = attitude.pointing(self.q, d)
        self.steering, self.t_off = d, t + duration
        self._segment(t)

    def _on_motor_off(self, t):
        self.steering, self.t_off = None, math.inf
        self._segment(t)

    def _on_slew(self, t):
        self.phase = SLEW
        self.log(t, self, "turning to burn attitude")

    def _spend_hydrazine(self, t, kg):
        # Pure couples: thrusters spend mass but give no net push. Mass is removed when the turn ends.
        if kg > 0:
            self._segment(t)
            have = np.array([x if p.propellant == "Hydrazine" else 0.0 for p, x in zip(self.design.parts, self.loads)])
            self.loads = self.loads - have * min(1.0, kg / max(have.sum(), 1e-30))
            self._segment(t)

    def _on_settled(self, t):
        p = self.plan
        self.phase, self.q, self.wheel_h = HOLD, p.q_end, p.wheel_end
        self._spend_hydrazine(t, p.rcs_used)

    def _on_ignition(self, t):
        self._sync(t)
        self.phase, self.dv_delivered, self.t_give_up = BURN, 0.0, math.inf
        self._segment(t)
        p = self.plan
        if self.thrust_now > 0:
            how = "following the orbit" if p.steer == FOLLOW else "fixed direction"
            self.log(t, self, f"ignition: {p.delta_v:.1f} m/s, about {p.t_cutoff - t:,.0f} s, {how}")
        else:
            self.log(t, self, "ignition delayed: waiting for electrical power")
        self._react(t)

    def _end_burn(self, t):
        self._sync(t)
        self.q, self.phase = self.attitude(t), COAST
        self._segment(t)
        self.plan, self.t_idle = None, t
        if self.nodes:
            self.nodes.pop(0)

    def _on_cutoff(self, t):
        self._end_burn(t)
        self.log(t, self, "engine cut-off")
        self._next_plan(t)
        self._react(t)

    def _on_give_up(self, t):
        self._end_burn(t)
        self.log(t, self, "burn aborted: no power for the engines for a day")
        self._next_plan(t)

    def _on_tank_empty(self, t):
        k = self.draw > 0
        empty = np.zeros(len(k), dtype=bool)
        empty[k] = self.loads[k] / self.draw[k] <= t - self.t_seg
        leaking = empty & (self.leak > 0)
        self.loads = np.where(empty, self.draw * (t - self.t_seg), self.loads)  # exactly zero at t
        self._segment(t)
        for i in np.flatnonzero(leaking):
            self.log(t, self, f"{self.design.parts[i].name} has leaked empty")
        if self.phase == BURN:
            if self.sum_of(self.loads, self.design.engines[0].propellant) <= 0:
                self._end_burn(t)
                self.log(t, self, "engine cut-off: propellant exhausted")
                self._next_plan(t)
        elif self.phase == COAST and self.nodes:
            self._next_plan(t)

    def _on_impact(self):
        tr = self.trajectory
        self.t_destroyed, self.destroyed_by = tr.t_impact, tr.impact_body
        s, sys = tr.state_at(tr.t_impact), self.field.system
        pos, vel = self.field.ephemeris.states(tr.t_impact)
        v = np.linalg.norm(s.v + vel[s.ref] - vel[self.destroyed_by])
        self.plan, self.nodes, self.phase, self.free = None, [], COAST, None
        self.revision += 1
        self.log(self.t_destroyed, self, f"destroyed: impact with {sys.names[self.destroyed_by]} at {v:,.0f} m/s")

    # --- failures and damage ---------------------------------------------------
    def _react(self, t):
        """Deal with parts that have just stopped or started working, or a new throttle setting."""
        why, seen = self.systems.why, self._seen
        changes = np.flatnonzero(why != seen)
        for i in changes:
            if OFF in (why[i], seen[i]):
                continue
            name = self.design.parts[i].name
            self.log(t, self, f"{name} working again" if why[i] == OK else f"{name} off: {REASONS[why[i]]}")
        self._seen = why.copy()
        self._note_voice(t)
        if not self.systems.has("computer"):
            if self.phase in (SLEW, HOLD, BURN) or self.nodes:
                self._interrupt(t, "manoeuvre aborted: the flight computer is not working", forget=True)
        elif self.phase in (HOLD, BURN) and max(self.actuators()) <= 0:
            self._interrupt(t, "manoeuvre aborted: no attitude control", forget=True)
        elif self.phase in (SLEW, RECOVER) and len(changes) and self._lost(changes, "wheels", "rcs"):
            self._interrupt(t, "turn interrupted: attitude control failed")
        elif self.phase == BURN or self.steering is not None:
            self._new_thrust(t)
        elif self.phase == COAST and len(changes):
            if self.free and max(self.actuators()) > 0:
                self._recover(t, self._tumble(t)[1])
            elif self.nodes:
                self._next_plan(t)

    def _lost(self, changes, *kinds):
        return any(self.design.parts[i].kind in kinds and self.systems.why[i] != OK for i in changes)

    def _new_thrust(self, t):
        before = self.thrust_now
        if self._engine_flow()[0] != before:
            self._segment(t)
            if before > 0 and self.thrust_now == 0:
                self.log(t, self, "engines stopped: no thrust available")
            elif before == 0 and self.thrust_now > 0:
                self.log(t, self, "engines restarted")

    def _interrupt(self, t, text, forget=False, extra=ZERO):
        """Break off whatever the ship is doing, keeping its true attitude and rotation."""
        self.log(t, self, text)
        q, phase = self.attitude(t), self.phase
        w = self._turn_rate(t) if phase in (SLEW, RECOVER) else ZERO
        if phase in (SLEW, RECOVER):  # wheels hold whatever the ship's rotation does not
            q0 = self.plan.history[0] if phase == SLEW else self.turn[2].history[0]
            if phase == SLEW:
                total = attitude.rotate(attitude.conjugate(q), attitude.rotate(q0, self.wheel_h))
                cap = self.design.wheel_momentum
                self.wheel_h = np.clip(total - self.inertia(t) @ w, -cap, cap)
        if phase == BURN:
            self._end_burn(t)
        self.phase, self.plan, self.turn, self.q = COAST, None, None, q
        if forget:
            self.nodes, self.queued = [], None
        self._recover(t, w + extra)

    def _recover(self, t, w):
        """Stop a rotation `w` if the ship still can; otherwise it tumbles freely."""
        self.free = None
        if not np.any(w):
            return self._next_plan(t)
        I, (torque, capacity, rcs_torque) = self.inertia(t), self.actuators()
        self.plan = None
        self.revision += 1
        self.q = self.q / np.linalg.norm(self.q)
        if max(torque, rcs_torque) > 0:
            res = attitude.slew(self.q, self.wheel_h, I, self.q, torque, capacity, rcs_torque, spin=w)
            rcs = self.design.rcs
            used = res.rcs_impulse / (rcs.arm * rcs.isp * G0) if rcs else 0.0
            if res.settled and used <= self.sum_of(self.loads_at(t), "Hydrazine") + 1e-12:
                self.phase, self.turn = RECOVER, (t, t + res.duration, res)
                self.log(t, self, f"stopping a spin of {math.degrees(np.linalg.norm(w)):.2f} deg/s")
                return
        self.phase = COAST
        self.free = (t, self.q, np.array(w, float), I, min(10.0, 0.05 / float(np.linalg.norm(w))))
        self.log(t, self, f"tumbling at {math.degrees(np.linalg.norm(w)):.2f} deg/s with no way to stop")
        self._next_plan(t)

    def _on_recovered(self, t):
        res, rcs = self.turn[2], self.design.rcs
        self.phase, self.turn, self.q, self.wheel_h = COAST, None, res.q, res.wheel_momentum
        self._spend_hydrazine(t, res.rcs_impulse / (rcs.arm * rcs.isp * G0) if rcs else 0.0)
        self.log(t, self, "attitude recovered")
        self._next_plan(t)

    def damage_part(self, t, i, amount, heat=0.0):
        """Take `amount` (0 to 1) off a part's health and let the consequences follow."""
        self._surprise(t)
        s, part = self.systems, self.design.parts[i]
        self._sync(t)
        old = float(s.health[i])
        s.health[i] = new = max(0.0, old - amount)
        s.X[1] = min(s.X[1], s.battery_capacity)
        if heat:
            s.add_heat(i, heat)
        self._sync(t)
        if new < old:
            if s.why[i] != BROKEN or self._seen[i] == BROKEN:
                self.log(t, self, f"{part.name} damaged: {new:.0%} left")
            if part.kind == "tank" and 1 - new >= HOLED and self.loads_at(t)[i] > 0:
                self._segment(t)
                self.leak = self.leak.copy()
                self.leak[i] = LEAK * (1 - new)
                self._segment(t)
                self.log(t, self, f"{part.name} leaking {self.leak[i]:.2f} kg/s of {part.propellant}")
                if self.phase == COAST and self.nodes:
                    self._next_plan(t)
        self.revision += 1
        self._react(t)

    def lose_contents(self, t, i):
        """A tank's propellant or a weapon's ammunition is gone at once (it exploded). The loss is taken as equal in all directions."""
        self._segment(t)
        self.loads = np.where(np.arange(len(self.loads)) == i, 0.0, self.loads)
        self.ammo = np.where(np.arange(len(self.ammo)) == i, 0, self.ammo)
        self._segment(t)

    def expend(self, t, i, rounds, impulse, energy, heat):
        """Weapon i fires: ammunition, battery energy, heat, and recoil (`impulse` in inertial axes).

        Thrusters cancel the turning moment, for its price in hydrazine. Without them the ship is set spinning.
        """
        self._surprise(t)
        self._sync(t)
        self.systems.spend(energy)
        self.systems.add_heat(i, heat)
        com = self.design.mass_properties(self.loads_at(t) + self.stores)[1]
        body = attitude.rotate(attitude.conjugate(self.attitude(t)), impulse)
        moment = np.cross(np.subtract(self.design.parts[i].pos, com), body)
        m = self.mass(t)
        self.ammo = self.ammo - np.where(np.arange(len(self.ammo)) == i, rounds, 0)
        self._segment(t, impulse / m)
        rcs, size = self.design.rcs, float(np.linalg.norm(moment))
        if self.actuators()[2] > 0:
            self._spend_hydrazine(t, max(0.0, size) / (rcs.arm * rcs.isp * G0))
        elif size > 0:
            self.push(t, ZERO, moment)
        self._sync(t)
        self._react(t)

    def split(self, t, gone, cid):
        """Break off the parts listed in `gone`. Returns them as a craft of their own, still moving as before."""
        self._surprise(t)
        if self.phase != COAST or self.nodes:
            self._interrupt(t, "manoeuvre abandoned: the ship is breaking up", forget=True)
        self._sync(t)
        spin = self.spin
        wreck = self.copy()
        wreck.id, wreck.name, wreck.live, wreck.log = cid, f"{self.name} wreck", True, self.log
        wreck.sense, wreck.parent, wreck.silent = self.sense.copy(), self.id, True
        wreck.nodes, wreck.inbox, wreck.engagements, wreck.queued, wreck.defend = [], [], [], None, False
        whole, com = self.mass(t), self.design.mass_properties(self.loads_at(t) + self.stores)[1]
        keep = np.array([i for i in range(len(self.design.parts)) if i not in set(gone)])
        away = attitude.rotate(self.attitude(t), np.array([1.0, 0.0, 0.0]))
        if np.mean([self.design.parts[i].pos[0] for i in gone]) < np.mean([self.design.parts[i].pos[0] for i in keep]):
            away = -away
        lost = whole - self._mass_of(keep, t)
        wreck._reduce(t, np.array(gone), com, away * PARTING * (1 - lost / whole), wreck.design.name + " wreck")
        self._reduce(t, keep, com, -away * PARTING * lost / whole, self.design.name)
        wreck.systems.switch = np.zeros(len(gone), dtype=np.int64)  # cut off from the ship's power and control
        wreck._sync(t)
        wreck._seen = wreck.systems.why.copy()
        wreck._note_voice(t)
        for c in (self, wreck):
            if np.any(spin):
                c._recover(t, spin)
        return wreck

    def _mass_of(self, idx, t):
        return float(sum(self.design.parts[i].mass for i in idx) + (self.loads_at(t) + self.stores)[idx].sum())

    def _reduce(self, t, idx, com, dv, name):
        q = self.attitude(t)
        design = replace(self.design, name=name, parts=tuple(self.design.parts[i] for i in idx))
        self.loads = self.loads_at(t)
        self.design, self.systems = design, self.systems.reduced(design, idx)
        self.loads, self.leak, self.draw = self.loads[idx], self.leak[idx], self.draw[idx]
        self.ammo, self.ready, self._seen = self.ammo[idx], self.ready[idx], self._seen[idx]
        self.t_seg = t
        new = design.mass_properties(self.loads + self.stores)[1]
        self._segment(t, dv, attitude.rotate(q, new - com))
        self._react(t)

    def push(self, t, impulse, angular_impulse):
        """A knock: `impulse` in inertial axes, N s, and its moment about the centre of mass in body axes, N m s."""
        self._surprise(t)
        self._segment(t, np.asarray(impulse, float) / self.mass(t))
        w = np.linalg.solve(self.inertia(t), np.asarray(angular_impulse, float))
        room = ABSORB * self.actuators()[1]
        if self.phase in (HOLD, BURN) and np.abs(self.wheel_h + angular_impulse).max() <= room:
            self.wheel_h = self.wheel_h + angular_impulse  # wheels hold the ship steady
        elif self.phase == COAST and not self.free:
            self._recover(t, w)
        elif self.free:
            q, spin = self._tumble(t)
            self.q = q
            self._recover(t, spin + w)
        else:
            self._interrupt(t, "hit again while stopping a spin" if self.phase == RECOVER else
                            "manoeuvre broken off: the ship was knocked off course", extra=w)


def _replay(history, q_end, elapsed):
    x = elapsed / (attitude.DT * attitude.HISTORY_EVERY)
    k = min(max(int(x), 0), len(history) - 1)
    a, b = history[k], history[k + 1] if k + 1 < len(history) else q_end
    q = a + min(max(x - k, 0.0), 1.0) * (b - a)
    return q / np.linalg.norm(q)

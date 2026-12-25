"""The authoritative simulation: celestial bodies, spacecraft, sensing, orders and the event log.

`log` holds everything that really happened. What the player is told is `heard()` and `view_of()`:
only what has had time to reach mission control. Sides are numbers: 0 is the player's.
"""
import importlib.util
import math
from typing import NamedTuple

import numpy as np

from ..constants import DAY
from ..physics.ephemeris import Ephemeris
from ..physics.propagator import Field
from ..sensing.columns import SENSE
from ..sensing.network import Network
from ..universe.bodies import load_solar_system
from .craft import Craft

HISTORY = 60 * DAY  # how much past celestial motion to keep


class Event(NamedTuple):
    t: float
    craft: str
    text: str


class World:
    def __init__(self, system=None, start=None):
        self.system = system or load_solar_system()
        self.ephemeris = Ephemeris(self.system, start=start)
        self.field = Field(self.ephemeris)
        self.t = self.ephemeris.t_start
        self.craft, self.log, self._next_id = [], [], 1
        self._heard = []       # (time mission control learned of it, event)
        self._unheard = []     # (event, craft id) still to be reported
        self.outbox = []       # (craft id, order) waiting for a route
        self.contact = {}      # craft id -> [last tick with a route down, that delay, last tick with a route up, that delay]
        names = self.system.names
        self.home = names.index("Earth") if "Earth" in names else min(1, len(names) - 1)
        self.network = Network(self)
        self.combat = _load_combat(self)  # None until orbital/combat/battle.py exists: see docs/COMBAT_SPEC.md

    def add_craft(self, name, design, state, **kw):
        cid = self._next_id
        self._next_id += 1
        self.network.reserve(cid)
        c = Craft(cid, name, design, self.field, self.t, state, log=self.record_event, **kw)
        c.on_break = self.break_up
        self.craft.append(c)
        return c

    def break_up(self, craft, t):
        """The main structure has failed: whatever lies beyond its middle, away from the flight computer, breaks off."""
        parts, frame = craft.design.parts, craft.systems.L.frame
        ends = [[i for i, p in enumerate(parts) if i != frame and (p.pos[0] > parts[frame].pos[0]) == ahead] for ahead in (True, False)]
        if not all(ends):
            return None
        gone = min(ends, key=lambda e: (any(parts[i].kind == "computer" for i in e), sum(parts[i].mass for i in e)))
        cid = self._next_id
        self._next_id += 1
        self.network.reserve(cid)
        self.record_event(t, craft, "has broken in two")
        wreck = craft.split(t, gone, cid)
        self.craft.append(wreck)
        return wreck

    def remove_craft(self, craft):
        self.craft.remove(craft)

    def craft_by_id(self, cid):
        return next((c for c in self.craft if c.id == cid), None)

    def record_event(self, t, craft, text, local=False):
        """Log an event. `local` events happen at mission control, which knows them at once."""
        e = Event(t, craft.name, text)
        self.log.append(e)
        if craft.side == 0:
            if local:
                self._heard.append((t, e))
            else:
                self._unheard.append((e, craft.id))

    def advance(self, t):
        """Move the universe to time `t`. Any slicing of time gives the same result."""
        if t < self.t:
            raise ValueError("time only runs forward")
        while True:
            # Orders waiting for a route can change a ship's path at any tick, so then go tick by tick.
            stop = min(t, self.network.next * SENSE) if self.outbox else t
            stop = min(stop, self._combat_due())
            fired = self.combat and any(when <= stop for when in self._firing_orders())
            self._advance(max(stop, self.t))
            if self.combat and (self.combat.next <= self.t or fired):
                self.combat.step(self.t)
            if stop >= t:
                break
        if t - self.ephemeris.t_start > 2 * HISTORY:
            self.ephemeris.trim(t - HISTORY)

    def _firing_orders(self):
        """When each order to fire that is on its way will arrive."""
        return [when for c in self.craft for when, order in c.inbox if isinstance(order, dict) and "engage" in order]

    def _combat_due(self):
        return min([self.combat.next, *self._firing_orders()]) if self.combat else math.inf

    def _advance(self, t):
        seen = len(self.log)
        for c in self.craft:
            c.advance(t)
        self.log[seen:] = sorted(self.log[seen:], key=lambda e: e.t)
        self.t = t
        self.ephemeris.ensure(t)
        times, down, up = self.network.process(t)
        self._deliver_news(times, down, up)
        self._send_waiting(times, up)

    # --- what mission control knows -------------------------------------------------
    def _deliver_news(self, times, down, up):
        """Work out when each pending report reaches mission control, then remember the latest contact."""
        waiting = {cid for _, cid in self._unheard} | {c.id for c in self.craft if any(b[2] is None for b in c.beliefs)}
        for i, c in enumerate(self.craft):
            old = self.contact.get(c.id)
            if c.id in waiting:
                t, d = times, down[:, i] if len(times) else times
                if old:
                    t, d = np.insert(t, 0, old[4]), np.insert(d, 0, old[5])
                def known(when):
                    return _arrival(when, t, d, any(a <= when < b for a, b in c.mutes))
                rest = []
                for e, cid in self._unheard:
                    k = known(e.t) if cid == c.id else None
                    if k is None:
                        rest.append((e, cid))
                    else:
                        self._heard.append((k, e))
                self._unheard = rest
                for b in c.beliefs:
                    if b[2] is None:
                        b[2] = known(b[0])
            c.beliefs = [b for b in c.beliefs if b[2] is None or b[2] > self.t]
            if len(times):
                new = old or [-math.inf, math.inf, -math.inf, math.inf, 0.0, 0.0]
                for k, delays in ((0, down[:, i]), (2, up[:, i])):
                    ok = np.flatnonzero(np.isfinite(delays))
                    if len(ok):
                        new[k], new[k + 1] = float(times[ok[-1]]), float(delays[ok[-1]])
                new[4], new[5] = float(times[-1]), float(down[-1, i])
                self.contact[c.id] = new
        self._heard.sort(key=lambda x: (x[0], x[1].t, x[1].craft))
        del self._heard[:-2000]

    def heard(self):
        """Events mission control has learned of, in the order it did."""
        return [e for known, e in self._heard if known <= self.t]

    def view_of(self, craft):
        """The ship as mission control believes it to be: the real one, unless there is news still on its way."""
        for _, copy, known in craft.beliefs:
            if known is None or known > self.t:
                if not copy.destroyed and copy.t_now < self.t:
                    copy.advance(self.t)
                return copy
        return craft

    def contacts(self, side, node=None):
        """Foreign ships as `side` knows them, at its command post or as last sent to one of its ships."""
        if node is None:
            return self.network.contacts(side, self.t)
        last = self.contact.get(node.id)
        if last is None or not math.isfinite(last[3]):
            return []
        connected = last[2] >= last[4]
        return self.network.contacts(side, self.t, cutoff=(self.t if connected else last[2]) - last[3], lag=last[3])

    # --- communications ------------------------------------------------------
    def _delay(self, craft, up):
        p = self.network.links(believed=True)
        i, hub = p.ids.index(craft.id), p.commands[craft.side]
        if hub < 0:
            return math.inf
        return float(p.delay[hub, i] if up else p.delay[i, hub])

    def signal_delay(self, craft):
        """Seconds for an order to reach a craft by the quickest route now, or infinity if there is none."""
        return self._delay(craft, True)

    def report_delay(self, craft):
        """Seconds for a report from a craft to reach its command, or infinity."""
        return self._delay(craft, False)

    def transmit(self, craft, nodes):
        """Send orders: a list of manoeuvres, or a dictionary such as an order to fire. They take effect only when the signal arrives."""
        return self._send(craft, nodes if isinstance(nodes, dict) else list(nodes))

    def command(self, craft, **settings):
        """Order emitters on or off: radar, jammer, silent."""
        return self._send(craft, settings)

    def _send(self, craft, order):
        delay = self.signal_delay(craft)
        if math.isfinite(delay):
            self._post(craft, self.t + delay, order)
            self.record_event(self.t, craft, f"orders sent, arriving in {delay:.2f} s", local=True)
        else:
            self.outbox.append((craft.id, order))
            self.record_event(self.t, craft, "no link: orders will be sent when contact returns", local=True)
        return delay

    def _post(self, craft, when, order):
        for c in [craft] + [b[1] for b in craft.beliefs]:  # command expects its orders to be followed
            c.inbox = sorted(c.inbox + [(when, order)], key=lambda m: m[0])
            c.revision += 1

    def _send_waiting(self, times, up):
        if not self.outbox or not len(times):
            return
        rest = []
        for cid, order in self.outbox:
            i = next((i for i, c in enumerate(self.craft) if c.id == cid and not c.destroyed), None)
            if i is None:
                continue
            if math.isfinite(up[-1, i]):
                self._post(self.craft[i], float(times[-1] + up[-1, i]), order)
                self.record_event(float(times[-1]), self.craft[i], f"contact: orders sent, arriving in {up[-1, i]:.2f} s", local=True)
            else:
                rest.append((cid, order))
        self.outbox = rest

    def next_events(self):
        """Times of coming events on the player's ships, as mission control expects them."""
        return [t for c in self.craft if c.side == 0 and not c.destroyed for t in (self.view_of(c).next_event()[0],) if t < math.inf]


def _load_combat(world):
    if importlib.util.find_spec("orbital.combat") is None or importlib.util.find_spec("orbital.combat.battle") is None:
        return None
    from ..combat.battle import Combat
    return Combat(world)


def _arrival(when, times, delays, muted=False):
    """When news from `when` arrives, given the delay to command at each tick (infinite without a route).

    A ship that was `muted` when it happened has to wait for the next tick with a route.
    """
    k = int(np.searchsorted(times, when, side="right")) - 1
    if k >= 0 and not muted and math.isfinite(delays[k]):
        return float(when + delays[k])
    later = np.flatnonzero(np.isfinite(delays[k + 1:]))
    if len(later):
        j = k + 1 + int(later[0])
        return float(times[j] + delays[j])
    return None

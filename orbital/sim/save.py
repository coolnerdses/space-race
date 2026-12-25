"""Save games. JSON floats round-trip exactly, so a loaded game continues bit-identically."""
import base64
import json
import math
import zlib
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..physics.propagator import Control, Trajectory
from ..physics.attitude import SlewResult
from ..sensing.columns import SIZE
from ..sensing.tracking import M_WIDTH, WIDTH
from ..spacecraft.design import Design, Part, find_design
from ..spacecraft.systems import Systems, layout
from ..universe import procedural
from .craft import Craft
from .manoeuvre import BurnPlan, Node
from .world import Event, World

VERSION = 3


def _nodes(nodes):
    """Orders as JSON: a list of manoeuvres, or a dictionary of settings."""
    return nodes if isinstance(nodes, dict) else [[n.t, list(n.dv), n.ref, n.steer] for n in nodes]


def _load_nodes(rows):
    return rows if isinstance(rows, dict) else [Node(t, tuple(dv), ref, steer) for t, dv, ref, steer in rows]


def _pack(a):
    """An array, bit for bit. Track histories are mostly zeros, so they compress well."""
    return [str(a.dtype), list(a.shape), base64.b64encode(zlib.compress(a.tobytes())).decode()]


def _unpack(x):
    return np.frombuffer(zlib.decompress(base64.b64decode(x[2])), dtype=x[0]).reshape(x[1]).copy()


ARRAYS = ("loads", "leak", "draw", "_seen")
SCALARS = ("t_seg", "m_seg", "t_now", "t_idle", "thrust_now", "mdot", "dv_delivered", "t_give_up")


PLAIN = ("engagements", "defend", "t_return", "parent", "t_born", "count", "scatter", "target", "boost", "t_off", "t_hit")


def _design(d):
    """The name of a standard design, or every part of a ship that has broken up."""
    try:
        if find_design(d.name) == d:
            return d.name
    except KeyError:
        pass
    return asdict(d)


def _load_design(x):
    if isinstance(x, str):
        return find_design(x)
    tuples = lambda d: {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
    return Design(**{**tuples(x), "parts": tuple(Part(**tuples(p)) for p in x["parts"])})


def _weapons(c):
    lists = {k: None if getattr(c, k) is None else np.asarray(getattr(c, k)).tolist() for k in ("steering", "track")}
    return {**{k: getattr(c, k) for k in PLAIN}, **lists, "ammo": c.ammo.tolist(), "ready": c.ready.tolist()}


def _load_weapons(c, x):
    """Saves from before weapons existed get full magazines."""
    n = len(c.design.parts)
    c.parent, c.t_born, c.count, c.scatter, c.target, c.boost = 0, c.t_now, 1, 0.0, 0, 0.0
    c.engagements, c.defend, c.t_return, c.t_off, c.t_hit = [], True, -math.inf, math.inf, math.inf
    c.steering = c.track = None
    c.ammo, c.ready = c.design.full_magazines.copy(), np.full(n, -math.inf)
    if x:
        for k in PLAIN:
            setattr(c, k, x[k])
        for k in ("steering", "track"):
            setattr(c, k, None if x[k] is None else np.array(x[k], float))
        c.ammo, c.ready = np.array(x["ammo"], dtype=np.int64), np.array(x["ready"], float)


def _flight(c):
    s = c.systems
    return {**{k: getattr(c, k).tolist() for k in ARRAYS}, **{k: float(getattr(c, k)) for k in SCALARS},
            "systems": {"T": s.T.tolist(), "health": s.health.tolist(), "why": s.why.tolist(), "X": s.X.tolist(), "switch": s.switch.tolist()},
            "side": c.side, "silent": c.silent, "live": c.live, "mutes": c.mutes, "sense": c.sense.tolist(),
            "turn": [*c.turn[:2], [x.tolist() if hasattr(x, "tolist") else x for x in c.turn[2]]] if c.turn else None,
            "free": [x.tolist() if hasattr(x, "tolist") else x for x in c.free] if c.free else None}


def _load_flight(c, x):
    for k in ARRAYS:
        setattr(c, k, np.array(x[k]))
    for k in SCALARS:
        setattr(c, k, x[k])
    s = c.systems = object.__new__(Systems)
    s.design, s.L = c.design, layout(c.design)
    s.T, s.health, s.X = (np.array(x["systems"][k], float) for k in ("T", "health", "X"))
    s.why = np.array(x["systems"]["why"], dtype=np.int64)
    s.switch = np.array(x["systems"]["switch"], dtype=np.int64)
    c.side, c.silent, c.live, c.sense = x["side"], x["silent"], x["live"], np.array(x["sense"])
    c.mutes = x["mutes"]
    c._buffer, c._samples = np.empty((64, SIZE)), []
    arrays = lambda row: [np.array(v, float) if isinstance(v, list) else v for v in row]
    c.turn = (x["turn"][0], x["turn"][1], SlewResult(*arrays(x["turn"][2]))) if x["turn"] else None
    c.free = tuple(arrays(x["free"])) if x["free"] else None
    c.path_only = False


NETWORK = ("tracks", "looks", "past", "marks")


def _craft(c):
    return {
        "id": c.id, "name": c.name, "design": _design(c.design), "weapons": _weapons(c), **_flight(c), "q": c.q.tolist(),
        "wheel_h": c.wheel_h.tolist(), "phase": c.phase, "plan": c.plan.to_dict() if c.plan else None,
        "nodes": _nodes(c.nodes), "inbox": [[a, _nodes(n)] for a, n in c.inbox],
        "queued": None if c.queued is None else _nodes(c.queued),
        "destroyed": None if not c.destroyed else [c.t_destroyed, c.destroyed_by],
        "S": c.trajectory.S.tolist(), "control": list(c.trajectory.control),
        "beliefs": [[t, _craft(b), known] for t, b, known in c.beliefs],
    }


def _load_craft(x, w):
    c = object.__new__(Craft)
    c.id, c.name, c.design, c.field, c.log = x["id"], x["name"], _load_design(x["design"]), w.field, w.record_event
    if len(x["loads"]) != len(c.design.parts):
        raise ValueError(f"the {c.design.name} design has changed since this game was saved")
    c.on_break = w.break_up if x["live"] else None
    _load_flight(c, x)
    _load_weapons(c, x.get("weapons"))
    if not c.live:
        c.log = lambda t, craft, text: None
    c.q, c.wheel_h, c.phase, c.revision = np.array(x["q"]), np.array(x["wheel_h"]), x["phase"], 0
    c.plan = BurnPlan.from_dict(x["plan"]) if x["plan"] else None
    c.nodes, c.inbox = _load_nodes(x["nodes"]), [(a, _load_nodes(n)) for a, n in x["inbox"]]
    c.queued = None if x["queued"] is None else _load_nodes(x["queued"])
    c.t_destroyed, c.destroyed_by = x["destroyed"] or (math.inf, None)
    tr = object.__new__(Trajectory)
    tr.field, tr.fixed_ref, tr.S, tr.control = w.field, False, np.array(x["S"]), Control(*x["control"])
    c.trajectory = tr
    c.beliefs = [[t, _load_craft(b, w), known] for t, b, known in x["beliefs"]]
    return c


def save(world, path):
    # Ships may still be mid-step, so keep celestial motion from the earliest committed step.
    ships = world.craft + [b[1] for c in world.craft for b in c.beliefs]
    t0 = min([world.t] + [c.trajectory.S[0] for c in ships if not c.destroyed])
    t, pos, vel = world.ephemeris.checkpoint(t0)
    data = {
        "version": VERSION, "bodies": world.system.names, "procedural": getattr(world, "procedural", None), "t": world.t,
        "ephemeris": {"t": t, "pos": pos.tolist(), "vel": vel.tolist()},
        "log": [list(e) for e in world.log[-500:]], "next_id": world._next_id,
        "heard": [[k, list(e)] for k, e in world._heard], "unheard": [[list(e), cid] for e, cid in world._unheard],
        "outbox": [[cid, _nodes(o)] for cid, o in world.outbox], "contact": list(world.contact.items()),
        "network": {"seed": world.network.seed, "next": world.network.next,
                    **{k: _pack(getattr(world.network, k)) for k in NETWORK}},
        "craft": [_craft(c) for c in world.craft], "combat": world.combat.to_dict() if world.combat else None,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def load(path):
    d = json.loads(Path(path).read_text())
    if d["version"] != VERSION:
        raise ValueError(f"save version {d['version']} is not supported (expected {VERSION})")
    system = procedural.build_system(tuple(d["procedural"])) if d["procedural"] else None
    e = d["ephemeris"]
    w = World(system, start=(e["t"], np.array(e["pos"]), np.array(e["vel"])))
    if w.system.names != d["bodies"]:
        raise ValueError("save was made with a different set of celestial bodies")
    w.procedural, w.t, w._next_id = d["procedural"], d["t"], d["next_id"]
    w.log = [Event(*x) for x in d["log"]]
    w.ephemeris.ensure(w.t)
    w._heard = [(k, Event(*e)) for k, e in d["heard"]]
    w._unheard = [(Event(*e), cid) for e, cid in d["unheard"]]
    w.outbox = [(cid, _load_nodes(o)) for cid, o in d["outbox"]]
    w.contact = {k: v for k, v in d["contact"]}
    w.network.seed, w.network.next = d["network"]["seed"], d["network"]["next"]
    for k in NETWORK:
        a = _unpack(d["network"][k])
        width = {"tracks": WIDTH, "past": WIDTH, "looks": M_WIDTH}.get(k, 0)
        if a.shape[-1] < width:  # saved before a column was added
            a = np.concatenate([a, np.zeros(a.shape[:-1] + (width - a.shape[-1],))], -1)
        setattr(w.network, k, a)
    w.craft = [_load_craft(x, w) for x in d["craft"]]
    if w.combat and d.get("combat"):
        w.combat.load(d["combat"])
    return w

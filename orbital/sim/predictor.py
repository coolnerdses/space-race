"""Runs trajectory prediction on a background thread, always for the newest request."""
import threading
from typing import NamedTuple

from .prediction import closest_approach, coast, predict_auto


class Request(NamedTuple):
    key: tuple          # identifies the inputs; a new key means the old result is out of date
    craft: object       # private copy
    t: float
    nodes: list | None
    horizon: float | None
    target: object      # body index, (craft id, copy), a tracked contact, or None


class Result(NamedTuple):
    key: tuple
    prediction: object
    after: object       # elements after the last burn
    after_ref: int | None
    messages: list
    approach: object
    target_prediction: object


class Predictor:
    def __init__(self):
        self.results, self.errors = {}, []
        self._queue, self._busy = {}, None
        self._wake = threading.Condition()
        self._generation = 0
        threading.Thread(target=self._run, daemon=True, name="predictor").start()

    def submit(self, cid, request, urgent=False):
        with self._wake:
            if self._busy == (cid, request.key):
                return
            if urgent:
                self._queue = {cid: request, **{k: v for k, v in self._queue.items() if k != cid}}
            else:
                self._queue[cid] = request
            self._wake.notify()

    def reset(self):
        with self._wake:
            self._generation += 1
            self._queue.clear()
            self.results = {}

    @property
    def idle(self):
        with self._wake:
            return not self._queue and self._busy is None

    def _run(self):
        while True:
            with self._wake:
                while not self._queue:
                    self._wake.wait()
                cid = next(iter(self._queue))
                req = self._queue.pop(cid)
                self._busy, generation = (cid, req.key), self._generation
            try:
                result = self.compute(req)
            except Exception as e:  # keep the game alive, but never hide the problem
                self.errors.append(f"{type(e).__name__}: {e}")
                result = None
            with self._wake:
                if result and generation == self._generation:
                    self.results[cid] = result
                self._busy = None

    @staticmethod
    def compute(req):
        pred, after, ref, messages = predict_auto(req.craft, req.t, req.nodes, req.horizon)
        approach = other = None
        if isinstance(req.target, int):
            approach = closest_approach(req.craft.field, pred, req.target)
        elif req.target is not None:
            span = max(pred.t_end - req.t, 1.0)
            k = req.target
            other = coast(req.craft.field, req.t, k.ref, k.relative[:3], k.relative[3:], span) if hasattr(k, "relative") \
                else predict_auto(k[1], req.t, None, span)[0]
            approach = closest_approach(req.craft.field, pred, other)
        return Result(req.key, pred, after, ref, messages, approach, other)

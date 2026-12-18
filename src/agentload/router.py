"""Session router of a fleet run (FLEET, paper_icml/fleet_2026-12-03/SPEC.md Sec. 1.3 and 2).

The load generator drives several engines; every session has a HOME engine, to which all its turns are sent. The router picks
the home when the session is admitted (:meth:`Router.admit`) and may move it before each follow-up turn
(:meth:`Router.before_turn`). It reads only

* its own random stream ``make_rng(seed, S_ROUTE, ORIGIN_CODE[origin], idx)`` (keyed by session identity, so a session's draw
  does not depend on the order of routing calls or on any other stream of the plan), and
* the live per-engine state the client keeps in :class:`Engine` (``inflight`` requests, ``outstanding_tokens``: the prompt
  tokens of the requests in flight to the engine).

so the session plan (arrivals, classes, turns, lengths, tool times, content) is the same for every arm of a seed.

Policies (``ROUTERS``; a later policy, e.g. failover, is one more subclass in that dict):

* ``sticky_weighted``: home drawn with probability weight_i / sum(weights): ``v = rng.random()``, home = first i with
  ``v < cumsum(w)[i] / sum(w)`` (the last engine if rounding leaves v above). Never moves.
* ``sticky_escape``: ``sticky_weighted`` at admission; before each turn >= 2 the session moves to the engine with the least
  expected wait (ties: lowest index) iff ``w_home > rel_factor * w_min`` and ``w_home - w_min >= abs_gap_s``, where the expected
  wait of engine i is ``outstanding_tokens_i / all_miss_tokens_per_s_i`` (seconds). Under per-engine gates the client passes the
  engines whose gate would admit at once as ``eligible``.
* ``round_robin``: a counter over admission calls (in call order), engine ``counter % N``. Never moves.
* ``least_outstanding``: the engine with the fewest requests in flight at admission (ties: lowest index). Never moves.

An aimed burst (``fleet.aimed_burst``): every burst session's home at admission is that engine; the policy is not consulted (the
round-robin counter does not advance), and such a session may escape later like any other (decision D1, default yes).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Type

from .workload import ORIGIN_CODE, S_ROUTE, SessionPlan, make_rng

ROUTE_STREAM = "make_rng(seed, 9, origin, idx).random()"


@dataclass
class Engine:
    """One engine of the fleet and the client's live view of it."""
    index: int
    name: str
    base_url: str = ""
    weight: float = 1.0
    all_miss_tokens_per_s: Optional[float] = None   # resolved; None: expected wait undefined (NaN)
    n_cap: Optional[int] = None                     # resolved per-engine cap (gate per_engine), else None
    inflight: int = 0                               # requests in flight to this engine
    outstanding_tokens: int = 0                     # prompt tokens of those requests (the client's count)


class Router:
    """Base class: ``admit`` (aimed burst first, then the policy's :meth:`_admit`) and ``before_turn`` (stay home)."""
    policy = ""

    def __init__(self, engines: Sequence[Engine], seed: int, rel_factor: float = 2.0, abs_gap_s: float = 30.0,
                 aimed: Optional[int] = None):
        if not engines:
            raise ValueError("a router needs at least one engine")
        self.engines: List[Engine] = list(engines)
        self.seed = int(seed)
        self.rel_factor = float(rel_factor)
        self.abs_gap_s = float(abs_gap_s)
        self.aimed = aimed
        self.n_admit_calls = 0                      # admissions decided by the policy (aimed burst sessions excluded)

    # ------------------------------------------------------------ state
    def expected_wait(self, i: int) -> float:
        """Seconds: outstanding prompt tokens of engine i / its all-miss token rate (NaN without a rate)."""
        e = self.engines[i]
        if not e.all_miss_tokens_per_s:
            return float("nan")
        return e.outstanding_tokens / float(e.all_miss_tokens_per_s)

    # ------------------------------------------------------------ decisions
    def admit(self, sp: SessionPlan) -> int:
        """Home engine (index) of a session at admission."""
        if self.aimed is not None and sp.origin == "burst":
            return int(self.aimed)
        self.n_admit_calls += 1
        return int(self._admit(sp))

    def _admit(self, sp: SessionPlan) -> int:      # pragma: no cover  (abstract)
        raise NotImplementedError

    def before_turn(self, sp: SessionPlan, home: int, turn: int, eligible: Optional[Sequence[int]] = None) -> int:
        """Home for turn ``turn`` (>= 2) of a session whose home is ``home``; ``eligible``: the engines it may move to (None:
        all). The default policy never moves."""
        return home


class StickyWeighted(Router):
    policy = "sticky_weighted"

    def weighted_draw(self, sp: SessionPlan) -> int:
        v = make_rng(self.seed, S_ROUTE, ORIGIN_CODE[sp.origin], sp.idx).random()
        total = float(sum(e.weight for e in self.engines))
        acc = 0.0
        for e in self.engines:
            acc += float(e.weight)
            if v < acc / total:
                return e.index
        return self.engines[-1].index

    def _admit(self, sp: SessionPlan) -> int:
        return self.weighted_draw(sp)


class StickyEscape(StickyWeighted):
    policy = "sticky_escape"

    def best(self, eligible: Optional[Sequence[int]] = None) -> int:
        """The engine with the least expected wait among ``eligible`` (all if None); ties: lowest index."""
        cand = range(len(self.engines)) if eligible is None else sorted(set(int(i) for i in eligible))
        best_i, best_w = -1, math.inf
        for i in cand:
            w = self.expected_wait(i)
            if w < best_w:
                best_i, best_w = i, w
        return best_i

    def should_move(self, w_home: float, w_to: float) -> bool:
        """The escape condition: w_home > rel_factor * w_to and w_home - w_to >= abs_gap_s."""
        return w_home > self.rel_factor * w_to and (w_home - w_to) >= self.abs_gap_s

    def before_turn(self, sp: SessionPlan, home: int, turn: int, eligible: Optional[Sequence[int]] = None) -> int:
        b = self.best(eligible)
        if b < 0 or b == home:
            return home
        return b if self.should_move(self.expected_wait(home), self.expected_wait(b)) else home


class RoundRobin(Router):
    policy = "round_robin"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.counter = 0

    def _admit(self, sp: SessionPlan) -> int:
        i = self.counter % len(self.engines)
        self.counter += 1
        return i


class LeastOutstanding(Router):
    policy = "least_outstanding"

    def _admit(self, sp: SessionPlan) -> int:
        return min(range(len(self.engines)), key=lambda i: (self.engines[i].inflight, i))


ROUTERS: Dict[str, Type[Router]] = {c.policy: c for c in (StickyWeighted, StickyEscape, RoundRobin, LeastOutstanding)}


def make_router(policy: str, engines: Sequence[Engine], seed: int, rel_factor: float = 2.0, abs_gap_s: float = 30.0,
                aimed: Optional[int] = None) -> Router:
    try:
        cls = ROUTERS[policy]
    except KeyError:
        raise ValueError(f"unknown router policy {policy!r} (known: {sorted(ROUTERS)})") from None
    return cls(engines, seed, rel_factor=rel_factor, abs_gap_s=abs_gap_s, aimed=aimed)

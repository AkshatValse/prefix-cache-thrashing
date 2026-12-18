"""Seeded workload generation: session arrivals, turn counts, tool times and synthetic content.

Mirrors ``prefixmeta.workload`` (the simulator): Poisson session arrivals, an optional scripted burst
(``N`` extra sessions with start times uniform on ``[t_b, t_b+W)``), an optional piecewise-linear rate ramp
(thinning), ``T ~ min(Geometric(1/mean_turns), max_turns)`` turns, and tool times ``Z ~ Exp(mean)`` between
turns. Prompt context at turn ``t`` is ``P_t = L0 + (t-1)(Delta+d)`` tokens.

Reproducibility. Every random quantity comes from ``numpy.random.Generator`` objects built from
``SeedSequence(entropy=seed, spawn_key=(stream, ...))``. Arrivals use stream-level generators; everything
per-session (turn count, tool times, content) is keyed by ``(origin, index-within-origin[, turn])`` so a
session's spec and text depend only on ``(seed, origin, index)``: adding a burst or changing the rate does not
change the content or length of the other sessions (common random numbers across configurations).

Length-and-timing replay (``workload.kind: replay``; TRACE). Session (origin, idx) replays trajectory
``rng.integers(0, N)`` of the replay table, with ``rng = make_rng(seed, S_SPEC, origin, idx)`` (with replacement): its turn
count, its per-turn prompt lengths (turn 1 sends prompt_0 fresh tokens; before turn t+1 the client appends the server's output of
turn t, decode_t tokens, and append_t fresh tokens), its per-turn max_tokens (decode_t) and its tool times. Arrivals, token content
and the model's outputs stay synthetic. The default kind (``law``) is unchanged.

Session classes (``workload.classes``; FLEET, paper_icml/fleet_2026-12-03/SPEC.md Sec. 2). Session (origin, idx) is of class k,
the first k with ``u < cumsum(shares)[k]``, ``u = make_rng(seed, S_CLASS, origin, idx).random()`` (burst sessions take
``workload.burst_class`` when it is set and draw nothing). Its spec is then drawn as the class says: a law class by
:func:`session_spec` under the workload with the class's law fields (same S_SPEC key), a replay class by :func:`replay_draw` on
the class's table. Every class session carries its per-turn lengths in the plan. Without classes nothing of this exists.

Stationary closed start (``arrivals.closed_start: stationary``; SAT, ported from sat-reg commit e6467bb0). Slot i < closed_n's
first session starts at turn a_i drawn with P(a) = P(T >= a) / E[T] and has a synthetic first prompt of L0 + (a_i - 1)(Delta + d)
fresh tokens (:func:`stationary_start_spec`, :meth:`ContentGen.start_context`, stream S_START). Without the option nothing of
this exists.
"""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .config import CLASS_LAW_KEYS, ArrivalsCfg, ReplayCfg, WorkloadCfg, treatment_p, treatment_schedule

# stream ids (first element of every spawn_key)
S_ARRIVALS, S_THIN, S_BURST, S_SPEC, S_CONTENT, S_SYNTH_OUT = range(6)
S_RESET = 6                  # context_reset remaps (keyed by origin, idx, reset index [, content salt]); unused without the option
S_ASSIGN = 7                 # workload.treatment: one uniform per session (keyed by origin, idx; NEVER the content salt); unused without the option
S_CLASS = 8                  # workload.classes: one uniform per session (keyed by origin, idx); unused without the option
S_ROUTE = 9                  # fleet router (sticky_weighted home draw, keyed by origin, idx); used by the router only
# arrivals.closed_start=stationary: a slot's starting turn, remaining length and tool times (keyed by origin, idx) and its synthetic
# starting context (origin, idx, 1 [, content salt]); unused without it. The value 7 is SAT's (sat-reg e6467bb0), kept so that a
# seed draws the same start turns and content as SAT's client; it equals S_ASSIGN, so the config check refuses the option together
# with workload.treatment (and with replay or classes, whose turn law is not the geometric one).
S_START = 7
ORIGIN_CODE = {"base": 0, "burst": 1, "closed": 2}
ARM_CONTROL, ARM_TREATED = "control", "treated"       # workload.treatment: the per-session arm labels

Context = Union[np.ndarray, str]


def make_rng(seed: int, *key: int) -> np.random.Generator:
    """Generator for stream ``key`` of run seed ``seed`` (explicit, never global state)."""
    return np.random.default_rng(np.random.SeedSequence(entropy=int(seed), spawn_key=tuple(int(k) for k in key)))


@dataclass(frozen=True)
class SessionPlan:
    sid: int                     # unique within a run (rank in arrival order for open plans)
    origin: str                  # base | burst | closed
    idx: int                     # index within origin (keys the per-session random streams)
    arrival_s: float
    n_turns: int
    tool_times_s: Tuple[float, ...]    # length n_turns - 1 (entry t - 1 is the tool time after turn t)
    # workload.treatment only (the defaults are what every plan without the option carries)
    arm: str = ""                      # control | treated
    assign_u: Optional[float] = None   # the session's assignment uniform: treated iff assign_u < p(arrival_s)
    n_turns_raw: Optional[int] = None  # the Geometric(1/mean_turns) draw before the arm's cap: n_turns = min(n_turns_raw, cap)
    # workload.kind=replay or a replay class only (None on the default path, so default plans compare equal to those before the option):
    traj_id: Optional[int] = None                        # the replayed trajectory (row block of the replay table)
    # replay sessions and every class session (None on the default path): per-turn lengths read by ContentGen and the client
    prompt_tokens: Optional[Tuple[int, ...]] = None      # prompt length of turn t (1-based) at index t-1; length n_turns
    decode_tokens: Optional[Tuple[int, ...]] = None      # max_tokens of turn t at index t-1; length n_turns
    append_tokens: Optional[Tuple[int, ...]] = None      # tokens appended before turn t+1 at index t-1; length n_turns - 1
    # workload.classes only: the session's class name (None without classes)
    session_class: Optional[str] = None
    # arrivals.closed_start=stationary only: the turn the session's first request has (1 for every other session). Entries
    # 0 .. start_turn - 2 of tool_times_s are 0.0 and never used.
    start_turn: int = 1


# ---------------------------------------------------------------- replay table (workload.kind=replay, replay classes)
REPLAY_FIELDS = ["traj_id", "turn", "prompt_tokens", "decode_tokens", "append_after", "tool_after_s"]
REPO_ROOT = Path(__file__).resolve().parents[2]      # the repository of the running code (src/agentload/workload.py -> repo)


@dataclass(frozen=True)
class ReplayTable:
    """A length-and-timing replay table, one entry per trajectory (index = traj_id)."""
    path: str
    sha256: str
    prompt: Tuple[Tuple[int, ...], ...]
    decode: Tuple[Tuple[int, ...], ...]
    append: Tuple[Tuple[int, ...], ...]
    tool: Tuple[Tuple[float, ...], ...]

    @property
    def n_traj(self) -> int:
        return len(self.prompt)

    @property
    def mean_turns(self) -> float:
        """E[T] of a session: the mean turn count over the table's trajectories (sessions draw them uniformly)."""
        return sum(len(p) for p in self.prompt) / self.n_traj

    @property
    def mean_prompt_tokens(self) -> float:
        """Planned all-miss prompt tokens of a session, averaged over the trajectories."""
        return sum(sum(p) for p in self.prompt) / self.n_traj

    @property
    def max_prompt_tokens(self) -> int:
        return max(max(p) for p in self.prompt)


_REPLAY_CACHE: Dict[Tuple[str, str], ReplayTable] = {}


def replay_table_path(table: str) -> Path:
    """Absolute path of a configured table: as given if absolute, else relative to the repository of the running code."""
    p = Path(table)
    return p if p.is_absolute() else REPO_ROOT / p


def parse_replay_table(data: bytes, where: str = "replay table") -> Tuple[Tuple[Tuple[int, ...], ...], ...]:
    """(prompt, decode, append, tool) per trajectory from the table's bytes. Strict: the header, contiguous traj_id 0..N-1 and turns
    0..n-1, positive decode, prompt_{t+1} = prompt_t + decode_t + append_t, non-negative appends, positive finite tool times, and
    append / tool present on every turn but the last of each trajectory and empty on the last."""
    rd = csv.reader(io.StringIO(data.decode("ascii")))
    head = next(rd, None)
    if head != REPLAY_FIELDS:
        raise ValueError(f"{where}: header {head!r} is not {REPLAY_FIELDS!r}")
    blocks: List[List[List[str]]] = []
    for k, r in enumerate(rd, start=2):
        if len(r) != len(REPLAY_FIELDS):
            raise ValueError(f"{where} line {k}: {len(r)} fields")
        j, t = int(r[0]), int(r[1])
        if t == 0:
            if j != len(blocks):
                raise ValueError(f"{where} line {k}: traj_id {j} out of order (expected {len(blocks)})")
            blocks.append([])
        elif not blocks or j != len(blocks) - 1 or t != len(blocks[-1]):
            raise ValueError(f"{where} line {k}: turn {t} of traj_id {j} out of order")
        blocks[-1].append(r)
    if not blocks:
        raise ValueError(f"{where}: no rows")
    P, D, A, Z = [], [], [], []
    for j, b in enumerate(blocks):
        n = len(b)
        p = tuple(int(r[2]) for r in b)
        d = tuple(int(r[3]) for r in b)
        if any(x < 1 for x in p) or any(x < 1 for x in d):
            raise ValueError(f"{where}: traj_id {j} has a non-positive prompt or decode length")
        if b[-1][4] != "" or b[-1][5] != "":
            raise ValueError(f"{where}: traj_id {j}: the last turn must have empty append_after and tool_after_s")
        if any(r[4] == "" or r[5] == "" for r in b[:-1]):
            raise ValueError(f"{where}: traj_id {j}: a turn before the last lacks append_after or tool_after_s")
        a = tuple(int(r[4]) for r in b[:-1])
        z = tuple(float(r[5]) for r in b[:-1])
        if any(x < 0 for x in a) or any(not (math.isfinite(x) and x > 0) for x in z):
            raise ValueError(f"{where}: traj_id {j}: a negative append or a non-positive tool time")
        if any(p[i + 1] != p[i] + d[i] + a[i] for i in range(n - 1)):
            raise ValueError(f"{where}: traj_id {j}: prompt_tokens do not grow by decode + append")
        P.append(p), D.append(d), A.append(a), Z.append(z)
    return tuple(P), tuple(D), tuple(A), tuple(Z)


def load_replay_table(rp: ReplayCfg) -> ReplayTable:
    """The table of ``workload.replay``, refused (ValueError) unless its bytes hash to ``replay.sha256``. The file is read and hashed
    on every call; only the parse is cached (per path and verified hash)."""
    path = replay_table_path(rp.table)
    if not path.is_file():
        raise FileNotFoundError(f"workload.replay.table not found: {path}")
    data = path.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != rp.sha256:
        raise ValueError(f"workload.replay.table {path}: sha256 {got} differs from workload.replay.sha256 {rp.sha256}; refusing the table")
    key = (str(path), got)
    tab = _REPLAY_CACHE.get(key)
    if tab is not None:
        return tab
    P, D, A, Z = parse_replay_table(data, str(path))
    tab = ReplayTable(path=str(path), sha256=got, prompt=P, decode=D, append=A, tool=Z)
    _REPLAY_CACHE[key] = tab
    return tab


def replay_table_of(wl: WorkloadCfg) -> Optional[ReplayTable]:
    """The loaded table of a replay workload; None for the law."""
    if wl.kind != "replay":
        return None
    assert wl.replay is not None
    return load_replay_table(wl.replay)


def replay_draw(seed: int, origin: str, idx: int, n_traj: int) -> int:
    """Trajectory replayed by session (origin, idx): rng.integers(0, n_traj) with rng = make_rng(seed, S_SPEC, origin, idx), with
    replacement. Depends only on (seed, origin, idx), so arms with the same seed share every session (common random numbers)."""
    return int(make_rng(seed, S_SPEC, ORIGIN_CODE[origin], idx).integers(0, n_traj))


# ---------------------------------------------------------------- session classes (workload.classes)
CLASS_STREAM = "make_rng(seed, 8, origin, idx).random(); class = first k with u < cumsum(shares)[k]"


@dataclass(frozen=True)
class SessionClass:
    """One resolved class of ``workload.classes``: ``wl`` is the workload with the class's law fields (law classes; the top-level
    workload for replay classes), ``table`` the loaded table (replay classes; None for law classes)."""
    name: str
    share: float
    kind: str
    wl: WorkloadCfg
    table: Optional[ReplayTable] = None

    @property
    def mean_turns(self) -> float:
        return self.table.mean_turns if self.table is not None else _law_mean_turns(self.wl)


def class_workload(wl: WorkloadCfg, law: Dict[str, Any]) -> WorkloadCfg:
    """The workload of a law class: the top-level workload with the class's law fields replaced (no classes, no burst class)."""
    return dataclasses.replace(wl, classes=[], burst_class=None, **dict(law))


def resolve_classes(wl: WorkloadCfg) -> Optional[List[SessionClass]]:
    """The resolved classes of ``workload.classes`` (replay tables loaded and hash-checked); None without classes."""
    if not wl.classes:
        return None
    out = []
    for c in wl.classes:
        if c.kind == "replay":
            assert c.replay is not None
            out.append(SessionClass(name=c.name, share=float(c.share), kind="replay", wl=class_workload(wl, {}),
                                    table=load_replay_table(c.replay)))
        else:
            out.append(SessionClass(name=c.name, share=float(c.share), kind="law", wl=class_workload(wl, c.law)))
    return out


def class_meta(wl: WorkloadCfg, classes: Sequence[SessionClass]) -> List[Dict[str, Any]]:
    """meta.json ``classes``: per class name, share, kind, mean_turns and the effective law fields (law) or the table, its sha256
    and its trajectory count (replay)."""
    out: List[Dict[str, Any]] = []
    for cfg_c, c in zip(wl.classes, classes):
        d: Dict[str, Any] = {"name": c.name, "share": c.share, "kind": c.kind}
        if c.table is None:
            d["law"] = {k: getattr(c.wl, k) for k in CLASS_LAW_KEYS}
        else:
            assert cfg_c.replay is not None
            d.update(table=cfg_c.replay.table, table_resolved=c.table.path, sha256=c.table.sha256, n_trajectories=c.table.n_traj,
                     mean_planned_prompt_tokens_per_session=c.table.mean_prompt_tokens,
                     max_prompt_tokens=c.table.max_prompt_tokens)
        d["mean_turns"] = c.mean_turns
        out.append(d)
    return out


def class_draw(seed: int, origin: str, idx: int, shares: Sequence[float]) -> int:
    """Class index of session (origin, idx): the first k with u < cumsum(shares)[k], u = make_rng(seed, S_CLASS, origin, idx).random()
    (the last class when rounding leaves u above the last partial sum). Depends only on (seed, origin, idx)."""
    u = float(make_rng(seed, S_CLASS, ORIGIN_CODE[origin], idx).random())
    acc = 0.0
    for k, s in enumerate(shares):
        acc += float(s)
        if u < acc:
            return k
    return len(shares) - 1


def session_class_of(seed: int, origin: str, idx: int, wl: WorkloadCfg, classes: Sequence[SessionClass]) -> SessionClass:
    """The class of session (origin, idx): ``workload.burst_class`` for a burst session when set (no draw), else class_draw."""
    if origin == "burst" and wl.burst_class is not None:
        for c in classes:
            if c.name == wl.burst_class:
                return c
        raise ValueError(f"workload.burst_class {wl.burst_class!r} names no class")
    return classes[class_draw(seed, origin, idx, [c.share for c in classes])]


def _class_plan(seed: int, wl: WorkloadCfg, sid: int, origin: str, idx: int, arrival_s: float,
                classes: Sequence[SessionClass]) -> "SessionPlan":
    c = session_class_of(seed, origin, idx, wl, classes)
    if c.table is not None:
        tab = c.table
        j = replay_draw(seed, origin, idx, tab.n_traj)
        return SessionPlan(sid=sid, origin=origin, idx=idx, arrival_s=arrival_s, n_turns=len(tab.prompt[j]),
                           tool_times_s=tab.tool[j], traj_id=j, prompt_tokens=tab.prompt[j], decode_tokens=tab.decode[j],
                           append_tokens=tab.append[j], session_class=c.name)
    w = c.wl
    n_turns, tools = session_spec(seed, origin, idx, w)
    return SessionPlan(sid=sid, origin=origin, idx=idx, arrival_s=arrival_s, n_turns=n_turns, tool_times_s=tools,
                       prompt_tokens=tuple(prompt_len(w, t) for t in range(1, n_turns + 1)),
                       decode_tokens=(int(w.decode_tokens),) * n_turns,
                       append_tokens=(int(w.new_prompt_tokens),) * (n_turns - 1), session_class=c.name)


# ---------------------------------------------------------------- per-session spec
def draw_tool_times(rng: np.random.Generator, n: int, dist: str, mean: float, cv: float) -> np.ndarray:
    if n <= 0:
        return np.zeros(0)
    if dist == "exp":
        return rng.exponential(mean, size=n)
    if dist == "lognormal":
        s2 = np.log1p(cv * cv)
        return rng.lognormal(np.log(mean) - 0.5 * s2, np.sqrt(s2), size=n)
    if dist == "const":
        return np.full(n, float(mean))
    raise ValueError(f"unknown tool_time_dist {dist!r}")


def session_spec(seed: int, origin: str, idx: int, wl: WorkloadCfg) -> Tuple[int, Tuple[float, ...]]:
    """(n_turns, tool_times) of session ``(origin, idx)``. T ~ min(Geometric(1/mean_turns), max_turns). Replay: the turn count and
    tool times of the trajectory the session replays (replay_draw)."""
    tab = replay_table_of(wl)
    if tab is not None:
        j = replay_draw(seed, origin, idx, tab.n_traj)
        return len(tab.prompt[j]), tab.tool[j]
    rng = make_rng(seed, S_SPEC, ORIGIN_CODE[origin], idx)
    t = min(int(rng.geometric(1.0 / wl.mean_turns)), wl.max_turns)
    tools = draw_tool_times(rng, t - 1, wl.tool_time_dist, wl.tool_time_mean_s, wl.tool_time_cv)
    return t, tuple(float(x) for x in tools)


def _law_mean_turns(wl: WorkloadCfg) -> float:
    p = 1.0 / wl.mean_turns
    return (1.0 - (1.0 - p) ** wl.max_turns) / p


def effective_mean_turns(wl: WorkloadCfg) -> float:
    """E[min(Geometric(1/mean_turns), max_turns)] (same formula as the simulator). Replay: the mean turn count of the (truncated)
    table, so every consumer (rate conversion turns/s / E[T], throughput, plan checks) uses the replay E[T]. Classes:
    sum_k share_k E[T_k] (the base sessions' mixture; a burst_class does not enter)."""
    if wl.classes:
        cls = resolve_classes(wl)
        assert cls is not None
        return float(sum(c.share * c.mean_turns for c in cls))
    tab = replay_table_of(wl)
    if tab is not None:
        return tab.mean_turns
    return _law_mean_turns(wl)


# ---------------------------------------------------------------- per-session treatment (workload.treatment)
def assign_uniform(seed: int, origin: str, idx: int) -> float:
    """The assignment uniform of session ``(origin, idx)``: a function of the run seed and the session's identity only (not of
    the content salt, the rate, the schedule or the other sessions), so runs with one seed share it and the treated set
    ``{u < p}`` grows with p."""
    return float(make_rng(seed, S_ASSIGN, ORIGIN_CODE[origin], idx).random())


def session_spec_capped(seed: int, origin: str, idx: int, wl: WorkloadCfg, cap: int) -> Tuple[int, int, Tuple[float, ...]]:
    """(raw, n_turns, tool_times) of session ``(origin, idx)`` under turn cap ``cap``: raw ~ Geometric(1/mean_turns) and
    n_turns = min(raw, cap), from the session's spec stream exactly as :func:`session_spec` draws them (with
    ``cap = wl.max_turns`` the last two equal its result). The tool times are the first n_turns - 1 draws of that stream after
    the turn count, so under two caps the shorter session's tool times are a prefix of the longer one's."""
    rng = make_rng(seed, S_SPEC, ORIGIN_CODE[origin], idx)
    raw = int(rng.geometric(1.0 / wl.mean_turns))
    t = min(raw, int(cap))
    tools = draw_tool_times(rng, t - 1, wl.tool_time_dist, wl.tool_time_mean_s, wl.tool_time_cv)
    return raw, t, tuple(float(x) for x in tools)


def plan_session(seed: int, wl: WorkloadCfg, sid: int, origin: str, idx: int, arrival_s: float,
                 tab: Optional[ReplayTable] = None, classes: Optional[Sequence[SessionClass]] = None) -> "SessionPlan":
    """The plan of one session arriving at ``arrival_s``. Without ``workload.treatment``, classes or replay: its spec under
    ``wl.max_turns`` and no arm fields (the plan of the client before the options). With treatment: the arm is decided by the
    session's assignment uniform against p(arrival_s), and the spec is drawn under that arm's cap. With classes: the session's
    class (S_CLASS draw or burst_class) and its spec within the class. Replay: the trajectory of the table. ``tab`` and
    ``classes`` are the replay table and the resolved classes already loaded by the caller (loaded here when not given)."""
    tr = wl.treatment
    if tr is None:
        if wl.classes:
            if classes is None:
                classes = resolve_classes(wl)
            assert classes is not None
            return _class_plan(seed, wl, sid, origin, idx, arrival_s, classes)
        if wl.kind == "replay":
            if tab is None:
                tab = replay_table_of(wl)
            assert tab is not None
            j = replay_draw(seed, origin, idx, tab.n_traj)
            return SessionPlan(sid=sid, origin=origin, idx=idx, arrival_s=arrival_s, n_turns=len(tab.prompt[j]),
                               tool_times_s=tab.tool[j], traj_id=j, prompt_tokens=tab.prompt[j], decode_tokens=tab.decode[j],
                               append_tokens=tab.append[j])
        n_turns, tools = session_spec(seed, origin, idx, wl)
        return SessionPlan(sid=sid, origin=origin, idx=idx, arrival_s=arrival_s, n_turns=n_turns, tool_times_s=tools)
    u = assign_uniform(seed, origin, idx)
    treated = u < treatment_p(treatment_schedule(tr), arrival_s)
    raw, n_turns, tools = session_spec_capped(seed, origin, idx, wl, tr.max_turns if treated else wl.max_turns)
    return SessionPlan(sid=sid, origin=origin, idx=idx, arrival_s=arrival_s, n_turns=n_turns, tool_times_s=tools,
                       arm=ARM_TREATED if treated else ARM_CONTROL, assign_u=u, n_turns_raw=raw)


def arm_caps(wl: WorkloadCfg) -> Dict[str, int]:
    """Turn cap per arm of a workload with ``workload.treatment``."""
    assert wl.treatment is not None
    return {ARM_CONTROL: int(wl.max_turns), ARM_TREATED: int(wl.treatment.max_turns)}


def treatment_plan_stats(plan: Sequence["SessionPlan"], wl: WorkloadCfg) -> Dict[str, Any]:
    """Planned counts of a plan built with ``workload.treatment``: per arm (sessions, turns, sessions cut by the arm's cap, the
    law's expected turns), per schedule step (sessions arriving in [t_start_s, next start) and how many of them are treated),
    and what the treatment changes against the all-control plan of the same seed (treated sessions whose turn count differs
    from the control cap's, and the turns that adds; negative when the treated cap is the smaller one)."""
    assert wl.treatment is not None
    caps = arm_caps(wl)
    p_geo = 1.0 / wl.mean_turns
    arms: Dict[str, Any] = {}
    for arm, cap in caps.items():
        ss = [sp for sp in plan if sp.arm == arm]
        arms[arm] = {"max_turns": cap, "n_sessions": len(ss), "n_turns_total": int(sum(sp.n_turns for sp in ss)),
                     "n_sessions_cut_by_cap": sum(1 for sp in ss if sp.n_turns_raw > cap),
                     "expected_turns_per_session": (1.0 - (1.0 - p_geo) ** cap) / p_geo}
    sched = treatment_schedule(wl.treatment)
    steps: List[Dict[str, Any]] = []
    for i, (t0, p) in enumerate(sched):
        t1 = sched[i + 1][0] if i + 1 < len(sched) else None
        ss = [sp for sp in plan if sp.arrival_s >= t0 and (t1 is None or sp.arrival_s < t1)]
        steps.append({"t_start_s": t0, "t_end_s": t1, "p": p, "n_sessions": len(ss),
                      "n_treated": sum(1 for sp in ss if sp.arm == ARM_TREATED)})
    trt = [sp for sp in plan if sp.arm == ARM_TREATED]
    ctl_turns = [min(sp.n_turns_raw, caps[ARM_CONTROL]) for sp in trt]
    return {"arms": arms, "steps": steps,
            "n_treated_sessions_changed": sum(1 for sp, c in zip(trt, ctl_turns) if sp.n_turns != c),
            "n_turns_added_by_treatment": int(sum(sp.n_turns - c for sp, c in zip(trt, ctl_turns)))}


def prompt_len(wl: WorkloadCfg, turn: int) -> int:
    """Prompt context P_t (tokens) at 1-based turn t:  L0 + (t-1)(Delta+d). The law only (a replay or class session's prompt
    lengths are in its plan: session_prompt_len)."""
    return wl.initial_context_tokens + (turn - 1) * (wl.new_prompt_tokens + wl.decode_tokens)


def session_prompt_len(wl: WorkloadCfg, sp: SessionPlan, turn: int) -> int:
    """Prompt length of 1-based turn ``turn`` of session ``sp``: the plan's own length for a replay or class session, else prompt_len."""
    if sp.prompt_tokens is not None:
        return int(sp.prompt_tokens[turn - 1])
    return prompt_len(wl, turn)


def session_decode_len(wl: WorkloadCfg, sp: SessionPlan, turn: int) -> int:
    """max_tokens of 1-based turn ``turn``: the plan's own value for a replay or class session, else workload.decode_tokens."""
    if sp.decode_tokens is not None:
        return int(sp.decode_tokens[turn - 1])
    return wl.decode_tokens


# ---------------------------------------------------------------- arrivals
def poisson_times(rng: np.random.Generator, rate: float, t0: float, t1: float) -> np.ndarray:
    """Homogeneous Poisson on [t0, t1): N ~ Poisson(rate*dt), then sorted uniforms (exact)."""
    if rate <= 0 or t1 <= t0:
        return np.zeros(0)
    n = int(rng.poisson(rate * (t1 - t0)))
    return np.sort(rng.uniform(t0, t1, size=n))


def ramp_rate(t: np.ndarray, knots: Sequence[Tuple[float, float]]) -> np.ndarray:
    """Piecewise-linear rate through ``knots`` = [(t_s, rate)], constant outside the knot range."""
    ts = np.array([k[0] for k in knots], dtype=float)
    rs = np.array([k[1] for k in knots], dtype=float)
    return np.interp(np.asarray(t, dtype=float), ts, rs)


def ramp_times(rng_cand: np.random.Generator, rng_keep: np.random.Generator,
               knots: Sequence[Tuple[float, float]], horizon: float) -> np.ndarray:
    """Non-homogeneous Poisson with the piecewise-linear ramp rate on [0, horizon) via thinning."""
    rate_max = max(r for _, r in knots)
    cand = poisson_times(rng_cand, rate_max, 0.0, horizon)
    if len(cand) == 0:
        return cand
    keep = rng_keep.random(cand.shape[0]) < ramp_rate(cand, knots) / rate_max
    return cand[keep]


def burst_times(seed: int, n: int, t0: float, width: float) -> np.ndarray:
    """``n`` burst start times uniform on [t0, t0+width), sorted."""
    rng = make_rng(seed, S_BURST)
    return np.sort(rng.uniform(t0, t0 + width, size=n)) if width > 0 else np.full(n, float(t0))


def batch_times(n: int, t0: float, width: float) -> np.ndarray:
    """``n`` arrival times evenly spaced in [t0, t0 + width): t0 + i * width / n (all at t0 when width is 0)."""
    return float(t0) + np.arange(int(n), dtype=float) * (float(width) / int(n))


def build_open_plan(seed: int, wl: WorkloadCfg, arr: ArrivalsCfg, duration_s: float,
                    rate: Optional[float], ramp_knots: Sequence[Tuple[float, float]]) -> List[SessionPlan]:
    """All sessions of an open-loop run (constant or ramp arrivals, plus an optional burst; or, for kind batch, exactly the
    batch), sorted by arrival. Session ids are ranks in arrival order (stable: base before burst on ties). A session's spec
    depends only on (seed, origin, idx), never on the gate or on the other sessions, so two runs with the same seed have
    identical plans whatever their gate settings (common random numbers)."""
    if arr.kind == "batch":
        if arr.batch is None:
            raise ValueError("arrivals.kind=batch needs arrivals.batch")
        base = batch_times(arr.batch.n, arr.batch.t_s, arr.batch.width_s)
    elif arr.kind == "constant":
        if rate is None:
            raise ValueError("constant arrivals need a rate (arrivals.rate or rate_mult*lambda_ref)")
        base = poisson_times(make_rng(seed, S_ARRIVALS), rate, 0.0, duration_s)
    elif arr.kind == "ramp":
        base = ramp_times(make_rng(seed, S_ARRIVALS), make_rng(seed, S_THIN), ramp_knots, duration_s)
    else:
        raise ValueError(f"build_open_plan does not handle kind={arr.kind!r}")
    parts: List[Tuple[str, int, float]] = [("base", i, float(t)) for i, t in enumerate(base)]
    if arr.burst is not None and arr.burst.n > 0:
        bt = burst_times(seed, arr.burst.n, arr.burst.t_s, arr.burst.width_s)
        parts += [("burst", i, float(t)) for i, t in enumerate(bt)]
    parts.sort(key=lambda p: p[2])          # python sort is stable: base precedes burst on ties
    tab = replay_table_of(wl)                   # None for the law
    classes = resolve_classes(wl)               # None without workload.classes
    return [plan_session(seed, wl, sid, origin, idx, t, tab, classes) for sid, (origin, idx, t) in enumerate(parts)]


def make_closed_session(seed: int, wl: WorkloadCfg, sid: int, idx: int, arrival_s: float,
                        tab: Optional[ReplayTable] = None, classes: Optional[Sequence[SessionClass]] = None) -> SessionPlan:
    """Session ``idx`` of a closed-population run (the first ``closed_n`` start at t=0, replacements later). With
    ``workload.treatment`` its arm is decided at ``arrival_s``, the time it starts. ``tab`` / ``classes``: the replay table / the
    resolved classes already loaded by the caller (loaded here when not given)."""
    return plan_session(seed, wl, sid, "closed", idx, arrival_s, tab, classes)


# ---------------------------------------------------------------- stationary closed start (arrivals.closed_start=stationary)
def stationary_turn_law(wl: WorkloadCfg) -> np.ndarray:
    """pi(a), a = 1 .. max_turns: the share of requests at turn a in a closed population whose slots renew sessions of length
    T = min(Geometric(1/mean_turns), max_turns), pi(a) = P(T >= a) / E[T] = (1 - p)^(a - 1) / E[T] (renewal reward). The law
    workload only (the config check refuses the option with replay and classes)."""
    p = 1.0 / wl.mean_turns
    a = np.arange(1, int(wl.max_turns) + 1, dtype=float)
    w = (1.0 - p) ** (a - 1.0)
    return w / effective_mean_turns(wl)


def stationary_start_spec(seed: int, idx: int, wl: WorkloadCfg) -> Tuple[int, int, Tuple[float, ...]]:
    """(start_turn a, n_turns T, tool_times) of slot ``idx``'s first session under the stationary start. From the stream
    (S_START, closed, idx) only, in this order: one uniform u (a = the smallest a with u < F(a), F the cumulative of
    :func:`stationary_turn_law`, F(max_turns) set to 1); one G ~ Geometric(1/mean_turns), T = min(a - 1 + G, max_turns) (the law of T
    given T >= a: the geometric part is memoryless, the cap is applied after); then T - a tool times for turns a .. T - 1. The tool
    times are returned indexed as in :class:`SessionPlan` (entry t - 1 after turn t), with entries 0 .. a - 2 set to 0.0."""
    rng = make_rng(seed, S_START, ORIGIN_CODE["closed"], idx)
    cdf = np.cumsum(stationary_turn_law(wl))
    cdf[-1] = 1.0
    u = float(rng.random())
    a = int(np.searchsorted(cdf, u, side="right")) + 1
    a = min(a, int(wl.max_turns))
    g = int(rng.geometric(1.0 / wl.mean_turns))
    t = min(a - 1 + g, int(wl.max_turns))
    tools = draw_tool_times(rng, t - a, wl.tool_time_dist, wl.tool_time_mean_s, wl.tool_time_cv)
    return a, t, tuple([0.0] * (a - 1) + [float(x) for x in tools])


def stationary_start_turns(seed: int, n: int, wl: WorkloadCfg) -> List[int]:
    """The starting turns of slots 0 .. n - 1 (what a scorer recomputes from a run's seed)."""
    return [stationary_start_spec(seed, i, wl)[0] for i in range(int(n))]


def make_closed_session_stationary(seed: int, wl: WorkloadCfg, sid: int, idx: int, arrival_s: float) -> SessionPlan:
    """Slot ``idx``'s first session under arrivals.closed_start=stationary (idx < closed_n). Replacement sessions (idx >=
    closed_n) are made by :func:`make_closed_session` and start at turn 1, exactly as without the option."""
    a, t, tools = stationary_start_spec(seed, idx, wl)
    return SessionPlan(sid=sid, origin="closed", idx=idx, arrival_s=arrival_s, n_turns=t, tool_times_s=tools, start_turn=a)


# ---------------------------------------------------------------- synthetic content
# Distinct common English words (count is len(WORDS), tested for uniqueness), intended to be ~one token each (with a leading space) in common BPE
# vocabularies. NOT verified against the Qwen tokenizer offline: text mode reports the server's prompt_tokens.
WORDS: Tuple[str, ...] = tuple("""
the of and to in is it you that he was for on are with as his they be at one have this from or had by hot but some
what there we can out other were all your when up use word how said an each she which do their time if will way
about many then them would write like so these her long make thing see him two has look more day could go come did
number sound no most people my over know water than call first who may down side been now find any new work part take
get place made live where after back little only round man year came show every good me give our under name very
through just form much great think say help low line before turn cause same mean differ move right boy old too does
tell sentence set three want air well also play small end put home read hand port large spell add even land here must
big high such follow act why ask men change went light kind off need house picture try us again animal point mother
world near build self earth father head stand own page should country found answer school grow study still learn
plant cover food sun four between state keep eye never last let thought city tree cross farm hard start might story saw
far sea draw left late run while press close night real life few north open seem together next white children begin
got walk example ease paper group always music those both mark often letter until mile river car feet care second book
carry took science eat room friend began idea fish mountain stop once base hear horse cut sure watch color face wood main
""".split())


def _words_text(rng: np.random.Generator, n_words: int) -> str:
    idx = rng.integers(0, len(WORDS), size=n_words)
    return "".join(" " + WORDS[i] for i in idx)


class ContentGen:
    """Deterministic synthetic text/tokens per (seed, origin, idx, turn[, content_salt])."""

    def __init__(self, seed: int, wl: WorkloadCfg):
        self.seed = int(seed)
        self.wl = wl

    def _n(self, tokens: int) -> int:
        return max(1, int(round(tokens * self.wl.text_words_per_token)))

    def _fresh(self, stream: int, origin: str, idx: int, turn: int, n_tokens: int) -> Context:
        key = (stream, ORIGIN_CODE[origin], idx, turn)
        if self.wl.content_salt:                       # salt 0 keeps the unsalted streams (legacy / common content)
            key += (int(self.wl.content_salt),)
        rng = make_rng(self.seed, *key)
        if self.wl.prompt_mode == "tokens":
            return rng.integers(self.wl.token_id_low, self.wl.token_id_high, size=n_tokens, dtype=np.int32)
        return _words_text(rng, self._n(n_tokens))

    def initial(self, sp: SessionPlan) -> Context:
        """Turn-1 prompt context: L0 tokens (a replay or class session: its prompt_0), unique to the session."""
        n = self.wl.initial_context_tokens if sp.prompt_tokens is None else int(sp.prompt_tokens[0])
        return self._fresh(S_CONTENT, sp.origin, sp.idx, 1, n)

    def start_context(self, sp: SessionPlan) -> Context:
        """arrivals.closed_start=stationary: the synthetic context of a session whose first request is turn a = sp.start_turn > 1:
        exactly prompt_len(a) = L0 + (a - 1)(Delta + d) fresh tokens from the stream (S_START, origin, idx, 1 [, content_salt]),
        sharing no prefix with any other session. Later turns append the output and delta(sp, turn) as for any session."""
        return self._fresh(S_START, sp.origin, sp.idx, 1, prompt_len(self.wl, sp.start_turn))

    def delta(self, sp: SessionPlan, turn: int) -> Context:
        """New content appended at turn ``turn`` >= 2: Delta tokens (a replay or class session: the append after turn ``turn`` - 1)."""
        n = self.wl.new_prompt_tokens if sp.append_tokens is None else int(sp.append_tokens[turn - 2])
        return self._fresh(S_CONTENT, sp.origin, sp.idx, turn, n)

    def synthetic_output(self, sp: SessionPlan, turn: int) -> Context:
        """Stand-in for the model's output when the server returns no token ids (tokens mode): d tokens (replay or class: the
        decode of the turn)."""
        n = self.wl.decode_tokens if sp.decode_tokens is None else int(sp.decode_tokens[turn - 1])
        return self._fresh(S_SYNTH_OUT, sp.origin, sp.idx, turn, n)

    def remap(self, sp: SessionPlan, reset_k: int, ctx: Context) -> Context:
        """Context after the ``reset_k``-th cache-invalidation event (workload.context_reset): fresh random token ids (words in
        text mode) of exactly the length of ``ctx``, from the per-session-and-reset stream (S_RESET, origin, idx, reset_k
        [, content_salt]). Replaces the WHOLE context (earlier prompt, server outputs and the new delta alike), so the prompt
        shares no prefix with anything cached; its length, and so every per-turn token count, is unchanged."""
        n = context_len(ctx)
        key = (S_RESET, ORIGIN_CODE[sp.origin], sp.idx, int(reset_k))
        if self.wl.content_salt:
            key += (int(self.wl.content_salt),)
        rng = make_rng(self.seed, *key)
        if self.wl.prompt_mode == "tokens":
            return rng.integers(self.wl.token_id_low, self.wl.token_id_high, size=n, dtype=np.int32)
        return _words_text(rng, n)


def extend_context(ctx: Context, more: Context) -> Context:
    if isinstance(ctx, str):
        assert isinstance(more, str)
        return ctx + more
    assert not isinstance(more, str)
    return np.concatenate([ctx, np.asarray(more, dtype=np.int32)])


def context_len(ctx: Context) -> int:
    """Length in tokens (tokens mode) or whitespace-separated words (text mode)."""
    return len(ctx.split()) if isinstance(ctx, str) else int(ctx.shape[0])

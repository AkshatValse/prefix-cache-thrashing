"""Open-loop multi-turn agent session load generator.

Open loop: sessions start at their planned arrival times regardless of how the server is doing (or, in
``closed`` mode, a fixed population is maintained for throughput calibration). Within a session the agent is a
closed loop: turn ``t+1`` is sent after the response to turn ``t`` plus a tool time ``Z_t``. Each request is
``POST /v1/completions`` with a prompt (token-id list or text), ``max_tokens=d`` and ``ignore_eos=true`` (via
``server.extra_body``), non-streaming.

Time convention. All logged times are seconds since run start on the event loop's monotonic clock.
``t_headers`` is when the response headers arrived; since streaming is off, servers typically send headers
together with the body, so ``t_headers`` is close to ``t_complete`` and is NOT a time-to-first-token.

Safety (a real engine under overload queues without bound): the run aborts, cancelling all in-flight
requests (which are logged with ``status=cancelled``), when more than ``run.max_inflight`` requests are
outstanding or ``run.max_errors`` requests failed. The abort reason and time are written to ``meta.json``.
SIGTERM / SIGINT abort the same way (reason ``signal_SIGTERM`` ...), so a job killed at its wall limit still
writes ``sessions.csv`` and a finished ``meta.json``.

Failed requests keep ``status=error`` and carry ``error_kind``: ``http`` (non-200), ``transport`` (connection
reset / server disconnected / payload error), ``timeout``, ``parse``, ``no_output`` or ``other``; counts per kind
are in ``meta.json`` (``outcome.errors_by_kind``). Connections are not reused by default
(``server.force_close_connections``): reuse races the server's keep-alive timeout.

Client-side session gate (``gate.n_cap``, the CAPPED arm). Sessions still arrive on the open-loop schedule, but at
most ``n_cap`` of them are admitted (= active: admitted and not yet ended); the rest wait in a FIFO queue between
arrival and their first request (:mod:`agentload.gate`). ``sessions.csv`` carries ``t_admit`` and ``gate_wait_s`` for
every session (0.0 without a gate); a session cancelled while still queued has an empty ``t_admit`` and
``gate_censored=1`` (its ``gate_wait_s`` is the wait up to the cancel). The first request's ``sched_delay_s`` is
measured from the admission time when the session waited (the wait is reported separately).

Rescue gate (``gate.mode: rescue``, the RESCUE arm; see :class:`agentload.config.GateCfg`). The run is uncapped until
``gate.t_on_s``: no session ever waits and :meth:`SessionGate.checkpoint` returns without suspending, so the client is
byte-identical to the BURST arm up to then (same plan, same event order). A control task engages the cap ``n_cap`` at
``t_on_s`` and releases it when both gate queues have stayed empty for ``release_hold_s`` (checked every
``release_check_s`` from ``t_on_s + min_on_s``). With ``pause_at_turns`` the session calls the checkpoint before each turn
>= 2, after its tool time: over the cap it pauses (gives up its slot) until a slot is handed back. Each request row
carries ``t_ready`` (when the turn was ready to send: the planned time of turn 1, the end of the tool time otherwise) and
``pause_s`` (the pause before it, 0.0 if none); ``sched_delay_s`` of a paused turn is measured from the resume, as for a
gated first turn. ``sessions.csv`` carries ``n_pauses``, ``pause_s_total`` (a pause still open at the end is counted up
to ``t_end``) and ``pause_censored`` (1: the session ended while paused). ``gate_events.csv`` lists engage, pause,
resume, release and censored-pause events with the cap, active, waiting and paused counts after each; the gauges
``agentload:paused_sessions`` and ``agentload:gate_cap`` (NaN = no cap) are logged. These files and gauges exist only
for a rescue run; the request and session columns exist in every run (0 / empty without a rescue gate).

Tool-latency spike (``workload.tool_slowdown``, plan N3 TOOLSLOW; see :class:`agentload.config.WorkloadCfg`). A tool call
whose sleep starts (the previous turn's response completed) at t in [t_s, t_s + width_s) sleeps its drawn tool time plus
``add_s``. Each tool call of such a run is logged in ``tool_calls.csv`` (sid, origin, idx, turn = the turn whose response
started it, t_start, tool_s drawn, add_s applied, t_ready = when the next turn became ready); ``meta.json`` gets a
``tool_slowdown`` block and ``outcome.tool_slowdown`` counts. Without the option none of this exists and the client's
event order, files and meta keys are those of the client before the option.

Synchronous batch (``arrivals.kind: batch``, exploratory X1). Exactly ``arrivals.batch.n`` sessions, arrival times evenly spaced in
[t_s, t_s + width_s), nothing else; per-session specs and content come from the same seeded per-session streams as every other
kind, so runs with the same seed and different gate settings have identical plans. ``run.end_when_drained`` ends a run with a
finite plan the moment no session is alive (pending, gated, in a request or in a tool call) and no arrival remains; the instant is
``drained_at_s`` in meta.json (top level and ``outcome``; null when ``duration_s`` was hit first). Without the option nothing changes.

Cache-invalidation events (``workload.context_reset``, exploratory X2 "weight updates"; see :class:`agentload.config.ContextResetCfg`).
At each reset time t_r the client (a) sends no NEW request while the update runs and (b) marks every live session (gated, in a request, in a tool call, ready) so that its NEXT prompt is built from fresh random
token ids of exactly the same length (:meth:`ContentGen.remap`: the whole context, earlier outputs included). (a) depends on
``context_reset.in_flight``: ``drain`` (default) holds new sends from t_r, waits until no request is in flight (``drain_s``), then
keeps the engine idle for ``pause_s`` seconds; ``run_on`` only holds new sends during the clock window [t_r, t_r + pause_s) and lets
requests in flight at t_r run on (``drain_s`` 0). Each event is a row of
``context_resets.csv`` (k, t_r, t_actual_s, pause_s, sessions_reset, context_tokens_invalidated, drain_s); ``requests.csv`` gains the columns
``reset_wait_s`` (seconds the turn waited for a pause to end), ``ctx_epoch`` (remaps the session has undergone so far) and
``ctx_remapped`` (1: this very prompt is the first built after a remap, so it shares no prefix with anything cached); meta.json
gets a ``context_reset`` block and ``outcome.context_reset`` counts. Without the option none of this exists.

Per-session treatment with a schedule (``workload.treatment``, exploratory P2; see :class:`agentload.config.TreatmentCfg`). Each
session draws one assignment uniform from a stream keyed by (seed, origin, idx) only and is treated iff it is below p(t) at its
arrival time t (the planned arrival for base, burst and batch sessions; the start time for a session of a closed population);
p(t) is the piecewise-constant ``treatment.schedule``. A treated session runs under ``treatment.max_turns`` instead of
``workload.max_turns``; the two arms share the session's spec and content streams, so the shorter session is a prefix of the
longer one (turn count, tool times and prompts). The session loop itself is unchanged: it reads the plan's turn count and tool
times. The gate, the rescue gate, ``tool_slowdown`` and ``context_reset`` treat both arms alike. ``plan.csv`` and
``sessions.csv`` gain the columns ``arm`` (control | treated), ``assign_u`` and ``n_turns_raw`` (the turn draw before the arm's
cap); ``requests.csv`` is unchanged (join on ``sid``). meta.json gets a ``treatment`` block (caps, schedule, planned counts per
arm and per schedule step; ``planned`` is null for a closed population, which has no plan) and ``outcome.treatment`` (sessions
started / completed and turns completed per arm). The existing keys ``expected_turns_per_session`` and ``n_sessions_planned``
keep their meaning (the control law's mean; all sessions). Without the option none of this exists.

Stop rule (``run.stop_rule``, P2; see :class:`agentload.config.StopRuleCfg` and :mod:`agentload.stoprule`). The client keeps,
per completion bin of ``bin_s`` seconds, the follow-up turns (status ok, turn >= 2) and how many were hits (cached_tokens /
prompt_tokens > 0.5), and at each bin edge the sessions in the system as FREEZE_A.md Sec. 7.1 lines 1163-1166 count them
(planned arrivals at or before the edge minus sessions completed or failed at or before it). A watcher task looks at each bin
once, when it has closed (bin edges before ``duration_s`` only), and the rule fires at the first edge at which the stop rule of
Sec. 7.2 holds: the event of Sec. 7.1 is confirmed (with at least ``event_min_backlog`` sessions at the end of its confirmation
bin), the current run of low bins (neutral bins skipped) is at least ``k_bins``, and at least ``min_backlog`` sessions are in
the system; that edge is ``e1_final.event``'s ``t_stop``. The run then goes on for ``grace_s`` seconds (0 in a registered run)
and ends through the ordinary end-of-run path (requests in flight are cancelled and logged); it is not an abort.
``events.log`` gets one line when the rule fires. meta.json gets a ``stop_rule`` block (the parameters, and
``freeze_a_values``: whether they are those of Freeze A), ``stopped_by_rule`` and ``stopped_at_s`` at the top level (null
while the run is going; false / null when ``duration_s`` or an abort ended it) and ``outcome.stop_rule``: the same two keys,
``fired`` / ``fired_at_s`` / ``fired_bin`` / ``sessions_in_system_at_fire`` / ``sessions_live_at_fire`` (the client's own
count of sessions not yet ended, for comparison) / ``n_low_bins_at_fire`` (the current run of low bins), ``event_from_s`` /
``event_confirmed_s`` (the event of Sec. 7.1 on the client's table and the backlogs it recorded; null without one),
``trailing_low_from_s`` (the first round's reader on this table, kept for comparison), ``cached_reported``, ``error`` (a
watcher that died; the run is then not stopped and not aborted) and ``bins``, the table up to the end of the run. A rule that
never fires leaves the run as it would have been. Without the option none of this exists.

Live-context gauge (``metrics.live_context_gauge``, P2, signal 5 of FREEZE_A.md Sec. 7.11 lines 1434-1435; see
``LIVE_CONTEXT_DEFINITION`` and notes/P2_HARNESS_ROUND2_GAUGE_2026-11-13.md). The client keeps, per session that has sent a turn
and not completed or failed, the prompt tokens of its last sent turn (the client's count from the send, the server's
``prompt_tokens`` once the response gives it), and writes their sum as the client gauge ``agentload:live_context_tokens`` at
every scrape, after the other client gauges. Its cost is one dictionary write per send and per response and one removal per
session end, and a sum over the sessions in the system per scrape. meta.json gets a ``live_context_gauge`` block (series and
definition). Without the option none of this exists.

Length-and-timing replay (``workload.kind: replay``; see :mod:`agentload.workload`). Each session replays one trajectory of the
replay table: its prompt lengths, per-turn ``max_tokens`` and tool times come from its plan. plan.csv and sessions.csv gain the
column ``traj_id``; meta.json gets a ``replay`` block (table, sha256, E[T]) and ``expected_turns_per_session`` is the table's mean
turn count. Without the option none of this exists.

Session classes (``workload.classes``, FLEET; see :mod:`agentload.workload`). Each session is of one class (a law with its own
parameters, or a replay table), drawn from its own stream; its per-turn lengths and tool times come from its plan. plan.csv and
sessions.csv gain ``session_class, traj_id`` (traj_id empty for law classes), requests.csv gains ``session_class``; meta.json gets
``classes``, ``class_stream``, ``burst_class`` and ``outcome.classes``, and ``expected_turns_per_session`` is sum_k share_k E[T_k].
Without the option none of this exists.

Fleet (``fleet``, FLEET; see :class:`agentload.config.FleetCfg`, :mod:`agentload.router` and paper_icml/fleet_2026-12-03/SPEC.md
Sec. 1.3, 3). Several engines; every session has a home engine picked by the router at admission (after the global gate, if any)
and all its turns go there; ``sticky_escape`` may move the home before a turn >= 2 (after the tool time, the rescue checkpoint
and a reset pause). Under ``fleet.gate: per_engine`` the session then waits in its home engine's own FIFO gate (cap
``n_cap`` of that server); a move goes only to an engine whose gate admits at once, the slot moving with no await in between.
Each engine is preflighted (``server_models`` = {name: info}) and scraped into ``metrics_<name>.csv`` (with its client gauges,
``agentload:outstanding_prompt_tokens`` and ``agentload:expected_wait_s``); ``metrics.csv`` holds the fleet-wide client gauges
only. requests.csv gains ``engine, moved``, sessions.csv ``engine, engine_end, n_moves, gate_engine``; ``routes.csv`` logs every
admission and move; meta.json gets ``fleet`` and ``outcome.fleet``. Without the option none of this exists.

Stationary closed start (``arrivals.closed_start: stationary``, SAT; ported from sat-reg commit e6467bb0). The first ``closed_n``
sessions (one per slot, idx 0 .. n - 1, sid 0 .. n - 1) do not start at turn 1: slot i's session starts at turn a_i, drawn with
P(a) = P(T >= a) / E[T], and its first request carries a synthetic context of exactly L0 + (a_i - 1)(Delta + d) fresh tokens
(:func:`agentload.workload.stationary_start_spec`, random stream ``S_START``); from then on it runs as any session. Replacement
sessions start at turn 1 as before. ``meta.json`` gets a ``closed_start`` block with the start turns. Without the option (null, the
default) nothing changes. A closed population runs on the single-server path only (fleet refuses arrivals.kind=closed).

Time zero. ``meta.json`` records ``t0_unix`` (wall clock, ``time.time()``) taken at the instant the monotonic run
clock starts, so ``wall time = t0_unix + t_s`` aligns these logs with server.log, gpu_util.csv and SLURM logs.
"""
from __future__ import annotations

import asyncio
import bisect
import csv
import hashlib
import json
import math
import signal
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO, Tuple, Union

import aiohttp
import numpy as np
import yaml

from .config import (Config, context_reset_times, gate_rescue_params, resolve_fleet_value, resolve_lambda_ref, resolve_n_cap,
                     resolve_rate, resolve_ramp, resolve_uncached_tokens_ref, stop_rule_freeze_a_deviations, stop_rule_params,
                     tool_slowdown_add_s, treatment_schedule)
from .gate import SessionGate
from .parse import extract_output_ids, extract_output_text, extract_usage
from .poller import MetricsPoller
from .router import ROUTE_STREAM, Engine, make_router
from .runmeta import build_meta, git_info, new_result_dir, write_meta
from .stoprule import HIT_ABOVE, PARTIAL_S, StopRuleState, trailing_low_start
from .workload import (CLASS_STREAM, S_ASSIGN, S_START, ContentGen, Context, SessionPlan, arm_caps, build_open_plan, class_meta,
                       context_len, effective_mean_turns, extend_context, make_closed_session, make_closed_session_stationary,
                       replay_table_of, resolve_classes, session_decode_len, stationary_turn_law, treatment_plan_stats)

LIVE_CONTEXT_SERIES = "agentload:live_context_tokens"
LIVE_CONTEXT_DEFINITION = (
    "reading (a) of plan decision D4 (FREEZE_A.md Sec. 7.11 lines 1434-1435 leave 'current context length' undefined): at each "
    "scrape, the sum over the sessions in the system (arrived, not completed or failed; cancelled sessions stay in) of the "
    "prompt tokens of the session's last sent turn: from the send the client's count (prompt_tokens_client), replaced by "
    "the server's prompt_tokens when the response gives it; 0 for a session that has not sent its first turn; a planned "
    "session that has not arrived contributes nothing. Computed with the other client gauges, after the scrape's response "
    "(t_s + scrape_latency_s)")

REQ_FIELDS = ["req_id", "sid", "origin", "turn", "n_turns", "t_planned", "t_send", "t_headers", "t_complete",
              "latency_s", "sched_delay_s", "status", "http_status", "error", "prompt_tokens_client",
              "prompt_tokens", "completion_tokens", "cached_tokens", "cached_source", "output_ids_source",
              "prompt_hash", "raw_usage_json", "error_kind", "t_ready", "pause_s"]
SESSION_FIELDS = ["sid", "origin", "idx", "arrival_s", "n_turns", "t_first_send", "t_end", "turns_completed",
                  "status", "t_admit", "gate_wait_s", "gate_censored", "n_pauses", "pause_s_total", "pause_censored"]
GATE_EVENT_FIELDS = ["t_s", "event", "sid", "cap", "active", "waiting", "paused", "pause_s"]
# outcome.gate of a static / uncapped run: exactly the keys the client wrote before the rescue arm existed
STATIC_GATE_OUTCOME_KEYS = ("n_cap", "n_admitted", "n_waited", "max_active_seen", "max_waiting_seen", "wait_s_max",
                            "wait_s_mean", "n_still_waiting_at_end")
PLAN_FIELDS = ["sid", "origin", "idx", "arrival_s", "n_turns", "tool_time_total_s"]
# tool_calls.csv: one row per tool call of a run with workload.tool_slowdown (the file exists only for such runs)
TOOL_CALL_FIELDS = ["sid", "origin", "idx", "turn", "t_start", "tool_s", "add_s", "t_ready"]
# requests.csv gains these columns, and context_resets.csv exists, only for a run with workload.context_reset
RESET_REQ_FIELDS = ["reset_wait_s", "ctx_epoch", "ctx_remapped"]
RESET_EVENT_FIELDS = ["k", "t_r", "t_actual_s", "pause_s", "sessions_reset", "context_tokens_invalidated", "drain_s"]
# plan.csv and sessions.csv gain these columns (appended) only for a run with workload.treatment
TREATMENT_FIELDS = ["arm", "assign_u", "n_turns_raw"]
# workload.kind=replay only: plan.csv and sessions.csv gain the replayed trajectory (the default files are unchanged)
REPLAY_PLAN_FIELDS = ["traj_id"]
# workload.classes only: plan.csv and sessions.csv gain these (traj_id empty for law classes), requests.csv gains CLASS_REQ_FIELDS
CLASS_PLAN_FIELDS = ["session_class", "traj_id"]
CLASS_REQ_FIELDS = ["session_class"]
# fleet only: requests.csv and sessions.csv gain these (after the class columns); routes.csv exists
FLEET_REQ_FIELDS = ["engine", "moved"]
FLEET_SESSION_FIELDS = ["engine", "engine_end", "n_moves", "gate_engine"]
ROUTE_FIELDS = ["t_s", "sid", "origin", "idx", "session_class", "turn", "event", "from_engine", "to_engine", "w_from_s", "w_to_s",
                "out_tok_from", "out_tok_to"]
_TERMINAL = ("completed", "failed", "cancelled", "rejected")


def prompt_hash(ctx: Context) -> str:
    b = ctx.encode() if isinstance(ctx, str) else np.ascontiguousarray(ctx, dtype=np.int32).tobytes()
    return hashlib.blake2b(b, digest_size=6).hexdigest()


def _raise_nofile() -> Dict[str, Any]:
    """Raise the soft RLIMIT_NOFILE towards min(hard, 65536) and return what happened (recorded in meta.json;
    -1 means unlimited). Never raises: the caller decides whether the resulting soft limit is enough."""
    info: Dict[str, Any] = {"soft_before": None, "soft_after": None, "hard": None, "error": None}
    try:
        import resource

        def enc(v: int) -> int:
            return -1 if v == resource.RLIM_INFINITY else int(v)

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        info.update(soft_before=enc(soft), hard=enc(hard))
        want = 65536 if hard == resource.RLIM_INFINITY else min(hard, 65536)
        if soft != resource.RLIM_INFINITY and soft < want:
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
            except (ValueError, OSError) as e:
                info["error"] = f"{type(e).__name__}: {e}"
        info["soft_after"] = enc(resource.getrlimit(resource.RLIMIT_NOFILE)[0])
    except Exception as e:  # pragma: no cover  (non-Unix or restricted)
        info["error"] = f"{type(e).__name__}: {e}"
    return info


FLEET_DEAD_AFTER = 3        # fleet only: this many transport errors in a row from one engine abort the run (engine_dead:<name>)


def classify_error(e: BaseException) -> str:
    """Error kind of a failed request's exception (see module docstring)."""
    if isinstance(e, asyncio.TimeoutError):
        return "timeout"
    if isinstance(e, (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError)):
        return "transport"
    if isinstance(e, ValueError):               # json.JSONDecodeError
        return "parse"
    return "other"


class CsvLog:
    """Append-only CSV with periodic flush (partial results survive a killed job)."""

    def __init__(self, path: Path, fields: List[str]):
        self.fh: TextIO = open(path, "w", newline="")
        self.w = csv.DictWriter(self.fh, fieldnames=fields)
        self.w.writeheader()
        self.fields = fields
        self.n = 0

    def write(self, row: Dict[str, Any]) -> None:
        self.w.writerow({k: row.get(k, "") for k in self.fields})
        self.n += 1

    def flush(self) -> None:
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


@dataclass
class SessionState:
    plan: SessionPlan
    t_first_send: Optional[float] = None
    t_end: Optional[float] = None
    turns_completed: int = 0
    status: str = "pending"          # pending | gated | running | paused | completed | failed | cancelled
    t_admit: Optional[float] = None  # when the session passed the gate (None: never admitted)
    gate_wait_s: float = 0.0
    n_pauses: int = 0                # rescue gate: pauses at tool-call boundaries
    pause_s_total: float = 0.0       # ...their total duration (an open pause counted up to t_end)
    paused_since: Optional[float] = None   # set while paused
    reset_pending: Optional[int] = None    # context_reset: index of the newest reset not yet applied to this session's prompt
    n_remaps: int = 0                      # ...remaps applied so far
    ctx_len: int = 0                       # ...length of the context the engine may hold for this session (client's view)
    home: Optional[int] = None             # fleet: current home engine (index); None before routing
    engine_admit: Optional[int] = None     # fleet: home at admission
    n_moves: int = 0                       # fleet: home moves (sticky_escape)
    gate_engine: str = ""                  # fleet: engine whose gate was held ("" none, "global" the global gate)


@dataclass
class Outcome:
    out_dir: Path
    abort_reason: Optional[str]
    t_end_s: float
    counts: Dict[str, int] = field(default_factory=dict)
    drained_at_s: Optional[float] = None   # run.end_when_drained: when the plan drained (None: not requested, or duration_s hit first)
    stopped_at_s: Optional[float] = None   # run.stop_rule: when the rule ended the run (None: not requested, or it did not end the run)


class LoadGenerator:
    def __init__(self, cfg: Config, raw_cfg: Dict[str, Any], out_dir: Path, base_dir: Path):
        self.cfg, self.raw_cfg, self.out_dir, self.base_dir = cfg, raw_cfg, out_dir, base_dir
        self.seed = cfg.run.seed
        self.content = ContentGen(self.seed, cfg.workload)
        self.rate = resolve_rate(cfg.arrivals, base_dir) if cfg.arrivals.kind == "constant" else None
        self.ramp = resolve_ramp(cfg.arrivals, base_dir) if cfg.arrivals.kind == "ramp" else []
        self.n_cap = resolve_n_cap(cfg.gate, base_dir)
        # workload.kind=replay: load and hash-check the table before anything runs (None on the default path)
        self.replay = replay_table_of(cfg.workload)
        # workload.classes: the resolved classes, replay tables loaded and hash-checked (None on the default path)
        self.classes = resolve_classes(cfg.workload)
        self.uncached_tokens_ref = resolve_uncached_tokens_ref(cfg.arrivals, base_dir)
        self.url = cfg.server.base_url.rstrip("/") + cfg.server.completions_path
        self.states: Dict[int, SessionState] = {}
        self.tasks: Dict[int, asyncio.Task] = {}
        self.inflight = 0
        self.n_req = 0
        self.n_ok = self.n_err = self.n_cancel = 0
        self.err_kinds: Counter = Counter()
        self.src_counts: Counter = Counter()          # output_ids_source of ok requests
        self.n_prompt_mismatch = 0                    # tokens mode: server prompt_tokens != tokens sent
        self.n_prompt_missing = 0                     # tokens mode: response had no prompt_tokens
        self.max_inflight_seen = 0
        self.abort_reason: Optional[str] = None
        self.t_abort: Optional[float] = None
        self._signals: List[signal.Signals] = []
        self._stop: asyncio.Event = None  # type: ignore[assignment]   # created in run() inside the loop
        self._closing = False
        self._next_closed_idx = 0
        self._next_sid = 0
        self.closed_start_turns: List[int] = []        # arrivals.closed_start=stationary: slot i's starting turn, i = 0 .. n - 1
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._t0 = 0.0
        self.http: Optional[aiohttp.ClientSession] = None
        # static: the cap holds from t = 0 (CAPPED). rescue: uncapped until gate.t_on_s, then _gate_control acts.
        self.gate_mode = cfg.gate.mode
        self.rescue = gate_rescue_params(cfg.gate) if self.gate_mode == "rescue" else None
        self.pause_at_turns = bool(self.rescue and self.rescue["pause_at_turns"])
        self.gate = SessionGate(self.n_cap if self.gate_mode in ("static", "shed") else None, self.now)
        self.t_engage: Optional[float] = None
        self.t_release: Optional[float] = None
        self.gate_control_error: Optional[str] = None
        self.gate_at_stop: Optional[Dict[str, int]] = None    # rescue: gate queues when the run stopped, before the cancel
        self.tool_slowdown = cfg.workload.tool_slowdown          # plan N3; None = the client before the option
        self.tool_log: Optional[CsvLog] = None
        self.n_tool_calls = self.n_tool_calls_slowed = 0
        # run.end_when_drained (exploratory X1): the run ends when the finite plan has drained
        self.end_when_drained = cfg.run.end_when_drained
        self.drained_at_s: Optional[float] = None
        self._alive = 0                                # session tasks spawned and not yet finished
        self._sched_done = False                       # every planned arrival has been spawned
        # workload.context_reset (exploratory X2): None = the client before the option
        self.reset_cfg = cfg.workload.context_reset
        self.reset_times: List[float] = context_reset_times(self.reset_cfg, cfg.run.duration_s)
        self.reset_rows: List[Dict[str, Any]] = []
        self._send_ok: Optional[asyncio.Event] = None  # in_flight=drain: cleared from t_r until the pause ends (created in run)
        self.n_turns_remapped = 0                      # turns whose prompt was the first built after a remap
        self.n_turns_after_remap = 0                   # turns sent by a session that has been remapped at least once
        # workload.treatment (exploratory P2): None = the client before the option. The arm lives in the SessionPlan.
        self.treatment = cfg.workload.treatment
        # run.stop_rule (exploratory P2): None = the client before the option
        self.stop_rule = cfg.run.stop_rule
        self._stop_state: Optional[StopRuleState] = None
        if self.stop_rule is not None:
            sr = self.stop_rule
            self._stop_state = StopRuleState(sr.bin_s, sr.low, sr.min_followups, sr.k_bins, sr.min_backlog,
                                             event_min_backlog=sr.event_min_backlog)
        self._planned_arrivals: Optional[List[float]] = None  # run.stop_rule: sorted planned arrival times (set in run)
        self.stop_fired: Optional[Dict[str, Any]] = None     # set when the rule fires
        self.stopped_at_s: Optional[float] = None             # set when the rule ends the run
        self.stop_rule_error: Optional[str] = None
        # metrics.live_context_gauge (P2, FREEZE_A.md Sec. 7.11 signal 5): None = the client before the option. Otherwise sid ->
        # prompt tokens of the session's last sent turn, for the sessions that have sent a turn and not completed or failed.
        self._live_ctx: Optional[Dict[int, int]] = {} if cfg.metrics.live_context_gauge else None
        # fleet (FLEET): None = the single-server client. Engines, router, per-engine gates and counters.
        self.fleet = cfg.fleet
        self.engines: List[Engine] = []
        self.engine_urls: List[str] = []
        self.engine_gates: Optional[List[SessionGate]] = None
        self.engine_stats: List[Dict[str, int]] = []
        self.engine_resolved: List[Dict[str, Any]] = []
        self.engine_transport_streak: List[int] = []     # consecutive transport errors per engine (dead-engine abort)
        self.route_log: Optional[CsvLog] = None
        if self.fleet is not None:
            fl = self.fleet
            for i, s in enumerate(fl.servers):
                rate = resolve_fleet_value(s.all_miss_tokens_per_s, base_dir, f"fleet.servers[{i}].all_miss_tokens_per_s")
                lref = resolve_fleet_value(s.lambda_ref, base_dir, f"fleet.servers[{i}].lambda_ref")
                cap = resolve_fleet_value(s.n_cap, base_dir, f"fleet.servers[{i}].n_cap", integer=True)
                self.engines.append(Engine(index=i, name=s.name, base_url=s.base_url.rstrip("/"), weight=float(s.weight),
                                           all_miss_tokens_per_s=rate, n_cap=cap))
                self.engine_urls.append(s.base_url.rstrip("/") + cfg.server.completions_path)
                self.engine_resolved.append({"name": s.name, "base_url": s.base_url, "weight": float(s.weight),
                                             "all_miss_tokens_per_s_resolved": rate, "lambda_ref_resolved": lref,
                                             "n_cap_resolved": cap, "hardware": s.hardware})
                st_dict = {"sessions_admitted": 0, "moves_in": 0, "moves_out": 0, "requests_ok": 0,
                           "requests_error": 0, "requests_cancelled": 0}
                if fl.gate == "per_engine_shed":
                    st_dict["sessions_rejected"] = 0
                self.engine_stats.append(st_dict)
                self.engine_transport_streak.append(0)
            names =[e.name for e in self.engines]
            aimed = names.index(fl.aimed_burst) if fl.aimed_burst is not None else None
            self.router = make_router(fl.router.policy, self.engines, self.seed, rel_factor=fl.router.rel_factor,
                                      abs_gap_s=fl.router.abs_gap_s, aimed=aimed)
            if fl.gate in ("per_engine", "per_engine_shed"):
                self.engine_gates = [SessionGate(e.n_cap, self.now) for e in self.engines]

    # ------------------------------------------------------------ time
    def now(self) -> float:
        assert self._loop is not None
        return self._loop.time() - self._t0

    async def _sleep_until(self, t: float) -> None:
        d = t - self.now()
        if d > 0:
            await asyncio.sleep(d)

    # ------------------------------------------------------------ plan
    def build_plan(self) -> List[SessionPlan]:
        a = self.cfg.arrivals
        if a.kind == "closed":
            return []
        return build_open_plan(self.seed, self.cfg.workload, a, self.cfg.run.duration_s, self.rate, self.ramp)

    # ------------------------------------------------------------ abort
    def _abort(self, reason: str) -> None:
        if self.abort_reason is None:
            self.abort_reason = reason
            self.t_abort = self.now() if self._t0 else None      # None: aborted before the run clock started
        self._stop.set()

    def _install_signals(self) -> None:
        assert self._loop is not None
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                self._loop.add_signal_handler(sig, self._abort, f"signal_{sig.name}")
                self._signals.append(sig)
            except (NotImplementedError, RuntimeError, ValueError):   # non-main thread / non-Unix
                pass

    def _remove_signals(self) -> None:
        for sig in self._signals:
            try:
                assert self._loop is not None
                self._loop.remove_signal_handler(sig)
            except Exception:  # pragma: no cover
                pass
        self._signals = []

    # ------------------------------------------------------------ one request
    async def _send(self, sp: SessionPlan, turn: int, ctx: Context, t_planned: float,
                    t_ready: Optional[float] = None, pause_s: float = 0.0, t_sched_ref: Optional[float] = None,
                    extra: Optional[Dict[str, Any]] = None, engine: Optional[int] = None,
                    moved: int = 0) -> Optional[Union[np.ndarray, str]]:
        """Send one turn. Returns the model output to append to the context, or None if the request failed (or
        returned nothing usable). The request row is always logged, including on cancellation.
        ``t_ready``/``pause_s`` are logged as given (``t_ready`` defaults to ``t_planned``); ``sched_delay_s`` is
        measured from ``t_sched_ref`` (default ``t_planned``; the resume time after a pause). ``engine`` (fleet only): the
        index of the engine to send to (the session's home), whose in-flight and outstanding-token counts this request is in
        from before the await to its end; ``moved``: logged in the ``moved`` column."""
        wl, srv = self.cfg.workload, self.cfg.server
        prompt: Any = ctx.tolist() if isinstance(ctx, np.ndarray) else ctx
        body: Dict[str, Any] = {"model": srv.model, "prompt": prompt, "max_tokens": session_decode_len(wl, sp, turn),
                                "temperature": wl.temperature, "stream": False}
        body.update(srv.extra_body)
        if srv.request_token_ids:
            body["return_token_ids"] = True
        self.n_req += 1
        row: Dict[str, Any] = {"req_id": self.n_req, "sid": sp.sid, "origin": sp.origin, "turn": turn,
                               "n_turns": sp.n_turns, "t_planned": t_planned,
                               "prompt_tokens_client": context_len(ctx), "prompt_hash": prompt_hash(ctx),
                               "t_ready": t_planned if t_ready is None else t_ready, "pause_s": pause_s}
        if self.classes is not None:                 # workload.classes only
            row["session_class"] = sp.session_class
        if extra:
            row.update(extra)
        url = self.url
        eng: Optional[Engine] = None
        if engine is not None:                       # fleet only
            eng = self.engines[engine]
            url = self.engine_urls[engine]
            row["engine"] = eng.name
            row["moved"] = int(moved)
        t_send = self.now()
        row["t_send"] = t_send
        row["sched_delay_s"] = t_send - (t_planned if t_sched_ref is None else t_sched_ref)
        if self._live_ctx is not None:               # live_context_gauge: from the send, the client's count of this turn
            self._live_ctx[sp.sid] = int(row["prompt_tokens_client"])
        self.inflight += 1
        ptok = 0
        if eng is not None:
            ptok = int(row["prompt_tokens_client"])
            eng.inflight += 1
            eng.outstanding_tokens += ptok
        self.max_inflight_seen = max(self.max_inflight_seen, self.inflight)
        if self.inflight > self.cfg.run.max_inflight:
            self._abort(f"max_inflight>{self.cfg.run.max_inflight}")
        out: Optional[Union[np.ndarray, str]] = None
        try:
            assert self.http is not None
            to = aiohttp.ClientTimeout(total=srv.request_timeout_s)
            async with self.http.post(url, json=body, timeout=to) as resp:
                row["t_headers"] = self.now()
                row["http_status"] = resp.status
                raw = await resp.read()
                if resp.status == 200:
                    data = json.loads(raw)
                    row["status"] = "ok"
                    row.update(extract_usage(data))
                    nxt = self._next_output(sp, turn, data)
                    if nxt is None:
                        row["status"] = "error"
                        row["error_kind"] = "no_output"
                        row["error"] = "no usable model output (missing text / token ids)"
                    else:
                        out, row["output_ids_source"] = nxt
                else:
                    row["status"] = "error"
                    row["error_kind"] = "http"
                    row["error"] = raw[:300].decode("utf-8", "replace")
        except asyncio.CancelledError:
            row["status"] = "cancelled"
            row["error"] = "cancelled"
            raise
        except Exception as e:
            row["status"] = "error"
            row["error_kind"] = classify_error(e)
            row["error"] = f"{type(e).__name__}: {e}"[:300]
        finally:
            self.inflight -= 1
            t_c = self.now()
            row["t_complete"] = t_c
            row["latency_s"] = t_c - t_send
            st = row.get("status", "error")
            row["status"] = st
            if eng is not None:
                eng.inflight -= 1
                eng.outstanding_tokens -= ptok
                es = self.engine_stats[eng.index]
                k = "requests_ok" if st == "ok" else ("requests_cancelled" if st == "cancelled" else "requests_error")
                es[k] += 1
                # a dead engine answers every request at once with a transport error, which drops its waits and in-flight
                # count to 0 and draws escape moves and least_outstanding admissions; failover is out of scope, so the
                # run aborts once FLEET_DEAD_AFTER requests in a row to one engine fail with a transport error
                if st == "ok":
                    self.engine_transport_streak[eng.index] = 0
                elif st == "error" and row.get("error_kind") == "transport":
                    self.engine_transport_streak[eng.index] += 1
                    if self.engine_transport_streak[eng.index] == FLEET_DEAD_AFTER:
                        self.events.append(f"{t_c:.3f} engine_dead {eng.name}: {FLEET_DEAD_AFTER} transport errors in a row")
                        self._abort(f"engine_dead:{eng.name}")
            if self._live_ctx is not None and row.get("prompt_tokens") is not None and sp.sid in self._live_ctx:
                self._live_ctx[sp.sid] = int(row["prompt_tokens"])   # live_context_gauge: the server's count once given
            if st == "ok":
                self.n_ok += 1
                self.src_counts[str(row.get("output_ids_source", ""))] += 1
                if wl.prompt_mode == "tokens":          # plan check (g): the server counted what we sent
                    if row.get("prompt_tokens") is None:
                        self.n_prompt_missing += 1
                    elif row["prompt_tokens"] != row["prompt_tokens_client"]:
                        self.n_prompt_mismatch += 1
                if self._stop_state is not None:        # run.stop_rule: the completion-bin table (no await since t_c was read)
                    self._stop_state.observe(turn, t_c, row.get("prompt_tokens"), row["prompt_tokens_client"],
                                             row.get("cached_tokens"))
            elif st == "cancelled":
                self.n_cancel += 1
            else:
                self.n_err += 1
                self.err_kinds[str(row.get("error_kind", "other"))] += 1
                if self.n_err >= self.cfg.run.max_errors:
                    self._abort(f"max_errors>={self.cfg.run.max_errors}")
            self.req_log.write(row)
        return out if row["status"] == "ok" else None

    def _next_output(self, sp: SessionPlan, turn: int, data: Dict[str, Any]
                     ) -> Optional[Tuple[Union[np.ndarray, str], str]]:
        """(context fragment for the model's output, source tag), or None if no usable output."""
        wl = self.cfg.workload
        if wl.prompt_mode == "text":
            txt = extract_output_text(data)
            return (txt, "server_text") if txt else None
        ids = None
        if wl.output_feedback != "synthetic":
            ids = extract_output_ids(data, self.cfg.server.output_ids_paths)
        if ids is not None:
            return np.asarray(ids, dtype=np.int32), "server_ids"
        if wl.output_feedback == "server":
            return None
        return self.content.synthetic_output(sp, turn), "synthetic"

    # ------------------------------------------------------------ one session
    async def _session(self, sp: SessionPlan) -> None:
        st = self.states[sp.sid]
        admitted = False                                         # True while the session holds a gate slot
        ever_admitted = False
        try:
            if self.gate_mode == "shed":
                if not self.gate.can_admit_now():
                    st.status = "rejected"
                    st.gate_wait_s = 0.0
                    return
            if self.gate.max_active is not None:
                st.status = "gated"
            st.gate_wait_s = await self.gate.acquire()           # FIFO; returns at once when there is no cap / room
            admitted = ever_admitted = True
            st.t_admit = self.now()
            st.status = "running"
            # start_turn is 1 for every session except a slot's first under arrivals.closed_start=stationary, so without the
            # option this is the client before it: the initial L0 context, turns 1 .. n_turns, the delta and the wait from turn 2
            first = sp.start_turn
            ctx = self.content.initial(sp) if first == 1 else self.content.start_context(sp)
            t_planned = sp.arrival_s if st.gate_wait_s <= 0.0 else st.t_admit
            for turn in range(first, sp.n_turns + 1):
                t_ready: Optional[float] = None
                pause_s = 0.0
                t_ref: Optional[float] = None
                if turn > first:
                    ctx = extend_context(ctx, self.content.delta(sp, turn))
                    await self._sleep_until(t_planned)
                    if self.pause_at_turns:                      # rescue: tool-call boundary = pause point
                        t_ready = self.now()
                        if self.gate.over_cap():
                            st.status = "paused"
                            st.paused_since = t_ready
                            admitted = False                     # checkpoint gives the slot up before it suspends
                        try:
                            pause_s = await self.gate.checkpoint(sp.sid)
                        except asyncio.CancelledError:
                            admitted = False                     # cancelled while paused: no slot is held
                            raise
                        if st.paused_since is not None:
                            st.n_pauses += 1
                            st.pause_s_total += pause_s
                            st.paused_since = None
                            st.status = "running"
                            t_ref = self.now()
                        admitted = True
                extra: Optional[Dict[str, Any]] = None
                if self.reset_cfg is not None:                   # context_reset: honour a pause, then apply a pending remap
                    reset_wait = await self._wait_reset_pause()
                    ctx, remapped = self._apply_pending_remap(sp, st, ctx)
                    st.ctx_len = context_len(ctx)
                    if st.n_remaps > 0:
                        self.n_turns_after_remap += 1
                    extra = {"reset_wait_s": reset_wait, "ctx_epoch": st.n_remaps, "ctx_remapped": int(remapped)}
                if st.t_first_send is None:
                    st.t_first_send = self.now()
                out = await self._send(sp, turn, ctx, t_planned, t_ready=t_ready, pause_s=pause_s, t_sched_ref=t_ref,
                                       extra=extra)
                if out is None:
                    st.status = "failed"
                    return
                st.turns_completed = turn
                ctx = extend_context(ctx, out)
                if self.reset_cfg is not None:
                    st.ctx_len = context_len(ctx)
                if turn < sp.n_turns:
                    if self.tool_slowdown is None:
                        t_planned = self.now() + sp.tool_times_s[turn - 1]
                    else:                                        # TOOLSLOW: the add depends on when the tool call starts
                        t_tool = self.now()
                        tool_s = sp.tool_times_s[turn - 1]
                        add = tool_slowdown_add_s(self.tool_slowdown, t_tool)
                        t_planned = t_tool + tool_s + add
                        self._log_tool_call(sp, turn, t_tool, tool_s, add, t_planned)
            st.status = "completed"
        except asyncio.CancelledError:
            st.status = "cancelled"
            raise
        finally:
            st.t_end = self.now()
            if not ever_admitted and st.status != "rejected":    # cancelled while queued: censored wait
                st.gate_wait_s = st.t_end - sp.arrival_s
            if st.paused_since is not None:                      # ended while paused: censored pause
                st.n_pauses += 1
                st.pause_s_total += st.t_end - st.paused_since
                self.gate.events.append({"t_s": st.t_end, "event": "pause_censored", "sid": sp.sid,
                                         "cap": self.gate.max_active, "active": self.gate.active,
                                         "waiting": self.gate.waiting_new, "paused": self.gate.paused,
                                         "pause_s": st.t_end - st.paused_since})
            if admitted:
                self.gate.release()
            if st.status == "running":
                st.status = "failed"
            if self._live_ctx is not None and st.status in ("completed", "failed"):
                self._live_ctx.pop(sp.sid, None)     # live_context_gauge: the session has left the system
            if self.cfg.arrivals.kind == "closed" and not self._closing and st.status in ("completed", "failed"):
                self._spawn_closed()
            self._alive -= 1
            self._check_drained()

    # ------------------------------------------------------------ one session of a fleet run
    def _route_row(self, sp: SessionPlan, turn: int, event: str, frm: Optional[int], to: int) -> None:
        r = self.router
        row: Dict[str, Any] = {"t_s": self.now(), "sid": sp.sid, "origin": sp.origin, "idx": sp.idx,
                               "session_class": "" if sp.session_class is None else sp.session_class, "turn": turn,
                               "event": event, "from_engine": "" if frm is None else self.engines[frm].name,
                               "to_engine": self.engines[to].name, "w_to_s": r.expected_wait(to),
                               "out_tok_to": self.engines[to].outstanding_tokens}
        if frm is not None:
            row["w_from_s"] = r.expected_wait(frm)
            row["out_tok_from"] = self.engines[frm].outstanding_tokens
        assert self.route_log is not None
        self.route_log.write(row)

    def _maybe_move(self, sp: SessionPlan, st: SessionState, home: int, turn: int, slot: Optional[int]
                    ) -> Tuple[int, Optional[int], int]:
        """Escape decision before turn ``turn`` (>= 2): returns (home, engine whose per-engine slot is held, moved 0/1). No await:
        under per_engine gates the target must admit at once and the slot moves from the old gate to the new one in one step."""
        eligible: Optional[List[int]] = None
        if self.engine_gates is not None:
            eligible = [i for i, g in enumerate(self.engine_gates) if i == home or g.can_admit_now()]
        new = self.router.before_turn(sp, home, turn, eligible)
        if new == home:
            return home, slot, 0
        self._route_row(sp, turn, "move", home, new)   # waits and tokens at the decision, before the slot moves
        if self.engine_gates is not None:
            if slot is not None:
                self.engine_gates[slot].release()
            self.engine_gates[new].take_now()
            slot = new
            st.gate_engine = self.engines[new].name
        self.engine_stats[home]["moves_out"] += 1
        self.engine_stats[new]["moves_in"] += 1
        st.n_moves += 1
        st.home = new
        return new, slot, 1

    async def _session_fleet(self, sp: SessionPlan) -> None:
        """:meth:`_session` with a home engine (see the module docstring, Fleet). The global gate (cap ``gate.n_cap``, static or
        rescue; uncapped for fleet.gate none / per_engine) comes first, then the router, then (per_engine) the home's gate."""
        st = self.states[sp.sid]
        admitted = False                                         # True while the session holds a global gate slot
        ever_admitted = False
        slot: Optional[int] = None                               # per_engine: the engine whose gate slot is held
        try:
            if self.fleet is not None and self.fleet.gate == "global":
                st.gate_engine = "global"
            if self.gate.max_active is not None:
                st.status = "gated"
            st.gate_wait_s = await self.gate.acquire()
            admitted = True
            home = self.router.admit(sp)
            st.home = st.engine_admit = home
            if self.fleet is not None and self.fleet.gate == "per_engine_shed":
                assert self.engine_gates is not None
                st.gate_engine = self.engines[home].name
                if not self.engine_gates[home].can_admit_now():
                    st.status = "rejected"
                    self.engine_stats[home]["sessions_rejected"] += 1
                    self._route_row(sp, 1, "reject", None, home)
                    return
            self.engine_stats[home]["sessions_admitted"] += 1
            self._route_row(sp, 1, "admit", None, home)
            if self.engine_gates is not None:
                st.status = "gated"
                st.gate_engine = self.engines[home].name
                st.gate_wait_s = await self.engine_gates[home].acquire()
                slot = home
            ever_admitted = True
            st.t_admit = self.now()
            st.status = "running"
            ctx = self.content.initial(sp)
            t_planned = sp.arrival_s if st.gate_wait_s <= 0.0 else st.t_admit
            for turn in range(1, sp.n_turns + 1):
                t_ready: Optional[float] = None
                pause_s = 0.0
                t_ref: Optional[float] = None
                moved = 0
                if turn > 1:
                    ctx = extend_context(ctx, self.content.delta(sp, turn))
                    await self._sleep_until(t_planned)
                    if self.pause_at_turns:                      # rescue (global gate): tool-call boundary = pause point
                        t_ready = self.now()
                        if self.gate.over_cap():
                            st.status = "paused"
                            st.paused_since = t_ready
                            admitted = False
                        try:
                            pause_s = await self.gate.checkpoint(sp.sid)
                        except asyncio.CancelledError:
                            admitted = False
                            raise
                        if st.paused_since is not None:
                            st.n_pauses += 1
                            st.pause_s_total += pause_s
                            st.paused_since = None
                            st.status = "running"
                            t_ref = self.now()
                        admitted = True
                extra: Optional[Dict[str, Any]] = None
                if self.reset_cfg is not None:
                    reset_wait = await self._wait_reset_pause()
                    ctx, remapped = self._apply_pending_remap(sp, st, ctx)
                    st.ctx_len = context_len(ctx)
                    if st.n_remaps > 0:
                        self.n_turns_after_remap += 1
                    extra = {"reset_wait_s": reset_wait, "ctx_epoch": st.n_remaps, "ctx_remapped": int(remapped)}
                if turn > 1:                                     # escape: after tool time, checkpoint and reset pause; no await
                    home, slot, moved = self._maybe_move(sp, st, home, turn, slot)
                if st.t_first_send is None:
                    st.t_first_send = self.now()
                out = await self._send(sp, turn, ctx, t_planned, t_ready=t_ready, pause_s=pause_s, t_sched_ref=t_ref,
                                       extra=extra, engine=home, moved=moved)
                if out is None:
                    st.status = "failed"
                    return
                st.turns_completed = turn
                ctx = extend_context(ctx, out)
                if self.reset_cfg is not None:
                    st.ctx_len = context_len(ctx)
                if turn < sp.n_turns:
                    if self.tool_slowdown is None:
                        t_planned = self.now() + sp.tool_times_s[turn - 1]
                    else:
                        t_tool = self.now()
                        tool_s = sp.tool_times_s[turn - 1]
                        add = tool_slowdown_add_s(self.tool_slowdown, t_tool)
                        t_planned = t_tool + tool_s + add
                        self._log_tool_call(sp, turn, t_tool, tool_s, add, t_planned)
            st.status = "completed"
        except asyncio.CancelledError:
            st.status = "cancelled"
            raise
        finally:
            st.t_end = self.now()
            if not ever_admitted and st.status != "rejected":
                st.gate_wait_s = st.t_end - sp.arrival_s
            if st.paused_since is not None:
                st.n_pauses += 1
                st.pause_s_total += st.t_end - st.paused_since
                self.gate.events.append({"t_s": st.t_end, "event": "pause_censored", "sid": sp.sid,
                                         "cap": self.gate.max_active, "active": self.gate.active,
                                         "waiting": self.gate.waiting_new, "paused": self.gate.paused,
                                         "pause_s": st.t_end - st.paused_since})
            if slot is not None and self.engine_gates is not None:
                self.engine_gates[slot].release()
            if admitted:
                self.gate.release()
            if st.status == "running":
                st.status = "failed"
            if self._live_ctx is not None and st.status in ("completed", "failed"):
                self._live_ctx.pop(sp.sid, None)
            self._alive -= 1
            self._check_drained()

    # ------------------------------------------------------------ end_when_drained
    def _check_drained(self) -> None:
        """run.end_when_drained: stop the run once every planned arrival has been spawned and no session task is alive."""
        if (self.end_when_drained and not self._closing and self._sched_done and self._alive == 0
                and self.drained_at_s is None):
            self.drained_at_s = self.now()
            self.events.append(f"{self.drained_at_s:.3f} drained: no session alive and no arrival remains")
            self._stop.set()

    # ------------------------------------------------------------ stop rule
    def _sessions_in_system(self) -> int:
        """Sessions that have arrived and not ended (pending, gated, running or paused): the client's live count, recorded by
        run.stop_rule at a fire for comparison only (the rule decides on :meth:`_backlog_at`, the count of Freeze A). Equal
        to the gauge ``agentload:sessions_in_system`` except under the rescue gate's pause points (the gauge counts paused
        sessions only there; no other run has paused sessions)."""
        return sum(1 for s in self.states.values() if s.status not in _TERMINAL)

    def _backlog_at(self, edge: float) -> int:
        """run.stop_rule: the sessions in the system at the bin edge ``edge`` as FREEZE_A.md Sec. 7.1 lines 1163-1166 count them:
        sessions whose planned arrival is at or before the edge minus sessions ended (completed or failed) at or before it. The
        planned arrivals are the arrival plan (``plan.csv``), so a session the client has not yet opened counts; a closed
        population has no plan, and there the sessions the client has started are the arrivals. Read a few milliseconds after
        the edge: a session that ended after the edge has its ``t_end`` after it and is not subtracted."""
        if self._planned_arrivals is not None:
            arrived = bisect.bisect_right(self._planned_arrivals, edge)
        else:
            arrived = sum(1 for s in self.states.values() if s.plan.arrival_s <= edge)
        ended = sum(1 for s in self.states.values()
                    if s.status in ("completed", "failed", "rejected") and s.t_end is not None and s.t_end <= edge)
        return int(arrived - ended)

    async def _stop_rule_watch(self) -> None:
        """run.stop_rule: look at each bin once, when it has closed, and end the run when the rule fires (see
        :class:`agentload.config.StopRuleCfg`). Bin k is closed once the run clock is in a later bin: every request logs its
        ``t_complete`` and enters the table in one step, so no later completion can fall into bin k. Bin edges at or after
        ``duration_s`` are not evaluated (the run ends there anyway). At a bin edge before ``not_before_s`` the bin's backlog is
        recorded but the rule does not fire. A watcher that dies is recorded (events.log,
        ``outcome.stop_rule.error``) and the run goes on to ``duration_s``: the rule only ever shortens a run."""
        try:
            st, sr = self._stop_state, self.stop_rule
            assert st is not None and sr is not None
            k = 0
            while (k + 1) * st.bin_s < self.cfg.run.duration_s:
                edge = (k + 1) * st.bin_s
                # re-checked on wake: a timer may fire a little early. Wait until the clock is STRICTLY past the edge: a session
                # that ends at a clock reading equal to the edge counts as ended at it (Sec. 7.1 lines 1164-1165, "at or before"),
                # and on a coarse clock (15.6 ms on Windows) such a session may end in the same tick after the watcher's turn.
                while self.now() <= edge or st.bin_index(self.now()) <= k:
                    await asyncio.sleep(max(edge - self.now(), 0.0005))
                backlog = self._backlog_at(edge)
                if st.decide(k, backlog) and edge >= sr.not_before_s - 1e-9:
                    t = self.now()
                    w = st.walk(k + 1)
                    self.stop_fired = {"fired_at_s": t, "fired_bin": k, "sessions_in_system_at_fire": backlog,
                                       "sessions_live_at_fire": self._sessions_in_system(),
                                       "n_low_bins_at_fire": int(w["run"][k])}
                    self.events.append(f"{t:.3f} stop_rule fired at the close of bin {k}: event at bin {w['event_bin']} "
                                       f"confirmed at bin {w['confirm_bin']}, current run of low bins {w['run'][k]} >= "
                                       f"{st.k_bins} (>= {st.min_followups} follow-ups, hit fraction <= {st.low:g}), "
                                       f"sessions_in_system={backlog} >= {st.min_backlog}; the run ends at "
                                       f"{t + sr.grace_s:.3f} (grace_s {sr.grace_s:g})")
                    t_stop = t
                    if sr.grace_s > 0:
                        while self.now() < t + sr.grace_s:
                            await asyncio.sleep(max(t + sr.grace_s - self.now(), 0.0005))
                        t_stop = self.now()
                    if not self._stop.is_set() and not self._closing:    # duration_s or an abort came first: not ours
                        self.stopped_at_s = t_stop
                        self._stop.set()
                    return
                k += 1
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self.stop_rule_error = f"{type(e).__name__}: {e}"
            self.events.append(f"{self.now():.3f} stop_rule_error {self.stop_rule_error}")

    # ------------------------------------------------------------ context_reset
    def _reset_pause_end(self, t: float) -> Optional[float]:
        """End of the pause window [t_r, t_r + pause_s) that contains ``t`` (None: ``t`` is in no pause window)."""
        cr = self.reset_cfg
        if cr is None or cr.pause_s <= 0:
            return None
        i = bisect.bisect_right(self.reset_times, t) - 1
        if i < 0:
            return None
        end = self.reset_times[i] + cr.pause_s
        return end if t < end else None

    async def _wait_reset_pause(self) -> float:
        """Hold a ready turn back while a reset pause is on; returns the seconds waited (0.0 without suspending outside one)."""
        t0 = self.now()
        if self.reset_cfg is not None and self.reset_cfg.in_flight == "drain":
            assert self._send_ok is not None
            if self._send_ok.is_set():                  # no pause on: report 0.0, not the microseconds of the check itself
                return 0.0
            await self._send_ok.wait()                  # set outside drain + pause; no await between this and the send's inflight += 1
            return self.now() - t0
        waited = False
        while True:
            end = self._reset_pause_end(self.now())
            if end is None:
                return self.now() - t0 if waited else 0.0
            waited = True
            await asyncio.sleep(max(end - self.now(), 0.0005))     # re-checked on wake: a timer may fire a little early

    def _apply_pending_remap(self, sp: SessionPlan, st: SessionState, ctx: Context) -> Tuple[Context, bool]:
        """Replace the whole context by fresh ids of the same length if a reset hit this session since its last prompt."""
        k = st.reset_pending
        if k is None:
            return ctx, False
        st.reset_pending = None
        st.n_remaps += 1
        self.n_turns_remapped += 1
        return self.content.remap(sp, k, ctx), True

    async def _reset_control(self) -> None:
        """One event per reset time: mark every live session (its next prompt is remapped) and log the event. The pause itself
        is a pure function of the clock (:meth:`_reset_pause_end`), so it needs no state here."""
        try:
            assert self.reset_cfg is not None
            for k, t_r in enumerate(self.reset_times):
                while self.now() < t_r:
                    await asyncio.sleep(max(t_r - self.now(), 0.0005))
                drain = self.reset_cfg.in_flight == "drain"
                if drain:
                    assert self._send_ok is not None
                    self._send_ok.clear()                      # no new send from now on; requests in flight run to completion
                n_sess = n_tok = 0
                for st in self.states.values():
                    if st.status in _TERMINAL:
                        continue
                    n_sess += 1
                    if st.reset_pending is None:               # a session already awaiting a remap holds no valid cache
                        n_tok += st.ctx_len
                    st.reset_pending = k
                row = {"k": k, "t_r": t_r, "t_actual_s": self.now(), "pause_s": self.reset_cfg.pause_s,
                       "sessions_reset": n_sess, "context_tokens_invalidated": n_tok, "drain_s": 0.0}
                self.reset_rows.append(row)
                self.events.append(f"{row['t_actual_s']:.3f} context_reset k={k} t_r={t_r:g} sessions={n_sess} tokens={n_tok}")
                if drain:
                    t_block = self.now()
                    while self.inflight > 0:
                        await asyncio.sleep(0.005)
                    row["drain_s"] = self.now() - t_block
                    t_resume = self.now() + self.reset_cfg.pause_s       # the engine is idle for the whole pause
                    while self.now() < t_resume:                          # re-checked on wake: a timer may fire a little early
                        await asyncio.sleep(max(t_resume - self.now(), 0.0005))
                    self._send_ok.set()
                    self.events.append(f"{self.now():.3f} context_reset k={k} resumed drain_s={row['drain_s']:.3f}")
        except asyncio.CancelledError:
            pass
        except Exception as e:                         # a dead controller must not leave the run silently without resets
            msg = f"{type(e).__name__}: {e}"
            self.events.append(f"{self.now():.3f} reset_control_error {msg}")
            self._abort("reset_control_error")

    def _log_tool_call(self, sp: SessionPlan, turn: int, t_start: float, tool_s: float, add_s: float, t_ready: float) -> None:
        self.n_tool_calls += 1
        if add_s > 0:
            self.n_tool_calls_slowed += 1
        if self.tool_log is not None:
            self.tool_log.write({"sid": sp.sid, "origin": sp.origin, "idx": sp.idx, "turn": turn, "t_start": t_start,
                                 "tool_s": tool_s, "add_s": add_s, "t_ready": t_ready})

    def _lambda_ref_value(self) -> Optional[float]:
        """Resolved ``arrivals.lambda_ref`` (sessions/s; the lambda_miss the arrival rate is a multiple of), if set and
        resolvable. The analysis needs it to judge the trap criterion; a placeholder here already failed in resolve_rate."""
        ref = self.cfg.arrivals.lambda_ref
        if ref is None:
            return None
        try:
            return float(resolve_lambda_ref(ref, self.base_dir))
        except (FileNotFoundError, ValueError):
            return None

    # ------------------------------------------------------------ spawning
    def _spawn(self, sp: SessionPlan) -> None:
        self._alive += 1
        self.states[sp.sid] = SessionState(plan=sp)
        coro = self._session(sp) if self.fleet is None else self._session_fleet(sp)
        self.tasks[sp.sid] = asyncio.get_running_loop().create_task(coro)

    def _spawn_closed(self) -> None:
        idx = self._next_closed_idx
        self._next_closed_idx += 1
        if self.cfg.arrivals.closed_start == "stationary" and idx < self.cfg.arrivals.closed_n:
            sp = make_closed_session_stationary(self.seed, self.cfg.workload, self._next_sid, idx, self.now())
            self.closed_start_turns.append(sp.start_turn)
        else:
            sp = make_closed_session(self.seed, self.cfg.workload, self._next_sid, idx, self.now(), self.replay, self.classes)
        self._next_sid += 1
        self._spawn(sp)

    async def _scheduler(self, plan: List[SessionPlan]) -> None:
        for sp in plan:
            await self._sleep_until(sp.arrival_s)
            self._spawn(sp)
        self._sched_done = True
        self._check_drained()

    # ------------------------------------------------------------ run
    def _client_gauges(self) -> Dict[str, float]:
        active = sum(1 for s in self.states.values() if s.status == "running")
        gated = sum(1 for s in self.states.values() if s.status == "gated")
        out = {"agentload:inflight_requests": float(self.inflight), "agentload:active_sessions": float(active),
               "agentload:gated_sessions": float(gated), "agentload:sessions_in_system": float(active + gated)}
        if self.rescue is not None:                    # rescue only, so static / uncapped metrics.csv files are unchanged
            paused = sum(1 for s in self.states.values() if s.status == "paused")
            cap = self.gate.max_active
            out["agentload:sessions_in_system"] = float(active + gated + paused)
            out["agentload:paused_sessions"] = float(paused)
            out["agentload:gate_cap"] = float("nan") if cap is None else float(cap)
        if self.fleet is not None and self.fleet.gate == "global":     # fleet only (the fleet-wide metrics.csv)
            cap = self.gate.max_active
            out["agentload:global_gate_cap"] = float("nan") if cap is None else float(cap)
        if self._live_ctx is not None:                 # option only, last, so every other series is written as before
            out[LIVE_CONTEXT_SERIES] = float(sum(self._live_ctx.values()))
        return out

    def _engine_gauges(self, i: int) -> Dict[str, float]:
        """Fleet: the client gauges of engine i under the single-server names (requests in flight to it, sessions homed there
        running / gated [/ paused under a rescue gate], sessions_in_system = their sum), plus its outstanding prompt tokens and
        expected wait (outstanding / all-miss token rate; NaN without a rate)."""
        e = self.engines[i]
        homed = [s for s in self.states.values() if s.home == i]
        active = sum(1 for s in homed if s.status == "running")
        gated = sum(1 for s in homed if s.status == "gated")
        out = {"agentload:inflight_requests": float(e.inflight), "agentload:active_sessions": float(active),
               "agentload:gated_sessions": float(gated), "agentload:sessions_in_system": float(active + gated)}
        if self.rescue is not None:
            paused = sum(1 for s in homed if s.status == "paused")
            out["agentload:sessions_in_system"] = float(active + gated + paused)
            out["agentload:paused_sessions"] = float(paused)
        if self.engine_gates is not None:
            out["agentload:gate_cap"] = float(self.engine_gates[i].max_active or float("nan"))
        out["agentload:outstanding_prompt_tokens"] = float(e.outstanding_tokens)
        out["agentload:expected_wait_s"] = float(self.router.expected_wait(i))
        return out

    # ------------------------------------------------------------ rescue gate control
    async def _gate_control(self) -> None:
        """Rescue arm: engage the cap at t_on_s; from t_on_s + min_on_s check every release_check_s (ticks at
        t_on_s + k * release_check_s) and release at the first tick at which both gate queues have been empty
        continuously for release_hold_s. No forced release: a run that never drains ends with the cap engaged.
        Any exception here aborts the run (``abort_reason`` gate_control_error, the message in events.log and in
        ``outcome.gate.gate_control_error``), so the post-run check fails instead of the run going on with a stale cap."""
        try:
            assert self.rescue is not None and self.n_cap is not None
            p = self.rescue
            t_on, hold, min_on, dt = p["t_on_s"], p["release_hold_s"], p["min_on_s"], p["release_check_s"]
            await self._sleep_until(t_on)
            self.gate.set_cap(self.n_cap, reason="engage")
            self.t_engage = self.now()
            k = 0
            while True:
                k += 1
                tick = t_on + k * dt
                await self._sleep_until(tick)
                if tick + 1e-9 < t_on + min_on:
                    continue
                since = self.gate.queues_empty_since()
                if since is not None and self.now() - since >= hold:
                    self.gate.set_cap(None, reason="release")
                    self.t_release = self.now()
                    return
        except asyncio.CancelledError:
            pass
        except Exception as e:                         # a dead controller must not leave the run capped / uncapped silently
            msg = f"{type(e).__name__}: {e}"
            self.gate_control_error = msg
            if isinstance(getattr(self, "events", None), list):
                self.events.append(f"{self.now():.3f} gate_control_error {msg}")
            self._abort("gate_control_error")

    async def _preflight(self, base_url: Optional[str] = None) -> Dict[str, Any]:
        """Wait (up to run.preflight_wait_s) for the health endpoint; record /v1/models for meta.json. ``base_url`` (fleet: one
        engine's) defaults to ``server.base_url``."""
        srv = self.cfg.server
        base = srv.base_url if base_url is None else base_url
        deadline = time.monotonic() + self.cfg.run.preflight_wait_s
        last = ""
        while True:
            if self._stop.is_set():
                raise RuntimeError(f"aborted during preflight ({self.abort_reason})")
            try:
                assert self.http is not None
                async with self.http.get(base.rstrip("/") + srv.health_path,
                                         timeout=aiohttp.ClientTimeout(total=10)) as r:
                    if r.status == 200:
                        break
                    last = f"health status {r.status}"
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
            if time.monotonic() > deadline:
                raise RuntimeError(f"server not healthy at {base}{srv.health_path}: {last}")
            await asyncio.sleep(1.0)
        info: Dict[str, Any] = {}
        try:
            async with self.http.get(base.rstrip("/") + srv.models_path,
                                     timeout=aiohttp.ClientTimeout(total=10)) as r:
                if r.status == 200:
                    info = await r.json()
        except Exception as e:
            info = {"error": f"{type(e).__name__}: {e}"}
        ids = [m.get("id") for m in (info.get("data") or []) if isinstance(m, dict)]
        if ids and srv.model not in ids:       # e.g. a foreign server on the derived port: refuse to drive it
            raise RuntimeError(f"server at {base} serves {ids}, not the configured model {srv.model!r}")
        info["model_check"] = ("ok" if ids else "unverified (no model list returned)")
        return info

    async def run(self, argv: List[str], git: Dict[str, Any], t_start: datetime, plan: List[SessionPlan]
                  ) -> Outcome:
        cfg = self.cfg
        nofile = _raise_nofile()
        self._loop = asyncio.get_running_loop()
        req_fields = REQ_FIELDS + RESET_REQ_FIELDS if self.reset_cfg is not None else REQ_FIELDS
        if self.classes is not None:                   # workload.classes only: the default header is unchanged
            req_fields = req_fields + CLASS_REQ_FIELDS
        if self.fleet is not None:                     # fleet only: the default header is unchanged
            req_fields = req_fields + FLEET_REQ_FIELDS
            self.route_log = CsvLog(self.out_dir / "routes.csv", ROUTE_FIELDS)
        self.req_log = CsvLog(self.out_dir / "requests.csv", req_fields)
        if self.tool_slowdown is not None:
            self.tool_log = CsvLog(self.out_dir / "tool_calls.csv", TOOL_CALL_FIELDS)
        self._send_ok = asyncio.Event()
        self._send_ok.set()
        self.events: List[str] = []
        self._stop = asyncio.Event()
        self._install_signals()
        connector = aiohttp.TCPConnector(limit=0, force_close=cfg.server.force_close_connections)
        self.http = aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=None))
        poller: Optional[MetricsPoller] = None
        poll_task: Optional[asyncio.Task] = None
        eng_pollers: List[MetricsPoller] = []          # fleet: one per engine (metrics_<name>.csv)
        eng_poll_tasks: List[asyncio.Task] = []
        sched_task: Optional[asyncio.Task] = None
        flush_task: Optional[asyncio.Task] = None
        gate_task: Optional[asyncio.Task] = None
        reset_task: Optional[asyncio.Task] = None
        stop_task: Optional[asyncio.Task] = None
        t_end = t_end_all = 0.0
        meta_extra: Dict[str, Any] = {
            "config_effective_file": "config_effective.yaml", "n_sessions_planned": len(plan),
            "resolved_rate_sessions_per_s": self.rate, "ramp_knots": self.ramp,
            "engine_label": cfg.meta.engine_label, "notes": cfg.meta.notes,
            "expected_turns_per_session": effective_mean_turns(cfg.workload),
            "duration_s_configured": cfg.run.duration_s,
            "time_convention": "seconds since run start (event-loop monotonic clock); wall time = t0_unix + t_s",
            "rlimit_nofile": nofile, "force_close_connections": cfg.server.force_close_connections,
            "output_feedback_configured": cfg.workload.output_feedback, "prompt_mode": cfg.workload.prompt_mode,
            "request_token_ids": cfg.server.request_token_ids, "content_salt": cfg.workload.content_salt,
            "start_state_verified": cfg.meta.start_state_verified, "start_state_detail": cfg.meta.start_state_detail,
            "arm": cfg.meta.arm, "analysis_t_burst_s": cfg.arrivals.analysis_t_burst_s,
            "gate_n_cap_configured": cfg.gate.n_cap, "gate_n_cap_resolved": self.n_cap,
            "lambda_ref_resolved": self._lambda_ref_value(),
            "uncached_tokens_ref_resolved": self.uncached_tokens_ref,
            "prereg_sha256": cfg.meta.prereg_sha256 or None, "prereg_file": cfg.meta.prereg_file or None}
        if cfg.meta.registration_sha256:               # P2 job path only (FREEZE_A.md Sec. 8 lines 1464-1465): other runs' keys are unchanged
            meta_extra["registration_sha256"] = cfg.meta.registration_sha256
            meta_extra["run_id"] = cfg.meta.run_id
            meta_extra["stage"] = cfg.meta.stage
        if self.rescue is not None:                    # rescue only: static / uncapped meta.json keys are unchanged
            meta_extra["gate_mode"] = self.gate_mode
            meta_extra["gate"] = {**self.rescue, "n_cap_resolved": self.n_cap}
        if self.tool_slowdown is not None:             # TOOLSLOW only: other runs' meta.json keys are unchanged
            ts = self.tool_slowdown
            meta_extra["tool_slowdown"] = {"t_s": float(ts.t_s), "width_s": float(ts.width_s), "add_s": float(ts.add_s),
                                           "applies_to": "tool calls whose sleep starts in [t_s, t_s + width_s)",
                                           "log": "tool_calls.csv"}
        if self.replay is not None:                    # replay only: other runs' meta.json keys are unchanged
            rp = cfg.workload.replay
            assert rp is not None
            meta_extra["replay"] = {"table": rp.table, "table_resolved": self.replay.path, "sha256": self.replay.sha256,
                                    "sha256_configured": rp.sha256, "n_trajectories": self.replay.n_traj,
                                    "mean_turns": self.replay.mean_turns,
                                    "mean_planned_prompt_tokens_per_session": self.replay.mean_prompt_tokens,
                                    "max_prompt_tokens": self.replay.max_prompt_tokens,
                                    "draw": "trajectory rng.integers(0, n_trajectories), rng = make_rng(seed, S_SPEC, origin, idx)"}
        if self.classes is not None:                   # workload.classes only: other runs' meta.json keys are unchanged
            meta_extra["classes"] = class_meta(cfg.workload, self.classes)
            meta_extra["class_stream"] = CLASS_STREAM
            meta_extra["burst_class"] = cfg.workload.burst_class
        if cfg.run.end_when_drained:                   # option only: other runs' meta.json keys are unchanged
            meta_extra["end_when_drained"] = True
            meta_extra["drained_at_s"] = None          # filled in when the run ends
        if cfg.arrivals.closed_start is not None:     # option only: other runs' meta.json keys are unchanged
            law = stationary_turn_law(cfg.workload)
            meta_extra["closed_start"] = {
                "mode": cfg.arrivals.closed_start, "random_stream": S_START, "n_slots": int(cfg.arrivals.closed_n),
                "law": "slot i < closed_n: start turn a with P(a) = P(T >= a) / E[T] (a = 1 .. max_turns), T | T >= a = "
                       "min(a - 1 + Geometric(1/mean_turns), max_turns), first prompt L0 + (a - 1)(Delta + d) fresh tokens; "
                       "replacement sessions start at turn 1",
                "expected_mean_turn": float(np.sum(np.arange(1, len(law) + 1) * law)),
                "start_turns": None}                   # filled in when the slots are spawned
        if self.reset_cfg is not None:                 # option only: other runs' meta.json keys are unchanged
            cr = self.reset_cfg
            meta_extra["context_reset"] = {"first_s": float(cr.first_s), "period_s": float(cr.period_s),
                                           "pause_s": float(cr.pause_s),
                                           "in_flight": cr.in_flight,
                                           "until_s": None if cr.until_s is None else float(cr.until_s),
                                           "reset_times_s": list(self.reset_times), "log": "context_resets.csv",
                                           "applies_to": "sessions alive at t_r (their next prompt is remapped to fresh ids of "
                                                         "the same length); in_flight=drain: no new request from t_r until the requests in flight "
                                                         "have finished and pause_s more seconds have passed; in_flight=run_on: no new "
                                                         "request is sent in [t_r, t_r + pause_s)"}
        if self.treatment is not None:                 # option only: other runs' meta.json keys are unchanged
            caps = arm_caps(cfg.workload)
            closed = cfg.arrivals.kind == "closed"
            meta_extra["treatment"] = {
                "max_turns": caps, "schedule": [[t, p] for t, p in treatment_schedule(self.treatment)],
                "assignment": f"treated iff assign_u < p(t); assign_u is one uniform per session from the stream (seed, {S_ASSIGN}, "
                              "origin, idx), independent of content_salt; p(t) is the p of the last schedule step with "
                              "t_start_s <= t",
                "assigned_at": "the session's start time (closed population)" if closed else "the planned arrival time",
                "log": "columns arm, assign_u, n_turns_raw in plan.csv and sessions.csv",
                "planned": None if closed else treatment_plan_stats(plan, cfg.workload)}
        if self.stop_rule is not None:                 # option only: other runs' meta.json keys are unchanged
            meta_extra["stop_rule"] = {
                **stop_rule_params(self.stop_rule), "hit_above": HIT_ABOVE, "by": "completion",
                "freeze_a_values": not stop_rule_freeze_a_deviations(self.stop_rule),
                "rule": "FREEZE_A.md Sec. 7.2 (e1_final.event's t_stop): follow-ups (status ok, turn >= 2) per bin [k bin_s, "
                        "(k+1) bin_s) of their completion time; hit: cached_tokens / prompt_tokens > hit_above; a closed bin is "
                        "low with >= min_followups follow-ups and hit fraction <= low, neutral with fewer; sessions in system at "
                        "an edge = planned arrivals at or before it minus sessions completed or failed at or before it; event: "
                        "the first low bin whose next k_bins - 1 non-neutral bins are low, with >= event_min_backlog sessions at "
                        "the end of the last of them; the rule fires at the first bin edge before duration_s, and not before "
                        "not_before_s, at which the event is confirmed, the current run of low bins (from the confirmation, "
                        "+1 per low bin, 0 at a high bin, neutral bins unchanged) is >= k_bins and sessions in system >= "
                        "min_backlog; the run ends grace_s later",
                "log": "outcome.stop_rule (bins up to the end of the run); one events.log line when the rule fires"}
            meta_extra["stopped_by_rule"] = None       # filled in when the run ends
            meta_extra["stopped_at_s"] = None
        if self._live_ctx is not None:                 # option only: other runs' meta.json keys are unchanged
            meta_extra["live_context_gauge"] = {"series": LIVE_CONTEXT_SERIES, "file": "metrics.csv", "unit": "tokens",
                                                "definition": LIVE_CONTEXT_DEFINITION}
        if self.fleet is not None:                     # fleet only: other runs' meta.json keys are unchanged
            fl = self.fleet
            meta_extra["fleet"] = {
                "servers": self.engine_resolved,
                "router": {"policy": fl.router.policy, "rel_factor": float(fl.router.rel_factor),
                           "abs_gap_s": float(fl.router.abs_gap_s)},
                "gate": fl.gate, "aimed_burst": fl.aimed_burst, "route_stream": ROUTE_STREAM,
                "expected_wait": "outstanding prompt tokens of the requests in flight to the engine / its all_miss_tokens_per_s",
                "files": {"requests": "requests.csv (columns engine, moved)",
                          "sessions": "sessions.csv (columns engine, engine_end, n_moves, gate_engine)",
                          "routes": "routes.csv (admit and move events)",
                          "metrics": "metrics.csv (fleet-wide client gauges only)",
                          "metrics_engine": {e.name: f"metrics_{e.name}.csv" for e in self.engines}}}

        def meta(status: str, ended: bool = False) -> None:
            write_meta(self.out_dir, build_meta(experiment=cfg.output.name, argv=argv, seeds=[self.seed],
                                                hardware=cfg.meta.hardware, git=git, t_start=t_start,
                                                t_end=datetime.now() if ended else None, extra=meta_extra,
                                                status=status))

        meta("starting")                      # a record exists even if the preflight fails
        try:
            need_fds = cfg.run.max_inflight + 256
            soft = nofile.get("soft_after")
            if soft is not None and soft != -1 and soft < need_fds:
                raise RuntimeError(f"RLIMIT_NOFILE soft limit {soft} < run.max_inflight + 256 = {need_fds} "
                                   f"(hard {nofile.get('hard')}): in-flight sockets would fail as connector errors")
            if self.fleet is None:
                meta_extra["server_models"] = await self._preflight()
            else:                                           # fleet: every engine, in list order; each must list the model
                models: Dict[str, Any] = {}
                for e in self.engines:
                    info = await self._preflight(e.base_url)
                    if info.get("model_check") != "ok":
                        raise RuntimeError(f"engine {e.name} at {e.base_url} did not list the configured model "
                                           f"{cfg.server.model!r} ({info.get('model_check')})")
                    models[e.name] = info
                meta_extra["server_models"] = models
            self._t0 = self._loop.time()
            meta_extra["t0_unix"] = time.time()             # wall-clock anchor of t_s = 0 (see module docstring)
            meta_extra["t0_utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            meta_extra["t0_monotonic_s"] = self._t0
            meta("running")
            if cfg.metrics.enabled and self.fleet is None:
                poller = MetricsPoller(self.http, cfg.server.base_url.rstrip("/") + cfg.server.metrics_path,
                                       cfg.metrics, self.out_dir, self.now, self._client_gauges)
                poller.open()
                poll_task = self._loop.create_task(poller.run())
            elif cfg.metrics.enabled:                       # fleet: fleet-wide gauges (no scrape) + one scraper per engine
                poller = MetricsPoller(self.http, None, cfg.metrics, self.out_dir, self.now, self._client_gauges)
                poller.open()
                poll_task = self._loop.create_task(poller.run())
                for e in self.engines:
                    ep = MetricsPoller(self.http, e.base_url + cfg.server.metrics_path, cfg.metrics, self.out_dir, self.now,
                                       (lambda i=e.index: self._engine_gauges(i)), file_name=f"metrics_{e.name}.csv",
                                       first_last_suffix=f"_{e.name}")
                    ep.open()
                    eng_pollers.append(ep)
                    eng_poll_tasks.append(self._loop.create_task(ep.run()))
            flush_task = self._loop.create_task(self._flusher())
            if self.rescue is not None:
                gate_task = self._loop.create_task(self._gate_control())
            if self.reset_cfg is not None:
                reset_task = self._loop.create_task(self._reset_control())
            if self.stop_rule is not None:
                if cfg.arrivals.kind != "closed":
                    self._planned_arrivals = sorted(float(sp.arrival_s) for sp in plan)
                stop_task = self._loop.create_task(self._stop_rule_watch())
            if cfg.arrivals.kind == "closed":
                for _ in range(cfg.arrivals.closed_n):
                    self._spawn_closed()
                if cfg.arrivals.closed_start is not None:
                    meta_extra["closed_start"]["start_turns"] = list(self.closed_start_turns)
                    meta_extra["closed_start"]["mean_start_turn"] = float(np.mean(self.closed_start_turns))
                    meta("running")
            else:
                sched_task = self._loop.create_task(self._scheduler(plan))
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=cfg.run.duration_s)
            except asyncio.TimeoutError:
                pass
            t_end = self.now()
            self._closing = True
            self.gate_at_stop = {"waiting": self.gate.waiting_new, "paused": self.gate.paused, "active": self.gate.active}
            if sched_task:
                sched_task.cancel()
            for t in list(self.tasks.values()):
                t.cancel()
            await asyncio.gather(*([sched_task] if sched_task else []), *self.tasks.values(),
                                 return_exceptions=True)
            t_end_all = self.now()
        except BaseException as e:
            meta_extra["error"] = f"{type(e).__name__}: {e}"
            meta("failed", ended=True)
            raise
        finally:
            for t in (poll_task, flush_task, gate_task, reset_task, stop_task, *eng_poll_tasks):
                if t:
                    t.cancel()
            await asyncio.gather(*[t for t in (poll_task, flush_task, gate_task, reset_task, stop_task, *eng_poll_tasks) if t],
                                 return_exceptions=True)
            if poller:
                poller.close()
            for ep in eng_pollers:
                ep.close()
            self._remove_signals()
            await self.http.close()
            self._finalize_files()
        counts = {"sessions_planned": len(plan), "sessions_started": len(self.states),
                  "sessions_completed": sum(s.status == "completed" for s in self.states.values()),
                  "sessions_failed": sum(s.status == "failed" for s in self.states.values()),
                  "sessions_cancelled": sum(s.status == "cancelled" for s in self.states.values()),
                  "sessions_never_admitted": sum(s.t_admit is None for s in self.states.values()),
                  "requests_total": self.n_req, "requests_ok": self.n_ok, "requests_error": self.n_err,
                  "requests_cancelled": self.n_cancel, "max_inflight_seen": self.max_inflight_seen,
                  "metrics_scrapes": poller.n_scrapes if poller else 0,
                  "metrics_scrape_failures": poller.n_failures if poller else 0,
                  "metrics_skipped_ticks": poller.n_skipped_ticks if poller else 0}
        if self.gate_mode == "shed":
            counts["sessions_rejected"] = sum(s.status == "rejected" for s in self.states.values())
        if self.fleet is not None:                     # fleet: scrapes are the engines' (the fleet-wide poller only writes gauges)
            if self.fleet.gate == "per_engine_shed":
                counts["sessions_rejected"] = sum(s.status == "rejected" for s in self.states.values())
            counts["metrics_scrapes"] = int(sum(ep.n_scrapes for ep in eng_pollers))
            counts["metrics_scrape_failures"] = int(sum(ep.n_failures for ep in eng_pollers))
            counts["metrics_skipped_ticks"] = int(sum(ep.n_skipped_ticks for ep in eng_pollers))
            poller = eng_pollers[0] if eng_pollers else None
        if poller and poller.first_scrape_unix is not None:
            meta_extra["first_metrics_scrape_unix"] = poller.first_scrape_unix
            meta_extra["first_metrics_scrape_t_s"] = poller.first_scrape_t_s
        meta_extra["outcome"] = {"abort_reason": self.abort_reason, "t_abort_s": self.t_abort, "t_end_s": t_end,
                                 "t_end_incl_cancel_s": t_end_all, **counts,
                                 "errors_by_kind": dict(self.err_kinds), "gate": self._gate_outcome(),
                                 "output_ids_source_counts": dict(self.src_counts),
                                 "prompt_tokens_mismatch": self.n_prompt_mismatch,
                                 "prompt_tokens_missing_in_response": self.n_prompt_missing}
        if self.tool_slowdown is not None:
            meta_extra["outcome"]["tool_slowdown"] = {"n_tool_calls": self.n_tool_calls,
                                                      "n_tool_calls_slowed": self.n_tool_calls_slowed}
        if cfg.run.end_when_drained:
            meta_extra["drained_at_s"] = self.drained_at_s
            meta_extra["outcome"]["drained_at_s"] = self.drained_at_s
        if self.reset_cfg is not None:
            meta_extra["outcome"]["context_reset"] = {
                "n_events": len(self.reset_rows), "n_events_planned": len(self.reset_times),
                "sessions_reset_total": int(sum(r["sessions_reset"] for r in self.reset_rows)),
                "context_tokens_invalidated_total": int(sum(r["context_tokens_invalidated"] for r in self.reset_rows)),
                "turns_sent_with_remapped_context": self.n_turns_remapped,
                "turns_sent_after_first_remap": self.n_turns_after_remap}
        if self.treatment is not None:
            meta_extra["outcome"]["treatment"] = {
                arm: {"sessions_started": sum(s.plan.arm == arm for s in self.states.values()),
                      "sessions_completed": sum(s.plan.arm == arm and s.status == "completed" for s in self.states.values()),
                      "turns_completed": int(sum(s.turns_completed for s in self.states.values() if s.plan.arm == arm))}
                for arm in arm_caps(cfg.workload)}
        if self.classes is not None:
            meta_extra["outcome"]["classes"] = {
                c.name: {"sessions_started": sum(s.plan.session_class == c.name for s in self.states.values()),
                         "sessions_completed": sum(s.plan.session_class == c.name and s.status == "completed"
                                                   for s in self.states.values()),
                         "turns_completed": int(sum(s.turns_completed for s in self.states.values()
                                                    if s.plan.session_class == c.name))}
                for c in self.classes}
        if self.fleet is not None:
            fo: Dict[str, Any] = {}
            for e in self.engines:
                d: Dict[str, Any] = dict(self.engine_stats[e.index])
                if self.engine_gates is not None:
                    g = self.engine_gates[e.index].summary()
                    d["gate"] = {k: g[k] for k in STATIC_GATE_OUTCOME_KEYS}
                    d["gate"]["n_moved_in"] = int(getattr(self.engine_gates[e.index], "n_moved_in", 0))
                ep = eng_pollers[e.index] if e.index < len(eng_pollers) else None
                d["metrics_scrapes"] = ep.n_scrapes if ep else 0
                d["metrics_scrape_failures"] = ep.n_failures if ep else 0
                fo[e.name] = d
            meta_extra["outcome"]["fleet"] = fo
        if self._stop_state is not None:
            # the backlog of every full bin the watcher was not asked about (the edge at duration_s, the bins after a stop with
            # grace_s, all bins after a watcher error) is filled in from the plan and the recorded end times before the event
            # is read, so that an event confirmed in the last bin is found as e1_final.event finds it (Sec. 7.1 line 1167)
            eor = self._stop_state.end_of_run(t_end, self._backlog_at)
            bins, ev = eor["bins"], eor["walk"]
            k_star = trailing_low_start([b["state"] for b in bins if b["state"] != PARTIAL_S])
            fired = self.stop_fired or {}
            meta_extra["stopped_by_rule"] = self.stopped_at_s is not None
            meta_extra["stopped_at_s"] = self.stopped_at_s
            meta_extra["outcome"]["stop_rule"] = {
                "stopped_by_rule": self.stopped_at_s is not None, "stopped_at_s": self.stopped_at_s,
                "fired": self.stop_fired is not None, "fired_at_s": fired.get("fired_at_s"),
                "fired_bin": fired.get("fired_bin"),
                "sessions_in_system_at_fire": fired.get("sessions_in_system_at_fire"),
                "sessions_live_at_fire": fired.get("sessions_live_at_fire"),
                "n_low_bins_at_fire": fired.get("n_low_bins_at_fire"),
                "event_from_s": None if ev["event_bin"] is None else ev["event_bin"] * self._stop_state.bin_s,
                "event_confirmed_s": None if ev["confirm_bin"] is None else (ev["confirm_bin"] + 1) * self._stop_state.bin_s,
                "cached_reported": self._stop_state.cached_seen,
                "n_full_bins": eor["n_full"],
                "backlog_filled_at_end_bins": eor["backlog_filled_bins"],
                "trailing_low_from_s": None if k_star is None else k_star * self._stop_state.bin_s,
                "error": self.stop_rule_error, "bins": bins}
        meta("finished", ended=True)
        return Outcome(out_dir=self.out_dir, abort_reason=self.abort_reason, t_end_s=t_end, counts=counts,
                       drained_at_s=self.drained_at_s, stopped_at_s=self.stopped_at_s)

    def _gate_outcome(self) -> Dict[str, Any]:
        """outcome.gate: the gate summary. Static / uncapped runs keep exactly the keys of the CAPPED client before the
        rescue arm (``STATIC_GATE_OUTCOME_KEYS``). A rescue run adds the pause counters, the mode, engage / release times,
        pause statistics per session, the gate queues when the run stopped (``n_still_waiting_at_end`` /
        ``n_still_paused_at_end``, taken before the end-of-run cancel empties them) and the gate state after the cancel
        (``active_after_end`` / ``queued_after_end``: both 0 unless a slot leaked)."""
        g = self.gate.summary()
        if self.rescue is None:
            return {k: g[k] for k in STATIC_GATE_OUTCOME_KEYS}
        ses = list(self.states.values())
        stop = self.gate_at_stop or {}
        g.update(mode=self.gate_mode, n_cap_engaged=self.n_cap, t_on_s=self.rescue["t_on_s"], t_engage=self.t_engage,
                 t_release=self.t_release, released=self.t_release is not None,
                 n_still_waiting_at_end=stop.get("waiting"), n_still_paused_at_end=stop.get("paused"),
                 active_at_stop=stop.get("active"), active_after_end=self.gate.active,
                 queued_after_end=self.gate.waiting, gate_control_error=self.gate_control_error,
                 n_sessions_paused=sum(1 for s in ses if s.n_pauses > 0),
                 n_sessions_paused_at_end=sum(1 for s in ses if s.paused_since is not None),
                 pause_session_s_total=float(sum(s.pause_s_total for s in ses)),
                 gate_wait_session_s_total=float(sum(s.gate_wait_s for s in ses)),
                 n_gate_events=len(self.gate.events))
        return g

    async def _flusher(self) -> None:
        try:
            while True:
                await asyncio.sleep(self.cfg.run.flush_every_s)
                self.req_log.flush()
                if self.tool_log is not None:
                    self.tool_log.flush()
                if self.route_log is not None:
                    self.route_log.flush()
        except asyncio.CancelledError:
            pass

    def _session_fields(self) -> List[str]:
        """sessions.csv header: base, treatment, then replay or class columns (SPEC Sec. 3 order); the default is SESSION_FIELDS."""
        fields = SESSION_FIELDS + TREATMENT_FIELDS if self.treatment is not None else SESSION_FIELDS
        if self.classes is not None:
            fields = fields + CLASS_PLAN_FIELDS
        elif self.replay is not None:
            fields = fields + REPLAY_PLAN_FIELDS
        if self.fleet is not None:
            fields = fields + FLEET_SESSION_FIELDS
        return fields

    def _finalize_files(self) -> None:
        """Close request log (and the TOOLSLOW tool-call log); write sessions.csv, events.log and (rescue runs) gate_events.csv."""
        self.req_log.close()
        if self.tool_log is not None:
            self.tool_log.close()
        if self.route_log is not None:
            self.route_log.close()
        with open(self.out_dir / "sessions.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=self._session_fields())
            w.writeheader()
            for sid in sorted(self.states):
                s = self.states[sid]
                row = {"sid": sid, "origin": s.plan.origin, "idx": s.plan.idx, "arrival_s": s.plan.arrival_s,
                       "n_turns": s.plan.n_turns, "t_first_send": s.t_first_send, "t_end": s.t_end,
                       "turns_completed": s.turns_completed, "status": s.status,
                       "t_admit": "" if s.t_admit is None else s.t_admit, "gate_wait_s": s.gate_wait_s,
                       "gate_censored": int(s.t_admit is None and s.status != "rejected"), "n_pauses": s.n_pauses,
                       "pause_s_total": s.pause_s_total, "pause_censored": int(s.paused_since is not None)}
                if self.treatment is not None:
                    row.update(_treatment_row(s.plan))
                if self.classes is not None:
                    row.update(_class_row(s.plan))
                elif self.replay is not None:
                    row["traj_id"] = s.plan.traj_id
                if self.fleet is not None:
                    row.update({"engine": "" if s.engine_admit is None else self.engines[s.engine_admit].name,
                                "engine_end": "" if s.home is None else self.engines[s.home].name,
                                "n_moves": s.n_moves, "gate_engine": s.gate_engine})
                w.writerow(row)
        if self.rescue is not None:
            with open(self.out_dir / "gate_events.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=GATE_EVENT_FIELDS)
                w.writeheader()
                for ev in sorted(self.gate.events, key=lambda e: e["t_s"]):
                    w.writerow({k: ("" if ev.get(k) is None else ev.get(k)) for k in GATE_EVENT_FIELDS})
        if self.reset_cfg is not None:
            with open(self.out_dir / "context_resets.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=RESET_EVENT_FIELDS)
                w.writeheader()
                for row in self.reset_rows:
                    w.writerow(row)
        (self.out_dir / "events.log").write_text("\n".join(self.events) + ("\n" if self.events else ""))


def _treatment_row(sp: SessionPlan) -> Dict[str, Any]:
    """The TREATMENT_FIELDS of a session planned with workload.treatment."""
    return {"arm": sp.arm, "assign_u": sp.assign_u, "n_turns_raw": sp.n_turns_raw}


def _class_row(sp: SessionPlan) -> Dict[str, Any]:
    """The CLASS_PLAN_FIELDS of a session planned with workload.classes (traj_id empty for a law class)."""
    return {"session_class": sp.session_class, "traj_id": "" if sp.traj_id is None else sp.traj_id}


def write_plan_csv(path: Path, plan: List[SessionPlan], treatment: Optional[bool] = None, replay: Optional[bool] = None,
                   classes: Optional[bool] = None) -> None:
    """Write plan.csv. ``treatment``: add the TREATMENT_FIELDS columns (a run with workload.treatment); ``replay``: add traj_id
    (workload.kind=replay); ``classes``: add session_class, traj_id (workload.classes). Each None (the default) decides from the plan
    itself, whose sessions carry an arm / a traj_id without a class / a class exactly when the option is set (an empty plan keeps
    the default header unless the flag is True). Replay and class plans sum tool times with math.fsum (exact, so the PC's Python
    3.12 and Nova's 3.11 write the same text); the default plan is unchanged."""
    if treatment is None:
        treatment = any(sp.arm for sp in plan)
    if classes is None:
        classes = bool(plan) and plan[0].session_class is not None
    if replay is None:
        replay = bool(plan) and plan[0].traj_id is not None and plan[0].session_class is None
    if classes:
        replay = False
    fields = PLAN_FIELDS + TREATMENT_FIELDS if treatment else PLAN_FIELDS
    if classes:
        fields = fields + CLASS_PLAN_FIELDS
    elif replay:
        fields = fields + REPLAY_PLAN_FIELDS
    exact = bool(classes or replay)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for sp in plan:
            row = {"sid": sp.sid, "origin": sp.origin, "idx": sp.idx, "arrival_s": sp.arrival_s, "n_turns": sp.n_turns,
                   "tool_time_total_s": float(math.fsum(sp.tool_times_s)) if exact else float(sum(sp.tool_times_s))}
            if treatment:
                row.update(_treatment_row(sp))
            if classes:
                row.update(_class_row(sp))
            elif replay:
                row["traj_id"] = sp.traj_id
            w.writerow(row)


def run_experiment(cfg: Config, raw_cfg: Dict[str, Any], cfg_path: str | Path, argv: List[str],
                   repo_dir: Path) -> Outcome:
    """Create the result dir, capture git state first, run the generator, write all outputs. Blocking."""
    git = git_info(repo_dir)                       # captured at START, before anything else
    t_start = datetime.now()
    out_dir = new_result_dir(cfg.output.root, cfg.output.name)
    Path(out_dir / "config.yaml").write_text(Path(cfg_path).read_text())
    (out_dir / "config_effective.yaml").write_text(yaml.safe_dump(raw_cfg, sort_keys=False))
    gen = LoadGenerator(cfg, raw_cfg, out_dir, repo_dir)
    plan = gen.build_plan()
    write_plan_csv(out_dir / "plan.csv", plan, treatment=cfg.workload.treatment is not None, replay=gen.replay is not None,
                   classes=gen.classes is not None)
    return asyncio.run(gen.run(argv, git, t_start, plan))

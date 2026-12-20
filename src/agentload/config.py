"""Typed, file-driven configuration for the load generator.

Configs live in ``configs/agentload_*.yaml``. The first key of every config is ``research_question``.
Unknown keys are rejected so typos in a config (or in a ``--set`` override) fail loudly.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml


@dataclass
class ServerCfg:
    base_url: str = "http://127.0.0.1:8000"
    model: str = "mock"
    completions_path: str = "/v1/completions"
    metrics_path: str = "/metrics"
    health_path: str = "/health"
    models_path: str = "/v1/models"
    request_timeout_s: float = 7200.0
    # One TCP connection per request (no keep-alive reuse). Idle pooled connections race with the server's own
    # keep-alive timeout (uvicorn defaults to ~5 s, about the tool time); a reused connection that the server just
    # closed fails with ServerDisconnectedError and would silently kill a whole session. Localhost connects are cheap.
    force_close_connections: bool = True
    # merged into every request body; SGLang and vLLM both accept ``ignore_eos``
    extra_body: Dict[str, Any] = field(default_factory=lambda: {"ignore_eos": True})
    # adds ``return_token_ids: true`` to the body (vLLM); harmless to leave on only if the engine accepts it
    request_token_ids: bool = False
    # dotted paths into the response JSON where output token ids may live (first present wins)
    output_ids_paths: List[str] = field(default_factory=lambda: ["choices.0.token_ids", "choices.0.output_ids",
                                                                 "choices.0.meta_info.output_ids"])


@dataclass
class WorkloadCfg:
    prompt_mode: str = "tokens"            # tokens | text
    initial_context_tokens: int = 2000     # L0
    new_prompt_tokens: int = 550           # Delta
    decode_tokens: int = 100               # d  (max_tokens, ignore_eos)
    mean_turns: float = 15.0               # Geometric(1/mean_turns) on {1,2,...}
    max_turns: int = 60
    tool_time_mean_s: float = 5.0
    tool_time_dist: str = "exp"            # exp | lognormal | const
    tool_time_cv: float = 1.5              # lognormal only
    token_id_low: int = 1000               # synthetic token ids are uniform on [low, high)
    token_id_high: int = 100000
    text_words_per_token: float = 1.0      # text mode: words emitted per requested token
    temperature: float = 0.0
    # tokens mode: where the next prompt's "previous model output" comes from.
    #   auto: server-returned ids if the response has them, else synthetic ids (logged per request)
    #   server: server ids only (a missing id list is an error);  synthetic: always synthetic ids
    #   REAL-ENGINE RUNS MUST PIN server|synthetic (slurm/common.sh requires OUTPUT_FEEDBACK for non-smoke modes and
    #   the analysis flags runs whose output_ids_source is mixed or differs across compared runs); auto is for the
    #   Stage-0 smoke run and the mock only.
    output_feedback: str = "auto"
    # text mode is not token-stable on a real engine (decoded text is re-tokenized, BPE merges can cross chunk
    # boundaries) and counts words, not tokens: it is accepted only for mock engines unless this flag is set.
    allow_text_mode: bool = False
    # per-run salt mixed into the CONTENT streams only (arrival and spec streams stay common across runs). The job
    # scripts give every run in a job a different salt, so a flush that silently failed cannot make the next run's
    # prompts hit the previous run's cache. 0 = the unsalted legacy streams.
    content_salt: int = 0
    # Optional tool-latency spike (plan N3, TOOLSLOW): every tool call whose sleep STARTS (the agent's previous response
    # completed) at t in [t_s, t_s + width_s) sleeps its drawn tool time plus add_s; tool calls starting outside the window
    # are unchanged. Logged per call in tool_calls.csv (only when set). null (the default) = no slowdown: the client, plan.csv
    # and every output file are then exactly those of the client before the option existed.
    tool_slowdown: Optional["ToolSlowdownCfg"] = None
    # Optional cache-invalidation events (exploratory, "weight updates" of asynchronous RL; see ContextResetCfg). null (the
    # default) = no events: the client, plan.csv and every output file are then exactly those of the client before the option.
    context_reset: Optional["ContextResetCfg"] = None
    # Optional per-session treatment with a schedule (exploratory P2; see TreatmentCfg): each arriving session is "treated" with
    # probability p(t) at its arrival time t and then runs under treatment.max_turns instead of max_turns. null (the default) =
    # no treatment: the client, plan.csv, sessions.csv and every meta key are then exactly those of the client before the option.
    treatment: Optional["TreatmentCfg"] = None
    # Where the per-session lengths and tool times come from. ``law`` (the default): the fields above (L0, Delta, d, geometric turn
    # count, tool-time law); the client, plan.csv and every output file are then exactly those of the client before the option.
    # ``replay``: a length-and-timing replay table (see ReplayCfg); every session draws one trajectory of the table and replays its
    # turn count, per-turn prompt growth, per-turn max_tokens and tool times. The law fields are then not used for lengths or times.
    kind: str = "law"
    replay: Optional["ReplayCfg"] = None
    # Optional session-class mixture (FLEET; see ClassCfg and paper_icml/fleet_2026-12-03/SPEC.md Sec. 1.2): [] (the default) =
    # no classes: the client and every output file are then exactly those of the client before the option.
    classes: List["ClassCfg"] = field(default_factory=list)
    burst_class: Optional[str] = None      # a class name: every burst session is of this class (no class draw); null = burst sessions draw


@dataclass
class ReplayCfg:
    """``workload.kind: replay`` (TRACE, REALISM_PLAN.md Sec. 1.3 and 1.5). ``table``: path of the replay table (CSV with columns
    traj_id, turn, prompt_tokens, decode_tokens, append_after, tool_after_s; one row per kept turn), absolute or relative to the
    repository root of the running code (the parent of ``src/``). ``sha256``: the table's sha256; the table is refused when its
    bytes hash to anything else."""
    table: str = ""
    sha256: str = ""


@dataclass
class ClassCfg:
    """One session class of ``workload.classes``. ``share`` > 0 (shares sum to 1). ``kind`` law: ``law`` holds any of the eight law
    fields (CLASS_LAW_KEYS), each defaulting to the top-level workload field of the same name. ``kind`` replay: ``replay`` is a
    {table, sha256} as ReplayCfg. The class of a session is drawn from its own stream (agentload.workload.class_draw)."""
    name: str = ""
    share: float = 0.0
    kind: str = "law"
    law: Dict[str, Any] = field(default_factory=dict)
    replay: Optional[ReplayCfg] = None


CLASS_LAW_KEYS = ("initial_context_tokens", "new_prompt_tokens", "decode_tokens", "mean_turns", "max_turns",
                  "tool_time_mean_s", "tool_time_dist", "tool_time_cv")


@dataclass
class ToolSlowdownCfg:
    t_s: float = 0.0                       # window start (seconds since run start)
    width_s: float = 0.0                   # window length: a tool call starting in [t_s, t_s + width_s) is slowed
    add_s: float = 0.0                     # seconds added to that tool call's drawn tool time


@dataclass
class ContextResetCfg:
    """Emulated weight updates (exploratory X2). At t_r = first_s + k * period_s (k = 0, 1, ...; t_r < until_s when given and
    t_r < run.duration_s): (a) the client sends no NEW request while the update runs. ``in_flight: drain`` (default; a weight
    sync that waits for running generation to finish): from t_r no new request is sent, the requests in flight at t_r run to
    completion (that wait is ``drain_s`` in context_resets.csv), then the engine is idle for ``pause_s`` seconds and sends resume
    (a reset never starts before the previous one has finished, so ``t_actual_s`` can exceed ``t_r`` when a drain is long).
    ``in_flight: run_on`` (the first version of the option): the pause is the clock window [t_r, t_r + pause_s); requests in
    flight at t_r keep running inside it, so the engine is idle for less than ``pause_s`` and for a latency-dependent time;
    (b) every session alive at t_r (gated, in a request, in a tool
    call or ready) has its context remapped: from its next prompt on, the whole context so far is replaced by fresh random token
    ids of exactly the same length (a per-session-and-reset seeded stream), so that prompt shares no prefix with anything the
    engine has cached. Sessions arriving after t_r are unaffected."""
    first_s: float = 0.0
    period_s: float = 0.0
    pause_s: float = 0.0
    until_s: Optional[float] = None
    in_flight: str = "drain"               # drain | run_on (see the class docstring)


@dataclass
class TreatmentCfg:
    """Per-session treatment with a schedule (exploratory P2: a mix of two session laws in one run, staged rollout, rollback).

    ``schedule`` is a list of steps ``[t_start_s, p]``: the first start is 0, starts are strictly increasing and inside the run,
    every p is in [0, 1]; p(t) is the p of the last step whose start is <= t (piecewise constant, a step takes effect AT its
    start). A constant fraction is the one-step schedule ``[[0, p]]``; a rollback is a later step with p = 0.

    Assignment. Session (origin, idx) draws one uniform u from the seeded stream (seed, S_ASSIGN, origin, idx): the run seed and
    the session's identity only, never ``content_salt`` (the job glue gives every run its own salt) and never the rate, the gate
    or the other sessions. The session is TREATED iff u < p(arrival time). So for one seed and one arrival plan the treated set
    at fraction p is a subset of the treated set at any larger p, and repeats of a run share the assignment.

    Arms. A control session runs min(raw, workload.max_turns) turns, a treated session min(raw, treatment.max_turns) turns, raw
    being the session's Geometric(1/mean_turns) draw. Both arms use the session's own spec stream, so the shorter session's tool
    times are a prefix of the longer one's and (content being keyed by session and turn) so are its prompts: with a larger
    treated cap the treated session is the control session continued. Everything else of the workload is common to both arms.

    Which arrival time: the planned arrival for the open kinds (base, burst and batch sessions alike, each by its own arrival
    time; a client-side gate delays admission, not assignment), the spawn time for a closed population (the first closed_n at
    about 0, every replacement when it starts). Sessions in flight at a step keep their arm. tool_slowdown, context_reset and
    the gate act on treated and control sessions alike and are unchanged."""
    max_turns: int = 0                     # the treated arm's turn cap (required, >= 1); the control arm keeps workload.max_turns
    schedule: List[List[float]] = field(default_factory=list)   # steps [[t_start_s, p], ...] (required), see the docstring


@dataclass
class BurstCfg:
    n: int = 200
    t_s: float = 5000.0
    width_s: float = 60.0


@dataclass
class BatchCfg:
    """Synchronous rollout batch (exploratory X1): exactly ``n`` sessions with arrival times evenly spaced in
    [t_s, t_s + width_s) (all at t_s when width_s is 0), and nothing else. Session i (origin "base", idx i) arrives at
    t_s + i * width_s / n."""
    n: int = 0
    t_s: float = 0.0
    width_s: float = 0.0


@dataclass
class ArrivalsCfg:
    kind: str = "constant"                 # constant | ramp | closed | batch
    rate: Optional[float] = None           # sessions/s (constant)
    rate_mult: Optional[float] = None      # alternative: rate = rate_mult * lambda_ref
    lambda_ref: Optional[Any] = None       # float, or "path/to/summary.json:key" (see config.resolve_rate)
    # ANALYSIS REFERENCE ONLY (the generator never uses it for load): the all-miss uncached prefill tokens/s of E0a that trap
    # criterion (a) compares the post-burst prefill-token rate with. float, or "path/to/calibration.json:key"
    # (``all_miss_uncached_tokens_per_s``); resolved at run start and recorded in meta.json. A placeholder fails loudly.
    uncached_tokens_ref: Optional[Any] = None
    ramp: List[List[float]] = field(default_factory=list)   # knots [[t_s, rate], ...], piecewise linear
    ramp_is_mult: bool = False             # true: ramp rates are multiples of lambda_ref (resolve_ramp)
    closed_n: int = 0                      # closed: population kept constant (replace on completion)
    # closed only: how the closed_n slots start. null (the default) = every slot starts a fresh session at turn 1 (the client before
    # the option, byte for byte). "stationary" = slot i's first session starts at a turn a_i drawn with P(a) proportional to
    # P(T >= a), its first prompt a synthetic context of L0 + (a_i - 1)(Delta + d) tokens (workload.stationary_start_spec); every
    # replacement session starts at turn 1 as before. Recorded in meta.json (key closed_start) only when set. SAT's option (sat-reg
    # e6467bb0), ported; on this branch also refused with workload.treatment, workload.kind=replay and workload.classes.
    closed_start: Optional[str] = None
    burst: Optional[BurstCfg] = None
    batch: Optional[BatchCfg] = None       # kind=batch: the one synchronous batch (the only arrivals of the run)
    # ANALYSIS REFERENCE ONLY (the generator ignores it): the burst time t_b of the paired BURST arm. The NOBURST arm has
    # ``burst: null`` but is evaluated over the same post-burst window, so every arm's config records the same t_b.
    analysis_t_burst_s: Optional[float] = None


@dataclass
class GateCfg:
    """Client-side session cap (the CAPPED arm). Sessions still ARRIVE on the open-loop schedule; the gate sits between
    arrival and the first request: at most ``n_cap`` sessions are admitted (= active: admitted and not yet ended,
    including their tool-time sleeps); the rest wait in a FIFO queue and their wait is logged. ``n_cap`` is an int, or
    ``"path/to/mu_curve.json:n_cap"`` (the Stage-C result, argmax of the closed-population curve mu(n)), resolved like
    ``arrivals.lambda_ref``. null = no gate.

    ``mode`` selects when the cap acts:

    * ``static`` (default; the CAPPED arm): the cap holds from t = 0. The rescue-only keys below must stay unset.
    * ``rescue`` (the RESCUE arm): the run is uncapped until ``t_on_s`` (so the client is byte-identical to the BURST arm
      before it), then the cap is set to ``n_cap``. The cap cannot evict, so it drops below the active count by
      attrition, and with ``pause_at_turns`` a session whose tool call ends while active > cap gives up its slot and
      waits in a resume deque that is served before new arrivals (FIFO within each). From ``t_on_s + min_on_s`` the
      gate checks every ``release_check_s`` seconds (ticks at ``t_on_s + k * release_check_s``) and is released
      (cap removed, both queues drained in order) at the first tick at which the arrival queue and the resume deque
      have both been empty continuously for ``release_hold_s``. There is no forced release. Requires ``n_cap``,
      ``t_on_s`` and ``pause_at_turns``."""
    n_cap: Optional[Any] = None
    mode: str = "static"                   # static | rescue
    t_on_s: Optional[float] = None         # rescue: when the cap is engaged (seconds since run start)
    pause_at_turns: Optional[bool] = None  # rescue: pause over-cap sessions at their next tool-call boundary
    release_hold_s: Optional[float] = None # rescue: both queues empty this long -> release (default 300)
    min_on_s: Optional[float] = None       # rescue: no release before t_on_s + min_on_s (default 600)
    release_check_s: Optional[float] = None  # rescue: release-check tick (default 10)


GATE_RESCUE_DEFAULTS = {"release_hold_s": 300.0, "min_on_s": 600.0, "release_check_s": 10.0}
_GATE_RESCUE_KEYS = ("t_on_s", "pause_at_turns", "release_hold_s", "min_on_s", "release_check_s")


@dataclass
class StopRuleCfg:
    """Client stop rule (P2): end the run at the first bin edge at which the stop rule of FREEZE_A.md Sec. 7.2 holds. The
    bookkeeping and the decision are :mod:`agentload.stoprule`; the decision is a copy of ``analysis/icml_p2/e1_final.py::event``
    (the reference that Sec. 7.1 line 1173 names), checked against it on 11,262 bin tables
    (tests/test_agentload_stop_rule_reference.py).

    The table. The client counts, per bin ``[k bin_s, (k+1) bin_s)`` of the run clock, the follow-up turns (status ok, turn >= 2)
    that COMPLETED in it and how many were hits (cached_tokens / prompt_tokens > 0.5) (Sec. 7.1 lines 1157-1159). A closed bin
    is *low* when it has at least ``min_followups`` follow-ups and a hit fraction <= ``low``; with fewer follow-ups it is
    *neutral*, otherwise *high* (Sec. 7.1 lines 1160-1161). While the engine has reported no cached count at all every bin is
    neutral. At each bin edge the client counts the sessions in the system as Sec. 7.1 lines 1163-1166 define them: sessions
    whose PLANNED arrival (the arrival plan, ``plan.csv``) is at or before the edge minus sessions that ended (completed or
    failed; their ``t_end`` in ``sessions.csv``) at or before it. A closed population has no plan; there the arrivals are the
    sessions the client has started.

    The rule. The *event* (Sec. 7.1 lines 1162-1163) is the first low bin whose next ``k_bins - 1`` non-neutral bins are low,
    with at least ``event_min_backlog`` sessions in the system at the end of the last of them (the confirmation bin). The rule
    FIRES at the end edge of bin k when (i) the event is confirmed at or before bin k, (ii) the current run of low bins at k is
    at least ``k_bins`` (counted from the confirmation bin, where it is ``k_bins``: a low bin adds one, a high bin sets it to
    0, a neutral bin leaves it), (iii) at least ``min_backlog`` sessions are in the system at that edge (Sec. 7.2 lines
    1178-1179), and (iv) the edge is at or after ``not_before_s``. The rule can fire at the end of a neutral bin. A bin edge at
    or after ``run.duration_s`` is not evaluated (the run ends there anyway): where ``e1_final.event`` gives ``t_stop`` equal
    to the run's horizon, the client does not stop.

    The registered values (Freeze A): ``bin_s`` 600, ``low`` 0.2, ``min_followups`` 5, ``k_bins`` 2, ``event_min_backlog`` 100,
    ``min_backlog`` 600, ``grace_s`` 0, ``not_before_s`` 0 (:data:`agentload.stoprule.FREEZE_A_SEC_7_2`;
    :func:`stop_rule_freeze_a_deviations` lists the keys of a block that differ). Other values are for tests and exploratory
    runs only; with them the rule is the same rule with other numbers.

    Meaning of the first round's keys. ``bin_s``, ``low``, ``min_followups`` and ``grace_s`` keep their meaning. ``k_bins`` was
    the number of CONSECUTIVE low bins (a neutral bin restarted the count); it is now the length of the low run that confirms
    the event and the length the current run of low bins must have, both with neutral bins skipped (Sec. 7.1 line 1162, Sec. 7.2
    line 1179). ``min_backlog`` was compared with the client's live count of sessions not yet ended; it is now compared with the
    count from planned arrivals above. ``event_min_backlog`` is new (default 0: no condition). ``not_before_s`` (default 0) is
    for a run whose later part must be observed whatever happens before it (a rollback schedule); Freeze A has no such
    condition, and Sec. 7.2 lines 1184-1186 turns the rule off in the rollback runs instead.

    Why ``not_before_s`` exists (the first round's reasoning, kept). A run with a ``workload.treatment`` schedule that has a
    rollback step must be observed after the rollback whatever happens before it: set ``not_before_s`` past the rollback plus
    the time the recovery is to be watched. Before it the watcher keeps the bin table and records each bin's backlog but never
    fires; at the first bin edge at or after it the rule is the ordinary one. Without it the rule is for constant-fraction runs:
    it would end a rollout run ``k_bins`` bins after the trap, before the rollback. ``k_bins`` >= 2 is the tested use;
    ``k_bins`` = 1 stops at the first low bin, and one real run (pool sweep 20261031-093158, 600 s bins) has a single low bin
    followed by a recovery, which it would have stopped as a trap.

    Why ``grace_s`` ends through the ordinary path (kept). After the grace the run is not aborted but closed like a run that
    reached ``duration_s``, so its files are complete and the reader treats it like any other run; with ``grace_s`` > 0 the
    run has bins after the stop edge, the reader reads those too, and their backlogs are filled in at the end of the run (the
    watcher was not asked about them). A registered run has ``grace_s`` 0 (Sec. 7.2: the run ends at the bin boundary).

    When it fires the run goes on unchanged for ``grace_s`` more seconds (0 in a registered run) and then ends through the
    ordinary end-of-run path: nothing new is admitted or sent, requests in flight are cancelled and logged ``status=cancelled``,
    ``sessions.csv`` and ``meta.json`` are written. It is not an abort (``abort_reason`` stays null, exit code 0). If
    ``run.duration_s`` comes first, the run ends there as without the rule. A rule that never fires changes nothing in the run:
    it only adds its record to ``meta.json``.

    Fit with the event. Bins are by completion time, so every bin that has closed is final, and the decision at a bin edge uses
    only the bins up to it. A run stopped at the edge after bin k therefore has the bins 0 .. k of the same run left alone; the
    event, which the stop needs, lies in them, and "the rule changes no event time" (Sec. 7.2 line 1181) holds by construction.

    Never shorten a run by lowering ``run.duration_s`` instead: the arrival plan is a function of the duration (Sec. 7.2 line
    1182)."""
    bin_s: float = 0.0                     # bin width in seconds (required, > 0, k_bins * bin_s < run.duration_s)
    low: float = 0.0                       # a bin is low when its follow-up hit fraction is <= this (required, in [0, 1))
    min_followups: int = 0                 # ...and it has at least this many follow-ups (required, integer >= 1)
    k_bins: int = 0                        # low bins (neutral skipped) that confirm the event and that the current run needs (required, >= 1)
    min_backlog: int = 0                   # sessions in system (planned arrivals - ended) at the stop edge (required, integer >= 0; 0 = none)
    grace_s: float = 0.0                   # seconds the run goes on after the rule fires (default 0, >= 0)
    not_before_s: float = 0.0              # the rule cannot fire at a bin edge before this time (default 0, >= 0, < run.duration_s)
    event_min_backlog: int = 0             # sessions in system at the end of the event's confirmation bin (default 0 = none; Freeze A: 100)


_STOP_RULE_REQUIRED = ("bin_s", "low", "min_followups", "k_bins", "min_backlog")


@dataclass
class RunCfg:
    duration_s: float = 60.0
    seed: int = 0
    max_inflight: int = 3000               # safety: abort (and cancel everything) above this many in-flight requests
    max_errors: int = 100                  # safety: abort after this many failed requests
    flush_every_s: float = 5.0
    preflight_wait_s: float = 60.0         # wait this long for the health endpoint before giving up
    # End the run as soon as no session is pending, gated, in a request or in a tool call and no arrival remains (only for a
    # finite arrival plan: kind batch, or an open kind). duration_s stays a hard cap. false (the default) = the client before
    # the option; true adds drained_at_s to meta.json (null when duration_s was hit first).
    end_when_drained: bool = False
    # Optional client stop rule (P2; see StopRuleCfg): end the run at the first bin edge at which the stop rule of FREEZE_A.md
    # Sec. 7.2 holds (the event of Sec. 7.1 confirmed, the current run of low bins at least k_bins, at least min_backlog sessions
    # in the system counted from planned arrivals). duration_s stays a hard cap. null (the
    # default) = no rule: the client, every output file and every meta key are then exactly those of the client before the option.
    stop_rule: Optional["StopRuleCfg"] = None


@dataclass
class MetricsCfg:
    enabled: bool = True
    interval_s: float = 5.0
    prefixes: List[str] = field(default_factory=lambda: ["vllm:", "sglang:"])
    drop_suffixes: List[str] = field(default_factory=lambda: ["_bucket"])
    timeout_s: float = 10.0
    # Optional client gauge agentload:live_context_tokens (P2, plan package WP2; signal 5 of FREEZE_A.md Sec. 7.11 lines
    # 1434-1435, "the summed current context length of the sessions in the system"). Freeze A does not define the quantity
    # further; the definition built is reading (a) of plan decision D4, the coordinator's default for Freeze B: at each scrape,
    # the sum over the sessions in the system (arrived and not yet completed or failed, the count of Sec. 7.1 lines
    # 1163-1166) of the prompt tokens of the session's last sent turn (the server's prompt_tokens once the response gave it,
    # the client's count before that or without it), 0 for a session that has not sent its first turn. See
    # notes/P2_HARNESS_ROUND2_GAUGE_2026-11-13.md. false (the default) = the client before the option: metrics.csv has the same
    # series and every output file is as before. true needs metrics.enabled.
    live_context_gauge: bool = False


@dataclass
class CanaryCfg:
    """Start-state check around a cache flush (``python -m agentload canary``; driven by slurm/common.sh).
    prime: wait until the engine is idle, send a fixed canary prompt twice; the 2nd must report cached_tokens >=
    resident_min_frac * tokens (the cache works and holds the canary). After the flush, check: idle again and the
    same canary must report cached_tokens <= max_cached_after_flush (one vLLM block is 16 tokens). The metric names
    are CANDIDATES from memory (first present wins) and are not verified for v0.5.22 / v0.32.0: a category with no
    metric present is reported as unknown, not as passed."""
    tokens: int = 1024
    resident_min_frac: float = 0.5
    max_cached_after_flush: int = 15
    idle_wait_s: float = 120.0
    idle_poll_s: float = 2.0
    kv_in_use_max: float = 0.02
    waiting_metrics: List[str] = field(default_factory=lambda: ["vllm:num_requests_waiting", "sglang:num_queue_reqs",
                                                                "sglang:num_waiting_reqs"])
    running_metrics: List[str] = field(default_factory=lambda: ["vllm:num_requests_running", "sglang:num_running_reqs"])
    kv_in_use_metrics: List[str] = field(default_factory=lambda: ["vllm:kv_cache_usage_perc",
                                                                  "vllm:gpu_cache_usage_perc", "sglang:token_usage"])


@dataclass
class MetaCfg:
    hardware: str = "Apple M3 Max CPU (simulation)"
    engine_label: str = "mock"
    notes: str = ""
    # set by the job script from the post-flush canary check (slurm/common.sh); recorded verbatim in meta.json
    start_state_verified: Optional[bool] = None
    start_state_detail: str = ""
    # which arm of a paired E2 set this run is: burst | noburst | capped | rescue | "" (not part of a paired set). Recorded
    # in meta.json; the analysis cross-checks it against what the config structurally implies (burst / gate present /
    # gate.mode). arm rescue requires gate.mode rescue and vice versa (config.validate).
    arm: str = ""
    # set by the job script for MODE=burst from the committed pre-registration it validated (slurm/common.sh); recorded in
    # meta.json so the analysis can check that the runs were launched under exactly the file that is being applied
    prereg_sha256: str = ""
    prereg_file: str = ""
    # set by the registration check of the P2 job path (agentload.registration, FREEZE_A.md Sec. 8 lines 1462-1465: the job
    # path "stamps the registration's sha256 and the node into meta.json"; the node is already in meta.slurm_env): the sha256
    # of the run list's bytes, the run id on that list and its stage. All three or none. "" (the default) = the client before
    # the option: meta.json then has none of the keys registration_sha256, run_id, stage.
    registration_sha256: str = ""
    run_id: str = ""
    stage: str = ""


@dataclass
class OutputCfg:
    root: str = "results"
    name: str = "agentload"


@dataclass
class FleetServerCfg:
    """One engine of a fleet (FLEET, paper_icml/fleet_2026-12-03/SPEC.md Sec. 1.3). ``base_url`` gets the ``server.*_path``
    suffixes appended, exactly as ``server.base_url`` does on the single-server path. ``all_miss_tokens_per_s``, ``lambda_ref``
    and ``n_cap`` take a number or ``"path.json:key"`` (resolved like ``arrivals.lambda_ref``)."""
    name: str = ""
    base_url: str = ""
    weight: float = 1.0                    # > 0: sticky_weighted home draw
    all_miss_tokens_per_s: Optional[Any] = None   # > 0; required for sticky_escape (expected wait = outstanding / this)
    lambda_ref: Optional[Any] = None       # > 0; this engine's all-miss session rate (recorded only)
    n_cap: Optional[Any] = None            # int >= 1; required on every server iff fleet.gate is per_engine
    hardware: str = ""                     # recorded only


@dataclass
class RouterCfg:
    policy: str = "sticky_weighted"        # sticky_weighted | sticky_escape | round_robin | least_outstanding
    rel_factor: float = 2.0                # sticky_escape: move iff w_home > rel_factor * w_min ...
    abs_gap_s: float = 30.0                # ... and w_home - w_min >= abs_gap_s


@dataclass
class FleetCfg:
    """Several engines behind the generator's own session-sticky router (SPEC Sec. 1.3). Absent / null = the single-server
    path, unchanged. ``gate``: none | global (one FIFO gate before routing: ``gate.n_cap``, static or rescue) | per_engine (route,
    then the home engine's own FIFO gate with that server's ``n_cap``)."""
    servers: List[FleetServerCfg] = field(default_factory=list)
    router: RouterCfg = field(default_factory=RouterCfg)
    aimed_burst: Optional[str] = None      # a server name: every burst session's home at admission is that server
    gate: str = "none"


FLEET_POLICIES = ("sticky_weighted", "sticky_escape", "round_robin", "least_outstanding")
FLEET_GATES = ("none", "global", "per_engine", "per_engine_shed")
_FLEET_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


@dataclass
class Config:
    research_question: str = ""
    server: ServerCfg = field(default_factory=ServerCfg)
    workload: WorkloadCfg = field(default_factory=WorkloadCfg)
    arrivals: ArrivalsCfg = field(default_factory=ArrivalsCfg)
    gate: GateCfg = field(default_factory=GateCfg)
    run: RunCfg = field(default_factory=RunCfg)
    metrics: MetricsCfg = field(default_factory=MetricsCfg)
    canary: CanaryCfg = field(default_factory=CanaryCfg)
    meta: MetaCfg = field(default_factory=MetaCfg)
    output: OutputCfg = field(default_factory=OutputCfg)
    fleet: Optional[FleetCfg] = None       # FLEET: None (absent or null) = the single-server path


_NESTED = {"server": ServerCfg, "workload": WorkloadCfg, "arrivals": ArrivalsCfg, "gate": GateCfg, "run": RunCfg,
           "metrics": MetricsCfg, "canary": CanaryCfg, "meta": MetaCfg, "output": OutputCfg}


def _build(cls: Any, d: Dict[str, Any], where: str) -> Any:
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise KeyError(f"unknown config key(s) in {where}: {sorted(unknown)}")
    kw = dict(d)
    if cls is ArrivalsCfg and kw.get("burst") is not None:
        kw["burst"] = _build(BurstCfg, kw["burst"], f"{where}.burst")
    if cls is ArrivalsCfg and kw.get("batch") is not None:
        b = kw["batch"]
        if not isinstance(b, dict):
            raise ValueError(f"{where}.batch must be a mapping {{n, t_s, width_s}} or null, got {b!r}")
        if "n" not in b:
            raise KeyError(f"{where}.batch lacks 'n' (the number of sessions in the batch)")
        kw["batch"] = _build(BatchCfg, b, f"{where}.batch")
    if cls is WorkloadCfg and kw.get("tool_slowdown") is not None:
        ts = kw["tool_slowdown"]
        if not isinstance(ts, dict):
            raise ValueError(f"{where}.tool_slowdown must be a mapping {{t_s, width_s, add_s}} or null, got {ts!r}")
        missing = sorted({"t_s", "width_s", "add_s"} - set(ts))
        if missing:
            raise KeyError(f"{where}.tool_slowdown lacks {missing} (all of t_s, width_s, add_s are required)")
        kw["tool_slowdown"] = _build(ToolSlowdownCfg, ts, f"{where}.tool_slowdown")
    if cls is WorkloadCfg and kw.get("context_reset") is not None:
        cr = kw["context_reset"]
        if not isinstance(cr, dict):
            raise ValueError(f"{where}.context_reset must be a mapping {{first_s, period_s, pause_s[, until_s]}} or null, got {cr!r}")
        missing = sorted({"first_s", "period_s", "pause_s"} - set(cr))
        if missing:
            raise KeyError(f"{where}.context_reset lacks {missing} (first_s, period_s and pause_s are required)")
        kw["context_reset"] = _build(ContextResetCfg, cr, f"{where}.context_reset")
    if cls is WorkloadCfg and kw.get("treatment") is not None:
        tr = kw["treatment"]
        if not isinstance(tr, dict):
            raise ValueError(f"{where}.treatment must be a mapping {{max_turns, schedule}} or null, got {tr!r}")
        missing = sorted({"max_turns", "schedule"} - set(tr))
        if missing:
            raise KeyError(f"{where}.treatment lacks {missing} (max_turns and schedule are required)")
        kw["treatment"] = _build(TreatmentCfg, tr, f"{where}.treatment")
    if cls is WorkloadCfg and kw.get("replay") is not None:
        kw["replay"] = _build_replay(kw["replay"], f"{where}.replay")
    if cls is WorkloadCfg and "classes" in kw:
        cl = kw["classes"]
        if cl is None:
            cl = []
        if not isinstance(cl, list):
            raise ValueError(f"{where}.classes must be a list of classes or empty, got {cl!r}")
        built = []
        for i, c in enumerate(cl):
            if not isinstance(c, dict):
                raise ValueError(f"{where}.classes[{i}] must be a mapping {{name, share, kind, law | replay}}, got {c!r}")
            c = dict(c)
            if c.get("law") is None:
                c.pop("law", None)
            elif not isinstance(c["law"], dict):
                raise ValueError(f"{where}.classes[{i}].law must be a mapping of law fields, got {c['law']!r}")
            if c.get("replay") is not None:
                c["replay"] = _build_replay(c["replay"], f"{where}.classes[{i}].replay")
            built.append(_build(ClassCfg, c, f"{where}.classes[{i}]"))
        kw["classes"] = built
    if cls is RunCfg and kw.get("stop_rule") is not None:
        sr = kw["stop_rule"]
        if not isinstance(sr, dict):
            raise ValueError(f"{where}.stop_rule must be a mapping {{bin_s, low, min_followups, k_bins, min_backlog[, grace_s, not_before_s, event_min_backlog]}} "
                             f"or null, got {sr!r}")
        missing = sorted(set(_STOP_RULE_REQUIRED) - set(sr))
        if missing:
            raise KeyError(f"{where}.stop_rule lacks {missing} (bin_s, low, min_followups, k_bins and min_backlog are required)")
        kw["stop_rule"] = _build(StopRuleCfg, sr, f"{where}.stop_rule")
    return cls(**kw)


def _build_replay(rp: Any, where: str) -> "ReplayCfg":
    if not isinstance(rp, dict):
        raise ValueError(f"{where} must be a mapping {{table, sha256}} or null, got {rp!r}")
    missing = sorted({"table", "sha256"} - set(rp))
    if missing:
        raise KeyError(f"{where} lacks {missing} (table and sha256 are required)")
    return _build(ReplayCfg, rp, where)


def _build_fleet(fl: Any, where: str) -> "FleetCfg":
    if not isinstance(fl, dict):
        raise ValueError(f"{where} must be a mapping {{servers, router, aimed_burst, gate}} or null, got {fl!r}")
    kw = dict(fl)
    sv = kw.get("servers")
    if not isinstance(sv, list) or not sv:
        raise ValueError(f"{where}.servers must be a non-empty list of servers {{name, base_url, ...}}, got {sv!r}")
    servers = []
    for i, s in enumerate(sv):
        if not isinstance(s, dict):
            raise ValueError(f"{where}.servers[{i}] must be a mapping {{name, base_url, ...}}, got {s!r}")
        missing = sorted({"name", "base_url"} - set(s))
        if missing:
            raise KeyError(f"{where}.servers[{i}] lacks {missing} (name and base_url are required)")
        servers.append(_build(FleetServerCfg, s, f"{where}.servers[{i}]"))
    kw["servers"] = servers
    rt = kw.get("router")
    if rt is None:
        kw["router"] = RouterCfg()
    elif not isinstance(rt, dict):
        raise ValueError(f"{where}.router must be a mapping {{policy, rel_factor, abs_gap_s}}, got {rt!r}")
    else:
        kw["router"] = _build(RouterCfg, rt, f"{where}.router")
    if kw.get("gate") is None:
        kw.pop("gate", None)
    return _build(FleetCfg, kw, where)


def config_from_dict(d: Dict[str, Any]) -> Config:
    """Build a validated :class:`Config` from a plain dict (unknown keys raise ``KeyError``)."""
    allowed = {"research_question", "assumptions_note", "fleet", *(_NESTED)}
    unknown = set(d) - allowed
    if unknown:
        raise KeyError(f"unknown top-level config key(s): {sorted(unknown)}")
    kw: Dict[str, Any] = {"research_question": str(d.get("research_question", ""))}
    for k, cls in _NESTED.items():
        kw[k] = _build(cls, d.get(k) or {}, k)
    if d.get("fleet") is not None:                 # FLEET only: absent / null keeps the single-server path
        kw["fleet"] = _build_fleet(d["fleet"], "fleet")
    cfg = Config(**kw)
    validate(cfg)
    return cfg


ARMS = {"", "burst", "noburst", "capped", "rescue"}
CLOSED_STARTS = {"stationary"}             # arrivals.closed_start values (null = the default turn-1 start)


def validate(cfg: Config) -> None:
    w, a, r = cfg.workload, cfg.arrivals, cfg.run
    if w.prompt_mode not in ("tokens", "text"):
        raise ValueError(f"workload.prompt_mode must be tokens|text, got {w.prompt_mode!r}")
    if w.output_feedback not in ("auto", "server", "synthetic"):
        raise ValueError(f"workload.output_feedback must be auto|server|synthetic, got {w.output_feedback!r}")
    if w.tool_time_dist not in ("exp", "lognormal", "const"):
        raise ValueError(f"workload.tool_time_dist must be exp|lognormal|const, got {w.tool_time_dist!r}")
    if w.mean_turns < 1 or w.max_turns < 1:
        raise ValueError("mean_turns and max_turns must be >= 1")
    if w.token_id_high <= w.token_id_low:
        raise ValueError("token_id_high must exceed token_id_low")
    if w.prompt_mode == "text" and not w.allow_text_mode and not cfg.meta.engine_label.lower().startswith("mock"):
        raise ValueError("workload.prompt_mode=text is only allowed for mock engines (meta.engine_label starting with "
                         "'mock') unless workload.allow_text_mode=true: text mode is not token-stable on real engines")
    if not isinstance(w.content_salt, int) or isinstance(w.content_salt, bool) or w.content_salt < 0:
        raise ValueError("workload.content_salt must be a non-negative integer")
    validate_tool_slowdown(cfg)
    validate_replay(cfg)
    validate_classes(cfg)
    if a.kind not in ("constant", "ramp", "closed", "batch"):
        raise ValueError(f"arrivals.kind must be constant|ramp|closed|batch, got {a.kind!r}")
    if a.kind == "closed" and a.closed_n < 1:
        raise ValueError("arrivals.closed_n must be >= 1 for kind=closed")
    if a.closed_start is not None:
        if a.closed_start not in CLOSED_STARTS:
            raise ValueError(f"arrivals.closed_start must be null or one of {sorted(CLOSED_STARTS)}, got {a.closed_start!r}")
        if a.kind != "closed":
            raise ValueError("arrivals.closed_start is for a closed population (arrivals.kind closed) only")
        # this branch's options that SAT's client did not have: the start law is that of the geometric turn law, and its random
        # stream id (S_START = 7, SAT's) is workload.treatment's S_ASSIGN
        if w.treatment is not None or w.kind != "law" or w.classes:
            raise ValueError("arrivals.closed_start is refused with workload.treatment, workload.kind=replay and "
                             "workload.classes (the stationary start draws from the geometric turn law)")
    if a.kind == "ramp" and len(a.ramp) < 2:
        raise ValueError("arrivals.ramp needs >= 2 knots [t_s, rate]")
    if r.duration_s <= 0:
        raise ValueError("run.duration_s must be positive")
    validate_batch(cfg)
    validate_end_when_drained(cfg)
    validate_stop_rule(cfg)
    validate_context_reset(cfg)
    validate_treatment(cfg)
    validate_live_context_gauge(cfg)
    validate_registration_meta(cfg)
    if cfg.meta.arm not in ARMS:
        raise ValueError(f"meta.arm must be one of {sorted(ARMS)}, got {cfg.meta.arm!r}")
    if cfg.gate.n_cap is not None:
        if a.kind == "closed":
            raise ValueError("gate.n_cap is for open-loop arrivals; a closed population is its own cap (arrivals.closed_n)")
        n = cfg.gate.n_cap
        if isinstance(n, bool) or not (isinstance(n, int) or (isinstance(n, str) and ":" in n)):
            raise ValueError(f"gate.n_cap must be an int or 'path/to/mu_curve.json:key', got {n!r}")
        if isinstance(n, int) and n < 1:
            raise ValueError("gate.n_cap must be >= 1")
    validate_gate(cfg)
    validate_fleet(cfg)
    if a.analysis_t_burst_s is not None and a.burst is not None and abs(a.analysis_t_burst_s - a.burst.t_s) > 1e-9:
        raise ValueError("arrivals.analysis_t_burst_s must equal arrivals.burst.t_s when a burst is configured")


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and v not in (float("inf"), float("-inf"))


def validate_tool_slowdown(cfg: Config) -> None:
    """``workload.tool_slowdown`` (plan N3): finite numbers with t_s >= 0, width_s > 0, add_s > 0, the window inside the run,
    and open-loop arrivals (a closed population is a calibration run, never slowed)."""
    ts = cfg.workload.tool_slowdown
    if ts is None:
        return
    for k in ("t_s", "width_s", "add_s"):
        if not _num(getattr(ts, k)):
            raise ValueError(f"workload.tool_slowdown.{k} must be a finite number, got {getattr(ts, k)!r}")
    if ts.t_s < 0:
        raise ValueError(f"workload.tool_slowdown.t_s must be >= 0, got {ts.t_s!r}")
    if ts.width_s <= 0:
        raise ValueError(f"workload.tool_slowdown.width_s must be > 0, got {ts.width_s!r}")
    if ts.add_s <= 0:
        raise ValueError(f"workload.tool_slowdown.add_s must be > 0 (omit the block for no slowdown), got {ts.add_s!r}")
    if ts.t_s + ts.width_s > cfg.run.duration_s:
        raise ValueError(f"workload.tool_slowdown window [{ts.t_s}, {ts.t_s + ts.width_s}) ends after run.duration_s "
                         f"{cfg.run.duration_s}")
    if cfg.arrivals.kind == "closed":
        raise ValueError("workload.tool_slowdown is for open-loop runs (arrivals.kind constant|ramp), not a closed population")


def _check_replay_cfg(rp: Any, where: str) -> None:
    if not isinstance(rp.table, str) or not rp.table.strip():
        raise ValueError(f"{where}.table must be a non-empty path, got {rp.table!r}")
    s = rp.sha256
    if not isinstance(s, str) or len(s) != 64 or any(ch not in "0123456789abcdef" for ch in s):
        raise ValueError(f"{where}.sha256 must be 64 lower-case hex characters, got {s!r}")


def validate_replay(cfg: Config) -> None:
    """``workload.kind`` law | replay. replay needs ``workload.replay`` with a non-empty table path and a 64-hex sha256, and token
    prompts (text mode cannot hold exact per-turn token counts); law must not carry a replay block. replay is refused with
    ``workload.treatment`` and with ``workload.classes`` (a replay class does that). The table itself (its hash and format) is
    checked when it is loaded (agentload.workload.load_replay_table), before any plan is built."""
    w = cfg.workload
    if w.kind not in ("law", "replay"):
        raise ValueError(f"workload.kind must be law|replay, got {w.kind!r}")
    if w.kind == "law":
        if w.replay is not None:
            raise ValueError("workload.replay is only for workload.kind=replay (kind is law)")
        return
    rp = w.replay
    if rp is None:
        raise ValueError("workload.kind=replay requires workload.replay: {table, sha256}")
    _check_replay_cfg(rp, "workload.replay")
    if w.prompt_mode != "tokens":
        raise ValueError("workload.kind=replay needs workload.prompt_mode=tokens (exact per-turn token counts)")
    if w.treatment is not None:
        raise ValueError("workload.kind=replay is refused with workload.treatment")
    if w.classes:
        raise ValueError("workload.kind=replay is refused with workload.classes (use a replay class instead)")


_CLASS_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,32}")


def _check_class_law(law: Dict[str, Any], where: str) -> None:
    """The law fields of a class, each checked as the top-level field is (plus integer / sign checks of the lengths)."""
    bad = sorted(set(law) - set(CLASS_LAW_KEYS))
    if bad:
        raise KeyError(f"{where}: unknown law key(s) {bad} (allowed: {list(CLASS_LAW_KEYS)})")
    for k, v in law.items():
        if k == "tool_time_dist":
            if v not in ("exp", "lognormal", "const"):
                raise ValueError(f"{where}.tool_time_dist must be exp|lognormal|const, got {v!r}")
            continue
        if k in ("initial_context_tokens", "decode_tokens", "max_turns", "new_prompt_tokens"):
            lo = 0 if k == "new_prompt_tokens" else 1
            if isinstance(v, bool) or not isinstance(v, int) or v < lo:
                raise ValueError(f"{where}.{k} must be an integer >= {lo}, got {v!r}")
            continue
        if not _num(v):
            raise ValueError(f"{where}.{k} must be a finite number, got {v!r}")
        if k == "mean_turns" and v < 1:
            raise ValueError(f"{where}.mean_turns must be >= 1, got {v!r}")
        if k in ("tool_time_mean_s", "tool_time_cv") and v < 0:
            raise ValueError(f"{where}.{k} must be >= 0, got {v!r}")


def validate_classes(cfg: Config) -> None:
    """``workload.classes`` and ``workload.burst_class`` (SPEC Sec. 1.2). Names unique ([A-Za-z0-9_-]{1,32}); shares > 0 summing to
    1 within 1e-9; kind law (``law`` only, no ``replay``) or replay (``replay`` required, no ``law``); token prompts; refused with
    ``workload.treatment`` and ``kind: replay``. ``burst_class`` needs classes and must name one. Whether a class can exceed the
    engine's context is not checked here."""
    w = cfg.workload
    if not isinstance(w.classes, list):
        raise ValueError(f"workload.classes must be a list, got {w.classes!r}")
    if not w.classes:
        if w.burst_class is not None:
            raise ValueError("workload.burst_class needs workload.classes")
        return
    if w.treatment is not None:
        raise ValueError("workload.classes is refused with workload.treatment")
    if w.kind != "law":
        raise ValueError("workload.classes is refused with workload.kind=replay (use a replay class instead)")
    if w.prompt_mode != "tokens":
        raise ValueError("workload.classes needs workload.prompt_mode=tokens (exact per-turn token counts)")
    names = []
    for i, c in enumerate(w.classes):
        where = f"workload.classes[{i}]"
        if not isinstance(c.name, str) or not _CLASS_NAME_RE.fullmatch(c.name):
            raise ValueError(f"{where}.name must match [A-Za-z0-9_-]{{1,32}}, got {c.name!r}")
        names.append(c.name)
        if not _num(c.share) or c.share <= 0:
            raise ValueError(f"{where}.share must be a number > 0, got {c.share!r}")
        if c.kind == "law":
            if c.replay is not None:
                raise ValueError(f"{where}: kind law forbids replay")
            _check_class_law(c.law, where + ".law")
        elif c.kind == "replay":
            if c.replay is None:
                raise ValueError(f"{where}: kind replay requires replay: {{table, sha256}}")
            if c.law:
                raise ValueError(f"{where}: kind replay forbids law")
            _check_replay_cfg(c.replay, where + ".replay")
        else:
            raise ValueError(f"{where}.kind must be law|replay, got {c.kind!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"workload.classes names must be unique, got {names}")
    tot = math.fsum(float(c.share) for c in w.classes)
    if abs(tot - 1.0) > 1e-9:
        raise ValueError(f"workload.classes shares must sum to 1 (within 1e-9), got {tot!r}")
    if w.burst_class is not None and w.burst_class not in names:
        raise ValueError(f"workload.burst_class {w.burst_class!r} names no class of {names}")


def validate_batch(cfg: Config) -> None:
    """``arrivals.batch`` (exploratory X1): kind=batch needs it (n >= 1, t_s >= 0, width_s >= 0, finite) and forbids every other
    arrival source (a batch is exactly n sessions and nothing else); the other kinds must not carry it."""
    a = cfg.arrivals
    if a.kind != "batch":
        if a.batch is not None:
            raise ValueError(f"arrivals.batch is only for arrivals.kind=batch (kind is {a.kind!r})")
        return
    b = a.batch
    if b is None:
        raise ValueError("arrivals.kind=batch requires arrivals.batch: {n, t_s, width_s}")
    if isinstance(b.n, bool) or not isinstance(b.n, int) or b.n < 1:
        raise ValueError(f"arrivals.batch.n must be an integer >= 1, got {b.n!r}")
    for k in ("t_s", "width_s"):
        v = getattr(b, k)
        if not _num(v) or v < 0:
            raise ValueError(f"arrivals.batch.{k} must be a finite number >= 0, got {v!r}")
    if b.t_s + b.width_s >= cfg.run.duration_s:
        raise ValueError(f"arrivals.batch window [{b.t_s}, {b.t_s + b.width_s}) must end before run.duration_s {cfg.run.duration_s}")
    if a.burst is not None or a.rate is not None or a.rate_mult is not None or a.ramp or a.closed_n:
        raise ValueError("arrivals.kind=batch is exactly the batch and nothing else: burst, rate, rate_mult, ramp and closed_n must be unset")


def validate_live_context_gauge(cfg: Config) -> None:
    """``metrics.live_context_gauge`` must be a boolean: a value that YAML does not read as a boolean (a quoted string such as
    "yes", a number, null) is refused, so that a typo cannot switch the gauge on or off unseen. An unquoted yes/no/on/off in the
    file or in ``--set`` is a YAML 1.1 boolean and is accepted as one. True needs ``metrics.enabled`` true: the gauge is
    written by the metrics poller, and a run that asked for it and recorded nothing would drop signal 5 (FREEZE_A.md Sec. 7.11
    lines 1447-1448)."""
    v = cfg.metrics.live_context_gauge
    if not isinstance(v, bool):
        raise ValueError(f"metrics.live_context_gauge must be true|false, got {v!r}")
    if v and not cfg.metrics.enabled:
        raise ValueError("metrics.live_context_gauge needs metrics.enabled: the gauge is written by the metrics poller")


def validate_registration_meta(cfg: Config) -> None:
    """``meta.registration_sha256``, ``meta.run_id`` and ``meta.stage`` (the stamp of the P2 job path, FREEZE_A.md Sec. 8 lines
    1464-1465): strings, all three set or all three empty, and the sha256 64 lower-case hex digits. A run with only part of the
    stamp could not be matched to its run list."""
    m = cfg.meta
    vals = {"registration_sha256": m.registration_sha256, "run_id": m.run_id, "stage": m.stage}
    for k, v in vals.items():
        if not isinstance(v, str):
            raise ValueError(f"meta.{k} must be a string, got {v!r}")
    if any(vals.values()) and not all(vals.values()):
        raise ValueError(f"meta.registration_sha256, meta.run_id and meta.stage are set together or not at all, got {vals!r}")
    if m.registration_sha256 and re.fullmatch(r"[0-9a-f]{64}", m.registration_sha256) is None:
        raise ValueError(f"meta.registration_sha256 must be 64 lower-case hex digits, got {m.registration_sha256!r}")


def validate_end_when_drained(cfg: Config) -> None:
    """``run.end_when_drained`` needs a finite arrival plan: kind batch, or an open kind (constant / ramp: their plan is drawn on
    [0, duration_s), so no arrival remains after its last one). A closed population replaces every finished session and never drains."""
    v = cfg.run.end_when_drained
    if not isinstance(v, bool):
        raise ValueError(f"run.end_when_drained must be true|false, got {v!r}")
    if v and cfg.arrivals.kind == "closed":
        raise ValueError("run.end_when_drained needs a finite arrival plan (kind batch, or an open kind); a closed population never drains")


def validate_stop_rule(cfg: Config) -> None:
    """``run.stop_rule``: bin_s a finite number > 0; low a finite number in [0, 1) (at 1 every bin with enough follow-ups would be
    low); min_followups and k_bins integers >= 1; min_backlog and event_min_backlog integers >= 0; grace_s a finite number >= 0; not_before_s a
    finite number >= 0 and < run.duration_s; and the first bin edge at which the rule could fire (the first multiple of bin_s
    that is >= k_bins * bin_s and >= not_before_s) must lie inside the run. Allowed with every
    arrival kind and every other option; note that ``workload.context_reset`` makes misses on purpose."""
    sr = cfg.run.stop_rule
    if sr is None:
        return
    if not _num(sr.bin_s) or sr.bin_s <= 0:
        raise ValueError(f"run.stop_rule.bin_s must be a finite number > 0, got {sr.bin_s!r}")
    if not _num(sr.low) or not 0.0 <= sr.low < 1.0:
        raise ValueError(f"run.stop_rule.low must be a finite number in [0, 1), got {sr.low!r}")
    for k, lo in (("min_followups", 1), ("k_bins", 1), ("min_backlog", 0)):
        v = getattr(sr, k)
        if isinstance(v, bool) or not isinstance(v, int) or v < lo:
            raise ValueError(f"run.stop_rule.{k} must be an integer >= {lo}, got {v!r}")
    if isinstance(sr.event_min_backlog, bool) or not isinstance(sr.event_min_backlog, int) or sr.event_min_backlog < 0:
        raise ValueError(f"run.stop_rule.event_min_backlog must be an integer >= 0, got {sr.event_min_backlog!r}")
    if not _num(sr.grace_s) or sr.grace_s < 0:
        raise ValueError(f"run.stop_rule.grace_s must be a finite number >= 0, got {sr.grace_s!r}")
    if sr.k_bins * sr.bin_s >= cfg.run.duration_s:
        raise ValueError(f"run.stop_rule: k_bins * bin_s = {sr.k_bins * sr.bin_s:g} s is not before run.duration_s "
                         f"{cfg.run.duration_s} (the rule could never fire)")
    if not _num(sr.not_before_s) or sr.not_before_s < 0 or sr.not_before_s >= cfg.run.duration_s:
        raise ValueError(f"run.stop_rule.not_before_s must be a finite number >= 0 and < run.duration_s {cfg.run.duration_s}, "
                         f"got {sr.not_before_s!r}")
    first_edge = math.ceil(sr.not_before_s / sr.bin_s - 1e-9) * sr.bin_s
    if first_edge >= cfg.run.duration_s:
        raise ValueError(f"run.stop_rule: the first bin edge at or after not_before_s {sr.not_before_s:g} is {first_edge:g} s, "
                         f"not before run.duration_s {cfg.run.duration_s} (the rule could never fire)")


def stop_rule_params(sr: StopRuleCfg) -> Dict[str, Any]:
    """The rule's parameters as recorded in meta.json (validated by :func:`validate_stop_rule`)."""
    return {"bin_s": float(sr.bin_s), "low": float(sr.low), "min_followups": int(sr.min_followups), "k_bins": int(sr.k_bins),
            "min_backlog": int(sr.min_backlog), "grace_s": float(sr.grace_s), "not_before_s": float(sr.not_before_s),
            "event_min_backlog": int(sr.event_min_backlog)}


def stop_rule_freeze_a_deviations(sr: Optional[StopRuleCfg]) -> List[str]:
    """The keys of a ``run.stop_rule`` block whose values differ from those of FREEZE_A.md Sec. 7.1 and 7.2
    (:data:`agentload.stoprule.FREEZE_A_SEC_7_2`), sorted; ``["stop_rule"]`` when there is no block. An empty list means the
    block is the registered rule. It is for the registered job path (plan package WP4), which must refuse a run of stage 4 or
    of the stop-rule shakedown whose block deviates; the client itself refuses nothing here, since tests and exploratory runs
    use other values."""
    from .stoprule import FREEZE_A_SEC_7_2
    if sr is None:
        return ["stop_rule"]
    got = stop_rule_params(sr)
    return sorted(k for k, v in FREEZE_A_SEC_7_2.items() if got[k] != v)


def context_reset_times(cr: Optional[ContextResetCfg], duration_s: float) -> List[float]:
    """The reset times t_r = first_s + k * period_s that fall inside the run (t_r < duration_s and, if given, < until_s)."""
    if cr is None:
        return []
    out: List[float] = []
    k = 0
    while True:
        t = float(cr.first_s) + k * float(cr.period_s)
        if t >= duration_s or (cr.until_s is not None and t >= cr.until_s):
            return out
        out.append(t)
        k += 1


def validate_context_reset(cfg: Config) -> None:
    """``workload.context_reset``: finite numbers, first_s >= 0, period_s > 0, 0 <= pause_s < period_s, until_s (optional) >
    first_s, and at least one reset inside the run."""
    cr = cfg.workload.context_reset
    if cr is None:
        return
    for k in ("first_s", "period_s", "pause_s"):
        if not _num(getattr(cr, k)):
            raise ValueError(f"workload.context_reset.{k} must be a finite number, got {getattr(cr, k)!r}")
    if cr.until_s is not None and not _num(cr.until_s):
        raise ValueError(f"workload.context_reset.until_s must be a finite number or null, got {cr.until_s!r}")
    if cr.first_s < 0:
        raise ValueError(f"workload.context_reset.first_s must be >= 0, got {cr.first_s!r}")
    if cr.period_s <= 0:
        raise ValueError(f"workload.context_reset.period_s must be > 0, got {cr.period_s!r}")
    if cr.pause_s < 0:
        raise ValueError(f"workload.context_reset.pause_s must be >= 0, got {cr.pause_s!r}")
    if cr.pause_s >= cr.period_s:
        raise ValueError(f"workload.context_reset.pause_s ({cr.pause_s}) must be < period_s ({cr.period_s})")
    if cr.in_flight not in ("drain", "run_on"):
        raise ValueError(f"workload.context_reset.in_flight must be drain|run_on, got {cr.in_flight!r}")
    if cr.until_s is not None and cr.until_s <= cr.first_s:
        raise ValueError(f"workload.context_reset.until_s ({cr.until_s}) must exceed first_s ({cr.first_s})")
    if not context_reset_times(cr, cfg.run.duration_s):
        raise ValueError(f"workload.context_reset: no reset falls inside the run (first_s {cr.first_s}, duration_s {cfg.run.duration_s})")


def validate_treatment(cfg: Config) -> None:
    """``workload.treatment``: max_turns an integer >= 1; schedule a non-empty list of [t_start_s, p] steps of finite numbers, the
    first start 0, starts strictly increasing and < run.duration_s (a later step could never take effect), every p in [0, 1].
    Allowed with every arrival kind (see :class:`TreatmentCfg` for which arrival time each kind uses)."""
    tr = cfg.workload.treatment
    if tr is None:
        return
    if isinstance(tr.max_turns, bool) or not isinstance(tr.max_turns, int) or tr.max_turns < 1:
        raise ValueError(f"workload.treatment.max_turns must be an integer >= 1, got {tr.max_turns!r}")
    sched = tr.schedule
    if not isinstance(sched, (list, tuple)) or len(sched) == 0:
        raise ValueError(f"workload.treatment.schedule must be a non-empty list of [t_start_s, p] steps, got {sched!r}")
    prev: Optional[float] = None
    for i, step in enumerate(sched):
        if not isinstance(step, (list, tuple)) or len(step) != 2 or not all(_num(v) for v in step):
            raise ValueError(f"workload.treatment.schedule[{i}] must be [t_start_s, p] with two finite numbers, got {step!r}")
        t, p = float(step[0]), float(step[1])
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"workload.treatment.schedule[{i}]: p must be in [0, 1], got {step[1]!r}")
        if i == 0 and t != 0.0:
            raise ValueError(f"workload.treatment.schedule must start at t_start_s = 0, got {step[0]!r}")
        if prev is not None and t <= prev:
            raise ValueError(f"workload.treatment.schedule starts must be strictly increasing, got {step[0]!r} after {prev!r}")
        if t >= cfg.run.duration_s:
            raise ValueError(f"workload.treatment.schedule[{i}] starts at {step[0]!r}, not before run.duration_s "
                             f"{cfg.run.duration_s} (the step could never take effect)")
        prev = t


def treatment_schedule(tr: TreatmentCfg) -> List[Tuple[float, float]]:
    """The schedule as ``[(t_start_s, p), ...]`` floats (validated by :func:`validate_treatment`)."""
    return [(float(t), float(p)) for t, p in tr.schedule]


def treatment_p(schedule: Sequence[Tuple[float, float]], t: float) -> float:
    """p(t) of the piecewise-constant schedule: the p of the last step whose start is <= t (the first step's p before it)."""
    p = float(schedule[0][1])
    for t_start, p_step in schedule:
        if t_start > t:
            break
        p = float(p_step)
    return p


def tool_slowdown_add_s(ts: Optional[ToolSlowdownCfg], t_start: float) -> float:
    """Seconds added to a tool call whose sleep starts at ``t_start`` (0.0 outside [t_s, t_s + width_s) or without the option)."""
    if ts is None:
        return 0.0
    return float(ts.add_s) if ts.t_s <= t_start < ts.t_s + ts.width_s else 0.0


def validate_gate(cfg: Config) -> None:
    """``gate.mode`` and the rescue keys (see :class:`GateCfg`). A static gate is exactly the CAPPED gate: the rescue
    keys must be unset. A shed gate rejects arrivals immediately when active >= n_cap. A rescue gate needs ``n_cap``,
    ``t_on_s`` and ``pause_at_turns``, open-loop arrivals, and ``meta.arm`` rescue (or "" outside a paired set)."""
    g = cfg.gate
    if g.mode not in ("static", "rescue", "shed"):
        raise ValueError(f"gate.mode must be static|rescue|shed, got {g.mode!r}")
    if g.mode in ("static", "shed"):
        set_keys = [k for k in _GATE_RESCUE_KEYS if getattr(g, k) is not None]
        if set_keys:
            raise ValueError(f"gate.{', gate.'.join(set_keys)} only apply to gate.mode=rescue (mode is {g.mode})")
        if cfg.meta.arm == "rescue":
            raise ValueError("meta.arm=rescue needs gate.mode=rescue")
        if g.mode == "shed":
            if g.n_cap is None:
                raise ValueError("gate.mode=shed requires gate.n_cap")
            if cfg.arrivals.kind == "closed":
                raise ValueError("gate.mode=shed is for open-loop arrivals")
            if cfg.fleet is not None:
                raise ValueError("gate.mode=shed is single-engine only (for fleet use fleet.gate=per_engine_shed)")
        return
    if cfg.meta.arm not in ("", "rescue"):
        raise ValueError(f"gate.mode=rescue is the rescue arm; meta.arm must be rescue (or ''), got {cfg.meta.arm!r}")
    if g.n_cap is None:
        raise ValueError("gate.mode=rescue requires gate.n_cap (the cap engaged at t_on_s)")
    if cfg.arrivals.kind == "closed":
        raise ValueError("gate.mode=rescue is for open-loop arrivals")
    if g.t_on_s is None or not _num(g.t_on_s) or g.t_on_s < 0:
        raise ValueError(f"gate.mode=rescue requires gate.t_on_s >= 0 (seconds since run start), got {g.t_on_s!r}")
    if not isinstance(g.pause_at_turns, bool):
        raise ValueError(f"gate.mode=rescue requires gate.pause_at_turns true|false, got {g.pause_at_turns!r}")
    for k in ("release_hold_s", "min_on_s"):
        v = getattr(g, k)
        if v is not None and (not _num(v) or v < 0):
            raise ValueError(f"gate.{k} must be a number >= 0, got {v!r}")
    v = g.release_check_s
    if v is not None and (not _num(v) or v <= 0):
        raise ValueError(f"gate.release_check_s must be a positive number, got {v!r}")


def _num_or_ref(v: Any) -> bool:
    return (_num(v) and v > 0) or (isinstance(v, str) and ":" in v)


def validate_fleet(cfg: Config) -> None:
    """``fleet`` (SPEC Sec. 1.3); nothing is checked without it. Names match [A-Za-z0-9_-]{1,32} and are unique, base_urls are
    unique; weights > 0; ``all_miss_tokens_per_s`` / ``lambda_ref`` a number > 0 or "path:key"; ``n_cap`` an int >= 1 or
    "path:key"; the router policy is known and rel_factor >= 1, abs_gap_s >= 0 (left at their defaults unless sticky_escape);
    sticky_escape needs every server's all-miss token rate; ``aimed_burst`` names a server and needs ``arrivals.burst``; gate
    none: no cap anywhere; global: ``gate.n_cap`` (static or rescue) and no server cap; per_engine: every server's ``n_cap``,
    ``gate.n_cap`` null and ``gate.mode`` static; a closed population is refused."""
    fl = cfg.fleet
    if fl is None:
        return
    if not fl.servers:
        raise ValueError("fleet.servers must list at least one server")
    names = [s.name for s in fl.servers]
    for i, s in enumerate(fl.servers):
        w = f"fleet.servers[{i}]"
        if not isinstance(s.name, str) or not _FLEET_NAME_RE.match(s.name):
            raise ValueError(f"{w}.name must match [A-Za-z0-9_-]{{1,32}}, got {s.name!r}")
        if not isinstance(s.base_url, str) or not s.base_url.strip():
            raise ValueError(f"{w}.base_url must be a non-empty URL, got {s.base_url!r}")
        if not _num(s.weight) or s.weight <= 0:
            raise ValueError(f"{w}.weight must be a number > 0, got {s.weight!r}")
        for k in ("all_miss_tokens_per_s", "lambda_ref"):
            v = getattr(s, k)
            if v is not None and not _num_or_ref(v):
                raise ValueError(f"{w}.{k} must be a number > 0 or 'path.json:key', got {v!r}")
        n = s.n_cap
        if n is not None and (isinstance(n, bool) or not ((isinstance(n, int) and n >= 1) or (isinstance(n, str) and ":" in n))):
            raise ValueError(f"{w}.n_cap must be an int >= 1 or 'path.json:key', got {n!r}")
        if not isinstance(s.hardware, str):
            raise ValueError(f"{w}.hardware must be a string, got {s.hardware!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"fleet.servers names must be unique, got {names}")
    urls = [s.base_url.rstrip("/") for s in fl.servers]
    if len(set(urls)) != len(urls):
        raise ValueError(f"fleet.servers base_urls must be unique, got {urls}")
    r = fl.router
    if r.policy not in FLEET_POLICIES:
        raise ValueError(f"fleet.router.policy must be one of {'|'.join(FLEET_POLICIES)}, got {r.policy!r}")
    if not _num(r.rel_factor) or r.rel_factor < 1:
        raise ValueError(f"fleet.router.rel_factor must be a number >= 1, got {r.rel_factor!r}")
    if not _num(r.abs_gap_s) or r.abs_gap_s < 0:
        raise ValueError(f"fleet.router.abs_gap_s must be a number >= 0, got {r.abs_gap_s!r}")
    if r.policy != "sticky_escape" and (r.rel_factor != RouterCfg.rel_factor or r.abs_gap_s != RouterCfg.abs_gap_s):
        raise ValueError("fleet.router.rel_factor and abs_gap_s only apply to policy sticky_escape (leave them at their defaults)")
    if r.policy == "sticky_escape":
        miss = [s.name for s in fl.servers if s.all_miss_tokens_per_s is None]
        if miss:
            raise ValueError(f"fleet.router.policy=sticky_escape needs all_miss_tokens_per_s on every server (missing: {miss})")
        if cfg.workload.prompt_mode != "tokens":
            # the expected wait divides outstanding prompt TOKENS by a token rate; text mode counts words (review finding)
            raise ValueError("fleet.router.policy=sticky_escape needs workload.prompt_mode=tokens (the expected wait is in tokens)")
    if fl.aimed_burst is not None:
        if fl.aimed_burst not in names:
            raise ValueError(f"fleet.aimed_burst must name a server of the fleet ({names}), got {fl.aimed_burst!r}")
        if cfg.arrivals.burst is None:
            raise ValueError("fleet.aimed_burst needs arrivals.burst")
    if cfg.arrivals.kind == "closed":
        raise ValueError("fleet refuses arrivals.kind=closed (a closed population is per engine: run one engine per run)")
    caps = [s.name for s in fl.servers if s.n_cap is not None]
    if fl.gate not in FLEET_GATES:
        raise ValueError(f"fleet.gate must be one of {'|'.join(FLEET_GATES)}, got {fl.gate!r}")
    if fl.gate == "none":
        if cfg.gate.n_cap is not None or caps:
            raise ValueError("fleet.gate=none: gate.n_cap and every fleet.servers[*].n_cap must be null")
    elif fl.gate == "global":
        if cfg.gate.n_cap is None:
            raise ValueError("fleet.gate=global needs gate.n_cap (static or rescue)")
        if caps:
            raise ValueError(f"fleet.gate=global: fleet.servers[*].n_cap must be null (set on {caps})")
    else:
        if cfg.gate.n_cap is not None:
            raise ValueError(f"fleet.gate={fl.gate}: gate.n_cap must be null (each server has its own n_cap)")
        if cfg.gate.mode != "static":
            raise ValueError(f"fleet.gate={fl.gate} needs gate.mode=static (the rescue gate is single engine or global only)")
        miss = [s.name for s in fl.servers if s.n_cap is None]
        if miss:
            raise ValueError(f"fleet.gate={fl.gate} needs n_cap on every server (missing: {miss})")


def resolve_fleet_value(v: Any, base_dir: Optional[Path], what: str, integer: bool = False) -> Optional[Any]:
    """A fleet server's number or "path.json:key" (None stays None); ``integer``: a positive integer, never rounded."""
    if v is None:
        return None
    x = float(resolve_lambda_ref(v, base_dir))
    if not (x == x and x > 0):
        raise ValueError(f"{what} resolved to {x!r}: need a positive value")
    if integer:
        if x < 1 or abs(x - round(x)) > 1e-9:
            raise ValueError(f"{what} resolved to {x!r}: need a positive integer")
        return int(round(x))
    return x


def load_fleet_file(path: str | Path) -> Dict[str, Any]:
    """The ``--fleet`` file: a YAML (or JSON) mapping holding the fleet block itself (a mapping whose only key is ``fleet`` is
    unwrapped)."""
    d = yaml.safe_load(Path(path).read_text())
    if isinstance(d, dict) and set(d) == {"fleet"}:
        d = d["fleet"]
    if not isinstance(d, dict):
        raise ValueError(f"--fleet {path}: expected a mapping {{servers, router, aimed_burst, gate}}, got {type(d).__name__}")
    return d


def gate_rescue_params(g: GateCfg) -> Dict[str, Any]:
    """The effective rescue parameters (defaults filled in), as recorded in meta.json."""
    out: Dict[str, Any] = {"mode": g.mode, "n_cap_configured": g.n_cap}
    if g.mode == "rescue":
        out.update(t_on_s=float(g.t_on_s), pause_at_turns=bool(g.pause_at_turns))
        for k, d in GATE_RESCUE_DEFAULTS.items():
            v = getattr(g, k)
            out[k] = float(d if v is None else v)
    return out


def load_config(path: str | Path, overrides: Optional[Sequence[str]] = None,
                fleet: Optional[str | Path] = None) -> Tuple[Config, Dict[str, Any]]:
    """Load a YAML config, apply ``key.sub=value`` overrides (value parsed as YAML), validate.
    Returns the typed config and the effective raw dict (after overrides). ``fleet`` (FLEET, the CLI's ``--fleet``): a file
    whose mapping replaces ``raw["fleet"]`` before the overrides apply."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if fleet is not None:
        raw["fleet"] = load_fleet_file(fleet)
    raw = apply_overrides(raw, overrides)
    return config_from_dict(raw), raw


def apply_overrides(raw: Dict[str, Any], overrides: Optional[Sequence[str]]) -> Dict[str, Any]:
    out = copy.deepcopy(raw)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like a.b=value, got {item!r}")
        key, val = item.split("=", 1)
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            if node.get(p) is None:
                node[p] = {}
            node = node[p]
        node[parts[-1]] = yaml.safe_load(val)
    return out


def resolve_lambda_ref(ref: Any, base_dir: Optional[Path] = None) -> float:
    """``ref`` is a number, or ``"path/to/file.json:key"`` whose JSON has a top-level numeric ``key``."""
    if isinstance(ref, (int, float)):
        return float(ref)
    if isinstance(ref, str) and ":" in ref:
        path_s, key = ref.rsplit(":", 1)
        p = Path(path_s)
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        if not p.is_file():
            raise FileNotFoundError(f"arrivals.lambda_ref file not found: {p} (is it still a placeholder? "
                                    f"set it with --set arrivals.lambda_ref=<path>/calibration.json:<key>)")
        return float(json.loads(p.read_text())[key])
    raise ValueError(f"cannot resolve lambda_ref {ref!r}")


def resolve_uncached_tokens_ref(a: ArrivalsCfg, base_dir: Optional[Path] = None) -> Optional[float]:
    """``arrivals.uncached_tokens_ref`` as a positive float (None if unset). A configured but unresolvable reference (e.g.
    the placeholder in configs/agentload_e2_burst.yaml) raises: the run would be unjudgeable by the token-unit criterion."""
    if a.uncached_tokens_ref is None:
        return None
    v = float(resolve_lambda_ref(a.uncached_tokens_ref, base_dir))
    if not (v == v and v > 0):
        raise ValueError(f"arrivals.uncached_tokens_ref resolved to {v!r}: need a positive tokens/s value")
    return v


def resolve_n_cap(g: GateCfg, base_dir: Optional[Path] = None) -> Optional[int]:
    """The gate's session cap as an int (None = no gate). ``"path:key"`` reads a top-level numeric ``key`` from a JSON
    file (the Stage-C ``mu_curve.json:n_cap``); a non-integer or non-positive value is an error, not rounded."""
    if g.n_cap is None:
        return None
    v = float(resolve_lambda_ref(g.n_cap, base_dir))
    if v != v or v < 1 or abs(v - round(v)) > 1e-9:
        raise ValueError(f"gate.n_cap resolved to {v!r}: need a positive integer (is the Stage-C n_cap null?)")
    return int(round(v))


def resolve_rate(a: ArrivalsCfg, base_dir: Optional[Path] = None) -> Optional[float]:
    """Constant arrival rate (sessions/s): ``rate`` if given, else ``rate_mult * lambda_ref``."""
    if a.rate is not None:
        if a.rate_mult is not None:
            raise ValueError("set either arrivals.rate or arrivals.rate_mult/lambda_ref, not both")
        return float(a.rate)
    if a.rate_mult is not None:
        if a.lambda_ref is None:
            raise ValueError("arrivals.rate_mult needs arrivals.lambda_ref")
        return float(a.rate_mult) * resolve_lambda_ref(a.lambda_ref, base_dir)
    return None


def resolve_ramp(a: ArrivalsCfg, base_dir: Optional[Path] = None) -> List[Tuple[float, float]]:
    """Ramp knots as ``(t_s, sessions/s)``; if ``ramp_is_mult`` the rates are multiplied by ``lambda_ref``."""
    scale = 1.0
    if a.ramp_is_mult:
        if a.lambda_ref is None:
            raise ValueError("arrivals.ramp_is_mult needs arrivals.lambda_ref")
        scale = resolve_lambda_ref(a.lambda_ref, base_dir)
    knots = [(float(t), float(r) * scale) for t, r in a.ramp]
    if any(knots[i][0] >= knots[i + 1][0] for i in range(len(knots) - 1)):
        raise ValueError("arrivals.ramp knot times must be strictly increasing")
    return knots

"""The client stop rule's bin table and decision (``run.stop_rule``; see :class:`agentload.config.StopRuleCfg`).

Pure bookkeeping, no clock and no I/O: the client feeds every ok request into :meth:`StopRuleState.observe` at the instant it
logs the request's ``t_complete`` and asks :meth:`StopRuleState.decide` once per bin, when the bin has closed, with the number
of sessions in the system at the bin's end edge.

The bin table (FREEZE_A.md Sec. 7.1, lines 1157-1161):

* a *follow-up* is a request with ``status == ok`` and ``turn >= 2``; it is a *hit* when cached_tokens / prompt_tokens >
  ``HIT_ABOVE`` (0.5, strict; the server's prompt count, the client's when the server sent none; a missing cached count is 0);
* a follow-up belongs to bin ``floor(t_complete / bin_s)``, i.e. ``[k bin_s, (k+1) bin_s)`` on the run clock;
* a full bin is ``low`` with at least ``min_followups`` follow-ups and hit fraction <= ``low``, ``high`` with at least
  ``min_followups`` and a larger fraction, ``neutral`` with fewer follow-ups;
* while no ok request has reported a cached count there is no hit fraction: every bin is neutral (a guard of the client only;
  ``e1_final.event`` has no such case, see the note notes/P2_HARNESS_ROUND2_STOP_RULE_2026-11-13.md, "For Freeze B").

The decision is :func:`event_walk`, a copy of ``analysis/icml_p2/e1_final.py::event`` (lines 142-182 at Freeze A, f4b4266) with
the number two of the freeze written as ``k_bins`` and the two backlogs ``B_EV`` (100) and ``B_STOP`` (600) written as
``event_min_backlog`` and ``min_backlog``. With ``k_bins = 2``, ``event_min_backlog = 100`` and ``min_backlog = 600`` it is
``e1_final.event`` itself: tests/test_agentload_stop_rule_reference.py replays 11,262 bin tables, on each of which
``e1_final.event`` was run once in the checkout of Freeze A (tests/fixtures/p2_stop_rule/), and finds the same event bin,
confirmation bin, stop bin and recovery flag on every one.

* The event (Sec. 7.1, lines 1162-1163): the first low bin k whose next ``k_bins - 1`` non-neutral bins are all low, with at
  least ``event_min_backlog`` sessions in the system at the end of the last of them (the confirmation bin j). Neutral bins
  are skipped; a high bin among them, or a backlog below the threshold, rejects k, and the search goes on at the next low bin.
* The stop (Sec. 7.2, lines 1178-1181): "the first bin boundary at which the event is confirmed, the current run of low bins
  has length at least two, and at least 600 sessions are in the system". The current run is counted from the confirmation
  bin, where it is ``k_bins``, as ``e1_final.event`` counts it: a low bin adds one, a high bin sets it to 0 (a recovery), a
  neutral bin leaves it as it is. The rule may therefore stop at the end of a neutral bin.

The decision at a bin edge uses only the bins up to that edge: the event search and the run counter never look ahead, so the
walk over the bins 0 .. k gives the same answer at bin k as the walk over the whole table (the replay test checks this on the
prefixes of every table).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence

HIT_ABOVE = 0.5
LOW_S, HIGH_S, NEUTRAL_S, PARTIAL_S = "low", "high", "neutral", "partial"

# The values that FREEZE_A.md fixes for the stop rule of a registered run (the open runs of stage 4 and the stop-rule
# shakedown of Sec. 7.4). bin_s, low, min_followups: Sec. 7.1 lines 1157-1161 (600 s bins, at most 20% hits, at least 5
# follow-ups); k_bins: the "next non-neutral bin" of Sec. 7.1 line 1162 and "length at least two" of Sec. 7.2 line 1179 and
# Sec. 11 row 28 (line 1652); event_min_backlog: "at least 100 sessions in the system at the end of that second bin", Sec. 7.1
# line 1163; min_backlog: "at least 600 sessions are in the system", Sec. 7.2 line 1179; grace_s and not_before_s: Sec. 7.2
# has neither (the run ends at the bin boundary itself), so both are 0. hit_above 0.5 (Sec. 7.1 line 1159) is a constant of
# the client, not a key.
FREEZE_A_SEC_7_2 = {"bin_s": 600.0, "low": 0.2, "min_followups": 5, "k_bins": 2, "event_min_backlog": 100, "min_backlog": 600,
                    "grace_s": 0.0, "not_before_s": 0.0}


def is_hit(prompt_tokens: Optional[float], prompt_tokens_client: Optional[float], cached_tokens: Optional[float],
           hit_above: float = HIT_ABOVE) -> bool:
    """The reader's hit flag of one ok request (``analysis.windows._prepare_requests``)."""
    prompt = prompt_tokens if prompt_tokens is not None else prompt_tokens_client
    if prompt is None or not prompt > 0:
        return False
    return float(cached_tokens or 0) / float(prompt) > hit_above


def bin_state(n_followup: int, n_hit: int, low: float, min_followups: int) -> str:
    """``low`` / ``high`` / ``neutral`` of one full bin (``e1_final.event`` line 149: ``hit / fu <= THR`` with ``fu >= MINFU``)."""
    if n_followup < min_followups or n_followup <= 0:
        return NEUTRAL_S
    return LOW_S if n_hit / n_followup <= low else HIGH_S


def event_walk(states: Sequence[str], insys: Sequence[Optional[int]], k_bins: int = 2, event_min_backlog: int = 0,
               min_backlog: int = 0) -> Dict[str, Any]:
    """The event and the stop of FREEZE_A.md Sec. 7.1 and 7.2 on a table of full bins (``e1_final.event``, see the module text).

    ``states[k]`` is ``low`` / ``high`` / ``neutral``; ``insys[k]`` the sessions in the system at the end edge of bin k (None:
    not known, which fails every backlog condition). Returns bin indices (None where ``e1_final.event`` returns infinity):
    ``event_bin`` (t_ev = event_bin * bin_s), ``confirm_bin`` (t_conf = (confirm_bin + 1) * bin_s), ``stop_bin`` (t_stop =
    (stop_bin + 1) * bin_s), ``run`` (the current run of low bins at each bin from the confirmation bin on, None before),
    ``stop_ok`` (per bin: the stop condition holds at its end edge) and ``recovered`` (a high bin after the confirmation bin)."""
    nb = len(states)
    k_bins = int(k_bins)

    def at_least(j: int, n: int) -> bool:
        v = insys[j] if j < len(insys) else None
        return v is not None and v >= n

    event_bin = confirm_bin = None
    for k in range(nb):
        if states[k] != LOW_S:
            continue
        j, need, ok = k, k_bins - 1, True
        while need > 0:
            j += 1
            while j < nb and states[j] == NEUTRAL_S:
                j += 1
            if j >= nb or states[j] != LOW_S:
                ok = False
                break
            need -= 1
        if ok and at_least(j, event_min_backlog):
            event_bin, confirm_bin = k, j
            break
    run: List[Optional[int]] = [None] * nb
    stop_ok = [False] * nb
    recovered = False
    stop_bin = None
    if confirm_bin is not None:
        r = k_bins
        for j in range(confirm_bin, nb):
            if j > confirm_bin:
                if states[j] == LOW_S:
                    r += 1
                elif states[j] == HIGH_S:
                    r = 0
                    recovered = True
            run[j] = r
            stop_ok[j] = r >= k_bins and at_least(j, min_backlog)
            if stop_ok[j] and stop_bin is None:
                stop_bin = j
    return {"event_bin": event_bin, "confirm_bin": confirm_bin, "stop_bin": stop_bin, "run": run, "stop_ok": stop_ok,
            "recovered": recovered}


def trailing_low_start(states: Sequence[str]) -> Optional[int]:
    """The first round's reader (``analysis.time_to_trap.trailing_low_start``): the first low bin of the trailing run of low
    bins that reaches the last bin, neutral bins skipped; None when the last non-neutral bin is high or there is none. Kept
    for the record ``outcome.stop_rule.trailing_low_from_s``; it is not the event of Freeze A."""
    k_star = None
    for k in range(len(states) - 1, -1, -1):
        if states[k] == NEUTRAL_S:
            continue
        if states[k] == LOW_S:
            k_star = k
        else:
            break
    return k_star


def n_full_bins(t_end: float, bin_s: float) -> int:
    """Bins that end at or before ``t_end`` (``analysis.windows.n_complete_windows``)."""
    return int(math.floor(t_end / bin_s + 1e-9))


class StopRuleState:
    """Follow-ups and hits per completion bin, the backlog at each bin edge, and the stop decision at a bin's close."""

    def __init__(self, bin_s: float, low: float, min_followups: int, k_bins: int, min_backlog: int,
                 hit_above: float = HIT_ABOVE, event_min_backlog: int = 0):
        self.bin_s, self.low, self.hit_above = float(bin_s), float(low), float(hit_above)
        self.min_followups, self.k_bins, self.min_backlog = int(min_followups), int(k_bins), int(min_backlog)
        self.event_min_backlog = int(event_min_backlog)
        self.fu: List[int] = []                  # follow-ups per bin
        self.hit: List[int] = []                 # ...of which hits
        self.cached_seen = False                 # an ok request has reported a cached count
        self.backlog_at: Dict[int, int] = {}     # sessions in system at the end edge of bin k (the bins decide() was asked about)

    def bin_index(self, t: float) -> int:
        return int(math.floor(t / self.bin_s))

    def observe(self, turn: int, t_complete: float, prompt_tokens: Optional[float], prompt_tokens_client: Optional[float],
                cached_tokens: Optional[float]) -> None:
        """One request with status ok. Turn 1 counts only towards ``cached_seen``."""
        if cached_tokens is not None:
            self.cached_seen = True
        if turn < 2:
            return
        k = self.bin_index(t_complete)
        if k < 0:
            return
        while len(self.fu) <= k:
            self.fu.append(0)
            self.hit.append(0)
        self.fu[k] += 1
        if is_hit(prompt_tokens, prompt_tokens_client, cached_tokens, self.hit_above):
            self.hit[k] += 1

    def state(self, k: int) -> str:
        """State of bin ``k``, taken as full (neutral while no cached count has been reported, or with no follow-up)."""
        if not self.cached_seen or k >= len(self.fu):
            return NEUTRAL_S
        return bin_state(self.fu[k], self.hit[k], self.low, self.min_followups)

    def walk(self, n_bins: int) -> Dict[str, Any]:
        """:func:`event_walk` over the bins 0 .. n_bins - 1 with the backlogs recorded so far."""
        return event_walk([self.state(j) for j in range(n_bins)], [self.backlog_at.get(j) for j in range(n_bins)],
                          self.k_bins, self.event_min_backlog, self.min_backlog)

    def run_length(self, k: int) -> int:
        """The current run of low bins at bin ``k`` in the sense of Sec. 7.2 (0 before the event is confirmed)."""
        r = self.walk(k + 1)["run"][k]
        return 0 if r is None else int(r)

    def n_consecutive_low(self, k: int) -> int:
        """Kept name of the first round; now the current run of low bins of :meth:`run_length` (neutral bins skipped)."""
        return self.run_length(k)

    def decide(self, k: int, backlog: int) -> bool:
        """Bin ``k`` has just closed with ``backlog`` sessions in the system at its end edge: does the stop condition of Sec.
        7.2 hold there? True when the event of Sec. 7.1 is confirmed at or before bin k, the current run of low bins at k is at
        least ``k_bins`` and ``backlog >= min_backlog``. Asked for every bin in order, the first True is at
        ``e1_final.event``'s ``t_stop``."""
        self.backlog_at[k] = int(backlog)
        return bool(self.walk(k + 1)["stop_ok"][k])

    def fill_backlog(self, n_bins: int, count: Callable[[float], int]) -> List[int]:
        """Record the backlog at the end edge of every bin 0 .. n_bins - 1 that :meth:`decide` was not asked about, as
        ``count(edge)`` gives it; returns those bins. The client calls it once at the end of the run, before :meth:`end_of_run`
        reads the event: the watcher never asks about the edge at ``run.duration_s``, and without its backlog an event that is
        confirmed in the last bin of the run would be lost, while ``e1_final.event`` finds it (Sec. 7.1 line 1167 allows t_ev up
        to the horizon minus 1,200 s). The count of Sec. 7.1 lines 1163-1166 (planned arrivals minus sessions completed or failed
        at or before the edge) can be taken after the fact from the plan and the recorded end times; sessions cancelled at the
        end of the run are not subtracted."""
        filled = []
        for k in range(int(n_bins)):
            if k not in self.backlog_at:
                self.backlog_at[k] = int(count((k + 1) * self.bin_s))
                filled.append(k)
        return filled

    def end_of_run(self, t_end: float, count: Optional[Callable[[float], int]] = None) -> Dict[str, Any]:
        """The record of the run's end: ``bins`` (:meth:`table`), ``n_full`` (full bins up to ``t_end``), ``walk``
        (:func:`event_walk` over the full bins, so the event, confirmation and stop of ``e1_final.event`` on the client's whole
        table) and ``backlog_filled_bins`` (the bins whose backlog was filled in by :meth:`fill_backlog` with ``count``; none
        when ``count`` is None)."""
        n_full = n_full_bins(t_end, self.bin_s)
        filled = self.fill_backlog(n_full, count) if count is not None else []
        return {"bins": self.table(t_end), "n_full": n_full, "walk": self.walk(n_full), "backlog_filled_bins": filled}

    def table(self, t_end: float) -> List[Dict[str, Any]]:
        """One row per bin up to ``t_end``, the reader's columns: the full bins (``state`` low | high | neutral) and, when the
        run does not end on a bin edge or a completion lies past the last full bin, a last row with ``state = partial``.
        ``sessions_in_system`` is the backlog at the bin's end edge (None for a bin the rule was not asked about)."""
        n_full = n_full_bins(t_end, self.bin_s)
        nb = max(int(math.ceil(t_end / self.bin_s - 1e-9)) if t_end > 0 else 0, len(self.fu), n_full)
        rows = []
        for k in range(nb):
            n, h = (self.fu[k], self.hit[k]) if k < len(self.fu) else (0, 0)
            full = k < n_full
            rows.append({"bin": k, "t_start": k * self.bin_s, "t_end": (k + 1) * self.bin_s if full else max(t_end, 0.0),
                         "n_followup": n, "n_hit": h if self.cached_seen else None,
                         "hit_frac": h / n if self.cached_seen and n else None,
                         "state": self.state(k) if full else PARTIAL_S, "sessions_in_system": self.backlog_at.get(k)})
        return rows

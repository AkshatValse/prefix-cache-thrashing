"""Time to trap of a real-engine (agentload) run, read from ``requests.csv``, and the censored estimates over a set of runs.

  python -m analysis.time_to_trap RUN_DIR [RUN_DIR ...] [--bin-s 600] [--low 0.2] [--min-followups 5]
         [--by completion|send] [--hit-above 0.5] [--queue-high 20] [--usage-high 0.5] [--no-metrics]
         [--estimate] [--conf 0.95] [--out FILE]

Prints one line per run and, with ``--out``, writes one JSON file: the arguments (``rule``), one entry per run (below), and with
``--estimate`` the pooled estimate of :func:`estimate_time_to_trap` over ALL the run dirs given (the caller passes the runs of ONE
treated fraction; the command does not group).

The rule (``COORD/icml-2027/P2_HARNESS_GAP_2026-11-12.md`` Sec. 2.2; the engine parallel of the simulator's
``analysis/icml_p2/g2b_sim.py::time_to_trap``). It reuses :mod:`analysis.load` and :func:`analysis.windows._prepare_requests`,
i.e. the repo's own parsing and its hit definition:

* a *follow-up* is a request with ``status == ok`` and ``turn >= 2``; it is a *hit* when cached_tokens / prompt_tokens >
  ``hit_above`` (0.5; a missing cached count is 0 when the engine reports cached counts at all, as in ``analysis.windows``);
* bins are ``[k bin_s, (k+1) bin_s)`` from the run clock's 0. A follow-up belongs to the bin of its COMPLETION time
  (``by = completion``, default: the only clock a live stop rule can use) or of its SEND time (``by = send``). The choice is
  written into every result (``by``). With ``send``, a request that never completed ok is not counted, so in a trap the last bins
  hold few follow-ups (the queue wait is minutes);
* only FULL bins (``(k+1) bin_s <= t_end``, as ``analysis.windows.n_complete_windows``) enter the rule. A partial last bin is
  listed in the table with ``state = partial`` and ignored. (The simulator counts its partial last bin; with a horizon that is a
  multiple of ``bin_s`` the two agree.)
* a full bin is ``low`` when it has at least ``min_followups`` follow-ups and hit fraction <= ``low``; ``high`` when it has at
  least ``min_followups`` and a hit fraction above ``low``; ``neutral`` when it has fewer than ``min_followups``;
* **neutral bins are skipped: they neither break nor start a trailing run.** Why: (i) it is the simulator's rule (an empty bin is
  neutral there), so the two readings stay comparable; (ii) a bin with under ``min_followups`` follow-ups carries no usable hit
  fraction (0 of 3 is not evidence of a trap, 1 of 3 is not evidence of recovery), and a deeply trapped engine, or ``by = send``
  near the run end, produces such bins; counting them as high would turn a trapped run into a censored one, counting them as
  low would let silence start a trap. The cost: a run whose engine goes quiet after one low bin reads as trapped. Every result
  therefore reports ``n_low_bins_tail`` and ``n_neutral_bins_tail`` (bins after the first low bin of the tail), and the bin
  table, so such a run can be seen;
* **time to trap** = start of the first ``low`` bin of the TRAILING run of low bins that reaches the last full bin (neutral bins
  skipped). ``status = trapped``. No such run (the last non-neutral full bin is high, or there is none): ``status = censored``
  at the run's end time ``horizon_s`` (``meta.outcome.t_end_s``), ``time_to_trap_s = None``;
* a *recovered episode* is a maximal run of low bins (neutral skipped) that is followed by a later high bin. It is NOT a trap;
  ``n_recovered_episodes`` counts them and ``recovered_episodes`` lists them;
* ``status = undefined`` when no ok request reports a cached count (no hit fraction exists); such a run is neither an event
  nor a censored observation;
* ``status = stopped_other_rule`` when the client's stop rule ended the run (``meta.stopped_by_rule``; ``run.stop_rule``) and
  this reading's ``bin_s``, ``low``, ``min_followups``, ``by`` or ``hit_above`` differ from the rule that stopped it (listed in
  ``stop_rule_mismatch``). Such a run ended BECAUSE its own rule saw a trap, so under another rule its end is not an
  independent censoring time: it is neither an event nor a censored observation, ``time_to_trap_s`` is None, and what the
  reading would have been is kept in ``reader_status`` / ``reader_time_to_trap_s``. Read a stopped run with its own rule.

Per run (:func:`time_to_trap_run`): ``run_id`` (directory name), ``run_dir``, ``label``, ``seed``, ``arm``, ``lam``,
``rate_mult``, ``t_burst_s`` (the run config's own ``arrivals.burst.t_s``, None without a burst), ``aborted`` /
``abort_reason``, the run's own records ``stop_rule`` (the parameters of ``meta.stop_rule``, None without the option),
``stopped_by_rule``, ``stopped_at_s`` and ``treatment`` (``max_turns`` per arm and ``schedule`` of ``meta.treatment``, None
without the option), the rule (``bin_s``, ``low``, ``min_followups``, ``by``, ``hit_above``), ``horizon_s``, ``n_full_bins``,
``last_full_bin_end_s``, ``status``, ``time_to_trap_s``, ``n_low_bins_tail``, ``n_neutral_bins_tail``, ``first_low_bin_s``,
``n_recovered_episodes``, ``recovered_episodes``, ``n_cached_missing_as_zero``, ``bins`` (one row per bin: ``bin``,
``t_start``, ``t_end``, ``n_followup``, ``n_hit``, ``hit_frac``, ``state``, ``low``, and the metric means below) and ``xcheck``.

Cross-checks (``xcheck``; none of them enters the rule):

* from ``sessions.csv``: ``sessions_in_system_end`` = sessions arrived by ``last_full_bin_end_s`` and not ended BEFORE it (a
  session that ends at that instant counts: a run that ends on the bin edge, e.g. a stopped run, ends all of them there);
* from ``metrics.csv`` when present (skipped with ``--no-metrics``): per full bin the mean of the engine's waiting queue
  (``engine_metrics.waiting`` of ``configs/agentload_analysis.yaml``: ``sglang:num_queue_reqs``), of the cache usage
  (``sglang:token_usage``) and of the client gauge ``agentload:sessions_in_system``; their values in the last full bin
  (``queue_end_mean``, ``token_usage_end_mean``, ``sessions_in_system_end_mean``); and ``queue_high_from_s`` /
  ``token_usage_high_from_s``: the start of the first bin of the trailing run of bins whose mean is >= ``queue_high`` (20) /
  ``usage_high`` (0.5), by the same trailing rule (a bin without a sample is neutral), None if the last bin is below.

Estimates over the runs of one treated fraction (:func:`estimate_time_to_trap`): the censored-exponential mean time to trap
(events, total exposure, estimate, confidence interval; :func:`exp_censored_estimate`) and the Kaplan-Meier median
(:func:`km_median`). A time to trap is a bin START and the trap began somewhere in that bin, so the exponential estimate is
given for both ends of the event bins (``mean_s`` .. ``mean_hi_s``) and its interval runs from the lower end of the first to
the upper end of the second. A censored run is observed to the end of its last full bin (the rule cannot see a trap in the
partial bin after it). ``undefined`` and ``stopped_other_rule`` runs are left out and counted; aborted runs are kept and
counted (``n_aborted``). The runs must share one ``treatment`` record (caps and schedule), else the estimate is refused. No SciPy (the Nova analysis environment has none): the chi-square quantiles have even degrees of freedom
and are solved from the Poisson sum.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from agentload.runmeta import git_info, json_default

from .load import Run, load_run
from .params import AnalysisParams, MetricRole, load_params
from .windows import _gauge_bins, _prepare_requests, n_complete_windows, pick_series

REPO = Path(__file__).resolve().parent.parent
DEFAULT_PARAMS = REPO / "configs" / "agentload_analysis.yaml"
BIN_S = 600.0
LOW = 0.2
MIN_FOLLOWUPS = 5
HIT_ABOVE = 0.5
QUEUE_HIGH = 20.0
USAGE_HIGH = 0.5
BY = {"completion": "complete", "send": "send"}      # CLI name -> windows.attribute_by
LOW_S, HIGH_S, NEUTRAL_S, PARTIAL_S = "low", "high", "neutral", "partial"
TRAPPED, CENSORED, UNDEFINED, STOPPED_OTHER = "trapped", "censored", "undefined", "stopped_other_rule"
STOP_RULE_KEYS = ("bin_s", "low", "min_followups", "k_bins", "min_backlog", "grace_s", "not_before_s", "hit_above", "by")
SIS_ROLE = MetricRole(names=["agentload:sessions_in_system"], agg="sum")


# ---------------------------------------------------------------- the rule, on a bin table
def bin_states(fu: Sequence[int], hit: Sequence[int], low: float = LOW, min_followups: int = MIN_FOLLOWUPS) -> List[str]:
    """``low`` / ``high`` / ``neutral`` per bin (module docstring). ``fu`` and ``hit`` are the follow-ups and hits of FULL bins."""
    out = []
    for n, h in zip(fu, hit):
        if n < min_followups or n <= 0:
            out.append(NEUTRAL_S)
        else:
            out.append(LOW_S if h / n <= low else HIGH_S)
    return out


def trailing_low_start(states: Sequence[str]) -> Optional[int]:
    """Index of the first ``low`` bin of the trailing run of low bins that reaches the last bin, neutral bins skipped; None when
    the last non-neutral bin is high or there is no non-neutral bin."""
    k_star = None
    for k in range(len(states) - 1, -1, -1):
        if states[k] == NEUTRAL_S:
            continue
        if states[k] == LOW_S:
            k_star = k
        else:
            break
    return k_star


def low_runs(states: Sequence[str]) -> List[Tuple[int, int, bool]]:
    """Maximal runs of low bins, neutral bins skipped: (first low bin, last low bin, followed by a later high bin)."""
    runs: List[Tuple[int, int, bool]] = []
    first = last = None
    for k, s in enumerate(states):
        if s == LOW_S:
            first = k if first is None else first
            last = k
        elif s == HIGH_S and first is not None:
            runs.append((first, last, True))
            first = last = None
    if first is not None:
        runs.append((first, last, False))
    return runs


def score_bins(fu: Sequence[int], hit: Sequence[int], bin_s: float = BIN_S, low: float = LOW,
               min_followups: int = MIN_FOLLOWUPS, horizon_s: Optional[float] = None) -> Dict[str, Any]:
    """The rule on the follow-up and hit counts of a run's FULL bins. ``horizon_s`` is the run's end time (default: the end of
    the last bin). Returns status (trapped | censored), time_to_trap_s (None when censored), the tail counts, the first low bin
    and the recovered episodes."""
    fu, hit = [int(x) for x in fu], [int(x) for x in hit]
    if len(fu) != len(hit):
        raise ValueError("fu and hit must have the same length")
    states = bin_states(fu, hit, low, min_followups)
    k_star = trailing_low_start(states)
    runs = low_runs(states)
    episodes = [{"t_start": a * bin_s, "t_end": (b + 1) * bin_s, "n_low_bins": sum(s == LOW_S for s in states[a:b + 1]),
                 "min_hit_frac": min(hit[k] / fu[k] for k in range(a, b + 1) if states[k] == LOW_S)}
                for a, b, recovered in runs if recovered]
    tail = states[k_star:] if k_star is not None else []
    return {"status": TRAPPED if k_star is not None else CENSORED,
            "time_to_trap_s": bin_s * k_star if k_star is not None else None,
            "horizon_s": float(horizon_s) if horizon_s is not None else bin_s * len(fu),
            "n_full_bins": len(fu), "last_full_bin_end_s": bin_s * len(fu),
            "n_low_bins_tail": sum(s == LOW_S for s in tail), "n_neutral_bins_tail": sum(s == NEUTRAL_S for s in tail),
            "first_low_bin_s": bin_s * runs[0][0] if runs else None,
            "n_recovered_episodes": len(episodes), "recovered_episodes": episodes, "states": states}


# ---------------------------------------------------------------- one run
def rule_params(by: str = "completion", hit_above: float = HIT_ABOVE, params: str | Path = DEFAULT_PARAMS) -> AnalysisParams:
    """The repo's analysis parameters with the two keys this rule fixes itself (the bin clock and the hit threshold)."""
    if by not in BY:
        raise ValueError(f"by must be one of {sorted(BY)}, got {by!r}")
    return load_params(params, [f"windows.attribute_by={BY[by]}", f"windows.cached_frac_threshold={hit_above}"])


def followup_bins(r: pd.DataFrame, bin_s: float, t_end: float) -> pd.DataFrame:
    """Follow-ups and hits per bin of ``t_attr``. ``r`` is :func:`analysis.windows._prepare_requests` output (ok requests).
    Full bins first; a partial last bin (``complete`` False) when the run does not end on a bin edge or a request lies past it."""
    fu = r[(r["turn"] >= 2) & r["t_attr"].notna()]
    idx = np.floor(fu["t_attr"].to_numpy(dtype=float) / bin_s).astype(np.int64) if len(fu) else np.zeros(0, dtype=np.int64)
    n_full = n_complete_windows(t_end, bin_s)
    nb = max(int(math.ceil(t_end / bin_s - 1e-9)) if t_end > 0 else 0, int(idx.max()) + 1 if len(idx) else 0, n_full)
    n = np.bincount(idx, minlength=nb)
    h = np.bincount(idx, weights=fu["cached_gt"].to_numpy(dtype=float), minlength=nb) if len(idx) else np.zeros(nb)
    k = np.arange(nb)
    return pd.DataFrame({"bin": k, "t_start": k * bin_s, "t_end": np.where(k < n_full, (k + 1) * bin_s, max(t_end, 0.0)),
                         "complete": k < n_full, "n_followup": n.astype(int), "n_hit": np.rint(h).astype(int)})


def sessions_in_system_at(ses: pd.DataFrame, t: float) -> Optional[int]:
    """Sessions arrived by ``t`` and not ended before ``t`` (None when sessions.csv lacks the columns)."""
    if not len(ses) or "arrival_s" not in ses.columns or "t_end" not in ses.columns:
        return None
    arrived = ses["arrival_s"] <= t
    ended = ses["t_end"].notna() & (ses["t_end"] < t)
    return int((arrived & ~ended).sum())


def _trailing_high_from(mean: np.ndarray, thr: float, bin_s: float) -> Optional[float]:
    k = trailing_low_start([NEUTRAL_S if v != v else (LOW_S if v >= thr else HIGH_S) for v in mean])
    return bin_s * k if k is not None else None


def metrics_xcheck(run: Run, p: AnalysisParams, bin_s: float, n_full: int, queue_high: float = QUEUE_HIGH,
                   usage_high: float = USAGE_HIGH) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Cross-checks from metrics.csv (module docstring) and the per-full-bin means (NaN where a series or a sample is missing)."""
    edges = np.arange(n_full + 1) * bin_s
    out: Dict[str, Any] = {"metrics_present": bool(len(run.metrics))}
    cols: Dict[str, np.ndarray] = {}
    for key, role, thr in (("queue", p.role("waiting"), queue_high), ("token_usage", p.role("cache_usage"), usage_high),
                           ("sessions_in_system", SIS_ROLE, None)):
        name, series = pick_series(run.metrics, role)
        mean, _ = _gauge_bins(series, edges)
        cols[f"{key}_mean"] = mean
        out[f"{key}_series"] = name
        last = float(mean[-1]) if n_full and mean[-1] == mean[-1] else None
        out[f"{key}_end_mean"] = last
        if thr is not None:
            out[f"{key}_high"] = thr
            out[f"{key}_high_from_s"] = _trailing_high_from(mean, thr, bin_s) if name is not None else None
    return out, cols


def _plain(v: Any) -> Any:
    """A table cell as a JSON value: None for a missing value, built-in bool / int / float for NumPy scalars."""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def run_records(meta: Dict[str, Any]) -> Dict[str, Any]:
    """The run's own stop-rule and treatment records from meta.json: ``stop_rule`` (its parameters; None without
    ``run.stop_rule``), ``stopped_by_rule``, ``stopped_at_s``, ``treatment`` (``max_turns`` per arm and ``schedule``; None
    without ``workload.treatment``)."""
    sr, tr = meta.get("stop_rule"), meta.get("treatment")
    return {"stop_rule": {k: sr[k] for k in STOP_RULE_KEYS if k in sr} if isinstance(sr, dict) else None,
            "stopped_by_rule": meta.get("stopped_by_rule"), "stopped_at_s": meta.get("stopped_at_s"),
            "treatment": {"max_turns": tr.get("max_turns"), "schedule": tr.get("schedule")} if isinstance(tr, dict) else None}


def stop_rule_mismatch(stop_rule: Optional[Dict[str, Any]], bin_s: float, low: float, min_followups: int, by: str,
                       hit_above: float) -> List[str]:
    """The reading parameters that differ from the rule that stopped the run (all five when the rule's record is missing)."""
    mine = {"bin_s": float(bin_s), "low": float(low), "min_followups": int(min_followups), "by": by, "hit_above": float(hit_above)}
    out = []
    for k, v in mine.items():
        w = (stop_rule or {}).get(k)
        same = (w == v) if k == "by" else (w is not None and math.isclose(float(w), float(v), rel_tol=1e-9, abs_tol=1e-12))
        if not same:
            out.append(k)
    return out


def time_to_trap_run(run: Run | str | Path, bin_s: float = BIN_S, low: float = LOW, min_followups: int = MIN_FOLLOWUPS,
                     by: str = "completion", hit_above: float = HIT_ABOVE, queue_high: float = QUEUE_HIGH,
                     usage_high: float = USAGE_HIGH, use_metrics: bool = True,
                     params: str | Path = DEFAULT_PARAMS) -> Dict[str, Any]:
    """Time to trap of one run (a loaded :class:`analysis.load.Run` or a run directory); see the module docstring."""
    if bin_s <= 0:
        raise ValueError("bin_s must be positive")
    p = rule_params(by, hit_above, params)
    if not isinstance(run, Run):
        run = load_run(run)
    r = _prepare_requests(run, p)
    bins = followup_bins(r, float(bin_s), run.t_end_s)
    full = bins[bins["complete"]]
    cached = bool(r["cached_reported"].any())
    if not cached:                                   # no hit fraction exists: every bin neutral, the run undefined
        bins["n_hit"] = None
    res = score_bins(full["n_followup"].tolist() if cached else [0] * len(full), full["n_hit"].tolist() if cached
                     else [0] * len(full), float(bin_s), low, min_followups, run.t_end_s)
    states = res.pop("states")
    n_full = res["n_full_bins"]
    bins["hit_frac"] = [h / n if cached and n else None for n, h in zip(bins["n_followup"], bins["n_hit"])]
    bins["state"] = states + [PARTIAL_S] * (len(bins) - n_full)
    bins["low"] = bins["state"] == LOW_S
    if not cached:
        res["status"] = UNDEFINED
    xcheck: Dict[str, Any] = {"sessions_in_system_end": sessions_in_system_at(run.sessions, res["last_full_bin_end_s"])}
    if use_metrics:
        mx, cols = metrics_xcheck(run, p, float(bin_s), n_full, queue_high, usage_high)
        xcheck.update(mx)
        for c, v in cols.items():
            bins[c] = [float(x) if x == x else None for x in v] + [None] * (len(bins) - n_full)
    out = {"run_id": run.dir.name, "run_dir": str(run.dir), "label": run.label, "seed": run.meta.get("seeds", [None])[0],
           "arm": run.arm, "lam": run.lam, "rate_mult": run.rate_mult, "t_burst_s": run.t_burst,
           "aborted": run.aborted, "abort_reason": run.abort_reason, **run_records(run.meta),
           "bin_s": float(bin_s), "low": float(low), "min_followups": int(min_followups), "by": by, "hit_above": float(hit_above)}
    out.update(res)
    if out["stopped_by_rule"] is True and res["status"] != UNDEFINED:
        diff = stop_rule_mismatch(out["stop_rule"], bin_s, low, min_followups, by, hit_above)
        if diff:                                     # stopped by another rule: informative end, no event and no censoring
            out.update({"stop_rule_mismatch": diff, "reader_status": res["status"],
                        "reader_time_to_trap_s": res["time_to_trap_s"], "status": STOPPED_OTHER, "time_to_trap_s": None})
    out["n_cached_missing_as_zero"] = int((~r["cached_reported"]).sum()) if cached else None
    out["bins"] = [{k: _plain(v) for k, v in row.items()} for row in bins.drop(columns=["complete"]).to_dict("records")]
    out["xcheck"] = xcheck
    return out


# ---------------------------------------------------------------- estimates over the runs of one treated fraction
def chi2_ppf_even(q: float, df: int) -> float:
    """Quantile of the chi-square law with EVEN ``df`` >= 2: P(X <= x) = 1 - exp(-x/2) sum_{j < df/2} (x/2)^j / j!."""
    if df < 2 or df % 2 or not 0.0 < q < 1.0:
        raise ValueError("chi2_ppf_even needs an even df >= 2 and 0 < q < 1")
    k = df // 2

    def sf(x: float) -> float:
        term = total = math.exp(-x / 2.0)
        for j in range(1, k):
            term *= (x / 2.0) / j
            total += term
        return total

    lo, hi = 0.0, float(df)
    while sf(hi) > 1.0 - q:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if sf(mid) > 1.0 - q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _observations(results: Sequence[Dict[str, Any]]) -> Tuple[List[Tuple[float, bool, float]], Dict[str, int]]:
    """(time, is_event, bin width) per usable run, and the counts of the runs left out (``undefined``, ``stopped_other_rule``)
    and of the aborted runs kept. A trapped run contributes its time to trap (a bin start) as an event and its ``bin_s`` (0
    when the result has none: an exact time); a censored run the end of its last full bin (``last_full_bin_end_s``;
    ``horizon_s`` when the result has no such key) as a censored time."""
    obs: List[Tuple[float, bool, float]] = []
    n = {"n_undefined_excluded": 0, "n_stopped_other_rule_excluded": 0, "n_aborted": 0}
    for res in results:
        if res.get("status") == UNDEFINED:
            n["n_undefined_excluded"] += 1
            continue
        if res.get("status") == STOPPED_OTHER:
            n["n_stopped_other_rule_excluded"] += 1
            continue
        n["n_aborted"] += bool(res.get("aborted"))
        if res.get("time_to_trap_s") is not None:
            obs.append((float(res["time_to_trap_s"]), True, float(res.get("bin_s") or 0.0)))
        else:
            t = res.get("last_full_bin_end_s")
            obs.append((float(res["horizon_s"] if t is None else t), False, 0.0))
    return obs, n


def exp_censored_estimate(results: Sequence[Dict[str, Any]], conf: float = 0.95) -> Dict[str, Any]:
    """Censored-exponential (constant hazard) estimate of the mean time to trap from run results (dicts with ``time_to_trap_s``,
    None when censored, ``horizon_s`` and, from :func:`time_to_trap_run`, ``bin_s`` and ``last_full_bin_end_s``).

    ``events`` d = trapped runs. A time to trap is the START of the bin in which the hit fraction first stayed low; the trap
    itself began somewhere in that bin (or late in the bin before). The estimate is therefore given for both ends of the event
    bins: ``exposure_s`` T = sum of the times to trap and of the censoring times, ``mean_s`` = T / d (events at their bin
    start: biased low), and ``exposure_hi_s`` = T + sum of the event runs' ``bin_s``, ``mean_hi_s`` = exposure_hi_s / d (events
    at their bin end). Both are None when d = 0 (no finite estimate). Interval at level ``conf``, the events treated as a
    Poisson count over the exposure (Garwood's exact interval for the rate), a = 1 - conf: ``ci_low_s`` =
    2 T / chi2_{1-a/2}(2d+2) from the lower exposure, ``ci_high_s`` = 2 exposure_hi / chi2_{a/2}(2d) from the upper one; with
    d = 0 the upper end is unbounded (None) and the lower end is T / -ln(a/2). It is not an interval-censored likelihood fit;
    its coverage for means of a few bins is a simulation result (notes/P2_HARNESS_2026-11-12.md), not a theorem."""
    if not 0.0 < conf < 1.0:
        raise ValueError("conf must be in (0, 1)")
    obs, n_out = _observations(results)
    d = sum(1 for _, e, _ in obs if e)
    T = float(sum(t for t, _, _ in obs))
    T_hi = T + float(sum(w for _, e, w in obs if e))
    a = 1.0 - conf
    out: Dict[str, Any] = {"n_runs": len(obs), "events": d, "n_censored": len(obs) - d, **n_out,
                           "exposure_s": T, "exposure_hi_s": T_hi, "mean_s": (T / d if d else None),
                           "mean_hi_s": (T_hi / d if d else None), "rate_per_s": (d / T if T > 0 else None),
                           "conf": conf, "ci_low_s": None, "ci_high_s": None,
                           "ci_method": "Garwood (Poisson count over the total exposure), lower end from the events at their "
                                        "bin start, upper end from the events at their bin end; None = unbounded"}
    if T > 0:
        out["ci_low_s"] = 2.0 * T / chi2_ppf_even(1.0 - a / 2.0, 2 * d + 2)
    if T_hi > 0 and d:
        out["ci_high_s"] = 2.0 * T_hi / chi2_ppf_even(a / 2.0, 2 * d)
    return out


def km_median(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Kaplan-Meier estimate of the survival function of the time to trap and its median: the smallest event time t with
    S(t) <= 0.5; ``median_s`` None when S never reaches 0.5 (too many censored runs: the median is beyond the data). A run
    censored at the time of an event is still at risk at that time. ``survival``: one row per distinct event time. Event times
    are bin starts: the median trap began in [median_s, median_s + bin_s)."""
    obs, n_out = _observations(results)
    steps = []
    s = 1.0
    median = None
    for t in sorted({t for t, e, _ in obs if e}):
        at_risk = sum(1 for u, _, _ in obs if u >= t)
        d = sum(1 for u, e, _ in obs if e and u == t)
        s *= 1.0 - d / at_risk
        steps.append({"t_s": t, "at_risk": at_risk, "events": d, "survival": s})
        if median is None and s <= 0.5 + 1e-12:
            median = t
    return {"n_runs": len(obs), "events": sum(1 for _, e, _ in obs if e), **n_out, "median_s": median, "survival": steps}


def estimate_time_to_trap(results: Sequence[Dict[str, Any]], conf: float = 0.95) -> Dict[str, Any]:
    """Both estimates for the runs of ONE treated fraction: ``exponential`` (:func:`exp_censored_estimate`) and
    ``kaplan_meier`` (:func:`km_median`). Raises ValueError when the runs that enter do not share one ``treatment`` record
    (caps and schedule; a result without the key counts as no treatment): runs of different schedules are not one sample."""
    used = [r for r in results if r.get("status") not in (UNDEFINED, STOPPED_OTHER)]
    kinds = sorted({json.dumps(r.get("treatment"), sort_keys=True) for r in used})
    if len(kinds) > 1:
        raise ValueError(f"the runs carry {len(kinds)} different treatment records (caps / schedule): {'; '.join(kinds)}; "
                         "estimate the runs of one schedule at a time")
    return {"treatment": used[0].get("treatment") if used else None, "exponential": exp_censored_estimate(results, conf),
            "kaplan_meier": km_median(results)}


# ---------------------------------------------------------------- CLI
def _fmt(v: Any) -> str:
    return "-" if v is None else (f"{v:.0f}" if isinstance(v, float) else str(v))


def _p_treated(tr: Optional[Dict[str, Any]]) -> str:
    """The treated fraction of a constant schedule, ``sched`` for a schedule with several steps, ``-`` without treatment."""
    sched = (tr or {}).get("schedule") or []
    return "-" if not sched else (f"{sched[0][1]:g}" if len(sched) == 1 else "sched")


def _ended_by(r: Dict[str, Any]) -> str:
    return "abort" if r["aborted"] else ("stop_rule" if r["stopped_by_rule"] else "duration")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m analysis.time_to_trap",
                                 description="time to trap of agentload runs (see the module docstring for the rule)")
    ap.add_argument("run_dirs", nargs="+", metavar="RUN_DIR")
    ap.add_argument("--bin-s", type=float, default=BIN_S, help="bin width, seconds (default 600)")
    ap.add_argument("--low", type=float, default=LOW, help="a bin is low when its follow-up hit fraction is <= this (default 0.2)")
    ap.add_argument("--min-followups", type=int, default=MIN_FOLLOWUPS,
                    help="bins with fewer follow-ups are neutral: skipped by the rule (default 5)")
    ap.add_argument("--by", choices=sorted(BY), default="completion",
                    help="clock that assigns a follow-up to a bin: its completion time (default) or its send time")
    ap.add_argument("--hit-above", type=float, default=HIT_ABOVE,
                    help="a follow-up is a hit when cached_tokens / prompt_tokens > this (default 0.5)")
    ap.add_argument("--queue-high", type=float, default=QUEUE_HIGH, help="cross-check only: engine waiting queue threshold")
    ap.add_argument("--usage-high", type=float, default=USAGE_HIGH, help="cross-check only: engine cache-usage threshold")
    ap.add_argument("--no-metrics", action="store_true", help="skip the metrics.csv cross-checks")
    ap.add_argument("--estimate", action="store_true",
                    help="add the censored-exponential mean and the Kaplan-Meier median over ALL the given runs (one treated fraction)")
    ap.add_argument("--conf", type=float, default=0.95, help="confidence level of the exponential interval (default 0.95)")
    ap.add_argument("--params", default=str(DEFAULT_PARAMS), help="analysis parameters (engine metric names)")
    ap.add_argument("--out", default=None, metavar="FILE", help="write the results as JSON to FILE")
    args = ap.parse_args(argv)
    t0 = datetime.now()
    runs = [time_to_trap_run(d, args.bin_s, args.low, args.min_followups, args.by, args.hit_above, args.queue_high,
                             args.usage_high, not args.no_metrics, args.params) for d in args.run_dirs]
    print(f"rule: bin_s={args.bin_s:g} low={args.low:g} min_followups={args.min_followups} by={args.by} hit_above={args.hit_above:g}")
    print("run_id               arm      seed lam      horizon_s status             time_to_trap_s low_tail neutral_tail recovered "
          "queue_from_s sis_end p_treated ended_by")
    for r in runs:
        x = r["xcheck"]
        print(f"{r['run_id']:<20} {r['arm'] or '-':<8} {_fmt(r['seed']):<4} {(r['lam'] or float('nan')):<8.5f} "
              f"{r['horizon_s']:<9.0f} {r['status']:<18} {_fmt(r['time_to_trap_s']):<14} {r['n_low_bins_tail']:<8} "
              f"{r['n_neutral_bins_tail']:<12} {r['n_recovered_episodes']:<9} {_fmt(x.get('queue_high_from_s')):<12} "
              f"{_fmt(x.get('sessions_in_system_end')):<7} {_p_treated(r['treatment']):<9} {_ended_by(r)}")
    doc: Dict[str, Any] = {"rule": {"bin_s": args.bin_s, "low": args.low, "min_followups": args.min_followups, "by": args.by,
                                    "hit_above": args.hit_above, "queue_high": args.queue_high, "usage_high": args.usage_high,
                                    "metrics": not args.no_metrics, "params": str(args.params)},
                           "argv": [sys.executable, "-m", "analysis.time_to_trap", *(argv if argv is not None else sys.argv[1:])],
                           "git": git_info(REPO), "created": t0.isoformat(timespec="seconds"), "runs": runs}
    if args.estimate:
        try:
            doc["estimate"] = est = estimate_time_to_trap(runs, args.conf)
        except ValueError as err:
            ap.error(f"--estimate: {err}")
        e, km = est["exponential"], est["kaplan_meier"]
        print(f"estimate over {e['n_runs']} runs: events={e['events']} exposure_s={e['exposure_s']:.0f} "
              f"mean_s={_fmt(e['mean_s'])}..{_fmt(e['mean_hi_s'])} (events at their bin start..end) "
              f"ci{100 * args.conf:g}=[{_fmt(e['ci_low_s'])}, {_fmt(e['ci_high_s'])}] km_median_s={_fmt(km['median_s'])}"
              + "".join(f" ({txt}: {e[k]})" for k, txt in (("n_undefined_excluded", "undefined runs left out"),
                                                          ("n_stopped_other_rule_excluded", "runs stopped by another rule left out"),
                                                          ("n_aborted", "aborted runs included")) if e[k]))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1, default=json_default) + "\n")
        print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

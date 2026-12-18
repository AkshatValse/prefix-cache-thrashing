"""Per-engine and fleet measures of a fleet run. Everything here is a measure; no pass/fail threshold (see rule.py).

Per engine the existing ``trap_v2_run`` is called on the engine's pseudo run (its record is kept whole under ``trap_v2``) and
the end-of-run hit state, backlog and hit fractions come from ``analysis.throughput`` functions; this module only adds what
the existing code lacks: hit fraction per time bin, with and without moved first turns, the outstanding-backlog slope, gate
wait statistics, the routed arrivals and the fleet and per-class aggregates.

Moved first turns (requests.csv ``moved`` == 1, SPEC Sec. 3) miss by construction. The end-of-run hit measures of an
engine, and the fleet counts built on them (what rule.py reads), are computed WITHOUT them; trap_v2's rate and backlog
criteria (a) and (b) keep them (real prefill work). The same measures with every request are kept under the names with
``_with_moved`` appended.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from analysis.params import AnalysisParams
from analysis.throughput import (backlog_mean, hit_stats, hit_value, outstanding_events, outstanding_mean)
from analysis.trap_v2 import _flatten, trap_v2_run
from analysis.windows import step_bins

from .params import FleetParams
from .split import EngineRun, FleetRun, home_segments, read_fleet_run, split_engines

NAN = float("nan")


def _f(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


def _fin(x: Any) -> bool:
    return isinstance(x, (int, float, np.floating, np.integer)) and x == x and abs(float(x)) != float("inf")


# ---------------------------------------------------------------- small pieces
def wait_stats(wait: pd.Series, censored: int = 0) -> Dict[str, Any]:
    """Waiting time at the gate of the given sessions (s): n, n_waited (> 0), mean over all, p90, max, censored count."""
    w = pd.to_numeric(wait, errors="coerce").dropna().to_numpy(dtype=float)
    if len(w) == 0:
        return {"n": 0, "n_waited": 0, "mean": NAN, "p90": NAN, "max": NAN, "censored": int(censored)}
    return {"n": int(len(w)), "n_waited": int((w > 0).sum()), "mean": float(w.mean()), "p90": float(np.percentile(w, 90)),
            "max": float(w.max()), "censored": int(censored)}


def _censored(ses: pd.DataFrame) -> int:
    if len(ses) == 0:
        return 0
    if "gate_censored" in ses.columns:
        return int(pd.to_numeric(ses["gate_censored"], errors="coerce").fillna(0).astype(bool).sum())
    if "t_admit" in ses.columns and "gate_wait_s" in ses.columns:
        return int((ses["t_admit"].isna() & (pd.to_numeric(ses["gate_wait_s"], errors="coerce").fillna(0) > 0)).sum())
    return 0


def outstanding_slope(run, t0: float, t1: float, dt: float) -> float:
    """OLS slope (per s) of the outstanding backlog's bin means (bins of dt) on [t0, t1); NaN with fewer than 3 bins."""
    if not (_fin(t0) and _fin(t1)):
        return NAN
    nb = int(math.floor((t1 - t0) / dt + 1e-9))
    if nb < 3:
        return NAN
    t, v = outstanding_events(run)
    if len(t) == 0:
        return NAN
    edges = t0 + dt * np.arange(nb + 1)
    mean, _ = step_bins(t, v, edges)
    return float(np.polyfit(0.5 * (edges[:-1] + edges[1:]), mean, 1)[0])


def _followups(run, a: float, b: float) -> int:
    r = run.requests
    if len(r) == 0:
        return 0
    m = (r["status"] == "ok") & (r["turn"] >= 2) & (r["t_complete"] >= a) & (r["t_complete"] < b)
    return int(m.sum())


MOVED_STATUS = "moved_first"     # status given to a moved first turn in the run without moved first turns


def moved_mask(req: pd.DataFrame) -> pd.Series:
    """True on the first turn a session sends to an engine after the router moved it there (requests.csv ``moved`` == 1)."""
    if "moved" not in req.columns or len(req) == 0:
        return pd.Series(False, index=req.index)
    return pd.to_numeric(req["moved"], errors="coerce").fillna(0) == 1


def without_moved(run):
    """The run without moved first turns. Such a turn misses by construction (the new engine never saw the session), so it
    says nothing about the hit state of the engine that receives it. Its status is set to ``MOVED_STATUS``: every hit
    fraction and completion count (they take ``status == "ok"`` only) leaves it out, while the outstanding backlog (any
    status) keeps it as the load it is. A run without a ``moved`` column, or with no moved turn, is returned unchanged."""
    req = run.requests
    m = moved_mask(req)
    if not bool(m.any()):
        return run
    req = req.copy()
    req.loc[m, "status"] = MOVED_STATUS
    return dataclasses.replace(run, requests=req)


def hit_bins(run, ap: AnalysisParams, bin_s: float, engine: str = "") -> pd.DataFrame:
    """Follow-up hit fraction (hit_stats' ``hit_frac_followup``) per bin of ``bin_s`` over [0, end of run], with all turns
    and with the moved first turns left out (a first turn on a new engine after a move cannot hit)."""
    end = float(run.t_end_s)
    nb = max(int(math.ceil(end / bin_s - 1e-9)), 0)
    run_nm = without_moved(run)
    rows = []
    for i in range(nb):
        a, b = i * bin_s, (i + 1) * bin_s
        last = i == nb - 1
        bb = end + 1e-9 if last else b
        h = hit_stats(run, ap, a, bb)
        hn = hit_stats(run_nm, ap, a, bb)
        rows.append({"engine": engine, "t0": a, "t1": min(b, end), "n_followups": _followups(run, a, bb),
                     "hit_frac_followup": h["hit_frac_followup"],
                     "n_followups_nomoved": _followups(run_nm, a, bb), "hit_frac_followup_nomoved": hn["hit_frac_followup"]})
    return pd.DataFrame(rows, columns=["engine", "t0", "t1", "n_followups", "hit_frac_followup", "n_followups_nomoved",
                                       "hit_frac_followup_nomoved"])


# ---------------------------------------------------------------- one engine
# Per-engine end-of-run measures that depend on whether moved first turns are counted. The plain names are computed on the
# run WITHOUT moved first turns (``without_moved``); the same names with WITH_MOVED appended keep every request.
WITH_MOVED = "_with_moved"
MOVED_DEPENDENT = ("state", "trapped", "recovered", "good", "draining", "hit_end", "hit_pre", "hit_eval", "no_hits_end",
                   "had_hits_pre", "t_first_no_hit_bin", "backlog_slope_eval", "eval_from", "error")


def _merge_trap(full: Dict[str, Any], hits: Dict[str, Any], tp: Dict[str, Any]) -> Dict[str, Any]:
    """trap_v2 record whose criteria (a) and (b) (completion rates, uncached tokens/s, backlog slope) come from the run with
    every request (``full``: a moved first turn is real work the engine did) and whose hit fractions (hit_end, hit_eval) come
    from the run without moved first turns (``hits``). ``recovered``, ``good`` and ``state`` are then recomputed with
    trap_v2's own rule and order (trapped, recovered, draining, indeterminate)."""
    rec = dict(full)
    for k in ("hit_end", "hit_end_turns_n", "hit_available", "hit_eval"):
        if k in hits:
            rec[k] = hits[k]
    b_end = rec["outstanding_end"] if rec.get("recovered_backlog_metric", "outstanding") == "outstanding" else rec["backlog_end"]
    he = rec["hit_end"]
    rec["recovered"] = bool(_fin(he) and he > float(tp["recovered_hit_above"]) and _fin(b_end)
                            and b_end < float(tp["recovered_backlog_below"]))
    rec["good"] = rec["recovered"]
    if rec.get("state_reason") == "window_too_short":
        rec["state"] = "recovered" if rec["recovered"] else "indeterminate"
    elif rec["trapped"]:
        rec["state"] = "trapped"
    elif rec["recovered"]:
        rec["state"] = "recovered"
    elif rec["draining"]:
        rec["state"] = "draining"
    else:
        rec["state"] = "indeterminate"
    rec["hits_without_moved"] = True
    return rec


def _end_state(run, ap: AnalysisParams, fp: FleetParams, bins: pd.DataFrame, n_col: str, h_col: str,
               run_full=None) -> Dict[str, Any]:
    """trap_v2 record, trap state and the end-of-run hit measures of one (pseudo) run; ``bins`` columns n_col / h_col give
    the follow-up count and hit fraction used for the time of the first bin without hits. With ``run_full`` (the same run
    with every request; ``run`` is then the run without moved first turns), trap_v2's criteria (a) and (b) are computed
    on ``run_full`` and only its hit fractions on ``run`` (``_merge_trap``)."""
    tp = ap.trap_v2
    err = ""
    try:
        trap = trap_v2_run(run, ap)
        if run_full is not None and run_full is not run:
            trap = _merge_trap(trap_v2_run(run_full, ap), trap, tp)
    except Exception as e:                                            # noqa: BLE001 - recorded, not hidden
        trap = None
        err = f"{type(e).__name__}: {e}"
    end = float(run.t_end_s)
    ew = min(float(tp["end_window_s"]), max(end, 0.0))
    if trap is not None:
        hit_end, outst_end, back_end = trap["hit_end"], trap["outstanding_end"], trap["backlog_end"]
        hit_eval, state = trap["hit_eval"], trap["state"]
        flags = {k: bool(trap[k]) for k in ("trapped", "recovered", "good", "draining")}
        eval_from, bslope = trap["eval_from"], trap["backlog_slope"]
    else:
        h = hit_stats(run, ap, end - ew, end + 1e-9) if ew > 0 else {}
        hit_end = hit_value(h, ap) if h else NAN
        outst_end = outstanding_mean(run, end - ew, end) if ew > 0 else NAN
        back_end = backlog_mean(run.sessions, end - ew, end) if ew > 0 else NAN
        hit_eval, state, bslope = NAN, "indeterminate", NAN
        flags = {"trapped": False, "recovered": False, "good": False, "draining": False}
        tb0 = run.t_burst_ref
        eval_from = (tb0 + float(tp["eval_from_s"])) if tb0 is not None else NAN
    tb = run.t_burst_ref
    pre_from = fp.pre_from_s if fp.pre_from_s is not None else (0.5 * tb if tb is not None else NAN)
    hit_pre = NAN
    if tb is not None and _fin(pre_from) and tb > pre_from:
        hit_pre = hit_value(hit_stats(run, ap, pre_from, tb), ap)
    t_loss = NAN
    if len(bins):
        t_from = tb if tb is not None else 0.0
        cand = bins[(bins["t0"] >= t_from - 1e-9) & (bins[n_col] >= fp.loss_min_followups)
                    & (bins[h_col] <= fp.no_hit_below)]
        if len(cand):
            t_loss = float(cand["t0"].iloc[0])
    return {"state": state, **flags, "hit_end": _f(hit_end), "hit_pre": _f(hit_pre), "hit_eval": _f(hit_eval),
            "no_hits_end": bool(_fin(hit_end) and hit_end <= fp.no_hit_below),
            "had_hits_pre": bool(_fin(hit_pre) and hit_pre > fp.hit_above),
            "t_first_no_hit_bin": t_loss, "outstanding_end": _f(outst_end), "backlog_end": _f(back_end),
            "backlog_slope_eval": _f(bslope), "eval_from": _f(eval_from), "error": err, "trap_v2": trap}


def engine_measures(er: EngineRun, ap: AnalysisParams, fp: FleetParams):
    """(record, hit_bins DataFrame) of one engine's pseudo run. A failure of ``trap_v2_run`` (a missing reference, no burst
    time) is recorded under ``error`` and the end-of-run numbers are still computed.

    The end-of-run hit measures (hit_end, hit_eval, hit_pre, and the hit part of ``recovered``) are computed on the run
    without the moved first turns (``without_moved``): such a turn misses by construction and is no sign that the receiving
    engine lost its hits. trap_v2's criteria (a) and (b) (completion rates, uncached tokens/s, backlog slope) keep every
    request, since a moved turn is real prefill work (PLAN Sec. 5: the state is analysis.trap_v2 unchanged). The same measures over all requests are kept under the names with ``_with_moved`` appended (and
    ``trap_v2_with_moved``). ``n_moved_first`` counts the moved first turns the engine received."""
    run = er.run
    tp = ap.trap_v2
    end = float(run.t_end_s)
    bins = hit_bins(run, ap, fp.bin_s, er.name)
    run_nm = without_moved(run)
    nm = _end_state(run_nm, ap, fp, bins, "n_followups_nomoved", "hit_frac_followup_nomoved", run_full=run)
    wm = nm if run_nm is run else _end_state(run, ap, fp, bins, "n_followups", "hit_frac_followup")
    ses = run.sessions
    adm = ses[ses["seg_kind"] == "admit"] if "seg_kind" in ses.columns else ses
    n_req = int(len(run.requests))
    rec: Dict[str, Any] = {
        "engine": er.name, "hardware": er.spec.get("hardware", ""), "n_admit": er.n_admit, "lambda_e": er.lam_e,
        "moves_in": er.moves_in, "moves_out": er.moves_out, "n_requests": n_req, "no_traffic": bool(n_req == 0),
        "n_moved_first": int(moved_mask(run.requests).sum()),
        **{k: nm[k] for k in ("state", "trapped", "recovered", "good", "draining", "hit_end", "hit_pre", "hit_eval",
                              "no_hits_end", "had_hits_pre", "t_first_no_hit_bin")},
        "outstanding_end": nm["outstanding_end"], "backlog_end": nm["backlog_end"],
        "outstanding_slope_eval": outstanding_slope(run, nm["eval_from"], end, float(tp["slope_dt_s"])),
        "backlog_slope_eval": nm["backlog_slope_eval"], "eval_from": nm["eval_from"],
        **{k + WITH_MOVED: wm[k] for k in MOVED_DEPENDENT if k != "error"},
        "gate_wait": wait_stats(adm["gate_wait_s"] if "gate_wait_s" in adm.columns else pd.Series(dtype=float),
                                _censored(adm)),
        "error": nm["error"], "error" + WITH_MOVED: wm["error"], "warnings": list(er.warnings),
        "files_missing": list(er.files_missing), "trap_v2": nm["trap_v2"], "trap_v2" + WITH_MOVED: wm["trap_v2"]}
    return rec, bins


# ---------------------------------------------------------------- classes
def _class_of_requests(fr: FleetRun) -> pd.Series:
    req = fr.run.requests
    if "session_class" in req.columns:
        return req["session_class"].fillna("").astype(str)
    ses = fr.run.sessions
    if "session_class" in ses.columns and "sid" in req.columns:
        m = dict(zip(ses["sid"], ses["session_class"].fillna("").astype(str)))
        return req["sid"].map(m).fillna("")
    return pd.Series(["all"] * len(req), index=req.index)


def class_measures(fr: FleetRun, ap: AnalysisParams, fp: FleetParams) -> Dict[str, Dict[str, Any]]:
    """Per session class: hit fraction of follow-ups over the evaluation window and over the end window, and the waiting time
    at the gate of its sessions (from sessions.csv; fleet-wide, whichever gate)."""
    run = fr.run
    tp = ap.trap_v2
    end = float(run.t_end_s)
    tb = run.t_burst_ref
    t0 = tb + float(tp["eval_from_s"]) if tb is not None else NAN
    ew = min(float(tp["end_window_s"]), max(end, 0.0))
    wl_classes = [str(c.get("name")) for c in ((run.cfg.get("workload") or {}).get("classes") or [])]
    rc = _class_of_requests(fr)
    ses = run.sessions
    has_sc = "session_class" in ses.columns
    names = list(wl_classes)
    for n in sorted(set(rc.unique()) | (set(ses["session_class"].dropna().astype(str)) if has_sc else set())):
        if n not in names and n != "":
            names.append(n)
    if not names:
        names = ["all"]
    out: Dict[str, Dict[str, Any]] = {}
    for n in names:
        rq = run.requests[rc.to_numpy() == n] if len(run.requests) else run.requests
        sub = dataclasses.replace(run, requests=rq)
        s_c = ses[ses["session_class"].fillna("").astype(str) == n] if has_sc else ses
        he = hit_stats(sub, ap, t0, end + 1e-9) if _fin(t0) and end > t0 else None
        hd = hit_stats(sub, ap, end - ew, end + 1e-9) if ew > 0 else None
        out[n] = {"n_sessions": int(len(s_c)), "n_requests": int(len(rq)),
                  "hit_followup_eval": he["hit_frac_followup"] if he else NAN,
                  "n_turns_eval": he["n_turns"] if he else 0,
                  "hit_followup_end": hd["hit_frac_followup"] if hd else NAN,
                  "n_turns_end": hd["n_turns"] if hd else 0,
                  "gate_wait": wait_stats(s_c["gate_wait_s"] if "gate_wait_s" in s_c.columns else pd.Series(dtype=float),
                                          _censored(s_c))}
    return out


# ---------------------------------------------------------------- fleet
def move_summary(fr: FleetRun) -> Dict[str, Any]:
    rt = fr.routes
    out: Dict[str, Any] = {"n_moves": 0, "times": [], "first_t": NAN, "pairs": {}, "from_target": 0, "to_non_target": 0,
                           "known": rt is not None}
    if rt is None or len(rt) == 0 or "event" not in rt.columns:
        return out
    mv = rt[rt["event"] == "move"].sort_values("t_s", kind="stable")
    out["n_moves"] = int(len(mv))
    out["times"] = [float(t) for t in mv["t_s"]]
    out["first_t"] = out["times"][0] if out["times"] else NAN
    pairs: Dict[str, int] = {}
    for a, b in zip(mv["from_engine"].astype(str), mv["to_engine"].astype(str)):
        pairs[f"{a}->{b}"] = pairs.get(f"{a}->{b}", 0) + 1
    out["pairs"] = pairs
    tg = fr.target
    if tg:
        out["from_target"] = int((mv["from_engine"].astype(str) == tg).sum())
        out["to_non_target"] = int((mv["to_engine"].astype(str) != tg).sum())
    return out


def fleet_measures(fr: FleetRun, recs: Dict[str, Dict[str, Any]], classes: Dict[str, Dict[str, Any]], fp: FleetParams
                   ) -> Dict[str, Any]:
    """Fleet measures of one run. The plain names (``engines[*].state``, ``n_without_hits_end``, ``others_lost_hits``, ...)
    are computed WITHOUT the moved first turns (see ``engine_measures``); the same measures with every request counted are
    given under the names with ``_with_moved`` appended (``engines_with_moved``, ``n_without_hits_end_with_moved``, ...)."""
    names = list(fr.names)
    tg = fr.target
    others = [n for n in names if n != tg]
    segs = home_segments(fr)
    routed = set(segs["sid"].astype(int)) if len(segs) else set()
    n_ses = int(len(fr.run.sessions))
    tgt = recs.get(tg) if tg else None
    warnings = list(fr.warnings)
    for n in names:
        warnings += [w for w in recs[n]["warnings"] if w not in warnings]
        if recs[n]["error"]:
            warnings.append(f"{n}: trap_v2 not computed: {recs[n]['error']}")
    eng_keys = ("state", "trapped", "recovered", "good", "hit_end", "hit_pre", "hit_eval", "no_hits_end", "had_hits_pre",
                "t_first_no_hit_bin")

    def view(sfx: str) -> Dict[str, Any]:
        lost = [n for n in others if recs[n]["no_hits_end" + sfx] and recs[n]["had_hits_pre" + sfx]]
        eng = {n: {**{k: recs[n][k + sfx] for k in eng_keys},
                   **{k: recs[n][k] for k in ("no_traffic", "lambda_e", "n_admit", "moves_in", "moves_out", "n_moved_first",
                                              "outstanding_end", "backlog_end")}} for n in names}
        v = {"engines": eng, "target_state": tgt["state" + sfx] if tgt else None,
             "target_good": bool(tgt["good" + sfx]) if tgt else None,
             "target_hit_end": tgt["hit_end" + sfx] if tgt else NAN,
             "n_without_hits_end": int(sum(1 for n in names if recs[n]["no_hits_end" + sfx])),
             "n_trapped": int(sum(1 for n in names if recs[n]["trapped" + sfx])),
             "n_good": int(sum(1 for n in names if recs[n]["good" + sfx])),
             "others_lost_hits": lost, "n_others_lost_hits": len(lost),
             "others_lost_hits_t": {n: recs[n]["t_first_no_hit_bin" + sfx] for n in lost},
             "others_states": {n: recs[n]["state" + sfx] for n in others}}
        return {k + sfx: x for k, x in v.items()}

    return {
        "run_dir": str(fr.dir), "label": fr.run.label, "seed": fr.run.seed, "arm": fr.run.arm or fr.run.arm_derived,
        "gate": fr.gate, "router": fr.fleet_cfg.get("router"), "n_engines": len(names), "target": tg, "others": others,
        **view(""),
        "n_no_traffic": int(sum(1 for n in names if recs[n]["no_traffic"])),
        "n_moved_first": int(sum(recs[n]["n_moved_first"] for n in names)),
        **view(WITH_MOVED),
        "moves": move_summary(fr), "classes": classes, "unrouted_sessions": n_ses - len(routed & set(
            fr.run.sessions["sid"].astype(int))) if n_ses else 0,
        "criteria": {"no_hit_below": fp.no_hit_below, "hit_above": fp.hit_above},
        "params": dataclasses.asdict(fp), "warnings": warnings, "files_missing": list(fr.files_missing)}


@dataclass
class ScoredRun:
    fr: FleetRun
    engines: Dict[str, Dict[str, Any]]
    bins: pd.DataFrame
    classes: Dict[str, Dict[str, Any]]
    fm: Dict[str, Any]


def score_run(run_dir: str | Path, ap: AnalysisParams, fp: Optional[FleetParams] = None) -> ScoredRun:
    fp = fp or FleetParams()
    fr = read_fleet_run(run_dir)
    recs: Dict[str, Dict[str, Any]] = {}
    bins: List[pd.DataFrame] = []
    for n, er in split_engines(fr, fp.lambda_def).items():
        recs[n], b = engine_measures(er, ap, fp)
        bins.append(b)
    classes = class_measures(fr, ap, fp)
    fm = fleet_measures(fr, recs, classes, fp)
    return ScoredRun(fr=fr, engines=recs, bins=pd.concat(bins, ignore_index=True) if bins else pd.DataFrame(), classes=classes,
                     fm=fm)


# ---------------------------------------------------------------- arms of one seed
_ALLOWED_PREFIXES = ("fleet.router", "fleet.gate", "fleet.aimed_burst", "gate", "arrivals.burst", "workload.content_salt",
                     "output.", "server.base_url", "research_question", "assumptions_note")
_ALLOWED_EXACT = ("meta.arm", "meta.start_state_verified", "meta.start_state_detail")


def _pairing_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import copy
    c = copy.deepcopy(cfg)
    fl = c.get("fleet")
    if isinstance(fl, dict):
        fl["servers"] = [{k: v for k, v in s.items() if k != "n_cap"} for s in (fl.get("servers") or [])]
    return c


def pairing(frs: Sequence[FleetRun]) -> Dict[str, Any]:
    """Are the given runs arms of one seed? ``plan_equal``: plan.csv byte-equal (None if a plan is missing); ``problems``:
    effective-config differences outside the allowed keys (fleet.router, fleet.gate, per-server n_cap, gate, arrivals.burst,
    fleet.aimed_burst, workload.content_salt, output., meta.arm, start-state keys) and different seeds."""
    hashes: Dict[str, Optional[str]] = {}
    for fr in frs:
        p = fr.dir / "plan.csv"
        hashes[str(fr.dir)] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    vals = list(hashes.values())
    plan_equal = None if any(v is None for v in vals) else len(set(vals)) == 1
    problems: List[str] = []
    if len(frs) > 1:
        ref = _flatten(_pairing_cfg(frs[0].run.cfg))
        for fr in frs[1:]:
            other = _flatten(_pairing_cfg(fr.run.cfg))
            diff = [k for k in sorted(set(ref) | set(other)) if ref.get(k, "<absent>") != other.get(k, "<absent>")
                    and k not in _ALLOWED_EXACT and not any(k == p.rstrip(".") or k.startswith(p) for p in _ALLOWED_PREFIXES)]
            if diff:
                problems.append(f"{fr.dir.name} vs {frs[0].dir.name}: configs differ in {diff}")
            if fr.run.seed != frs[0].run.seed:
                problems.append(f"{fr.dir.name} vs {frs[0].dir.name}: different seeds")
    return {"plan_equal": plan_equal, "plan_sha256": hashes, "problems": problems}

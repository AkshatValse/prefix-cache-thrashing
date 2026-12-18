"""Exploratory predictions (frozen before the runs) for the eight icml/explore Nova jobs of 2026-11-07 (J1 H200 open-stream flush,
J2 A100 closed resets, J3 A100 closed under the mini-SWE-agent v2 trace law).

Simulator = the round-6 calibrated discrete-event engine (configs/r6_predict.yaml: calibration/round6_server_log_fit engine block,
FCFS + LRU, ``mixed`` batching primary, ``separate_prefill_priority`` secondary), used UNCHANGED.  This module only drives it:

* client plans: J1 uses ``agentload.workload.build_open_plan`` on configs/agentload_e2_burst.yaml (burst null, 2.0 x lambda_ref of the
  H200 p600k cell), i.e. the arrival times, turn counts and tool times the real job sends (checked against the committed NOBURST
  plan.csv of each seed); J2/J3 (closed) use the simulator's own seeded streams.
* H200: every iteration-cost key divided by one speed factor s, fitted (bisection-free fixed point) so that the simulated closed
  POP-32 all-miss uncached prefill rate equals the H200 E0a value 29,865.9 tok/s.  Pool 600,000 tokens.
* the emulated weight update (workload.context_reset, in_flight: drain): at t_r the client stops sending (turns that become ready are
  buffered), the requests already sent (running or queued) finish, the engine idles pause_s, the buffered turns are sent at resume,
  and every session alive at t_r has its next ADMITTED prompt remapped: its resident KV is re-keyed to a dead entry that keeps its
  LRU position (stale KV kept, as in the emulation; variant ``stale=free`` frees it instead) and the prompt is a full miss.
* metrics from the engine trace, with the run-table definitions of analysis/icml_explore.py (follow-up turns, completion-time
  attribution, send time >= t_r for post-reset bins, baseline = the 300 s before the first reset, recovery = end offset of the first
  60 s bin with >= 5 follow-ups and hit >= 0.8 x baseline).

    PYTHONPATH="src;." python experiments/icml_explore_predict_20261106.py all --out <dir> --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parent.parent
for p in (str(REPO / "src"), str(REPO), str(REPO / "experiments")):
    if p not in sys.path:
        sys.path.insert(0, p)

from prefixmeta.probe import load_probe_config  # noqa: E402
from prefixmeta.sim import RunSpec, build_engine  # noqa: E402
from prefixmeta.workload import ArrivalPlan  # noqa: E402
import r11_predict_basin as r11  # noqa: E402

COST_KEYS = ("iter_fixed_s", "iter_floor_s", "per_token_s", "decode_attn_s", "prefill_attn_s")
H200_E0A_TOK = 29865.864771539782            # prereg/inputs/2026-10-31-h200-p600k/calibration.json all_miss_uncached_tokens_per_s
H200_LAMBDA_REF = 0.1938774949432175         # same file, lambda_miss_turns_based (the registered lambda_ref of the cell)
A100_LAMBDA_REF = 0.07153402100919228        # prereg/inputs/2026-10-23/calibration.json lambda_miss_turns_based
NAN = float("nan")

TRACE_WL = dict(initial_context_tokens=1862, new_prompt_tokens=429, decode_tokens=269, mean_turns=49.02, max_turns=60,
                tool_time_mean_s=1.394, tool_time_dist="lognormal", tool_time_cv=5.826)   # configs/workload_trace_mini_swe_v2.yaml `workload`


def base_cfg() -> dict:
    return load_probe_config("configs/r6_predict.yaml", REPO)


def engine_overrides(cfg: dict, speed: float = 1.0, pool: Optional[int] = None, batching: str = "mixed",
                     cache: bool = True) -> Dict[str, Any]:
    eo: Dict[str, Any] = {"batching": batching, "cache_enabled": bool(cache)}
    if speed != 1.0:
        for k in COST_KEYS:
            eo[k] = float(cfg["engine"][k]) / float(speed)
    if pool is not None:
        eo["kv_memory_tokens"] = int(pool)
    return eo


# ======================================================================= the reset emulation around an unchanged Engine
class ResetDriver:
    def __init__(self, eng, stale: str = "keep"):
        self.e = eng
        self.stale = stale
        self.paused = False
        self.buf: List[Tuple[int, float, float]] = []
        self.remap: set = set()
        self.ghost = 0
        self.send_t: Dict[Tuple[int, int], float] = {}
        self.events: List[Dict[str, float]] = []
        self._enq = eng._enqueue_turn
        self._adm = eng._admit
        eng._enqueue_turn = self._enqueue
        eng._admit = self._admit
        eng.trace = []

    def _enqueue(self, sid: int, t: float, ready: float) -> None:
        if self.paused:
            self.buf.append((sid, t, ready))
            return
        self.send_t[(sid, self.e._turn[sid])] = t
        self._enq(sid, t, ready)

    def _admit(self, req, now: float) -> int:
        if req.sid in self.remap:
            self.remap.discard(req.sid)
            e = self.e
            if req.sid in e.idle:
                if self.stale == "keep":           # dead KV keeps its LRU position until evicted
                    self.ghost += 1
                    g = -self.ghost
                    e.idle = OrderedDict((g if k == req.sid else k, v) for k, v in e.idle.items())
                else:                              # variant: freed at once
                    e.idle_sum -= e.idle.pop(req.sid)
        return self._adm(req, now)

    def reset(self, t_r: float, pause_s: float) -> None:
        e = self.e
        e.run(t_r)
        t0 = e.now
        self.paused = True
        live = set(range(e._next_idx))             # every session that arrived by t_r (finished ones are never admitted again)
        n_live = int(e.in_system)
        inval = int(sum(v for k, v in e.idle.items() if k >= 0))
        while e.n_D > 0 or e.prefill or e.n_wait > 0 or e._pending_done:
            e.run(e.now + 0.05)
        t_d = e.now
        self.remap |= live
        e.run(t_d + pause_s)
        t_res = e.now
        self.paused = False
        buf, self.buf = sorted(self.buf, key=lambda x: x[1]), []
        for sid, _t, ready in buf:
            self._enqueue(sid, t_res, ready)
        e.dirty = True
        self.events.append(dict(t_r=float(t_r), t_reached=float(t0), drain_s=float(t_d - t0), t_resume=float(t_res),
                                sessions_live=n_live, idle_tokens_invalidated=inval, turns_buffered=len(buf)))


def simulate_with_resets(cfg: dict, rs: RunSpec, specs, resets: Sequence[float], pause_s: float, stale: str = "keep"):
    eng, rec, cap = build_engine(cfg, rs, specs)
    drv = ResetDriver(eng, stale=stale)
    t0 = time.perf_counter()
    for t_r in resets:
        drv.reset(float(t_r), float(pause_s))
    eng.run(rs.horizon_s)
    wall = time.perf_counter() - t0
    return eng, drv, wall


def trace_frame(eng, drv: ResetDriver) -> pd.DataFrame:
    A = {}
    D = {}
    for ev in eng.trace:
        if ev[0] == "A":
            A[(ev[1], ev[2])] = (bool(ev[3]), float(ev[4]))
        elif ev[0] == "D":
            D[(ev[1], ev[2])] = float(ev[3])
    rows = []
    nt = eng._nt
    wl = eng.wl
    for key, td in D.items():
        sid, turn = key
        hit, ta = A.get(key, (False, NAN))
        rows.append((sid, turn, hit, ta, td, drv.send_t.get(key, NAN), turn == nt[sid], wl.prompt_len(turn)))
    df = pd.DataFrame(rows, columns=["sid", "turn", "hit", "t_admit", "t_done", "t_send", "last", "prompt"])
    return df.sort_values("t_done").reset_index(drop=True)


def fu_hit(df: pd.DataFrame, a: float, b: float, sent_from: Optional[float] = None) -> Tuple[int, float]:
    s = df[(df["t_done"] >= a) & (df["t_done"] < b) & (df["turn"] >= 2)]
    if sent_from is not None:
        s = s[s["t_send"] >= sent_from]
    return int(len(s)), (float(s["hit"].mean()) if len(s) else NAN)


def all_hit(df: pd.DataFrame, a: float, b: float) -> float:
    s = df[(df["t_done"] >= a) & (df["t_done"] < b)]
    return float(s["hit"].mean()) if len(s) else NAN


def recovery(df: pd.DataFrame, resets: Sequence[float], t_stop: float, bin_s: float = 60.0, pre_s: float = 300.0,
             frac: float = 0.8, min_fu: int = 5, floor: float = 0.5, warmup_s: float = 0.0) -> List[Dict[str, Any]]:
    out = []
    if not resets:
        return out
    b0 = min(max(warmup_s, 0.0, resets[0] - pre_s), resets[0])
    n_b, base = fu_hit(df, b0, resets[0])
    status = None
    if n_b < min_fu:
        status = "undefined"
    elif base < floor:
        status = "trapped_before"
    for i, t_r in enumerate(resets):
        bound = min(resets[i + 1] if i + 1 < len(resets) else t_stop, t_stop)
        nb = int(math.floor((bound - t_r) / bin_s + 1e-9))
        rec: Any = "censored" if nb < 1 else (status or "never")
        bins = []
        for j in range(nb):
            n, h = fu_hit(df, t_r + j * bin_s, t_r + (j + 1) * bin_s, sent_from=t_r)
            bins.append(h)
            if rec == "never" and n >= min_fu and h == h and h >= frac * base:
                rec = (j + 1) * bin_s
        out.append(dict(t_r=t_r, baseline=base, recovery_s=rec, bin_hits=bins))
    return out


def n_in_system(eng, df: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    arr = np.asarray(eng._arr, float)[: eng._next_idx]
    done = np.sort(df.loc[df["last"], "t_done"].to_numpy())
    arr = np.sort(arr[np.isfinite(arr)])
    return np.searchsorted(arr, grid, side="right") - np.searchsorted(done, grid, side="right")


# ======================================================================= jobs
def _job_specs(job: Dict[str, Any], cfg: dict):
    kind = job["kind"]
    eo = engine_overrides(cfg, job.get("speed", 1.0), job.get("pool"), job.get("batching", "mixed"), job.get("cache", True))
    H = float(job["horizon_s"])
    if kind == "open":
        plan, rate = r11.client_plan("configs/agentload_e2_burst.yaml", int(job["seed"]), float(job["mult"]), float(job["lambda_ref"]),
                                     H, int(job.get("burst_n", 0)))
        specs = r11.plan_to_specs(plan)
        rs = RunSpec(exp="icml_explore", policy="fcfs_lru", seed=int(job["seed"]), horizon_s=H,
                     plan=ArrivalPlan(kind="constant", horizon_s=H, rate=rate), engine_overrides=eo, meta={})
        return rs, specs, rate
    rs = RunSpec(exp="icml_explore", policy="fcfs_lru", seed=int(job["seed"]), horizon_s=H,
                 plan=ArrivalPlan(kind="closed", horizon_s=H, closed_n=int(job["n"]), pool=int(job.get("pool_sessions", 6000))),
                 engine_overrides=eo, workload_overrides=dict(job.get("workload") or {}), meta={})
    return rs, None, NAN


def work(job: Dict[str, Any]) -> Dict[str, Any]:
    cfg = base_cfg()
    rs, specs, rate = _job_specs(job, cfg)
    resets = list(job.get("resets") or [])
    eng, drv, wall = simulate_with_resets(cfg, rs, specs, resets, float(job.get("pause_s", 20.0)), job.get("stale", "keep"))
    df = trace_frame(eng, drv)
    H = float(job["horizon_s"])
    res: Dict[str, Any] = {"job": job, "rate": rate, "wall_s": wall, "events": drv.events, "sim_end_s": float(eng.end_time)}
    ET = float(eng.wl.effective_mean_turns())
    for name, (a, b) in (job.get("windows") or {}).items():
        n_fu, h_fu = fu_hit(df, a, b)
        sel = df[(df["t_done"] >= a) & (df["t_done"] < b)]
        tok = float(sel.loc[~sel["hit"], "prompt"].sum()) + float(sel["hit"].sum()) * eng.wl.new_prompt_tokens
        res[name] = dict(a=a, b=b, followup_hit=h_fu, n_followup=n_fu, all_turn_hit=all_hit(df, a, b),
                         sessions_per_s=float(sel["last"].sum()) / (b - a), turns_per_s=len(sel) / (b - a),
                         mu_turns_based=len(sel) / (b - a) / ET, uncached_tok_per_s=tok / (b - a))
    if job.get("kind") == "closed" and "cache" in job and not job["cache"]:
        sel = df[(df["t_done"] >= 900) & (df["t_done"] < H)]
        res["all_miss_tok_per_s"] = float(sel["prompt"].sum()) / (H - 900)
    if resets:
        res["resets"] = recovery(df, resets, H)
    if job.get("kind") == "open":
        g = np.arange(0.0, H, 10.0)
        ns = n_in_system(eng, df, g)
        w = (g >= 5700) & (g < 8700)
        sl = float(np.polyfit(g[w], ns[w], 1)[0]) if w.sum() > 2 else NAN
        res["n_sys"] = dict(mean_5700_8700=float(ns[w].mean()), slope_5700_8700=sl,
                            at_1200=float(np.interp(1200, g, ns)), max_1200_1500=float(ns[(g >= 1200) & (g < 1500)].max()),
                            trace_10s=[int(x) for x in ns[(g >= 1100) & (g < 1700)]])
        bins = []
        for t in np.arange(1080.0, 1560.0, 30.0):
            n, h = fu_hit(df, t, t + 30.0)
            bins.append((float(t), n, h))
        res["fu_hit_30s_1080_1560"] = bins
    if job.get("kind") == "closed":
        bins = []
        for t in np.arange(0.0, H, 60.0):
            n, h = fu_hit(df, t, t + 60.0)
            bins.append(h)
        res["fu_hit_60s"] = bins
    return res


def run_jobs(jobs: List[Dict[str, Any]], workers: int) -> List[Dict[str, Any]]:
    if workers <= 1:
        return [work(j) for j in jobs]
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(work, jobs, chunksize=1))


def fit_speed(workers: int, pool: int = 600000) -> Dict[str, Any]:
    """s such that the simulated closed POP-32 all-miss uncached prefill rate (cache off, [900, 2700) s, seeds 0-2) = H200 E0a."""
    hist = []
    s = H200_E0A_TOK / 11219.72185185185
    for _ in range(3):
        jobs = [dict(kind="closed", n=32, seed=sd, horizon_s=2700.0, speed=s, pool=pool, cache=False, batching="mixed") for sd in (0, 1, 2)]
        rr = run_jobs(jobs, workers)
        tok = float(np.mean([r["all_miss_tok_per_s"] for r in rr]))
        hist.append(dict(speed=s, tok_per_s=tok))
        s = s * H200_E0A_TOK / tok
        if abs(tok / H200_E0A_TOK - 1) < 1e-3:
            break
    return dict(speed=hist[-1]["speed"] if abs(hist[-1]["tok_per_s"] / H200_E0A_TOK - 1) < 1e-3 else s, history=hist)


def j1_jobs(speed: float, batching: str = "mixed") -> List[Dict[str, Any]]:
    win = {"eval": (5700.0, 8700.0), "pre": (900.0, 1200.0), "post_1200_8700": (1200.0, 8700.0)}
    base = dict(kind="open", mult=2.0, lambda_ref=H200_LAMBDA_REF, horizon_s=8700.0, speed=speed, pool=600000, batching=batching,
                windows=win, pause_s=20.0)
    p12 = [1200.0 + 600.0 * k for k in range(12)]          # until_s 8100: 1200, 1800, ..., 7800
    p11 = p12[:11]                                         # until_s 7800 / 7500: 1200, ..., 7200
    jobs = []
    for sd in (0, 1, 2):
        jobs.append({**base, "seed": sd, "arm": "noflush", "resets": []})
        jobs.append({**base, "seed": sd, "arm": "flush1", "resets": [1200.0]})
        jobs.append({**base, "seed": sd, "arm": "flushP600", "resets": p12})
    if batching == "mixed":
        for sd in (0, 1, 2):
            jobs.append({**base, "seed": sd, "arm": "flushP600_11", "resets": p11})
            jobs.append({**base, "seed": sd, "arm": "flush1_stalefree", "resets": [1200.0], "stale": "free"})
            jobs.append({**base, "seed": sd, "arm": "flushP600_stalefree", "resets": p12, "stale": "free"})
            jobs.append({**base, "seed": sd, "arm": "burst200_retro", "resets": [], "burst_n": 200})
            for b in (40, 60, 80, 100, 120, 150):
                jobs.append({**base, "seed": sd, "arm": f"burst{b}", "resets": [], "burst_n": b})
            for ps in (60.0, 120.0, 180.0, 240.0, 300.0, 400.0):
                jobs.append({**base, "seed": sd, "arm": f"flush1_pause{int(ps)}", "resets": [1200.0], "pause_s": ps})
        for sd in range(3, 23):                            # extra client-plan seeds (no engine run uses them)
            jobs.append({**base, "seed": sd, "arm": "flush1", "resets": [1200.0]})
            jobs.append({**base, "seed": sd, "arm": "flushP600", "resets": p12})
            jobs.append({**base, "seed": sd, "arm": "noflush", "resets": []})
    return jobs


def j2_jobs(batching: str = "mixed", seeds=tuple(range(10))) -> List[Dict[str, Any]]:
    win = {"w900_3300": (900.0, 3300.0), "w1200_3300": (1200.0, 3300.0), "w900_1200": (900.0, 1200.0)}
    jobs = []
    for n in (20, 24):
        for sd in seeds:
            for arm, rr in (("reset", [1200.0 + 300.0 * k for k in range(7)]), ("noreset", [])):
                jobs.append(dict(kind="closed", n=n, seed=sd, horizon_s=3300.0, batching=batching, resets=rr, pause_s=20.0,
                                 windows=win, arm=arm))
    return jobs


def j3_jobs(batching: str = "mixed", seeds=tuple(range(5)), grid=(8, 10, 12, 14, 16, 18, 20, 24, 28, 32)) -> List[Dict[str, Any]]:
    win = {"w900_2700": (900.0, 2700.0)}
    return [dict(kind="closed", n=n, seed=sd, horizon_s=2700.0, batching=batching, workload=TRACE_WL, windows=win, arm="trace",
                 pool_sessions=4000) for n in grid for sd in seeds]


# ======================================================================= first-principles model (frozen merged model, used unchanged)
def h2_mix(mean: float, cv: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Balanced-means two-phase hyperexponential with the given mean and CV (the model's supported family: a mixture of
    exponentials).  A REPRESENTATION of a heavy-tailed law for the sensitivity band, not a fit to the trace."""
    c2 = cv * cv
    p1 = 0.5 * (1.0 + math.sqrt((c2 - 1.0) / (c2 + 1.0)))
    p2 = 1.0 - p1
    return ((p1, mean / (2.0 * p1)), (p2, mean / (2.0 * p2)))


def theory(out: Path) -> Dict[str, Any]:
    from dataclasses import replace
    from analysis.theory.fluid_rigorous.model import (Model, Workload, annealed_curve, curve_on_grid, kv_dispersion,
                                                      summarize_curve)
    from analysis.theory.merged import extras as X
    from analysis.theory.merged.spec import build, costs_from, load_spec

    res: Dict[str, Any] = {}
    # ---- J1: H200 600k cell at 2.0 x lambda_ref (pred2 spec, frozen)
    spec = load_spec(str(REPO / "analysis/theory/cells/h200_600k.yaml"))
    m, _, info = build(spec)
    cs = summarize_curve(m)
    lam = 2.0 * 0.19388
    gs = X.good_state(m, cs, lam)
    pk = min(cs.pts, key=lambda q: abs(q["mu"] - cs.mu_max))
    I_D = kv_dispersion(m.wl, pk["S_bar"])["I_D"]
    wl = m.wl
    w = np.asarray(wl.w, float)
    P = np.asarray(wl.P, float)
    extra_tok_per_session = float((w * (P - wl.x_hit)).sum())       # present-turn mix ~ G_k (open good state): w
    n1 = float(gs["n1"])
    extra_tok = n1 * extra_tok_per_session
    tok_rate = H200_E0A_TOK
    reprefill_s = extra_tok / tok_rate
    drain_s = float(gs["S_bar"])                                    # requests in flight finish: about one mean service time
    tau = 20.0 + drain_s + reprefill_s
    d_sessions = lam * tau
    det = X.critical_burst_fresh(m, cs, lam)
    bt = X.burst_trap_probability(m, cs, lam, [0.0, 5.0, 10.0, round(d_sessions, 2), 15.0, 20.0, 30.0, 45.0, 60.0, 90.6, 120.0], I_D)
    mu_f, _, _, _, _ = X.curve_fn(cs)
    q_static = X.committor(mu_f, lam, I_D, cs.n_b, n1, n1 + d_sessions)
    pauses = {}
    for ps in (20.0, 60.0, 120.0, 180.0, 240.0, 300.0):
        dd = lam * (ps + drain_s + reprefill_s)
        Dt = None
        pauses[str(ps)] = dict(delta_sessions=dd, fresh_ratio_to_b_fresh=dd / det["b_fresh"], static_ratio_to_b_stat=dd / det["b_stat"],
                               committor_static=X.committor(mu_f, lam, I_D, cs.n_b, n1, n1 + dd))
    res["j1"] = dict(cell=spec.get("name"), speed_factor=info.get("speed_factor_fitted"), lam=lam, n1=n1, n_u=float(gs["n_u"]),
                     hit_good=float(gs["hit"]), S_bar=float(gs["S_bar"]), n_b=float(cs.n_b), b_stat=det["b_stat"], b_fresh=det["b_fresh"],
                     cohort_peak_kv=det["cohort_peak_kv"], I_D=I_D, extra_prefill_tokens_per_present_session=extra_tok_per_session,
                     extra_prefill_tokens=extra_tok, reprefill_s=reprefill_s, drain_s=drain_s, outage_s=tau,
                     delta_sessions=d_sessions, committor_static=q_static, burst_rows=bt, pause_sensitivity=pauses)
    # ---- J2: A100 300k closed (frozen a100_300k spec): fold check and the cost of one reset
    spec = load_spec(str(REPO / "analysis/theory/cells/a100_300k.yaml"))
    m, _, _ = build(spec)
    cs = summarize_curve(m)
    j2 = dict(single_valued=not cs.bistable, n_folds=len(cs.folds), n_half=cs.n_half, n_b=cs.n_b)
    wl = m.wl
    w = np.asarray(wl.w, float)
    P = np.asarray(wl.P, float)
    for n in (20.0, 24.0):
        f_mu, f_hit, _ = curve_on_grid(cs, np.array([n]))
        ann = annealed_curve(wl, m.cost, m.M, np.array([n]), n_theta=41)
        extra = n * float((w * (P - wl.x_hit)).sum())
        rp = extra / 11243.18
        j2[str(int(n))] = dict(mu_fluid=float(f_mu[0]), hit_fluid=float(f_hit[0]), mu_annealed=float(ann["mu"][0]),
                               hit_annealed=float(ann["hit"][0]), reprefill_tokens=extra, reprefill_s=rp,
                               lost_s_per_reset=20.0 + rp, mu_factor_1200_3300=1.0 - 7 * (20.0 + rp) / 2100.0)
    res["j2"] = j2
    # ---- J3: the trace workload in the same A100 300k model; tool law Exp(1.394) primary, H2 sensitivity
    j3 = {}
    variants = {"exp_1.394": (), "h2_cv5.826": h2_mix(1.394, 5.826), "h2_cv4.303": h2_mix(1.394, 4.303)}
    std = summarize_curve(m)
    thr_std = X.threshold_closed_form(m)
    j3["standard_workload_reference"] = dict(n_half=std.n_half, n_b=std.n_b, tool_call_part=thr_std["tool_call_part"],
                                             pool_part=thr_std["pool_part"], s_times_zbar=5.0)
    grid = np.array([8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0])
    for name, mix in variants.items():
        wt = Workload(L0=1862, delta=429, d=269, mean_turns=49.02, K=60, zbar=1.394, tool_mix=tuple(mix), x_hit=430)
        cost, _, _ = costs_from(spec, wt, 300000.0)
        mt = Model(wt, cost, 300000.0)
        c3 = summarize_curve(mt)
        thr = X.threshold_closed_form(mt)
        f_mu, f_hit, _ = curve_on_grid(c3, grid)
        ng = np.arange(2.0, 48.0, 0.5)
        try:
            ann = annealed_curve(wt, mt.cost, mt.M, ng, n_theta=41)
            a_mu = np.interp(grid, ng, ann["mu"]).tolist()
            a_hit = np.interp(grid, ng, ann["hit"]).tolist()
            hh = np.asarray(ann["hit"])
            j = np.where((hh[:-1] >= 0.5) & (hh[1:] < 0.5))[0]
            a_half = float(ng[j[0]] + (hh[j[0]] - 0.5) / (hh[j[0]] - hh[j[0] + 1]) * 0.5) if len(j) else NAN
            a_err = ""
        except Exception as ex:                    # the annealed layer may not support every law
            a_mu, a_hit, a_half, a_err = [NAN] * len(grid), [NAN] * len(grid), NAN, repr(ex)
        j3[name] = dict(tool_mix=[list(x) for x in mix], ET=float(mt.ET), peak_n=float(c3.n_star), mu_max=float(c3.mu_max),
                        hit_at_peak=float(c3.h_star), n_half=float(c3.n_half), n_b=float(c3.n_b), single_valued=not c3.bistable,
                        tool_call_part=thr["tool_call_part"], pool_part=thr["pool_part"], E_S=thr["E_S"], mu_b=thr["mu_b"],
                        grid=grid.tolist(), mu_fluid=f_mu.tolist(), hit_fluid=f_hit.tolist(), mu_annealed=a_mu,
                        hit_annealed=a_hit, n_half_annealed=a_half, annealed_error=a_err)
    res["j3"] = j3
    (out / "theory.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["speed", "j1", "j2", "j3", "all", "theory"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--batching", default="mixed")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w = min(int(a.workers), 4)
    if a.what == "theory":
        theory(out)
        return 0
    if a.what in ("speed", "all") or (a.what == "j1" and a.speed is None):
        sp = fit_speed(w)
        (out / "speed_fit.json").write_text(json.dumps(sp, indent=1))
        speed = sp["speed"]
    else:
        speed = a.speed if a.speed is not None else json.loads((out / "speed_fit.json").read_text())["speed"]
    todo = {"j1": lambda: j1_jobs(speed, a.batching), "j2": lambda: j2_jobs(a.batching), "j3": lambda: j3_jobs(a.batching)}
    for name in (["j1", "j2", "j3"] if a.what == "all" else [a.what] if a.what != "speed" else []):
        t0 = time.time()
        rr = run_jobs(todo[name](), w)
        (out / f"{name}_{a.batching}.json").write_text(json.dumps(rr, indent=1, default=float))
        print(f"{name} {a.batching}: {len(rr)} runs in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Drive the calibrated simulator (src/prefixmeta, unchanged) with a time-varying session arrival rate.

This is a MODEL study tool: it runs the project's calibrated iteration-level simulator of SGLang serving Qwen2.5-7B on one
A100 80GB PCIe, not an engine. Nothing in src/ is edited; the driver builds the sessions itself and hands them to
``prefixmeta.sim.simulate`` through its ``specs=`` argument (the route the round-11 predictions used for the engine's exact plans).

    PYTHONPATH="src;." python paper_icml/v4/analysis_2026-11-30/regime/scripts/drive.py kat      # known-answer tests
    PYTHONPATH="src;." python paper_icml/v4/analysis_2026-11-30/regime/scripts/drive.py demo     # one small run, printed

Run from the work-tree root (the config paths are relative to it; ``REPO`` below is found from this file's location).

One function, ``run``, takes a pool (300000 or 955757), either a list of (start second, rate) pieces or a list of arrival times,
a seed and an optional session cap, and returns per-window series and the good / trapped state per window.

Arrivals from pieces. The rate r(t) is piecewise constant: piece i holds from its start to the next start (the last to the
horizon); the first piece must start at 0. Arrivals are a non-homogeneous Poisson process made by thinning: candidates are a
homogeneous Poisson process at r_max = max_i r_i on [0, H), drawn from the simulator's own arrival stream exactly as the plain
simulator draws its constant-rate arrivals (prefixmeta.workload._poisson_times on child 0 of SeedSequence(seed)); each candidate
at time t is kept with probability r(t) / r_max, using uniforms from child 4 of the same SeedSequence (the child the simulator's
lull option uses; the lull option is not used here). Turn counts and tool times are drawn for every CANDIDATE from children 1 and
2 (the plain simulator's streams, in arrival order) and the kept sessions keep theirs, so two schedules with the same seed and
the same r_max share their sessions (common random numbers). With a constant schedule every candidate is kept, no thinning
uniform is drawn, and the sessions are exactly those of the plain simulator at that rate and seed (the known-answer test).

Arrivals from a list of times. The times are used as given (sorted); turn counts and tool times come from children 1 and 2 in
arrival order.

An optional burst (n sessions uniform on [t0, t0 + width)) is drawn as the plain simulator draws it (child 3), so the paper's
burst protocol can be reproduced; the regime study does not need it.

Windows. The simulator's recorder tiles [0, H) with windows of ``window_s`` (default 100 s, the width of every prediction of the
paper's simulator). Hits are attributed by ADMISSION time in the simulator (the engine tests attribute by completion time).
Per window the driver returns:
  arrivals            sessions arriving in the window (base + burst)
  admitted, followups admitted turns; admitted turns >= 2
  hits, fu_hit        follow-up hits (turn 1 always misses) and the follow-up hit fraction hits / followups (NaN if none)
  hit_all             hits / admitted turns (the "turns hit" of the paper's good rule)
  waiting_mean        mean waiting requests in the engine queue (time average; running requests are not recorded)
  gate_mean           mean sessions waiting at the session gate (0 without a cap)
  backlog_mean        waiting_mean + gate_mean (the simulator analogue of "outstanding" used by every prediction of the paper)
  in_system_end       sessions arrived minus sessions completed at the window end (gate included)
  first_wait_mean_s   mean time from a session's arrival to the admission of its turn 1 (gate wait plus engine queue wait),
                      over the turn-1 admissions of the window
  gate_wait_little_s  gate_mean * window_s / arrivals, a Little's-law estimate of the gate wait (NaN if no arrival)
  sessions_done, turns_per_s, prefill_tok_per_s, busy_frac, lat_p50_s, lat_p99_s
  fu_hit_3000, hit_300, backlog_300   the trailing statistics of the state rule (below)
  state               "trapped", "good" or "between"

State rule per window (the paper's run rules applied on trailing windows ending at the window's end; sec2.tex, appK.tex):
  trapped  follow-up hit fraction over the trailing 3,000 s < 0.2   (the engine tests' "stuck" rule over their last 3,000 s)
  good     over the trailing 300 s, hit_all > 0.8 and mean backlog < 20   (the "good" rule; checked only if not trapped)
  between  neither
Before 3,000 s the trailing span is what has elapsed. A trailing span with fewer than ``min_followups`` follow-ups gives NaN and
is not trapped. ``classify_run`` applies the same two rules to the end of a run (the paper's per-run call).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[5]
for _p in (str(REPO / "src"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from prefixmeta.probe import load_probe_config  # noqa: E402
from prefixmeta.sim import RunSpec, simulate  # noqa: E402
from prefixmeta.workload import (ArrivalPlan, SessionSpecs, WorkloadParams, _make_block,  # noqa: E402
                                 _poisson_times)

# ------------------------------------------------------------------ the two calibrated configurations (see SIMULATOR_NOTE.md)
CONFIGS = {
    300000: "configs/r6_predict.yaml",          # round-6 calibrated engine, 300,000-token pool (the headline engine cell)
    955757: "configs/r8_native_predict.yaml",   # the same engine with the engine's own pool of 955,757 tokens
}
POLICY = "fcfs_lru"                             # FCFS admission, LRU eviction (the engine tests' policy)
BATCHING = "mixed"                              # PRIMARY batching mode of every prediction; "separate_prefill_priority" is the secondary
# the simulator's own all-miss rate (turns-based, cache off, closed POP 32, 3 seeds, mixed); notes/PREDICTIONS.md B1 and
# notes/PREDICTIONS_native.md B1n
LAMBDA_MISS_SIM = {300000: 0.072187, 955757: 0.07204}
# the engine calibration's all-miss rate lambda_ref (analysis/theory/cells/a100_300k.yaml, a100_native.yaml)
LAMBDA_REF_ENGINE = {300000: 0.07153402100919228, 955757: 0.0717974}
# the client cap of the engine tests' capped arm (sec3/appG; cells a100_300k.yaml e2.cap and a100_native.yaml e2.cap)
CAP_ENGINE_TESTS = {300000: 20, 955757: 64}

STUCK_HIT_BELOW = 0.2
STUCK_SPAN_S = 3000.0
GOOD_HIT_ABOVE = 0.8
GOOD_BACKLOG_BELOW = 20.0
GOOD_SPAN_S = 300.0


def load_cfg(pool: int, window_s: float = 100.0) -> dict:
    """The merged calibrated config of ``pool`` with the metric windows set to ``window_s``."""
    if pool not in CONFIGS:
        raise ValueError(f"pool must be one of {sorted(CONFIGS)}, got {pool}")
    cfg = load_probe_config(str(REPO / CONFIGS[pool]), REPO)
    if int(cfg["engine"]["kv_memory_tokens"]) != int(pool):
        raise RuntimeError(f"{CONFIGS[pool]} has kv_memory_tokens {cfg['engine']['kv_memory_tokens']}, expected {pool}")
    cfg["metrics"] = {**cfg["metrics"], "window_s": float(window_s), "fine_window_s": float(window_s)}
    return cfg


# ------------------------------------------------------------------ sessions
def _check_pieces(pieces: Sequence[Tuple[float, float]], horizon_s: float) -> Tuple[np.ndarray, np.ndarray]:
    if not pieces:
        raise ValueError("pieces is empty")
    st = np.array([float(p[0]) for p in pieces])
    rt = np.array([float(p[1]) for p in pieces])
    if st[0] != 0.0:
        raise ValueError("the first piece must start at 0")
    if np.any(np.diff(st) <= 0.0):
        raise ValueError("piece starts must be strictly increasing")
    if np.any(rt < 0.0) or not np.all(np.isfinite(rt)):
        raise ValueError("rates must be finite and non-negative")
    if st[-1] >= horizon_s:
        raise ValueError("every piece must start before the horizon")
    return st, rt


def rate_at(t: np.ndarray, starts: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """r(t) of the piecewise-constant schedule."""
    return rates[np.searchsorted(starts, np.asarray(t, dtype=float), side="right") - 1]


def build_sessions(wl: WorkloadParams, seed: int, horizon_s: float,
                   pieces: Optional[Sequence[Tuple[float, float]]] = None,
                   arrival_times: Optional[Sequence[float]] = None,
                   burst: Optional[Tuple[int, float, float]] = None) -> SessionSpecs:
    """SessionSpecs for a piecewise-constant rate (thinning) or an explicit arrival list, plus an optional burst
    (n, t0, width); streams as in prefixmeta.workload.build_specs (see the module docstring)."""
    if (pieces is None) == (arrival_times is None):
        raise ValueError("give exactly one of pieces and arrival_times")
    ss = np.random.SeedSequence(seed)
    s_arr, s_turn, s_tool, s_extra = ss.spawn(4)
    arr_rng, turn_rng, tool_rng = (np.random.default_rng(s) for s in (s_arr, s_turn, s_tool))
    if pieces is not None:
        starts, rates = _check_pieces(pieces, horizon_s)
        rmax = float(rates.max())
        cand = _poisson_times(arr_rng, rmax, 0.0, horizon_s) if rmax > 0 else np.zeros(0)
        block = _make_block(cand, turn_rng, tool_rng, wl)
        if np.all(rates == rmax):
            keep = np.ones(cand.shape[0], dtype=bool)          # constant schedule: no thinning uniform is drawn
        else:
            (s_thin,) = ss.spawn(1)                            # child 4 of SeedSequence(seed)
            u = np.random.default_rng(s_thin).random(cand.shape[0])
            keep = u < rate_at(cand, starts, rates) / rmax
        blocks = [(block[0][keep], block[1][keep], block[2][keep], block[3])]
    else:
        base = np.sort(np.asarray(arrival_times, dtype=float))
        if base.size and (base[0] < 0.0 or base[-1] >= horizon_s or not np.all(np.isfinite(base))):
            raise ValueError("arrival times must lie in [0, horizon)")
        blocks = [_make_block(base, turn_rng, tool_rng, wl)]
    if burst is not None and int(burst[0]) > 0:
        n, t0, width = int(burst[0]), float(burst[1]), float(burst[2])
        e_main, e_turn, e_tool = (np.random.default_rng(s) for s in s_extra.spawn(3))
        tb = np.sort(e_main.uniform(t0, t0 + width, size=n))
        blocks.append(_make_block(tb, e_turn, e_tool, wl))
    arrival = np.concatenate([b[0] for b in blocks])
    nt = np.concatenate([b[1] for b in blocks])
    shift, offs, flats = 0, [], []
    for b in blocks:
        offs.append(b[2] + shift)
        flats.append(b[3])
        shift += b[3].shape[0]
    off = np.concatenate(offs) if offs else np.zeros(0, np.int64)
    flat = np.concatenate(flats) if flats else np.zeros(0)
    order = np.argsort(arrival, kind="stable")
    return SessionSpecs(arrival=arrival[order], n_turns=nt[order], tool_off=off[order], tool_flat=flat)


# ------------------------------------------------------------------ scoring
def _trailing(values: np.ndarray, k_end: int, n: int) -> np.ndarray:
    return values[max(0, k_end - n + 1):k_end + 1]


def score_windows(rows: List[Dict[str, Any]], window_s: float, min_followups: int = 20,
                  stuck_span_s: float = STUCK_SPAN_S, good_span_s: float = GOOD_SPAN_S) -> None:
    """Add fu_hit_3000, hit_300, backlog_300 and state to each row (in place). The spans default to the paper's 3,000 s and
    300 s; other spans are a sensitivity of this study, not the paper's rule (the keys keep their names)."""
    hits = np.array([r["hits"] for r in rows], dtype=float)
    fus = np.array([r["followups"] for r in rows], dtype=float)
    adm = np.array([r["admitted"] for r in rows], dtype=float)
    blog = np.array([r["backlog_mean"] for r in rows], dtype=float)
    n_stuck = max(1, int(round(stuck_span_s / window_s)))
    n_good = max(1, int(round(good_span_s / window_s)))
    for k, r in enumerate(rows):
        h3, f3 = _trailing(hits, k, n_stuck).sum(), _trailing(fus, k, n_stuck).sum()
        fu3 = h3 / f3 if f3 >= min_followups else float("nan")
        h_, a_ = _trailing(hits, k, n_good).sum(), _trailing(adm, k, n_good).sum()
        hit3 = h_ / a_ if a_ > 0 else float("nan")
        b3 = float(np.nanmean(_trailing(blog, k, n_good)))
        r["fu_hit_3000"], r["hit_300"], r["backlog_300"] = float(fu3), float(hit3), b3
        if fu3 < STUCK_HIT_BELOW:
            r["state"] = "trapped"
        elif hit3 > GOOD_HIT_ABOVE and b3 < GOOD_BACKLOG_BELOW:
            r["state"] = "good"
        else:
            r["state"] = "between"


def classify_run(rows: List[Dict[str, Any]], window_s: float, min_followups: int = 20) -> Dict[str, Any]:
    """The paper's per-run calls at the run's end: stuck (follow-up hit fraction over the last 3,000 s < 0.2) and good
    (over the last 300 s, more than 80% of turns hit with a mean backlog under 20)."""
    if not rows:
        return {"stuck": False, "good": False, "fu_hit_last3000": float("nan"), "hit_last300": float("nan"),
                "backlog_last300": float("nan")}
    tmp = [dict(r) for r in rows]
    score_windows(tmp, window_s, min_followups)
    last = tmp[-1]
    return {"stuck": bool(last["fu_hit_3000"] < STUCK_HIT_BELOW),
            "good": bool(last["hit_300"] > GOOD_HIT_ABOVE and last["backlog_300"] < GOOD_BACKLOG_BELOW),
            "fu_hit_last3000": last["fu_hit_3000"], "hit_last300": last["hit_300"], "backlog_last300": last["backlog_300"]}


# ------------------------------------------------------------------ the one function
def run(pool: int, pieces: Optional[Sequence[Tuple[float, float]]] = None, arrival_times: Optional[Sequence[float]] = None,
        seed: int = 0, cap: Optional[int] = None, horizon_s: Optional[float] = None, window_s: float = 100.0,
        burst: Optional[Tuple[int, float, float]] = None, batching: str = BATCHING,
        stop_backlog_above: Optional[int] = None, min_followups: int = 20, cfg: Optional[dict] = None,
        stuck_span_s: float = STUCK_SPAN_S, good_span_s: float = GOOD_SPAN_S) -> Dict[str, Any]:
    """Run the calibrated simulator at ``pool`` tokens on a piecewise-constant rate schedule ``pieces`` = [(start_s, rate in
    sessions/s), ...] or on ``arrival_times``; ``cap`` = static FIFO session cap (None = no cap). ``horizon_s`` defaults to the
    last piece start + window_s (pieces) or the last arrival + window_s rounded up to a window (times); give it explicitly.
    Returns {"windows": [per-window dict], "summary": simulator summary, "run_call": classify_run, "n_sessions", "wall_s"}."""
    if cfg is None:
        cfg = load_cfg(pool, window_s)
    if horizon_s is None:
        last = float(pieces[-1][0]) if pieces is not None else (float(max(arrival_times)) if len(arrival_times) else 0.0)
        horizon_s = window_s * math.ceil((last + window_s) / window_s)
    H = float(horizon_s)
    wl = WorkloadParams.from_dict(cfg["workload"])
    specs = build_sessions(wl, seed, H, pieces=pieces, arrival_times=arrival_times, burst=burst)
    rmax = float(max(r for _, r in pieces)) if pieces is not None else 0.0
    rs = RunSpec(exp="regime", policy=POLICY, seed=int(seed), plan=ArrivalPlan(kind="constant", horizon_s=H, rate=rmax),
                 horizon_s=H, variant="drive", engine_overrides={"batching": batching},
                 session_cap_override=(int(cap) if cap is not None else None), stop_backlog_above=stop_backlog_above)
    arr = specs.arrival.copy()
    t0 = time.perf_counter()
    res = simulate(cfg, rs, specs=specs)
    wall = time.perf_counter() - t0
    W = float(cfg["metrics"]["window_s"])
    win = res["windows"]
    edges = W * np.arange(len(win) + 1)
    n_arr = np.histogram(arr, bins=edges)[0] if len(win) else np.zeros(0, int)
    done_cum = 0
    arr_cum = 0
    rows: List[Dict[str, Any]] = []
    for k, w in enumerate(win):
        adm = int(w["admitted_turns"])
        fu = adm - int(w["first_turn_admits"])
        hits = int(w["hits"])
        sd = int(round(w["sessions_per_s"] * W))
        arr_cum += int(n_arr[k])
        done_cum += sd
        gm = float(w["gate_mean"]) if w["gate_mean"] == w["gate_mean"] else 0.0
        qm = float(w["queue_mean"])
        rows.append({
            "t_start": float(w["t_start"]), "t_end": float(w["t_end"]), "arrivals": int(n_arr[k]),
            "admitted": adm, "followups": fu, "hits": hits, "fu_hit": hits / fu if fu > 0 else float("nan"),
            "hit_all": float(w["hit_rate"]), "waiting_mean": qm, "gate_mean": gm, "backlog_mean": qm + gm,
            "in_system_end": arr_cum - done_cum, "first_wait_mean_s": float(w["first_turn_wait_mean_s"]),
            "gate_wait_little_s": (gm * W / n_arr[k]) if n_arr[k] > 0 else float("nan"),
            "sessions_done": sd, "turns_per_s": float(w["turns_per_s"]), "prefill_tok_per_s": float(w["prefill_tok_per_s"]),
            "busy_frac": float(w["busy_frac"]), "lat_p50_s": float(w["lat_p50_s"]), "lat_p99_s": float(w["lat_p99_s"]),
        })
    score_windows(rows, W, min_followups, stuck_span_s, good_span_s)
    return {"pool": int(pool), "seed": int(seed), "cap": cap, "horizon_s": H, "window_s": W, "batching": batching,
            "n_sessions": int(len(arr)), "wall_s": wall, "windows": rows, "summary": res["summary"],
            "run_call": classify_run(rows, W, min_followups)}


# ------------------------------------------------------------------ known-answer tests
_VOLATILE = {"wall_s", "wall_s_per_10k_sim_s", "variant", "exp"}


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _plain(cfg: dict, rate: float, seed: int, H: float, cap: Optional[int], burst: Optional[Tuple[int, float, float]]):
    plan = ArrivalPlan(kind="constant", horizon_s=H, rate=rate,
                       burst_n=(int(burst[0]) if burst else 0), burst_t0=(float(burst[1]) if burst else 0.0),
                       burst_width_s=(float(burst[2]) if burst else 0.0))
    rs = RunSpec(exp="plain", policy=POLICY, seed=seed, plan=plan, horizon_s=H, engine_overrides={"batching": BATCHING},
                 session_cap_override=cap)
    return simulate(cfg, rs)


def kat(pool: int = 300000, mult: float = 1.65, seed: int = 0, H: float = 3000.0, verbose: bool = True) -> bool:
    """Known-answer tests: (a) a constant schedule, (b) a two-piece schedule with the same rate in both pieces, (c) a constant
    schedule with a burst and a cap, each against the plain simulator at that rate, seed, burst and cap; every window field and
    every non-timing summary field must be identical. (d) The same driver call twice gives identical windows (determinism)."""
    cfg = load_cfg(pool)
    rate = mult * LAMBDA_REF_ENGINE[pool]
    ok = True
    cases = [("constant", [(0.0, rate)], None, None),
             ("two equal pieces", [(0.0, rate), (1234.5, rate)], None, None),
             ("burst + cap", [(0.0, rate)], (200, 1200.0, 60.0), CAP_ENGINE_TESTS[pool])]
    for name, pieces, burst, cap in cases:
        p = _plain(cfg, rate, seed, H, cap, burst)
        d = run(pool, pieces=pieces, seed=seed, cap=cap, horizon_s=H, burst=burst, cfg=cfg)
        wp = p["windows"]
        same_w = len(wp) == len(d["windows"]) and all(
            _same(wp[k]["hits"], d["windows"][k]["hits"]) and _same(wp[k]["admitted_turns"], d["windows"][k]["admitted"])
            and _same(wp[k]["queue_mean"], d["windows"][k]["waiting_mean"]) for k in range(len(wp)))
        sp = {k: v for k, v in p["summary"].items() if k not in _VOLATILE}
        sd = {k: v for k, v in d["summary"].items() if k not in _VOLATILE}
        same_s = sp.keys() == sd.keys() and all(_same(sp[k], sd[k]) for k in sp)
        # full window dicts of the plain run against a second, raw simulate call on the driver's sessions
        cfg2 = cfg
        wl = WorkloadParams.from_dict(cfg2["workload"])
        specs = build_sessions(wl, seed, H, pieces=pieces, burst=burst)
        rs = RunSpec(exp="plain", policy=POLICY, seed=seed, plan=ArrivalPlan(kind="constant", horizon_s=H, rate=rate),
                     horizon_s=H, engine_overrides={"batching": BATCHING}, session_cap_override=cap)
        raw = simulate(cfg2, rs, specs=specs)
        same_full = len(raw["windows"]) == len(wp) and all(
            all(_same(wp[k][f], raw["windows"][k][f]) for f in wp[k]) for k in range(len(wp)))
        good = same_w and same_s and same_full
        ok &= good
        if verbose:
            print(f"KAT pool {pool} {name:18s} rate {rate:.5f} seed {seed} H {H:.0f}: windows {same_w}, summary {same_s}, "
                  f"all window fields {same_full} -> {'PASS' if good else 'FAIL'}  (sessions {d['n_sessions']}, "
                  f"end state {d['windows'][-1]['state']}, wall {d['wall_s']:.1f} s)")
    # (e) arrival-time injection: the plain simulator's own arrival times, given as a list, reproduce the plain run
    from prefixmeta.workload import build_specs
    wl0 = WorkloadParams.from_dict(cfg["workload"])
    times = build_specs(wl0, ArrivalPlan(kind="constant", horizon_s=H, rate=rate), seed).arrival
    p = _plain(cfg, rate, seed, H, None, None)
    d = run(pool, arrival_times=times.tolist(), seed=seed, horizon_s=H, cfg=cfg)
    same_t = all(all(_same(p["windows"][k][f], v) for f, v in (("hits", d["windows"][k]["hits"]),
                                                                ("admitted_turns", d["windows"][k]["admitted"]),
                                                                ("queue_mean", d["windows"][k]["waiting_mean"])))
                 for k in range(len(p["windows"]))) and len(p["windows"]) == len(d["windows"])
    ok &= same_t
    if verbose:
        print(f"KAT pool {pool} arrival-time list    : {'PASS' if same_t else 'FAIL'} ({len(times)} sessions)")
    d1 = run(pool, pieces=[(0.0, rate), (1000.0, 0.5 * rate), (2000.0, 2.0 * rate)], seed=seed, horizon_s=H, cfg=cfg)
    d2 = run(pool, pieces=[(0.0, rate), (1000.0, 0.5 * rate), (2000.0, 2.0 * rate)], seed=seed, horizon_s=H, cfg=cfg)
    det = json.dumps(d1["windows"], sort_keys=True) == json.dumps(d2["windows"], sort_keys=True)
    # thinning sanity: arrivals per piece against the schedule
    a = np.array([r["arrivals"] for r in d1["windows"]], dtype=float)
    per = [a[0:10].sum() / 1000.0, a[10:20].sum() / 1000.0, a[20:30].sum() / 1000.0]
    ok &= det
    if verbose:
        print(f"KAT determinism (three-piece schedule twice): {'PASS' if det else 'FAIL'}; arrivals/s per piece "
              f"{per[0]:.4f} {per[1]:.4f} {per[2]:.4f} against {rate:.4f} {0.5 * rate:.4f} {2 * rate:.4f}")
    return bool(ok)


def _demo() -> None:
    lam = LAMBDA_REF_ENGINE[300000]
    pieces = [(0.0, 1.0 * lam), (600.0, 1.65 * lam), (1200.0, 1.0 * lam)]
    out = run(300000, pieces=pieces, seed=0, horizon_s=1800.0)
    for r in out["windows"]:
        print(f"{r['t_start']:6.0f} arr {r['arrivals']:3d} fu_hit {r['fu_hit']:.3f} backlog {r['backlog_mean']:7.2f} "
              f"in_sys {r['in_system_end']:4d} state {r['state']}")
    print(out["run_call"], f"wall {out['wall_s']:.1f} s")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "kat"
    if cmd == "kat":
        res = [kat(300000), kat(955757, mult=4.0)]
        print("ALL KAT PASS" if all(res) else "KAT FAILED")
        sys.exit(0 if all(res) else 1)
    elif cmd == "demo":
        _demo()
    else:
        raise SystemExit(f"unknown command {cmd!r} (kat | demo)")

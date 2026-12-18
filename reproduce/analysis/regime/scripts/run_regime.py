"""Runner of the operating-regime study (a MODEL study with the calibrated simulator; not an engine test).

Run from the work-tree root with the PC venv:
    PYTHONPATH="src;." python paper_icml/v4/analysis_2026-11-30/regime/scripts/run_regime.py manifest CONFIG
    PYTHONPATH="src;." python paper_icml/v4/analysis_2026-11-30/regime/scripts/run_regime.py run CONFIG [--workers 5] [--limit N]
    PYTHONPATH="src;." python paper_icml/v4/analysis_2026-11-30/regime/scripts/run_regime.py segments CONFIG
    PYTHONPATH="src;." python paper_icml/v4/analysis_2026-11-30/regime/scripts/run_regime.py kat

CONFIG is a JSON file in regime/configs/ (smoke.json, production.json). 'manifest' writes runs/<name>/manifest.json (the
config, the list of runs, the SHA-256 of the inputs and scripts); 'run' runs every run of the manifest whose output file
runs/<name>/out/<run_id>.json.gz does not exist yet (resumable; each output is written to a temporary name and renamed),
refusing if the config or an input changed since the manifest was written. 'segments' prints the schedule of every
(trace, offset) at the config's levels (scaled mean, peak, the thinning probability) without running anything.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import regime_lib as RL  # noqa: E402

RUNS = RL.STUDY / "runs"
SCRIPT_FILES = ["regime_lib.py", "run_regime.py", "drive.py"]


# ------------------------------------------------------------------ manifest
def load_config(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = RL.STUDY / "configs" / p.name
    cfg = json.loads(p.read_text(encoding="utf-8"))
    cfg["_path"] = str(p)
    return cfg


def config_hash(cfg: Dict[str, Any]) -> str:
    c = {k: v for k, v in cfg.items() if not k.startswith("_") and k != "workers"}
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()


def run_id(sp: Dict[str, Any]) -> str:
    tr = sp["trace"] or "none"
    return (f"{sp['arm']}__{tr}__p{sp['pool']}__L{sp['level']:g}__c{1 if sp['cap'] else 0}"
            f"__o{sp['offset_idx'] if sp['offset_idx'] is not None else 'na'}__s{sp['seed']}")


def expand(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The run list. Trace arms: one run per (trace, pool, level, cap, offset, seed), seed = 100000 + 1000 * offset_idx + s
    for s < seeds_per_offset. The Poisson control: one run per (pool, level, cap, seed), seeds 0 .. n_offsets * S - 1, so
    every cell of every arm has the same number of runs."""
    S = int(cfg["seeds_per_offset"])
    offs = list(cfg.get("offset_idx", list(range(RL.N_OFFSETS))))
    specs = []
    for arm, a in cfg["arms"].items():
        pools = [int(p) for p in a.get("pools", cfg["pools"])]
        for pool in pools:
            levels = a.get("levels", {}).get(str(pool), cfg["levels"][str(pool)])
            for level in levels:
                for cap in cfg["caps"]:
                    if arm == "poisson":
                        for i in range(len(offs) * S):
                            specs.append({"arm": arm, "trace": None, "pool": pool, "level": float(level), "cap": bool(cap),
                                          "offset_idx": None, "seed": i})
                        continue
                    for tr in a["traces"]:
                        for j in offs:
                            for s in range(S):
                                specs.append({"arm": arm, "trace": tr, "pool": pool, "level": float(level), "cap": bool(cap),
                                              "offset_idx": int(j), "seed": 100000 + 1000 * int(j) + s})
    for sp in specs:
        sp["run_id"] = run_id(sp)
    ids = [sp["run_id"] for sp in specs]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate run ids")
    return specs


def inputs_hashes(cfg: Dict[str, Any]) -> Dict[str, str]:
    traces = sorted({t for a in cfg["arms"].values() for t in a.get("traces", [])})
    h = {f"derived/{RL.TRACES[t]['file']}": RL.sha256_file(RL.DERIVED / RL.TRACES[t]["file"]) for t in traces}
    for f in SCRIPT_FILES:
        h[f"scripts/{f}"] = RL.sha256_file(HERE / f)
    repo = RL.STUDY.parents[3]
    for c in ("configs/r6_predict.yaml", "configs/r8_native_predict.yaml", "configs/prefix_meta_r5.yaml", "configs/prefix_meta.yaml"):
        h[c] = RL.sha256_file(repo / c)
    return h


def git_head() -> str:
    try:
        return subprocess.run(["git", "-C", str(RL.STUDY), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=20).stdout.strip()
    except Exception:
        return "unknown"


def cmd_manifest(cfg: Dict[str, Any]) -> Path:
    d = RUNS / cfg["name"]
    (d / "out").mkdir(parents=True, exist_ok=True)
    mpath = d / "manifest.json"
    specs = expand(cfg)
    if mpath.exists():
        old = json.loads(mpath.read_text(encoding="utf-8"))
        if old["config_sha256"] != config_hash(cfg):
            raise SystemExit(f"{mpath} exists with another config; the design is fixed (write a new config name instead)")
        print(f"manifest exists and matches: {len(old['runs'])} runs")
        return mpath
    man = {"study": "operating-regime study; MODEL study with the calibrated simulator (src/prefixmeta), not an engine test",
           "name": cfg["name"], "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
           "config_sha256": config_hash(cfg), "inputs_sha256": inputs_hashes(cfg), "git_head_at_manifest": git_head(),
           "python": platform.python_version(), "numpy": np.__version__, "machine": platform.node(),
           "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
           "constants": {"WARMUP_S": RL.WARMUP_S, "DAY_S": RL.DAY_S, "WINDOW_S": RL.WINDOW_S, "LAMBDA_MISS": RL.LAMBDA_MISS,
                         "C_ON_EDGE": RL.C_ON_EDGE, "C_ON_PEAK": RL.C_ON_PEAK, "CAP": RL.CAP, "N_OFFSETS": RL.N_OFFSETS,
                         "strides_s": {k: v["stride_s"] for k, v in RL.TRACES.items()},
                         "MIN_COUNT_PER_SMOOTH": RL.MIN_COUNT_PER_SMOOTH, "HOURLY_BINS": RL.HOURLY_BINS,
                         "BURSTGPT_MIN_DAY_ARRIVALS": RL.BURSTGPT_MIN_DAY_ARRIVALS},
           # per (trace, offset): scored-day arrivals, the smoothing width k of the primary and global arms, and the
           # relative counting noise at the day's mean (PLAN_REGIME.md Sec. 2; Table R0)
           "segments": RL.segment_table(sorted({t for a in cfg["arms"].values() for t in a.get("traces", [])})),
           "n_runs": len(specs), "runs": specs}
    mpath.write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"wrote {mpath}: {len(specs)} runs")
    return mpath


# ------------------------------------------------------------------ one run
_CFG_CACHE: Dict[int, dict] = {}


def do_run(sp: Dict[str, Any], out_dir: str) -> Dict[str, Any]:
    import drive  # noqa: E402  (imported in the worker)
    out = Path(out_dir) / f"{sp['run_id']}.json.gz"
    if out.exists():
        return {"run_id": sp["run_id"], "status": "exists", "wall_s": 0.0}
    pool = int(sp["pool"])
    if pool not in _CFG_CACHE:
        _CFG_CACHE[pool] = drive.load_cfg(pool, RL.WINDOW_S)
    cap = RL.CAP[pool] if sp["cap"] else None
    t0 = time.perf_counter()
    info: Dict[str, Any] = {}
    if sp["arm"] == "poisson":
        res = drive.run(pool, pieces=[(0.0, RL.level_rate(pool, sp["level"]))], seed=sp["seed"], cap=cap,
                        horizon_s=RL.HORIZON_S, window_s=RL.WINDOW_S, cfg=_CFG_CACHE[pool])
    elif sp["arm"] == "thinned":
        times, info = RL.thinned_arrivals(sp["trace"], sp["offset_idx"], pool, sp["level"], sp["seed"])
        if times is None:
            rec = {"spec": sp, "status": "infeasible", "info": info}
            RL.write_json_gz(out, rec)
            return {"run_id": sp["run_id"], "status": "infeasible", "wall_s": time.perf_counter() - t0}
        res = drive.run(pool, arrival_times=times.tolist(), seed=sp["seed"], cap=cap, horizon_s=RL.HORIZON_S,
                        window_s=RL.WINDOW_S, cfg=_CFG_CACHE[pool])
    else:
        pieces, info = RL.trace_pieces(sp["trace"], sp["offset_idx"], pool, sp["level"], sp["arm"])
        res = drive.run(pool, pieces=pieces, seed=sp["seed"], cap=cap, horizon_s=RL.HORIZON_S, window_s=RL.WINDOW_S,
                        cfg=_CFG_CACHE[pool])
    rows = res["windows"]
    series = RL.compact_series(rows)
    met = RL.run_metrics(series, pool)
    alt = RL.states_from_series(series, RL.ALT_STUCK_SPAN_S)
    met_alt = RL.run_metrics(series, pool, state=alt)
    wall = time.perf_counter() - t0
    rec = {"spec": sp, "status": "done", "info": info, "n_sessions": res["n_sessions"], "wall_s": wall,
           "metrics": met, "metrics_alt_span1000": {k: met_alt[k] for k in ("frac_trapped", "any_trap", "n_entries",
                                                                             "n_exited", "n_episodes", "t_first_trap_s")},
           "state_alt_span1000": alt, "series": series}
    RL.write_json_gz(out, rec)
    return {"run_id": sp["run_id"], "status": "done", "wall_s": wall}


def _do(args):
    sp, out_dir = args
    try:
        return do_run(sp, out_dir)
    except Exception as e:  # recorded, the run stays missing and is retried on the next 'run'
        return {"run_id": sp["run_id"], "status": f"error: {type(e).__name__}: {e}", "wall_s": 0.0}


def cmd_run(cfg: Dict[str, Any], workers: int, limit: int) -> None:
    d = RUNS / cfg["name"]
    mpath = d / "manifest.json"
    if not mpath.exists():
        raise SystemExit("no manifest: run 'manifest' first")
    man = json.loads(mpath.read_text(encoding="utf-8"))
    if man["config_sha256"] != config_hash(cfg):
        raise SystemExit("config changed since the manifest was written; refusing")
    now = inputs_hashes(cfg)
    if now != man["inputs_sha256"]:
        diff = [k for k in now if now[k] != man["inputs_sha256"].get(k)]
        raise SystemExit(f"inputs changed since the manifest was written: {diff}; refusing")
    ncpu = os.cpu_count() or 2
    workers = max(1, min(int(workers), ncpu // 2))
    out_dir = d / "out"
    todo = [sp for sp in man["runs"] if not (out_dir / f"{sp['run_id']}.json.gz").exists()]
    if limit:
        todo = todo[:limit]
    print(f"{cfg['name']}: {len(man['runs'])} runs, {len(todo)} to do, {workers} workers", flush=True)
    log = open(d / "progress.log", "a", encoding="utf-8")
    log.write(f"{_dt.datetime.now().isoformat(timespec='seconds')} start: {len(todo)} to do, {workers} workers\n")
    t0 = time.time()
    n = 0
    walls = []
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=500) as p:
        for r in p.imap_unordered(_do, [(sp, str(out_dir)) for sp in todo], chunksize=1):
            n += 1
            if r["status"] == "done":
                walls.append(r["wall_s"])
            if not r["status"].startswith(("done", "exists", "infeasible")):
                log.write(f"{r['run_id']} {r['status']}\n")
                print(r["run_id"], r["status"], flush=True)
            if n % 50 == 0 or n == len(todo):
                el = time.time() - t0
                msg = (f"{n}/{len(todo)} done, elapsed {el / 60:.1f} min, mean run wall {np.mean(walls) if walls else 0:.2f} s, "
                       f"eta {el / n * (len(todo) - n) / 60:.1f} min")
                print(msg, flush=True)
                log.write(f"{_dt.datetime.now().isoformat(timespec='seconds')} {msg}\n")
                log.flush()
    log.close()


def cmd_segments(cfg: Dict[str, Any]) -> None:
    offs = list(cfg.get("offset_idx", list(range(RL.N_OFFSETS))))
    for tr in sorted({t for a in cfg["arms"].values() for t in a.get("traces", [])}):
        t = RL.trace(tr)
        print(f"\n{tr}: {t['n_bins']} bins, mean {t['mean_rate']:.4f}/s, "
              f"offsets {[RL.TRACES[tr]['stride_s'] * j / 3600 for j in offs][:3]}... h")
        for j in offs:
            pieces, info = RL.trace_pieces(tr, j, 300000, 1.0, "primary")
            print(f"  o{j:02d} smoothing {info['smooth_bins']} bins ({info['smooth_bins'] * RL.BIN_S:.0f} s), scored-day "
                  f"arrivals {info['day_arrivals']}, counting noise at the day mean {info['rel_noise_at_day_mean']:.3f}")
            r = np.array([p[1] for p in pieces]) / RL.LAMBDA_MISS[300000]
            nw = int(RL.WARMUP_S / RL.BIN_S)
            c =t["counts"][t["offset_bins"][j]:t["offset_bins"][j] + int(RL.HORIZON_S / RL.BIN_S)]
            n_day = c[nw:].sum()
            pmax_level = n_day / RL.DAY_S / RL.LAMBDA_MISS[300000]
            print(f"  o{j:02d} start {info['offset_s'] / 3600:7.1f} h: segment mean {info['trace_mean_scored_per_s']:.4f}/s "
                  f"({info['trace_mean_scored_per_s'] / t['mean_rate']:.2f} x trace mean); at level 1: peak "
                  f"{r[nw:].max():.2f}x, P99 {np.percentile(r[nw:], 99):.2f}x, min {r[nw:].min():.2f}x, "
                  f"time above 2x {np.mean(r[nw:] > 2):.3f}; thinning feasible up to level {pmax_level:.2f}")


# ------------------------------------------------------------------ known-answer tests of the study layer
def cmd_kat() -> bool:
    import drive
    ok = True
    pool = 300000
    cfgp = drive.load_cfg(pool, RL.WINDOW_S)
    # (1) a FLAT trace through trace_pieces gives exactly the Poisson control (same seed): checks scaling, windows, metrics
    flat = np.full(int(RL.HORIZON_S / RL.BIN_S) + 10, 7.0)
    RL._TRACE_CACHE["_flat"] = {"name": "_flat", "counts": flat, "mean_per_bin": 7.0, "mean_rate": 0.7,
                                "x_hourly": RL.boxcar(flat, RL.HOURLY_BINS),
                                "offset_bins": [0], "n_bins": flat.size, "path": "synthetic"}
    for level, cap in ((1.0, None), (2.5, RL.CAP[pool])):
        pieces, info = RL.trace_pieces("_flat", 0, pool, level, "primary")
        a = drive.run(pool, pieces=pieces, seed=3, cap=cap, horizon_s=RL.HORIZON_S, window_s=RL.WINDOW_S, cfg=cfgp)
        b = drive.run(pool, pieces=[(0.0, RL.level_rate(pool, level))], seed=3, cap=cap, horizon_s=RL.HORIZON_S,
                      window_s=RL.WINDOW_S, cfg=cfgp)
        same = json.dumps(RL.compact_series(a["windows"])) == json.dumps(RL.compact_series(b["windows"]))
        rates_equal = len({p[1] for p in pieces}) == 1
        print(f"KAT1 flat trace = Poisson control, level {level}, cap {cap}: series identical {same}, one rate {rates_equal} "
              f"-> {'PASS' if same and rates_equal else 'FAIL'}")
        ok &= same and rates_equal
    # (2) scaling: the scored-day mean of every real trace schedule equals the level exactly (primary and hourly arms)
    worst = 0.0
    for tr in RL.TRACES:
        for j in (0, RL.N_OFFSETS - 1):
            for arm in ("primary", "hourly"):
                for pl, L in ((300000, 1.4), (955757, 4.55)):    # own name: 'pool' (300,000) is used by KAT3 to KAT6
                    _, info = RL.trace_pieces(tr, j, pl, L, arm)
                    worst = max(worst, abs(info["sched_mean_scored"] / RL.level_rate(pl, L) - 1.0))
    print(f"KAT2 scored-day mean of the schedule = level x all-miss rate: worst relative error {worst:.2e} -> "
          f"{'PASS' if worst < 1e-9 else 'FAIL'}")
    ok &= worst < 1e-9
    # (2b) the per-offset smoothing rule on every scored day of every trace: k odd, k x day mean >= 100 and k - 2 not enough,
    # and the segment smoothing equals the whole-trace boxcar sliced to the run
    bad = []
    worst_seg = 0.0
    for tr in RL.TRACES:
        t = RL.trace(tr)
        for j in range(RL.N_OFFSETS):
            si = RL.segment_info(tr, j)
            k, m = si["smooth_bins"], si["day_mean_per_bin"]
            if k % 2 != 1 or k * m < RL.MIN_COUNT_PER_SMOOTH or (k > 1 and (k - 2) * m >= RL.MIN_COUNT_PER_SMOOTH):
                bad.append((tr, j, k, m))
            if j in (0, RL.N_OFFSETS - 1):
                o, nb = t["offset_bins"][j], int(RL.HORIZON_S / RL.BIN_S)
                worst_seg = max(worst_seg, float(np.max(np.abs(RL.boxcar_segment(t["counts"], o, nb, k)
                                                               - RL.boxcar(t["counts"], k)[o:o + nb]))))
    print(f"KAT2b per-offset smoothing rule on all {len(RL.TRACES) * RL.N_OFFSETS} scored days: violations {bad}; "
          f"segment boxcar vs whole-trace boxcar max abs difference {worst_seg:.1e} -> "
          f"{'PASS' if not bad and worst_seg < 1e-9 else 'FAIL'}")
    ok &= (not bad) and worst_seg < 1e-9
    # (3) thinning: expected kept count; 200 seeds on one Copilot segment, mean within 3 standard errors of level x rate x day
    tr, j, L = "copilot", 0, 1.0
    ns = []
    for sd in range(200):
        times, info = RL.thinned_arrivals(tr, j, pool, L, sd)
        ns.append(np.sum(times >= RL.WARMUP_S))
    ns = np.array(ns, float)
    target = RL.level_rate(pool, L) * RL.DAY_S
    z = (ns.mean() - target) / (ns.std(ddof=1) / np.sqrt(ns.size))
    print(f"KAT3 thinned arm: mean kept in the scored day {ns.mean():.1f} against {target:.1f} (z = {z:.2f}) -> "
          f"{'PASS' if abs(z) < 3 else 'FAIL'}")
    ok &= abs(z) < 3
    # (4) metrics on a hand-made state string
    n = RL.N_WARM_WIN + RL.N_DAY_WIN
    st = ["G"] * n
    for k in range(RL.N_WARM_WIN - 2, RL.N_WARM_WIN + 10):     # trapped from the warm-up into the day: inherited, exits
        st[k] = "T"
    for k in range(RL.N_WARM_WIN + 100, RL.N_WARM_WIN + 150):  # an entry at 10,000 s that exits at 15,000 s
        st[k] = "T"
    for k in range(RL.N_WARM_WIN + 800, n):                    # an entry at 80,000 s still trapped at the end
        st[k] = "T"
    s = {"state": "".join(st), "arrivals": [10] * n, "admitted": [20] * n, "followups": [15] * n, "hits": [3] * n,
         "backlog_mean": [1.0] * n, "gate_mean": [0.0] * n, "in_system_end": [5] * n, "first_wait_mean_s": [2.0] * n,
         "sessions_done": [9] * n, "fu_hit_3000": [0.5] * n}
    m = RL.run_metrics(s, pool)
    exp = {"n_episodes": 3, "n_entries": 2, "n_exited": 2, "trapped_at_start": True, "t_first_trap_s": 100.0,
           "frac_trapped": (10 + 50 + 64) / RL.N_DAY_WIN, "fu_hit_day": 0.2, "done_per_h": 9 * 36.0, "wait_first_mean_s": 2.0}
    good = all(abs(m[k] - v) < 1e-12 if isinstance(v, float) else m[k] == v for k, v in exp.items())
    good &= [e["start_s"] for e in m["episodes"]] == [0.0, 10000.0, 80000.0]
    good &= [e["dur_s"] for e in m["episodes"]] == [1000.0, 5000.0, 6400.0]
    print(f"KAT4 metrics on a hand-made state string: {'PASS' if good else 'FAIL'} ({ {k: m[k] for k in exp} })")
    ok &= good
    # (5) the stored series recompute the driver's own states with the paper's 3,000-s span
    a = drive.run(pool, pieces=[(0.0, RL.level_rate(pool, 1.0)), (20000.0, RL.level_rate(pool, 3.5)),
                                (30000.0, RL.level_rate(pool, 0.5))], seed=5, horizon_s=RL.HORIZON_S, window_s=RL.WINDOW_S,
                  cfg=cfgp)
    ser = RL.compact_series(a["windows"])
    re = RL.states_from_series(ser, 3000.0)
    print(f"KAT5 states recomputed from the stored series = driver states: {re == ser['state']} "
          f"(trapped windows {ser['state'].count('T')}) -> {'PASS' if re == ser['state'] else 'FAIL'}")
    ok &= re == ser["state"]
    # (6) the driver's thinning against a NON-CONSTANT intensity: a sinusoid with a 200-s spike and a 2,000-s zero stretch on
    # 10-s pieces, 400 seeds, arrivals built by drive.build_sessions exactly as in drive.run. Realised counts per 500-s block
    # against the integral of r (chi-square over blocks with mass), per-block dispersion (variance / mean over seeds), no
    # arrival in the zero stretch, the spike's count, and turn counts independent of the rate
    H6, n_seed6 = 19000.0, 400
    tt = np.arange(0.0, H6, RL.BIN_S)
    r6 = 0.3 * (1.0 + 0.7 * np.sin(2.0 * np.pi * tt / 5000.0))
    r6[(tt >= 8000.0) & (tt < 8200.0)] = 0.6
    r6[(tt >= 12000.0) & (tt < 14000.0)] = 0.0
    pieces6 = [(float(a), float(b)) for a, b in zip(tt, r6)]
    edges = np.arange(0.0, H6 + 1.0, 500.0)
    mu = np.array([r6[(tt >= lo) & (tt < hi)].sum() * RL.BIN_S for lo, hi in zip(edges[:-1], edges[1:])])
    wl = drive.WorkloadParams.from_dict(cfgp["workload"])
    cnt = np.zeros((n_seed6, mu.size))
    n_zero, spike, turns_hi, turns_lo = 0, [], [], []
    for sd in range(n_seed6):
        sp6 = drive.build_sessions(wl, 600000 + sd, H6, pieces=pieces6)
        a6 = np.asarray(sp6.arrival, float)
        cnt[sd] = np.histogram(a6, bins=edges)[0]
        n_zero += int(np.sum((a6 >= 12000.0) & (a6 < 14000.0)))
        spike.append(int(np.sum((a6 >= 8000.0) & (a6 < 8200.0))))
        rr = drive.rate_at(a6, tt, r6)
        nt6 = np.asarray(sp6.n_turns, float)
        turns_hi.append(nt6[rr >= 0.3])
        turns_lo.append(nt6[rr < 0.3])
    pos = mu > 0
    tot = cnt.sum(axis=0)
    chi2 = float(np.sum((tot[pos] - n_seed6 * mu[pos]) ** 2 / (n_seed6 * mu[pos])))
    df = int(pos.sum())
    wh = ((chi2 / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(2.0 / (9.0 * df))   # Wilson-Hilferty z
    zmax = float(np.max(np.abs(tot[pos] - n_seed6 * mu[pos]) / np.sqrt(n_seed6 * mu[pos])))
    disp = cnt[:, pos].var(axis=0, ddof=1) / cnt[:, pos].mean(axis=0)
    sp_mean, sp_target = float(np.mean(spike)), 0.6 * 200.0
    sp_z = (sp_mean - sp_target) / math.sqrt(sp_target / n_seed6)
    th, tl = np.concatenate(turns_hi), np.concatenate(turns_lo)
    tz = (th.mean() - tl.mean()) / math.sqrt(th.var(ddof=1) / th.size + tl.var(ddof=1) / tl.size)
    good6 = (abs(wh) < 3.09 and zmax < 4.0 and disp.min() > 0.75 and disp.max() < 1.25 and n_zero == 0
             and abs(sp_z) < 3.0 and abs(tz) < 3.0)
    print(f"KAT6 thinning against a non-constant intensity ({n_seed6} seeds, 500-s blocks): chi2 {chi2:.1f} on {df} df "
          f"(Wilson-Hilferty z {wh:.2f}), max |z| per block {zmax:.2f}, variance/mean {disp.min():.2f} to {disp.max():.2f}, "
          f"arrivals in the zero stretch {n_zero}, 200-s spike count {sp_mean:.1f} against {sp_target:.0f} (z {sp_z:.2f}), "
          f"mean turns at r >= 0.3 {th.mean():.3f} vs r < 0.3 {tl.mean():.3f} (z {tz:.2f}) -> {'PASS' if good6 else 'FAIL'}")
    ok &= bool(good6)
    del RL._TRACE_CACHE["_flat"]
    print("ALL REGIME KAT PASS" if ok else "REGIME KAT FAILED")
    return bool(ok)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["manifest", "run", "segments", "kat"])
    ap.add_argument("config", nargs="?")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "kat":
        sys.exit(0 if cmd_kat() else 1)
    cfg = load_config(a.config)
    if a.cmd == "manifest":
        cmd_manifest(cfg)
    elif a.cmd == "run":
        cmd_run(cfg, a.workers or int(cfg.get("workers", 5)), a.limit)
    elif a.cmd == "segments":
        cmd_segments(cfg)


if __name__ == "__main__":
    main()

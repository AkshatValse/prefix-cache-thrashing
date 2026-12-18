"""Short runs behind SIMULATOR_NOTE.md: the simulator's all-miss rate, its from-empty edge (cache-on capacity), its speed and its
determinism by seed, at the two calibrated pools. Model runs of the calibrated simulator, not engine runs.

    PYTHONPATH="src;." python paper_icml/v4/analysis_2026-11-30/regime/scripts/measure_note.py [allmiss|edge|speed|det|thin|all]

Writes paper_icml/v4/analysis_2026-11-30/regime/derived/note_<part>.json and prints a summary. At most 4 worker processes.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drive as D  # noqa: E402
from prefixmeta.sim import RunSpec, simulate  # noqa: E402
from prefixmeta.workload import ArrivalPlan  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "derived"
WORKERS = 4
ET = 14.761


def _allmiss(job):
    pool, seed = job
    cfg = D.load_cfg(pool)
    cfg["engine"] = {**cfg["engine"], "cache_enabled": False}
    rs = RunSpec(exp="allmiss", policy=D.POLICY, seed=seed, plan=ArrivalPlan(kind="closed", horizon_s=2700.0, closed_n=32, pool=5000),
                 horizon_s=2700.0, engine_overrides={"batching": D.BATCHING})
    res = simulate(cfg, rs)
    w = [r for r in res["windows"] if r["t_start"] >= 900.0]
    turns = sum(r["turns_per_s"] * 100.0 for r in w)
    return {"pool": pool, "seed": seed, "lambda_miss_turns_based": turns / 1800.0 / ET,
            "sessions_per_s": float(np.mean([r["sessions_per_s"] for r in w])),
            "prefill_tok_per_s": float(np.mean([r["prefill_tok_per_s"] for r in w]))}


def _edge(job):
    pool, mult, seed = job
    rate = mult * D.LAMBDA_MISS_SIM[pool]
    out = D.run(pool, pieces=[(0.0, rate)], seed=seed, horizon_s=3000.0)
    w = out["windows"]
    blog = np.array([r["backlog_mean"] for r in w])
    tc = np.array([0.5 * (r["t_start"] + r["t_end"]) for r in w])
    sel = tc >= 1500.0
    rise = float(np.polyfit(tc[sel], blog[sel], 1)[0] * 1500.0)
    stable = bool(blog[-1] < 50.0 and rise <= 10.0)
    return {"pool": pool, "mult": mult, "seed": seed, "stable_queue_rule": stable, "end_state": w[-1]["state"],
            "fu_hit_last": w[-1]["fu_hit"], "backlog_last": float(blog[-1])}


def _speed(job):
    pool, mult, H = job
    rate = mult * D.LAMBDA_MISS_SIM[pool]
    t0 = time.perf_counter()
    out = D.run(pool, pieces=[(0.0, rate)], seed=0, horizon_s=H)
    wall = time.perf_counter() - t0
    st = [r["state"] for r in out["windows"]]
    return {"pool": pool, "mult": mult, "horizon_s": H, "wall_total_s": wall, "wall_sim_s": out["wall_s"],
            "sim_hours_per_wall_min": (H / 3600.0) / (wall / 60.0), "n_sessions": out["n_sessions"],
            "frac_trapped": st.count("trapped") / len(st), "frac_good": st.count("good") / len(st),
            "end_state": st[-1], "backlog_end": out["windows"][-1]["backlog_mean"]}


def _pool_map(fn, jobs):
    with mp.get_context("spawn").Pool(WORKERS) as p:
        return p.map(fn, jobs, chunksize=1)


def part_allmiss():
    rows = _pool_map(_allmiss, [(pool, s) for pool in D.CONFIGS for s in (0, 1, 2)])
    for pool in D.CONFIGS:
        v = [r["lambda_miss_turns_based"] for r in rows if r["pool"] == pool]
        print(f"all-miss pool {pool}: turns-based {np.mean(v):.6f} (seeds {', '.join(f'{x:.5f}' for x in v)}); "
              f"note value {D.LAMBDA_MISS_SIM[pool]}")
    return rows


def part_edge():
    grid = {300000: (1.5, 2.0, 2.25, 2.5, 3.0), 955757: (5.0, 6.0, 6.5, 7.0, 7.5)}
    jobs = [(pool, m, s) for pool in grid for m in grid[pool] for s in range(10)]
    rows = _pool_map(_edge, jobs)
    for pool in grid:
        for m in grid[pool]:
            rr = [r for r in rows if r["pool"] == pool and r["mult"] == m]
            print(f"edge pool {pool} x{m}: queue-rule stable {sum(r['stable_queue_rule'] for r in rr)}/10, end good "
                  f"{sum(r['end_state'] == 'good' for r in rr)}/10, end trapped {sum(r['end_state'] == 'trapped' for r in rr)}/10")
    return rows


def part_speed():
    rows = []
    for pool in D.CONFIGS:                       # one process at a time: the wall clock of a single run
        for m in (1.0, 2.0, 3.0):
            r = _speed((pool, m, 20000.0))
            rows.append(r)
            print(f"speed pool {pool} x{m}: {r['sim_hours_per_wall_min']:.1f} simulated h per wall min "
                  f"(20,000 s in {r['wall_total_s']:.1f} s; {r['n_sessions']} sessions; trapped {r['frac_trapped']:.2f}, "
                  f"good {r['frac_good']:.2f}, end {r['end_state']}, backlog {r['backlog_end']:.0f})")
    return rows


def part_det():
    rows = []
    for pool in D.CONFIGS:
        lam = D.LAMBDA_MISS_SIM[pool]
        pcs = [(0.0, lam), (1000.0, 2.0 * lam), (2000.0, 0.5 * lam)]
        a = D.run(pool, pieces=pcs, seed=7, horizon_s=4000.0)
        b = D.run(pool, pieces=pcs, seed=7, horizon_s=4000.0)
        c = D.run(pool, pieces=pcs, seed=8, horizon_s=4000.0)
        same = json.dumps(a["windows"], sort_keys=True) == json.dumps(b["windows"], sort_keys=True)
        diff = json.dumps(a["windows"], sort_keys=True) != json.dumps(c["windows"], sort_keys=True)
        rows.append({"pool": pool, "same_seed_identical": same, "other_seed_differs": diff})
        print(f"determinism pool {pool}: same seed identical {same}; seed 8 differs from seed 7 {diff}")
    return rows


def part_thin():
    """Thinning check: mean arrivals per piece over 200 seeds of a 3-piece schedule (session building only, no simulation)."""
    from prefixmeta.workload import WorkloadParams
    cfg = D.load_cfg(300000)
    wl = WorkloadParams.from_dict(cfg["workload"])
    lam = D.LAMBDA_REF_ENGINE[300000]
    pcs = [(0.0, lam), (1000.0, 0.5 * lam), (2000.0, 2.0 * lam)]
    cnt = np.zeros(3)
    for s in range(200):
        sp = D.build_sessions(wl, s, 3000.0, pieces=pcs)
        cnt += np.histogram(sp.arrival, bins=[0, 1000, 2000, 3000])[0]
    got = cnt / 200 / 1000.0
    want = np.array([lam, 0.5 * lam, 2.0 * lam])
    se = np.sqrt(want * 1000.0 / 200) / 1000.0
    print("thinning: mean rate per piece", np.round(got, 5), "target", np.round(want, 5), "z", np.round((got - want) / se, 2))
    return {"got": got.tolist(), "want": want.tolist(), "z": ((got - want) / se).tolist()}


PARTS = {"allmiss": part_allmiss, "edge": part_edge, "speed": part_speed, "det": part_det, "thin": part_thin}

if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    if which == ["all"]:
        which = list(PARTS)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in which:
        t0 = time.time()
        rows = PARTS[name]()
        meta = {"part": name, "wall_s": time.time() - t0, "python": platform.python_version(), "machine": platform.node(),
                "configs": D.CONFIGS, "batching": D.BATCHING, "rows": rows}
        (OUT / f"note_{name}.json").write_text(json.dumps(meta, indent=1, default=float))
        print(f"[{name}] {time.time() - t0:.1f} s")

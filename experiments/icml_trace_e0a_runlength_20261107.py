"""ICML real-trace cell, E0a protocol: how long must the cache-off calibration run under the mini-SWE-agent v2 trace law?

Simulated closed all-miss runs (A100 300k cell; the round-6 calibrated simulator via experiments/icml_explore_predict_20261106.py,
unchanged), turns-based lambda_miss per window, POP 32 and 64, 16,200-s horizon, seeds 0-2; the standard workload at POP 32 as
the control. Result (2026-11-07): the registered E0a window [900, 2700) s reads 0.012 (POP 32) and 0.016 (POP 64) under the
trace law against ~0.014 stationary (sessions last ~2300 s at POP 32 and are all started at t = 0); from 2700 s on the windows
agree across POP within noise. The standard workload shows no such drift. Hence the cell runs E0a with MISS_RUN_S=10800 and
analyses it with --warmup-s 2700.

Usage: PYTHONPATH="src;.;experiments" python experiments/icml_trace_e0a_runlength_20261107.py OUT.json"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = ["src", ".", "experiments"]
import icml_explore_predict_20261106 as P

WIN = {"w900_2700": (900.0, 2700.0), "w2700_5400": (2700.0, 5400.0), "w5400_8100": (5400.0, 8100.0),
       "w8100_10800": (8100.0, 10800.0), "w10800_16200": (10800.0, 16200.0), "w900_8100": (900.0, 8100.0),
       "w3600_8100": (3600.0, 8100.0), "w5400_10800": (5400.0, 10800.0)}

def job(n, sd, wl):
    return dict(kind="closed", n=n, seed=sd, horizon_s=16200.0, batching="mixed", cache=False, workload=wl, windows=WIN,
                pool_sessions=4000)

if __name__ == "__main__":
    jobs = [job(n, sd, P.TRACE_WL) for n in (32, 64) for sd in (0, 1, 2)] + [job(32, sd, None) for sd in (0, 1, 2)]
    t0 = time.time()
    with ProcessPoolExecutor(8) as ex:
        rr = list(ex.map(P.work, jobs))
    out = []
    for j, r in zip(jobs, rr):
        row = {"n": j["n"], "seed": j["seed"], "wl": "trace" if j["workload"] else "standard", "wall_s": r["wall_s"]}
        for k in WIN:
            row[k] = r[k]["mu_turns_based"]
            row[k + "_tok"] = r[k]["uncached_tok_per_s"]
        out.append(row)
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items() if not k.endswith("_tok")}), flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print("elapsed", time.time() - t0)

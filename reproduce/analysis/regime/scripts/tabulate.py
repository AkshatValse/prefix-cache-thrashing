"""Tables of the operating-regime study (a MODEL study with the calibrated simulator; not an engine test).

    PYTHONPATH="src;." python paper_icml/v4/analysis_2026-11-30/regime/scripts/tabulate.py CONFIG_NAME

Reads runs/<name>/manifest.json and runs/<name>/out/*.json.gz; writes
    results/<name>/runs.csv       one row per run (spec and scalar metrics)
    results/<name>/cells.csv      one row per cell (arm, trace, pool, level, cap) with every reported number
    results/<name>/TABLES.md      the tables R0 to R5 of PLAN_REGIME.md Sec. 6
Missing runs are counted and shown (n done / n planned); nothing is imputed. Intervals are percentile intervals of a
bootstrap (2,000 resamples, numpy seed 20261130) that resamples whole offsets (all seeds of an offset together) for the
trace arms and single runs for the Poisson control; offsets overlap in time for the Copilot trace, so these intervals
describe the spread of this design and are not a sampling statement about deployments.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import regime_lib as RL  # noqa: E402

B = 2000
BOOT_SEED = 20261130
SUB = "burstgpt_ge50k"
SRC_ORDER = ["poisson", "copilot", "azure24_code", "azure24_conv", "burstgpt", SUB]
SRC_LABEL = {"poisson": "Poisson (same mean)", "copilot": "Copilot agent sessions", "azure24_code": "Azure 2024 code",
             "azure24_conv": "Azure 2024 conversation", "burstgpt": "BurstGPT 1+2",
             SUB: "BurstGPT 1+2, days >= 50,000 arrivals"}
NO_DIFF_ABS = 0.05      # plan Sec. 8: 'no different' needs |delta| < 0.05 with a 95% interval that contains 0


def reading(d) -> str:
    """Plan Sec. 8, fixed before the production manifest: real shape (or arm) minus reference, by the 95% interval."""
    est, lo, hi = d
    if any(isinstance(x, float) and math.isnan(x) for x in d):
        return "n/a"
    if lo > 0:
        return "adds"
    if hi < 0:
        return "removes"
    if abs(est) < NO_DIFF_ABS:
        return "no different"
    return "inconclusive at this n"


def reading_hourly(d) -> str:
    """Plan Sec. 8: the hourly arm reproduces the primary arm when the 95% interval of delta(hourly - primary, fraction
    trapped) contains 0 and |delta| < 0.05; otherwise the remainder is attributed to minute-scale shape."""
    est, lo, hi = d
    if any(isinstance(x, float) and math.isnan(x) for x in d):
        return "n/a"
    return "reproduces primary" if (lo <= 0 <= hi and abs(est) < NO_DIFF_ABS) else "remainder: minute-scale shape"


def load(name: str):
    d = RL.STUDY / "runs" / name
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    recs = []
    for sp in man["runs"]:
        p = d / "out" / f"{sp['run_id']}.json.gz"
        if p.exists():
            r = RL.read_json_gz(p)
            r.pop("series", None)
            r.pop("state_alt_span1000", None)
            recs.append(r)
    return man, recs


def cell_key(sp):
    return (sp["arm"], sp["trace"] or "poisson", int(sp["pool"]), float(sp["level"]), bool(sp["cap"]))


def cluster_of(sp):
    return sp["offset_idx"] if sp["trace"] else sp["seed"]


def boot_mean(vals: np.ndarray, clusters: np.ndarray, rng) -> tuple:
    """Mean and a 95% percentile interval, resampling clusters."""
    if vals.size == 0:
        return (float("nan"),) * 3
    u = np.unique(clusters)
    idx = {c: np.where(clusters == c)[0] for c in u}
    means = np.empty(B)
    for b in range(B):
        pick = rng.choice(u, size=u.size, replace=True)
        ii = np.concatenate([idx[c] for c in pick])
        means[b] = vals[ii].mean()
    return float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def boot_diff(va, ca, vb, cb, rng) -> tuple:
    """mean(a) - mean(b), each side resampled by its own clusters."""
    if va.size == 0 or vb.size == 0:
        return (float("nan"),) * 3
    ua, ub = np.unique(ca), np.unique(cb)
    ia = {c: np.where(ca == c)[0] for c in ua}
    ib = {c: np.where(cb == c)[0] for c in ub}
    d = np.empty(B)
    for b in range(B):
        pa = np.concatenate([ia[c] for c in rng.choice(ua, size=ua.size, replace=True)])
        pb = np.concatenate([ib[c] for c in rng.choice(ub, size=ub.size, replace=True)])
        d[b] = va[pa].mean() - vb[pb].mean()
    return float(va.mean() - vb.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def q(v, p):
    """Percentile; 'inverted_cdf' (an order statistic, no interpolation) so that censored values (inf) give inf, not nan."""
    v = np.asarray(v, float)
    return float(np.percentile(v, p, method="inverted_cdf")) if v.size else float("nan")


def summarize(recs: List[dict], planned: int, rng) -> Dict[str, Any]:
    done = [r for r in recs if r["status"] == "done"]
    inf = [r for r in recs if r["status"] == "infeasible"]
    out: Dict[str, Any] = {"n_planned": planned, "n_done": len(done), "n_infeasible": len(inf)}
    if not done:
        return out
    M = [r["metrics"] for r in done]
    cl = np.array([cluster_of(r["spec"]) for r in done])
    anyt = np.array([m["any_trap"] for m in M], float)
    fr = np.array([m["frac_trapped"] for m in M], float)
    tf = np.array([m["t_first_trap_s"] if m["t_first_trap_s"] is not None else np.inf for m in M], float)
    out["p_any"], out["p_any_lo"], out["p_any_hi"] = boot_mean(anyt, cl, rng)
    out["frac_mean"], out["frac_lo"], out["frac_hi"] = boot_mean(fr, cl, rng)
    out["frac_p10"], out["frac_p50"], out["frac_p90"] = q(fr, 10), q(fr, 50), q(fr, 90)
    out["tfirst_p10_h"], out["tfirst_p50_h"], out["tfirst_p90_h"] = (q(tf, 10) / 3600, q(tf, 50) / 3600, q(tf, 90) / 3600)
    ent = np.array([m["n_entries"] for m in M], float)
    out["entries_mean"], out["entries_p90"] = float(ent.mean()), q(ent, 90)
    out["n_trapped_at_start"] = int(sum(m["trapped_at_start"] for m in M))
    eps = [e for m in M for e in m["episodes"]]
    out["n_episodes"] = len(eps)
    out["n_exited"] = int(sum(e["exited"] for e in eps))
    ex = [e for e in eps if e["exited"]]
    out["exit_dur_p50_h"] = q([e["dur_s"] for e in ex], 50) / 3600 if ex else float("nan")
    out["exit_rate_before_p50_x"] = q([e["rate_before_exit_x"] for e in ex], 50) if ex else float("nan")
    ent_eps = [e for e in eps if not e["inherited"]]
    out["entry_rate_before_p50_x"] = q([e["rate_before_entry_x"] for e in ent_eps], 50) if ent_eps else float("nan")
    for k, nm in (("fu_hit_day", "fu"), ("done_per_h", "done"), ("arrivals_per_h", "arr"), ("wait_first_mean_s", "wait"),
                  ("wait_first_p95win_s", "wait95"), ("in_system_end", "endq"), ("mean_rate_x", "rate"),
                  ("peak_hour_x", "peak")):
        v = np.array([m[k] for m in M], float)
        v = v[~np.isnan(v)]
        out[f"{nm}_p10"], out[f"{nm}_p50"], out[f"{nm}_p90"] = q(v, 10), q(v, 50), q(v, 90)
    alt = [r["metrics_alt_span1000"] for r in done]
    out["alt_p_any"] = float(np.mean([a["any_trap"] for a in alt]))
    out["alt_frac_mean"] = float(np.mean([a["frac_trapped"] for a in alt]))
    out["_vals"] = {"any": anyt, "frac": fr, "cl": cl, "keys": [(r["spec"]["offset_idx"], r["spec"]["seed"]) for r in done]}
    return out


def f(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if isinstance(x, float) and math.isinf(x):
        return ">24"
    return f"{x:.{nd}f}"


def fh(x):
    """hours with censoring at the scored day"""
    if x is None or (isinstance(x, float) and (math.isnan(x))):
        return "n/a"
    return ">24" if x > 24.0 else f"{x:.1f}"


def main(name: str) -> None:
    man, recs = load(name)
    rng = np.random.default_rng(BOOT_SEED)
    planned = defaultdict(int)
    for sp in man["runs"]:
        planned[cell_key(sp)] += 1
    by = defaultdict(list)
    for r in recs:
        by[cell_key(r["spec"])].append(r)
    # the fixed BurstGPT sub-row (plan Sec. 8): primary-arm runs of offsets whose scored day has >= 50,000 arrivals
    segs = man.get("segments") or RL.segment_table(sorted({sp["trace"] for sp in man["runs"] if sp["trace"]}))
    big = {s["offset_idx"] for s in segs if s["trace"] == "burstgpt" and s["day_arrivals"] >= RL.BURSTGPT_MIN_DAY_ARRIVALS}
    sub = lambda k: ("primary", SUB, k[2], k[3], k[4])  # noqa: E731
    for sp in man["runs"]:
        if sp["arm"] == "primary" and sp["trace"] == "burstgpt" and sp["offset_idx"] in big:
            planned[sub(cell_key(sp))] += 1
    for r in recs:
        sp = r["spec"]
        if sp["arm"] == "primary" and sp["trace"] == "burstgpt" and sp["offset_idx"] in big:
            by[sub(cell_key(sp))].append(r)
    cells = {k: summarize(by.get(k, []), planned[k], rng) for k in sorted(planned, key=lambda k: (k[0], SRC_ORDER.index(k[1]) if k[1] in SRC_ORDER else 9, k[2], k[3], k[4]))}
    outd = RL.STUDY / "results" / name
    outd.mkdir(parents=True, exist_ok=True)
    # runs.csv
    scal = ["frac_trapped", "frac_good", "any_trap", "trapped_at_start", "t_first_trap_s", "n_entries", "n_episodes", "n_exited",
            "fu_hit_day", "wait_first_mean_s", "wait_first_p95win_s", "done_per_h", "arrivals_per_h", "in_system_end",
            "in_system_max", "mean_rate_x", "peak_hour_x"]
    with open(outd / "runs.csv", "w", newline="", encoding="utf-8") as fh_:
        w = csv.writer(fh_)
        w.writerow(["run_id", "arm", "trace", "pool", "level", "cap", "offset_idx", "seed", "status", "wall_s", "n_sessions"] + scal
                   + ["alt1000_frac_trapped", "alt1000_any_trap"])
        for r in recs:
            sp = r["spec"]
            m = r.get("metrics", {})
            a = r.get("metrics_alt_span1000", {})
            w.writerow([sp["run_id"], sp["arm"], sp["trace"] or "", sp["pool"], sp["level"], int(sp["cap"]), sp["offset_idx"],
                        sp["seed"], r["status"], f(r.get("wall_s"), 3) if r.get("wall_s") is not None else "", r.get("n_sessions", "")]
                       + [m.get(k, "") for k in scal] + [a.get("frac_trapped", ""), a.get("any_trap", "")])
    # differences
    diffs = {}
    for k, c in cells.items():
        arm, src, pool, level, cap = k
        if src == "poisson" or "_vals" not in c:
            continue
        ctl = cells.get(("poisson", "poisson", pool, level, cap))
        if ctl and "_vals" in ctl:
            v, cv = c["_vals"], ctl["_vals"]
            diffs[(k, "poisson")] = {"d_any": boot_diff(v["any"], v["cl"], cv["any"], cv["cl"], rng),
                                     "d_frac": boot_diff(v["frac"], v["cl"], cv["frac"], cv["cl"], rng)}
        if arm != "primary":
            pr = cells.get(("primary", src, pool, level, cap))
            if pr and "_vals" in pr:
                pv = pr["_vals"]
                v = c["_vals"]
                if arm == "thinned":
                    # paired: per-run differences thinned minus primary of the same (offset, seed), for the runs where
                    # thinning was feasible; the bootstrap resamples offsets and averages the differences of the drawn offsets
                    pidx = {kk: i for i, kk in enumerate(pv["keys"])}
                    ti = [i for i, kk in enumerate(v["keys"]) if kk in pidx]
                    pi = [pidx[v["keys"][i]] for i in ti]
                    cl_pair = v["cl"][ti]
                    diffs[(k, "primary")] = {"d_any": boot_mean(v["any"][ti] - pv["any"][pi], cl_pair, rng),
                                             "d_frac": boot_mean(v["frac"][ti] - pv["frac"][pi], cl_pair, rng),
                                             "n_pair": len(ti)}
                else:
                    diffs[(k, "primary")] = {"d_any": boot_diff(v["any"], v["cl"], pv["any"], pv["cl"], rng),
                                             "d_frac": boot_diff(v["frac"], v["cl"], pv["frac"], pv["cl"], rng),
                                             "n_pair": int(pv["any"].size)}
    # cells.csv
    cols = sorted({kk for c in cells.values() for kk in c if not kk.startswith("_")})
    with open(outd / "cells.csv", "w", newline="", encoding="utf-8") as fh_:
        w = csv.writer(fh_)
        w.writerow(["arm", "source", "pool", "level", "cap", "util_edge", "util_peak"] + cols
                   + ["d_any_vs_poisson", "d_any_lo", "d_any_hi", "d_frac_vs_poisson", "d_frac_lo", "d_frac_hi",
                      "d_any_vs_primary", "d_any_vs_primary_lo", "d_any_vs_primary_hi", "d_frac_vs_primary",
                      "d_frac_vs_primary_lo", "d_frac_vs_primary_hi", "n_pair_vs_primary"])
        for k, c in cells.items():
            dp = diffs.get((k, "poisson"), {})
            dq = diffs.get((k, "primary"), {})
            w.writerow(list(k[:4]) + [int(k[4]), k[3] / RL.C_ON_EDGE[k[2]], k[3] / RL.C_ON_PEAK[k[2]]]
                       + [c.get(kk, "") for kk in cols]
                       + list(dp.get("d_any", ("", "", ""))) + list(dp.get("d_frac", ("", "", "")))
                       + list(dq.get("d_any", ("", "", ""))) + list(dq.get("d_frac", ("", "", ""))) + [dq.get("n_pair", "")])
    # TABLES.md
    L: List[str] = []
    L.append(f"# Operating-regime study: tables ({name})\n")
    L.append("MODEL study: the calibrated simulator (src/prefixmeta, configs r6_predict / r8_native_predict) driven by session "
             "arrivals whose intensity follows public LLM-serving arrival traces. Not an engine test; no number here is an "
             f"engine measurement. Multiples are of the simulator's all-miss rate ({RL.LAMBDA_MISS[300000]} sessions/s at "
             f"300,000 tokens, {RL.LAMBDA_MISS[955757]} at 955,757). Each run: 1 h warm-up from empty, then one scored simulated day; 100-s windows; "
             "'trapped' = follow-up hit fraction over the trailing 3,000 s below 0.2. Spread: n = offsets x seeds runs per cell; "
             "[a, b] = 95% bootstrap interval over offsets (trace arms) or runs (Poisson); (P10-P90) over runs.\n")
    L.append(f"Manifest: {man['n_runs']} runs; done {sum(c['n_done'] for c in cells.values())}, infeasible "
             f"{sum(c['n_infeasible'] for c in cells.values())}; git head at manifest {man['git_head_at_manifest'][:10]}.\n")
    L.append("## R0. Provisioning levels\n")
    L.append("| pool | level (x all-miss) | x engine lambda_ref | utilisation of the from-empty edge | utilisation of the closed peak |")
    L.append("|---|---:|---:|---:|---:|")
    for pool in man["config"]["pools"]:
        for lv in man["config"]["levels"][str(pool)]:
            L.append(f"| {pool:,} | {lv:g} | {lv * RL.LAMBDA_MISS[pool] / RL.LAMBDA_REF_ENGINE[pool]:.3f} | "
                     f"{lv / RL.C_ON_EDGE[pool]:.2f} | {lv / RL.C_ON_PEAK[pool]:.2f} |")
    L.append("")
    L.append("Headroom rule (mean load = (1 - headroom) x cache-on capacity): " + "; ".join(
        f"{pool:,}: " + ", ".join(f"{int(h * 100)}% -> {(1 - h) * RL.C_ON_EDGE[pool]:.2f}x (edge) / {(1 - h) * RL.C_ON_PEAK[pool]:.2f}x (peak)"
                                  for h in RL.HEADROOMS) for pool in man["config"]["pools"]) + ".\n")
    L.append("Scored days (per trace and offset): arrivals, the day's mean relative to the trace mean, the smoothing width of the "
             "primary and global arms (k chosen from the day's own mean: k x mean count per 10-s bin >= 100), the relative "
             "counting noise of the trace at the day's mean intensity (1 / sqrt(k x day mean)), and the share of 10-s bins "
             f"with no arrival. The BurstGPT sub-row uses the offsets with >= {RL.BURSTGPT_MIN_DAY_ARRIVALS:,} arrivals: "
             f"{sorted(big)}.\n")
    L.append("| trace | offset | start, h | scored-day arrivals | day mean / trace mean | k, s | noise at day mean | zero bins |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in segs:
        L.append(f"| {s['trace']} | o{s['offset_idx']:02d} | {s['offset_s'] / 3600:.0f} | {s['day_arrivals']:,} | "
                 f"{s['day_mean_over_trace_mean']:.2f} | {s['smooth_bins'] * RL.BIN_S:.0f} | {s['rel_noise_at_day_mean']:.3f} | "
                 f"{s['zero_bin_fraction_day']:.2f} |")
    L.append("")

    def rows_for(arm, cap, pool):
        out = []
        for lv in man["config"]["levels"][str(pool)]:
            for src in SRC_ORDER:
                a = "poisson" if src == "poisson" else arm
                k = (a, src, pool, float(lv), cap)
                if k in cells:
                    out.append((lv, src, k, cells[k]))
        return out

    for pool in man["config"]["pools"]:
        L.append(f"## R1. No cap, pool {pool:,}: primary arm against the Poisson control\n")
        L.append("| level | source | n | P(any trap) [95%] | first trap, h: P50 (P10-P90) | fraction of time trapped: mean [95%] (P10-P90) "
                 "| entries per day: mean (P90) | episodes ended in run / all; rate before exit P50 | follow-up hit P50 (P10-P90) "
                 "| done per h P50 | arrivals per h P50 | peak-hour rate, x all-miss: P50 (P10-P90) |")
        L.append("|---:|---|---:|---|---|---|---|---|---|---:|---:|---|")
        for lv, src, k, c in rows_for("primary", False, pool):
            if not c.get("n_done"):
                L.append(f"| {lv:g} | {SRC_LABEL[src]} | 0/{c['n_planned']} | | | | | | | | |")
                continue
            L.append(f"| {lv:g} | {SRC_LABEL[src]} | {c['n_done']}/{c['n_planned']} | {f(c['p_any'])} [{f(c['p_any_lo'])}, {f(c['p_any_hi'])}] "
                     f"| {fh(c['tfirst_p50_h'])} ({fh(c['tfirst_p10_h'])}-{fh(c['tfirst_p90_h'])}) "
                     f"| {f(c['frac_mean'])} [{f(c['frac_lo'])}, {f(c['frac_hi'])}] ({f(c['frac_p10'])}-{f(c['frac_p90'])}) "
                     f"| {f(c['entries_mean'])} ({f(c['entries_p90'], 0)}) | {c['n_exited']}/{c['n_episodes']}; "
                     f"{f(c['exit_rate_before_p50_x']) + 'x' if c['n_exited'] else 'n/a'} "
                     f"| {f(c['fu_p50'])} ({f(c['fu_p10'])}-{f(c['fu_p90'])}) | {f(c['done_p50'], 0)} | {f(c['arr_p50'], 0)} "
                     f"| {f(c['peak_p50'])} ({f(c['peak_p10'])}-{f(c['peak_p90'])}) |")
        L.append("")
    for pool in man["config"]["pools"]:
        L.append(f"## R2. Cap {RL.CAP[pool]} (static FIFO session gate), pool {pool:,}\n")
        L.append("| level | source | n | P(any trap) | fraction trapped: mean | wait to first admission, s: P50 (P10-P90) "
                 "| P95 of window means, s: P50 | done per h: P50 (P10-P90) | done per h without cap: P50 | in system at end: P50 (P90) |")
        L.append("|---:|---|---:|---:|---:|---|---:|---|---:|---|")
        for lv, src, k, c in rows_for("primary", True, pool):
            if not c.get("n_done"):
                continue
            nc = cells.get((k[0], k[1], k[2], k[3], False), {})
            L.append(f"| {lv:g} | {SRC_LABEL[src]} | {c['n_done']}/{c['n_planned']} | {f(c['p_any'])} | {f(c['frac_mean'])} "
                     f"| {f(c['wait_p50'], 0)} ({f(c['wait_p10'], 0)}-{f(c['wait_p90'], 0)}) | {f(c['wait95_p50'], 0)} "
                     f"| {f(c['done_p50'], 0)} ({f(c['done_p10'], 0)}-{f(c['done_p90'], 0)}) | {f(nc.get('done_p50'), 0)} "
                     f"| {f(c['endq_p50'], 0)} ({f(c['endq_p90'], 0)}) |")
        L.append("")
    L.append("## R3. Real arrival shape minus Poisson at the same mean (primary arm)\n")
    L.append("Reading (plan Sec. 8, fixed before the manifest), of delta fraction trapped: adds = lower 95% bound > 0; removes = "
             "upper bound < 0; no different = interval contains 0 and |delta| < 0.05; otherwise inconclusive at this n.\n")
    L.append("| pool | level | source | no cap: delta P(any trap) [95%] | no cap: delta fraction trapped [95%] | no cap: reading "
             "| cap: delta fraction trapped [95%] | cap: reading |")
    L.append("|---|---:|---|---|---|---|---|---|")
    for pool in man["config"]["pools"]:
        for lv in man["config"]["levels"][str(pool)]:
            for src in SRC_ORDER[1:]:
                d0 = diffs.get((("primary", src, pool, float(lv), False), "poisson"))
                d1 = diffs.get((("primary", src, pool, float(lv), True), "poisson"))
                if not d0:
                    continue
                g = lambda t: f"{f(t[0])} [{f(t[1])}, {f(t[2])}]"  # noqa: E731
                L.append(f"| {pool:,} | {lv:g} | {SRC_LABEL[src]} | {g(d0['d_any'])} | {g(d0['d_frac'])} | "
                         f"{reading(d0['d_frac'])} | {g(d1['d_frac']) if d1 else 'n/a'} | "
                         f"{reading(d1['d_frac']) if d1 else 'n/a'} |")
    L.append("")
    L.append("## R4. Sensitivity arms (no cap) against the primary arm of the same trace\n")
    L.append("thinned = binomial thinning of the raw 10-s counts (paired with the primary runs of the same offset and seed where "
             "thinning was feasible: per-run differences, bootstrap over offsets; infeasible where the day has fewer arrivals "
             "than the level needs); hourly = 3,610-s smoothing (daily shape only); global = scaled by the whole trace's mean "
             "(day-to-day level kept); hourly and global against all primary runs, unpaired bootstrap over offsets; span 1000 = "
             "the primary arm re-scored with a 1,000-s trailing stuck span (no new runs). Reading (plan Sec. 8) of delta fraction "
             "trapped: hourly 'reproduces primary' when the 95% interval contains 0 and |delta| < 0.05, otherwise the remainder "
             "is attributed to minute-scale shape; other arms read as in R3.\n")
    L.append("| pool | level | source | arm | n (infeasible) | P(any trap) | fraction trapped: mean | delta P(any) vs primary [95%] "
             "| delta fraction vs primary [95%] | reading |")
    L.append("|---|---:|---|---|---|---:|---:|---|---|---|")
    for pool in man["config"]["pools"]:
        for lv in man["config"]["levels"][str(pool)]:
            for src in SRC_ORDER[1:]:
                for arm in ("thinned", "hourly", "global"):
                    k = (arm, src, pool, float(lv), False)
                    if k not in cells:
                        continue
                    c = cells[k]
                    d = diffs.get((k, "primary"))
                    g = (lambda t: f"{f(t[0])} [{f(t[1])}, {f(t[2])}]") if d else (lambda t: "n/a")  # noqa: E731
                    rd = ("n/a" if not d else (reading_hourly(d["d_frac"]) if arm == "hourly" else reading(d["d_frac"])))
                    L.append(f"| {pool:,} | {lv:g} | {SRC_LABEL[src]} | {arm} | {c['n_done']}/{c['n_planned']} ({c['n_infeasible']}) "
                             f"| {f(c.get('p_any'))} | {f(c.get('frac_mean'))} | {g(d['d_any']) if d else 'n/a'} | "
                             f"{g(d['d_frac']) if d else 'n/a'} | {rd} |")
                k = ("primary", src, pool, float(lv), False)
                if src != SUB and k in cells and cells[k].get("n_done"):
                    c = cells[k]
                    L.append(f"| {pool:,} | {lv:g} | {SRC_LABEL[src]} | span 1000 | {c['n_done']}/{c['n_planned']} | "
                             f"{f(c['alt_p_any'])} | {f(c['alt_frac_mean'])} | | | |")
    L.append("")
    # R5: the same runs (primary arm and Poisson, no cap) re-binned by the peak-hour rate of the scored day relative to the
    # cache-on capacity (from-empty edge): what an operator who sizes for the PEAK hour would see. Fixed bins.
    L.append("## R5. Primary arm and Poisson control, no cap, by peak-hour utilisation of the cache-on capacity\n")
    L.append("Peak-hour utilisation = the largest 1-h arrival rate of the scored day / the from-empty edge (2.0x at 300,000; "
             "6.5x at 955,757). Runs of all levels pooled; bins fixed in the plan.\n")
    L.append("| pool | source | peak-hour utilisation | n runs | P(any trap) | fraction trapped: mean |")
    L.append("|---|---|---|---:|---:|---:|")
    bins = RL.PEAK_UTIL_BINS
    for pool in man["config"]["pools"]:
        for src in SRC_ORDER:
            arm = "poisson" if src == "poisson" else "primary"
            rs = [r for r in recs if r["status"] == "done" and r["spec"]["arm"] == arm and int(r["spec"]["pool"]) == pool
                  and not r["spec"]["cap"] and (r["spec"]["trace"] or "poisson") == src]
            if not rs:
                continue
            u = np.array([r["metrics"]["peak_hour_x"] / RL.C_ON_EDGE[pool] for r in rs])
            for lo, hi in zip(bins[:-1], bins[1:]):
                sel = [r for r, x in zip(rs, u) if lo <= x < hi]
                if not sel:
                    continue
                L.append(f"| {pool:,} | {SRC_LABEL[src]} | [{lo:g}, {hi:g}) | {len(sel)} | "
                         f"{np.mean([r['metrics']['any_trap'] for r in sel]):.2f} | "
                         f"{np.mean([r['metrics']['frac_trapped'] for r in sel]):.2f} |")
    L.append("")
    (outd / "TABLES.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {outd / 'TABLES.md'}, cells.csv ({len(cells)} cells), runs.csv ({len(recs)} runs)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "smoke")

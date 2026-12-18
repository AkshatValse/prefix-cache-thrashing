"""OPERATOR: serving metrics of the scored burst-test and rescue runs, and the closed-loop reading (POST HOC, 2026-11-30).

Plan: ../PLAN_OPERATOR.md (written before any outcome here was computed). Metric definitions copied from BASE
(base-reg/paper_icml/base_2026-11-30/PLAN_BASE.md Sec. 5 and score/base_measure.py); departures D1 to D6 of the plan.

Read-only on the project: reads run folders under results/nova/ (only those named in the plan) and the registered
prereg/inputs/*/calibration.json and mu_curve.json; writes only into ../out/ next to this script's folder.

Run from the work tree root:
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="src;." <venv python> paper_icml/v4/analysis_2026-11-30/operator/scripts/operator_metrics.py
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
OP = HERE.parent
OUT = OP / "out"
REPO = OP.parents[3]
sys.path[:0] = [str(REPO), str(REPO / "src")]
NOVA = REPO / "results" / "nova"
INPUTS = REPO / "prereg" / "inputs"

# ------------------------------------------------------------------ BASE's constants (PLAN_BASE.md Sec. 5)
W1 = (1200.0, 6000.0)   # after the burst: sessions ARRIVING in [1,200, 6,000) s
W0 = (0.0, 6000.0)      # the run: sessions arriving in [0, 6,000) s
B_FACTOR = 2.0          # B = 2 x p95 of NOBURST's completed W1 service times, pooled over its runs, per rate
T_BURST, RUN_S = 1200.0, 8700.0
TOK_WINDOWS = {"after": (1200.0, 8700.0), "run": (0.0, 8700.0)}   # output tokens/s, by completion time (D5)
END_HIT = (5700.0, 8700.0)                                         # end-state check (follow-up hit fraction)
HIT_THR = 0.5                                                      # configs/agentload_analysis.yaml cached_frac_threshold

# ------------------------------------------------------------------ the scored runs (PLAN Sec. 1)
CELLS = [
    dict(cell="standard", name="Qwen2.5-7B, SGLang, A100, 300k", pulls=["e2_170933xx_pulled_20261025-144558"],
         label="sglang-fcfs-r1", rates=[1.35, 1.65], cap=20, inputs="2026-10-23",
         closed_pull="stageC_1706210x_pulled_20261022-125454"),
    dict(cell="own_pool", name="Qwen2.5-7B, SGLang, A100, own pool 955,757", pulls=["e2_native_vllm_burst_pulled_20261026-101256"],
         label="sglang-fcfs-r1-native", rates=[2.5, 4.0], cap=64, inputs="2026-10-25-native",
         closed_pull="r7_native_grid_vllm_pulled_20261025-145126"),
    dict(cell="vllm", name="Qwen2.5-7B, vLLM 0.32.0, A100, 300k", pulls=["e2_vllm_1716612x_pulled_20261031-020956"],
         label="vllm-fcfs", rates=[1.35, 1.65], cap=20, inputs="2026-10-25-vllm", mu_inputs="2026-10-30-vllm",
         closed_pull="stageC_vllm_1716295x_pulled_20261030-153621"),
    dict(cell="llama", name="Llama-3.1-8B, SGLang, A100, 300k", pulls=["llama31_e2_part*"],
         label="sglang-fcfs-r1-llama31", rates=[1.35, 1.65], cap=20, inputs="2026-10-30-llama31",
         closed_pull="llama31_wave1_pulled_20261031-033750"),
    dict(cell="h200_600k", name="Qwen2.5-7B, SGLang, H200 NVL, 600k", pulls=["h200p600k_e2_part*"],
         label="sglang-fcfs-r1-h200-p600k", rates=[1.5, 2.0], cap=48, inputs="2026-10-31-h200-p600k",
         closed_pull="h200p600k_stageC_e0b_171696xx_pulled_20261031-092822"),
]
RESCUE_PULL = "rescue_1716896x_pulled_20261031-070502"
RESCUE = [dict(cell="standard", label="sglang-fcfs-r1-rescue", rates=[1.35, 1.65]),
          dict(cell="own_pool", label="sglang-fcfs-r1-rescue-native", rates=[4.0])]
FORBIDDEN = ("recover", "bracket", "life", "trace", "sp8k", "fine", "sat", "seeds", "capt", "cellb", "32b")


def rel(p) -> str:
    return os.path.relpath(str(p), str(REPO)).replace("\\", "/")


def guard(path: str):
    low = rel(path).lower()
    for w in FORBIDDEN:
        if f"/{w}" in low or low.startswith(w):
            raise SystemExit(f"refusing a path outside the plan: {path}")


def quantile(xs, q):
    """BASE's quantile (base_common.quantile): linear interpolation that keeps +inf; None for an empty sample."""
    v = sorted(float(x) for x in xs)
    if not v:
        return None
    h = (len(v) - 1) * q
    lo, hi = int(math.floor(h)), int(math.ceil(h))
    a, b = v[lo], v[hi]
    if lo == hi:
        return a
    if math.isinf(a) or math.isinf(b):
        return math.inf
    return a + (h - lo) * (b - a)


def find_runs(pull_globs, label, sub="agentload_e2_burst"):
    out = []
    for g in pull_globs:
        for pull in sorted(glob.glob(str(NOVA / g))):
            guard(pull)
            for mp in sorted(glob.glob(os.path.join(pull, "**", sub, "*", "meta.json"), recursive=True)):
                guard(mp)
                m = json.loads(Path(mp).read_text())
                if m.get("engine_label") == label:
                    out.append((Path(mp).parent, m))
    return out


# ------------------------------------------------------------------ engine histograms (BASE M3, report only)
def _le(labels):
    import re
    m = re.search(r'le="([^"]+)"', str(labels))
    if not m:
        return None
    return math.inf if m.group(1) in ("+Inf", "Inf", "inf") else float(m.group(1))


def _prom_buckets(path: Path, name: str) -> pd.Series:
    """Cumulative bucket counts of one histogram in a Prometheus text snapshot, summed over label sets, indexed by le."""
    acc = {}
    if not path.is_file():
        return pd.Series(dtype=float)
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith(name + "{"):
                continue
            lab, val = line.rsplit(" ", 1)
            le = _le(lab)
            if le is not None:
                acc[le] = acc.get(le, 0.0) + float(val)
    return pd.Series(acc, dtype=float).sort_index()


def engine_hists(run_dir: Path, prefix: str):
    """DEPARTURE D6 (found when the code first ran): the per-scrape metrics.csv carries no TTFT or ITL histogram, so BASE's
    window [first scrape >= 1,200 s, last <= 8,700 s] cannot be read. The histograms exist only in the snapshots
    metrics_first.txt (run start) and metrics_last.txt (run end): counts are last minus first, i.e. the WHOLE RUN, burst
    and before-burst included. Each quantile is the upper bound of the bucket it falls in (BASE histogram_quantiles)."""
    names = {f"{prefix}:time_to_first_token_seconds_bucket": "ttft", f"{prefix}:inter_token_latency_seconds_bucket": "itl"}
    out = {}
    for nm, key in names.items():
        c1 = _prom_buckets(run_dir / "metrics_last.txt", nm)
        c0 = _prom_buckets(run_dir / "metrics_first.txt", nm)
        if len(c1) == 0:
            out[key] = {"available": False}
            continue
        if True:
            cum = (c1 - c0.reindex(c1.index).fillna(0.0)).sort_index()
        total = float(cum.iloc[-1]) if len(cum) else 0.0
        r = {"available": True, "n": total}
        for q in (0.5, 0.95, 0.99):
            k = next((le for le, v in cum.items() if total > 0 and v >= q * total), None)
            r[f"p{int(round(q * 100))}"] = None if k is None else float(k)
        out[key] = r
    return out


# ------------------------------------------------------------------ one run
def measure(run_dir: Path, meta: dict, cell: str, want_hist: bool = True) -> dict:
    cfg = yaml.safe_load((run_dir / "config_effective.yaml").read_text())
    req = pd.read_csv(run_dir / "requests.csv", low_memory=False)
    ses = pd.read_csv(run_dir / "sessions.csv")
    plan = pd.read_csv(run_dir / "plan.csv")
    arr = cfg.get("arrivals") or {}
    gate = cfg.get("gate") or {}
    arm = str(meta.get("arm") or (cfg.get("meta") or {}).get("arm") or "")
    burst = arr.get("burst")
    gmode = meta.get("gate_mode") or gate.get("mode") or "static"
    derived = "rescue" if gmode == "rescue" else ("noburst" if not burst else
                                                 ("capped" if (meta.get("gate_n_cap_resolved") is not None or gate.get("n_cap") is not None) else "burst"))
    if arm != derived:
        raise SystemExit(f"arm mismatch {run_dir}: meta {arm}, derived {derived}")
    rate = round(float(meta["resolved_rate_sessions_per_s"]) / float(meta["lambda_ref_resolved"]), 2)
    row = dict(cell=cell, rate=rate, arm=arm, seed=int(meta["seeds"][0]), run_dir=rel(run_dir), label=meta.get("engine_label"),
               job=str((meta.get("slurm_env") or {}).get("SLURM_JOB_ID") or ""), status=meta.get("status"),
               duration_s=meta.get("duration_s_configured"), hardware=meta.get("hardware"))
    for c in ("latency_s", "sched_delay_s", "t_complete", "completion_tokens", "prompt_tokens", "cached_tokens"):
        req[c] = pd.to_numeric(req[c], errors="coerce")
    pause = pd.to_numeric(req["pause_s"], errors="coerce").fillna(0.0) if "pause_s" in req.columns else 0.0   # D2
    req["turn_lat"] = req["latency_s"] + req["sched_delay_s"].fillna(0.0) + pause
    ok = req[req["status"] == "ok"]
    row["cached_reported"] = bool(req["cached_tokens"].notna().any())
    row["n_rejected"] = int((ses["status"] == "rejected").sum())
    tool = dict(zip(plan["sid"].astype(int), plan["tool_time_total_s"].astype(float)))
    t1 = ok[ok["turn"] == 1].groupby("sid")["t_complete"].min()
    ses = ses.copy()
    ses["completed"] = ses["status"] == "completed"
    ses["service_s"] = np.where(ses["completed"], ses["t_end"] - ses["arrival_s"] - ses["sid"].map(tool), np.nan)
    ses["first_resp_s"] = ses["sid"].map(t1) - ses["arrival_s"]
    ses["first_resp_s"] = ses["first_resp_s"].fillna(math.inf)          # censored: no ok turn-1 response
    ses["gate_wait_s"] = pd.to_numeric(ses.get("gate_wait_s"), errors="coerce").fillna(0.0)
    row["missing_tool"] = int((ses["completed"] & ses["service_s"].isna()).sum())
    # end-state check: follow-up hit fraction over [5,700, 8,700) s
    e = ok[(ok["t_complete"] >= END_HIT[0]) & (ok["t_complete"] < END_HIT[1]) & (ok["turn"] >= 2)]
    pr = e["prompt_tokens"].where(e["prompt_tokens"].notna(), pd.to_numeric(e["prompt_tokens_client"], errors="coerce"))
    row["end_hit_followup"] = float(((e["cached_tokens"].fillna(0) / pr) > HIT_THR).mean()) if len(e) else float("nan")
    row["end_n_followup"] = int(len(e))
    # tokens/s by completion time (D5)
    for k, (a, b) in TOK_WINDOWS.items():
        s = ok[(ok["t_complete"] >= a) & (ok["t_complete"] < b)]
        prm = s["prompt_tokens"].where(s["prompt_tokens"].notna(), pd.to_numeric(s["prompt_tokens_client"], errors="coerce"))
        row[f"out_tok_s_{k}"] = float(s["completion_tokens"].sum()) / (b - a)
        row[f"unc_tok_s_{k}"] = float((prm - s["cached_tokens"].fillna(0)).sum()) / (b - a)
        row[f"turns_s_{k}"] = len(s) / (b - a)
    sesrows = ses[["sid", "origin", "arrival_s", "status", "completed", "service_s", "first_resp_s", "gate_wait_s"]].copy()
    arrival = dict(zip(ses["sid"], ses["arrival_s"]))
    turns = pd.DataFrame({"arrival_s": ok["sid"].map(arrival), "turn_lat": ok["turn_lat"], "origin": ok["origin"]}).dropna()
    base_plan = plan[plan["origin"] == "base"][["arrival_s", "n_turns", "tool_time_total_s"]].sort_values("arrival_s").to_numpy()
    if want_hist:
        h = engine_hists(run_dir, "vllm" if str(meta.get("engine_label", "")).startswith("vllm") else "sglang")
        for key in ("ttft", "itl"):
            for q in ("p50", "p95", "p99"):
                row[f"eng_{key}_{q}"] = h[key].get(q) if h[key].get("available") else None
            row[f"eng_{key}_n"] = h[key].get("n") if h[key].get("available") else None
    return row, sesrows, turns, base_plan


def window(row, ses, turns, w, B, tag, origin=None):
    t0, t1 = w
    s = ses[(ses["arrival_s"] >= t0) & (ses["arrival_s"] < t1)]
    tt = turns[(turns["arrival_s"] >= t0) & (turns["arrival_s"] < t1)]
    if origin:
        s = s[s["origin"] == origin]
        tt = tt[tt["origin"] == origin]
    n = len(s)
    comp = s[s["completed"]]
    good = int((comp["service_s"] <= B).sum())
    L = (t1 - t0) / 3600.0
    o = {f"{tag}_n": n, f"{tag}_M1": len(comp), f"{tag}_M1_share": len(comp) / n if n else None,
         f"{tag}_M1_per_h": len(comp) / L, f"{tag}_M2_good": good, f"{tag}_M2_per_h": good / L}
    if origin is None:
        fr = s["first_resp_s"].tolist()
        for q in (0.5, 0.95, 0.99):
            o[f"{tag}_fr_p{int(q * 100)}"] = quantile(fr, q)
            o[f"{tag}_turn_p{int(q * 100)}"] = quantile(tt["turn_lat"].tolist(), q)
        o[f"{tag}_fr_censored"] = int(np.isinf(s["first_resp_s"]).sum())
        gw = s["gate_wait_s"]
        o[f"{tag}_share_waited"] = float((gw > 0).mean()) if n else None
        o[f"{tag}_gate_p50"] = quantile(gw.tolist(), 0.5)
        o[f"{tag}_gate_p95"] = quantile(gw.tolist(), 0.95)
    else:
        # added 2026-11-30 after the check of the cost sentence (POST HOC): first-response percentiles over the shared
        # (origin) sessions only, so a burst run and its no-burst pair are compared on the same planned sessions.
        fr = s["first_resp_s"].tolist()
        for q in (0.5, 0.95):
            o[f"{tag}_fr_p{int(q * 100)}"] = quantile(fr, q)
        o[f"{tag}_fr_censored"] = int(np.isinf(s["first_resp_s"]).sum())
    row.update(o)


# ------------------------------------------------------------------ closed loop (PLAN Sec. 5)
def closed_loop():
    from analysis.closed import closed_point
    from analysis.load import load_run
    from analysis.params import load_params
    p = load_params(REPO / "configs" / "agentload_analysis.yaml")
    rows = []
    for c in CELLS:
        cal = json.loads((INPUTS / c["inputs"] / "calibration.json").read_text())
        mu = json.loads((INPUTS / c.get("mu_inputs", c["inputs"]) / "mu_curve.json").read_text())["cells"][c["label"]]
        reg = dict(zip(mu["n"], zip(mu["mu_sessions"], mu["hit_frac_followup"])))
        for d, m in find_runs([c["closed_pull"]], c["label"], sub="agentload_c_closed"):
            run = load_run(d)
            pt = closed_point(run, float(mu.get("warmup_s", 900.0)) if "warmup_s" in mu else 900.0, p)
            n = int(pt["n"])
            rows.append(dict(cell=c["cell"], n=n, run_dir=rel(d), job=str((m.get("slurm_env") or {}).get("SLURM_JOB_ID") or ""),
                             seed=pt["seed"], duration_s=m.get("duration_s_configured"), warmup_s=pt["warmup_s"],
                             measure_s=pt["measure_s"], sessions_completed=pt["sessions_completed"],
                             mu_sessions=pt["mu_sessions"], hit_frac_followup=pt["hit_frac_followup"],
                             cached_frac_tokens=pt["cached_frac_tokens"], aborted=pt["aborted"],
                             lambda_ref=cal["lambda_miss_turns_based"], mu_over_lref=pt["mu_sessions"] / cal["lambda_miss_turns_based"],
                             cap=c["cap"], reg_mu=reg.get(n, (None, None))[0], reg_hit=reg.get(n, (None, None))[1]))
    df = pd.DataFrame(rows).sort_values(["cell", "n"]).reset_index(drop=True)
    df["mu_matches_registered"] = (df["mu_sessions"] - df["reg_mu"]).abs() < 1e-9
    df["hit_matches_registered"] = (df["hit_frac_followup"] - df["reg_hit"]).abs() < 1e-9
    return df


# ------------------------------------------------------------------ main
def main() -> int:
    OUT.mkdir(exist_ok=True)
    runs, S, T, PLANS = [], {}, {}, {}
    manifest = {}
    for c in CELLS:
        found = find_runs(c["pulls"], c["label"])
        keep = [(d, m) for d, m in found if m.get("status") == "finished" and m.get("duration_s_configured") == 8700]
        manifest[c["cell"]] = dict(found=len(found), kept=len(keep))
        for d, m in keep:
            row, ses, turns, bp = measure(d, m, c["cell"])
            key = (c["cell"], row["rate"], row["seed"], row["arm"])
            if key in S:
                raise SystemExit(f"duplicate run {key}")
            runs.append(row); S[key], T[key], PLANS[key] = ses, turns, bp
        if len(keep) != 18:
            raise SystemExit(f"{c['cell']}: {len(keep)} runs, expected 18")
    for rc in RESCUE:
        found = find_runs([RESCUE_PULL], rc["label"])
        keep = [(d, m) for d, m in found if m.get("status") == "finished" and m.get("duration_s_configured") == 8700]
        manifest[rc["cell"] + "_rescue"] = dict(found=len(found), kept=len(keep))
        for d, m in keep:
            row, ses, turns, bp = measure(d, m, rc["cell"])
            key = (rc["cell"], row["rate"], row["seed"], row["arm"])
            runs.append(row); S[key], T[key], PLANS[key] = ses, turns, bp
        if len(keep) != 3 * len(rc["rates"]):
            raise SystemExit(f"rescue {rc['cell']}: {len(keep)} runs")
    df = pd.DataFrame(runs)

    # pairing: the Poisson (base) sessions' plan is the same in every variant of a (cell, rate, seed)
    pairing = []
    for (cell, rate, seed), g in df.groupby(["cell", "rate", "seed"]):
        ref = PLANS[(cell, rate, seed, "noburst")]
        for a in g["arm"]:
            x = PLANS[(cell, rate, seed, a)]
            pairing.append(dict(cell=cell, rate=rate, seed=seed, arm=a, n_base=len(x),
                                same_as_noburst=bool(x.shape == ref.shape and np.allclose(x, ref, atol=1e-6))))
    pairing = pd.DataFrame(pairing)

    # B per (cell, rate): 2 x p95 of NOBURST's completed W1 service times pooled over its runs (computed first)
    Bs = {}
    for (cell, rate), g in df[df["arm"] == "noburst"].groupby(["cell", "rate"]):
        pool = []
        for seed in g["seed"]:
            s = S[(cell, rate, seed, "noburst")]
            s = s[(s["arrival_s"] >= W1[0]) & (s["arrival_s"] < W1[1]) & s["completed"]]
            pool += s["service_s"].dropna().tolist()
        Bs[(cell, rate)] = dict(B_s=B_FACTOR * quantile(pool, 0.95), n_noburst_runs=len(g), n_service_times=len(pool),
                                p95_s=quantile(pool, 0.95), p50_s=quantile(pool, 0.5))
    for i, r in df.iterrows():
        key = (r.cell, r.rate, r.seed, r.arm)
        B = Bs[(r.cell, r.rate)]["B_s"]
        row = {"B_s": B}
        window(row, S[key], T[key], W1, B, "W1")
        window(row, S[key], T[key], W0, B, "W0")
        window(row, S[key], T[key], W1, B, "W1base", origin="base")    # D4
        for k, v in row.items():
            df.loc[i, k] = v
    df = df.sort_values(["cell", "rate", "arm", "seed"]).reset_index(drop=True)
    df.to_csv(OUT / "per_run.csv", index=False)
    pairing.to_csv(OUT / "pairing.csv", index=False)
    pd.DataFrame([dict(cell=k[0], rate=k[1], **v) for k, v in Bs.items()]).to_csv(OUT / "latency_target_B.csv", index=False)

    # ---- per (cell, rate, arm) summary: median over seeds, min, max
    Q = ["W1_M1_per_h", "W1_M1_share", "W1_M2_per_h", "W0_M1_per_h", "W0_M2_per_h", "W1base_M1_per_h", "W1base_M2_per_h",
         "W1_fr_p50", "W1_fr_p95", "W1_fr_p99", "W0_fr_p50", "W0_fr_p95", "W0_fr_p99", "W1_turn_p50", "W1_turn_p95",
         "W1_turn_p99", "W1_fr_censored", "W1_share_waited", "W1_gate_p95", "out_tok_s_after", "out_tok_s_run",
         "unc_tok_s_after", "turns_s_after", "end_hit_followup", "eng_ttft_p50", "eng_ttft_p95", "eng_ttft_p99",
         "eng_itl_p50", "eng_itl_p99"]
    sm = []
    for (cell, rate, arm), g in df.groupby(["cell", "rate", "arm"]):
        row = dict(cell=cell, rate=rate, arm=arm, n_runs=len(g), seeds=" ".join(map(str, sorted(g.seed))),
                   B_s=float(g.B_s.iloc[0]))
        for q in Q:
            x = pd.to_numeric(g[q], errors="coerce").replace([None], np.nan).astype(float)
            row[q + "_med"] = float(np.median(np.sort(x))) if x.notna().all() else float("nan")
            row[q + "_min"] = float(x.min())
            row[q + "_max"] = float(x.max())
        sm.append(row)
    sm = pd.DataFrame(sm)
    sm.to_csv(OUT / "summary.csv", index=False)

    # ---- pairs (PLAN Sec. 4): the pair is the unit
    PM = {"M2_W1": "W1_M2_per_h", "M2_W1_base": "W1base_M2_per_h", "M1_W1": "W1_M1_per_h", "M1_W1_base": "W1base_M1_per_h",
          "M2_W0": "W0_M2_per_h", "eng_ttft_p50": "eng_ttft_p50", "eng_ttft_p99": "eng_ttft_p99",
          "out_tok_after": "out_tok_s_after", "unc_tok_after": "unc_tok_s_after",
          "fr_p50_W1": "W1_fr_p50", "fr_p95_W1": "W1_fr_p95", "fr_p99_W1": "W1_fr_p99",
          "fr_p50_W1_base": "W1base_fr_p50"}   # last entry added 2026-11-30 (shared sessions; post hoc)
    idx = df.set_index(["cell", "rate", "seed", "arm"])
    pr = []
    for (cell, rate, seed), g in df.groupby(["cell", "rate", "seed"]):
        arms = set(g.arm)
        for num, den in (("burst", "noburst"), ("capped", "noburst"), ("rescue", "noburst"), ("rescue", "burst")):
            if num in arms and den in arms:
                for mname, col in PM.items():
                    a, b = float(idx.loc[(cell, rate, seed, num), col]), float(idx.loc[(cell, rate, seed, den), col])
                    if a == 0 and b == 0 or (math.isinf(a) and math.isinf(b)):
                        r = 1.0
                    elif b == 0:
                        r = math.inf
                    else:
                        r = a / b
                    pr.append(dict(cell=cell, rate=rate, seed=seed, pair=f"{num}/{den}", metric=mname, num=a, den=b, ratio=r))
    pr = pd.DataFrame(pr)
    pr.to_csv(OUT / "pairs.csv", index=False)
    ps = []
    for (pair, metric), g in pr.groupby(["pair", "metric"]):
        rr = g["ratio"].to_numpy(float)
        bys = g.groupby("seed")["ratio"].median()
        ps.append(dict(pair=pair, metric=metric, n_pairs=len(g), n_seed_values=g.seed.nunique(),
                       seeds=" ".join(map(str, sorted(g.seed.unique()))), median=float(np.median(rr)),
                       min=float(rr.min()), max=float(rr.max()), n_below_1=int((rr < 1).sum()), n_above_1=int((rr > 1).sum()),
                       n_equal_1=int((rr == 1).sum()), seed_medians=" ".join(f"{s}:{v:.4g}" for s, v in bys.items())))
    ps = pd.DataFrame(ps)
    ps.to_csv(OUT / "pairs_summary.csv", index=False)

    # ---- closed loop
    cl = closed_loop()
    cl.to_csv(OUT / "closed_loop.csv", index=False)
    cls = []
    for cell, g in cl.groupby("cell"):
        g = g.sort_values("n")
        kept = g[g.hit_frac_followup >= 0.9]
        lost = g[g.hit_frac_followup < 0.5]
        peak = g.loc[g.mu_sessions.idxmax()]
        cap = int(g.cap.iloc[0])
        atcap = g[g.n == cap]
        cls.append(dict(cell=cell, n_grid=" ".join(map(str, g.n)), n_runs=len(g), seeds=" ".join(map(str, sorted(g.seed.unique()))),
                        duration_s=float(g.duration_s.iloc[0]), measure_s=float(g.measure_s.iloc[0]),
                        largest_n_hit_ge_0p9=int(kept.n.max()) if len(kept) else None,
                        smallest_n_hit_lt_0p5=int(lost.n.min()) if len(lost) else None,
                        n_peak=int(peak.n), mu_peak=float(peak.mu_sessions), mu_peak_over_lref=float(peak.mu_over_lref),
                        cap=cap, hit_at_cap=float(atcap.hit_frac_followup.iloc[0]) if len(atcap) else None,
                        mu_at_cap_over_lref=float(atcap.mu_over_lref.iloc[0]) if len(atcap) else None,
                        mu_at_300_over_lref=float(g[g.n == 300].mu_over_lref.iloc[0]) if (g.n == 300).any() else None,
                        min_mu_over_lref=float(g.mu_over_lref.min()), n_at_min_mu=int(g.loc[g.mu_sessions.idxmin()].n),
                        all_match_registered=bool(g.mu_matches_registered.all() and g.hit_matches_registered.all())))
    cls = pd.DataFrame(cls)
    cls.to_csv(OUT / "closed_loop_summary.csv", index=False)

    manifest.update(n_runs=len(df), pairing_failures=int((~pairing.same_as_noburst).sum()),
                    rejected_total=int(df.n_rejected.sum()), missing_tool_total=int(df.missing_tool.sum()),
                    cached_reported_all=bool(df.cached_reported.all()), closed_runs=len(cl),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    plan_sha256=hashlib.sha256((OP / "PLAN_OPERATOR.md").read_bytes()).hexdigest(),
                    base_definitions="base-reg/paper_icml/base_2026-11-30/PLAN_BASE.md sha256 f6090184ee52be79a9eb5f71611e2ba2e673f35a80e0e34fbf879177ffe630a8; "
                                     "score/base_measure.py sha256 8e61adbb0bae4987e45081c53dd98e2529c6d9340b3409cbbdb1d9581fe48185 (uncommitted)",
                    jobs=sorted(set(df.job)), closed_jobs=sorted(set(cl.job)))
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("jobs", "closed_jobs")}, indent=1, default=str))
    print(ps.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(cls.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

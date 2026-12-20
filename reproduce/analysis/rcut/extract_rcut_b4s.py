"""Repeatable metric extractor and offline verifier for B4-S SWE-bench Verified rate cuts (12 A40 runs)."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
PER_RUN_CSV = HERE / "rcut_b4s_per_run.csv"
SUMMARY_JSON = HERE / "rcut_b4s_summary.json"

T_END = 39600.0
T_CUT = 2400.0
BIN = 60.0
FU_MIN = 5
HIT_THR = 0.5
HIT80 = 0.8
SLOPE_W = (3000.0, 39600.0)
SLOPE_THR = 0.0005


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson binomial interval via bisection (stdlib only)."""
    if k <= 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (a + b)
            cdf_ge = sum(math.comb(n, i) * (mid**i) * ((1.0 - mid) ** (n - i)) for i in range(k, n + 1))
            if cdf_ge < alpha / 2.0:
                a = mid
            else:
                b = mid
        lo = 0.5 * (a + b)
    if k >= n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (a + b)
            cdf_le = sum(math.comb(n, i) * (mid**i) * ((1.0 - mid) ** (n - i)) for i in range(0, k + 1))
            if cdf_le < alpha / 2.0:
                b = mid
            else:
                a = mid
        hi = 0.5 * (a + b)
    return round(lo, 4), round(hi, 4)


def backlog_slope(st, en, t0: float, t1: float, bin_s: int = 10) -> float:
    import numpy as np

    st, en = np.sort(st), np.sort(en)
    tt = np.arange(t0, t1, 1.0)
    n = np.searchsorted(st, tt, side="right") - np.searchsorted(en, tt, side="right")
    nb = int(len(tt) // bin_s)
    means = n[: nb * bin_s].reshape(nb, bin_s).mean(axis=1)
    centres = t0 + bin_s * (np.arange(nb) + 0.5)
    return float(np.polyfit(centres, means, 1)[0])


def t_empty_obs(d: Path) -> Optional[float]:
    for name in ("metrics.csv", "metrics.csv.gz"):
        src = d / name
        if src.is_file() and src.stat().st_size > 0:
            break
    else:
        return None
    q: Dict[float, float] = {}
    opener = (lambda p: gzip.open(p, "rt", newline="")) if src.suffix == ".gz" else (lambda p: open(p, newline=""))
    with opener(src) as fh:
        rd = csv.reader(fh)
        hdr = next(rd)
        it, im, iv = hdr.index("t_s"), hdr.index("name"), hdr.index("value")
        for row in rd:
            if row[im] != "sglang:num_queue_reqs":
                continue
            ts = float(row[it])
            if ts < T_CUT - 1e-9:
                continue
            q[ts] = q.get(ts, 0.0) + float(row[iv])
    for ts in sorted(q):
        if q[ts] == 0.0:
            return round(ts, 3)
    return None


def extract_run(rdir: Path) -> Dict[str, Any]:
    import numpy as np
    import pandas as pd

    meta = json.loads((rdir / "meta.json").read_text(encoding="utf-8"))
    rq = pd.read_csv(rdir / "requests.csv", low_memory=False)
    ses = pd.read_csv(rdir / "sessions.csv", low_memory=False)
    for c in ("t_send", "t_complete", "prompt_tokens", "prompt_tokens_client", "cached_tokens", "turn"):
        rq[c] = pd.to_numeric(rq[c], errors="coerce")
    for c in ("arrival_s", "t_end"):
        ses[c] = pd.to_numeric(ses[c], errors="coerce")

    run_name = rdir.parent.name
    parts = run_name.split("-")
    lvl_code = parts[1]
    level = {"060": 0.60, "070": 0.70, "115": 1.15}[lvl_code]
    seed = int((meta.get("seeds") or [int(parts[2][1:])])[0])
    t_end_run = float((meta.get("outcome") or {}).get("t_end_s") or np.nanmax(rq["t_complete"]))

    ok = rq[rq["status"] == "ok"]
    prompt = ok["prompt_tokens"].where(ok["prompt_tokens"].notna(), ok["prompt_tokens_client"]).to_numpy(float)
    cached = ok["cached_tokens"].fillna(0.0).to_numpy(float)
    hit = np.where(prompt > 0, cached / np.where(prompt > 0, prompt, 1.0), np.nan) > HIT_THR
    tc = ok["t_complete"].to_numpy(float)
    fu = ok["turn"].to_numpy(float) >= 2
    o = np.argsort(tc[fu], kind="stable")
    fu_t, fu_h = tc[fu][o], hit[fu][o]
    fu_cs = np.concatenate([[0], np.cumsum(fu_h)])

    def fu_hit(a: float, b: float) -> tuple[float, int]:
        lo = int(np.searchsorted(fu_t, a, side="left"))
        hi = int(np.searchsorted(fu_t, b, side="left"))
        n = hi - lo
        return (float("nan"), 0) if n <= 0 else (float((fu_cs[hi] - fu_cs[lo]) / n), n)

    def all_hit(a: float, b: float) -> Optional[float]:
        sel = (tc >= a) & (tc < b)
        return None if int(sel.sum()) == 0 else round(float(hit[sel].mean()), 4)

    countable = []
    for k in range(int(round(T_END / BIN))):
        h, n = fu_hit(k * BIN, (k + 1) * BIN)
        if n >= FU_MIN:
            countable.append((k * BIN, h))
    t_hit80 = None
    for i, (a, h) in enumerate(countable):
        if a < T_CUT - 1e-9 or a > T_END - BIN + 1e-9 or not h >= HIT80:
            continue
        nxt = countable[i + 1 : i + 4]
        if len(nxt) == 3 and sum(1 for _, hh in nxt if hh >= HIT80) >= 2:
            t_hit80 = round(float(a), 1)
            break

    pre_h, _ = fu_hit(2100.0, 2400.0)
    st_r = np.sort(rq["t_send"].dropna().to_numpy(float))
    en_r = np.sort(rq["t_complete"].fillna(np.inf).to_numpy(float))
    out2400 = int(np.searchsorted(st_r, T_CUT, side="right") - np.searchsorted(en_r, T_CUT, side="right"))
    tt_end = np.arange(T_END - 300.0, T_END, 1.0)
    out_end = round(float((np.searchsorted(st_r, tt_end, side="right") - np.searchsorted(en_r, tt_end, side="right")).mean()), 2)

    st_s = ses["arrival_s"].dropna().to_numpy(float)
    en_s = ses["t_end"].fillna(np.inf).to_numpy(float)
    ses2400 = int(np.searchsorted(np.sort(st_s), T_CUT, side="right") - np.searchsorted(np.sort(en_s), T_CUT, side="right"))
    slope = round(backlog_slope(st_s, en_s, *SLOPE_W), 6)

    hit_end = all_hit(T_END - 300.0, T_END + 1e-9)
    hit_eval = all_hit(36600.0, 39600.0)
    recovered = (hit_end is not None) and (hit_end > 0.8) and (out_end < 20.0)
    hits_back = bool(recovered or t_hit80 is not None)
    if hits_back or slope < -SLOPE_THR:
        drift_cls = "BELOW"
    elif (not hits_back) and slope > SLOPE_THR:
        drift_cls = "ABOVE"
    else:
        drift_cls = "UNDECIDED"

    t_emp = t_empty_obs(rdir)
    return dict(
        run_name=run_name,
        level=level,
        seed=seed,
        t_end_s=round(t_end_run, 2),
        pre_fu_hit=round(float(pre_h), 4),
        out_at_2400=out2400,
        sessions_at_2400=ses2400,
        slope_sessions_per_s=slope,
        t_empty_s=t_emp,
        t_hit80_s=t_hit80,
        post_cut_hit_h=None if t_hit80 is None else round((t_hit80 - T_CUT) / 3600.0, 2),
        empty_to_hit_s=None if (t_emp is None or t_hit80 is None) else round(t_hit80 - t_emp, 1),
        hit_eval_36600_39600=hit_eval,
        hit_end_300s=hit_end,
        out_end_300s=out_end,
        hits_back=hits_back,
        drift_class=drift_cls,
    )


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    rows = sorted(rows, key=lambda r: (float(r["level"]), int(r["seed"])))
    if len(rows) != 12:
        raise ValueError(f"Expected 12 B4-S runs, got {len(rows)}")
    levels_out: Dict[str, Any] = {}
    all_hit_h: List[float] = []
    all_lag_s: List[float] = []
    for code, lvl in [("060", 0.60), ("070", 0.70), ("115", 1.15)]:
        sub = [r for r in rows if abs(float(r["level"]) - lvl) < 1e-6]
        n = len(sub)
        n_below = sum(1 for r in sub if r["drift_class"] == "BELOW")
        n_above = sum(1 for r in sub if r["drift_class"] == "ABOVE")
        n_hits = sum(1 for r in sub if str(r["hits_back"]).lower() in ("true", "1"))
        slopes = [float(r["slope_sessions_per_s"]) for r in sub]
        hit_hs = [float(r["post_cut_hit_h"]) for r in sub if r["post_cut_hit_h"] not in (None, "")]
        lags = [float(r["empty_to_hit_s"]) for r in sub if r["empty_to_hit_s"] not in (None, "")]
        all_hit_h.extend(hit_hs)
        all_lag_s.extend(lags)
        levels_out[code] = dict(
            level=lvl,
            n_runs=n,
            n_below=n_below,
            below_ci=list(clopper_pearson(n_below, n)),
            n_above=n_above,
            above_ci=list(clopper_pearson(n_above, n)),
            n_hits_back=n_hits,
            hits_ci=list(clopper_pearson(n_hits, n)),
            slope_min=round(min(slopes), 6),
            slope_max=round(max(slopes), 6),
            post_cut_hit_h_min=round(min(hit_hs), 2) if hit_hs else None,
            post_cut_hit_h_max=round(max(hit_hs), 2) if hit_hs else None,
        )
    return dict(
        experiment="B4-S_SWEbench_Verified_A40_300k_rate_cuts",
        platform="SGLang 0.5.22, Qwen2.5-7B-Instruct, 48 GB A40, 300,000-token KV pool",
        horizon_s=int(T_END),
        horizon_h=11,
        cut_time_s=int(T_CUT),
        n_total_runs=len(rows),
        n_seeds_per_level=4,
        recovered_total=len(all_hit_h),
        post_cut_hit_h_min=round(min(all_hit_h), 2),
        post_cut_hit_h_max=round(max(all_hit_h), 2),
        empty_to_hit_s_min=round(min(all_lag_s), 1),
        empty_to_hit_s_max=round(max(all_lag_s), 1),
        levels=levels_out,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta-root", type=Path, default=None, help="Directory holding runs_25358180..25358186")
    ap.add_argument("--check", action="store_true", help="Verify summary JSON against per-run CSV offline")
    args = ap.parse_args()

    if args.check:
        with PER_RUN_CSV.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        expected = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        actual = summarize(rows)
        if actual != expected:
            raise SystemExit(f"B4-S summary mismatch:\nactual={actual}\nexpected={expected}")
        print("B4-S SWE-bench rate-cut summary matches per-run records (12 runs verified).")
        return

    if args.delta_root is None:
        raise SystemExit("Pass --delta-root /path/to/records or --check")

    rows: List[Dict[str, Any]] = []
    for rdir in sorted(args.delta_root.glob("runs_*/RC-*/*")):
        if (rdir / "meta.json").is_file():
            rows.append(extract_run(rdir))
    rows.sort(key=lambda r: (float(r["level"]), int(r["seed"])))
    summary = summarize(rows)

    HERE.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with PER_RUN_CSV.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

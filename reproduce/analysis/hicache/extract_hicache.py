"""Repeatable metric extractor and stdlib-only offline verifier for the 32-run paired HiCache vs. GPU-only matrix."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
PER_RUN_CSV = HERE / "hicache_per_run.csv"
SUMMARY_JSON = HERE / "hicache_summary.json"

CELL_MAP = {
    "T1S-NB": ("gpu_300k", "NB"),
    "GPU-B60": ("gpu_300k", "B60"),
    "T1S-B1": ("gpu_300k", "B200"),
    "GPU-CAP24": ("gpu_300k", "CAP24"),
    "HC-NB": ("hicache_32gib", "NB"),
    "HC-B60": ("hicache_32gib", "B60"),
    "HC-B200": ("hicache_32gib", "B200"),
    "HC-CAP24": ("hicache_32gib", "CAP24"),
}
SEEDS = (1510, 1511, 1512, 1513)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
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


def extract_run(rdir: Path, tier: str, cond: str, seed: int) -> Dict[str, Any]:
    import numpy as np
    import pandas as pd

    meta = json.loads((rdir / "meta.json").read_text(encoding="utf-8"))
    rq = pd.read_csv(rdir / "requests.csv", low_memory=False)
    ses = pd.read_csv(rdir / "sessions.csv", low_memory=False)
    for c in ("t_send", "t_complete", "prompt_tokens", "prompt_tokens_client", "cached_tokens", "turn"):
        rq[c] = pd.to_numeric(rq[c], errors="coerce")
    for c in ("arrival_s", "t_end", "t_admit", "gate_wait_s"):
        if c in ses.columns:
            ses[c] = pd.to_numeric(ses[c], errors="coerce")

    t_end = float((meta.get("outcome") or {}).get("t_end_s") or np.nanmax(rq["t_complete"]))
    ok = rq[rq["status"] == "ok"]
    prompt = ok["prompt_tokens"].where(ok["prompt_tokens"].notna(), ok["prompt_tokens_client"]).to_numpy(float)
    cached = ok["cached_tokens"].fillna(0.0).to_numpy(float)
    hit = np.where(prompt > 0, cached / np.where(prompt > 0, prompt, 1.0), np.nan) > 0.5
    tc = ok["t_complete"].to_numpy(float)
    fu = ok["turn"].to_numpy(float) >= 2

    end_fu = fu & (tc >= t_end - 300.0) & (tc <= t_end + 1e-9)
    fu_hit_end = round(float(hit[end_fu].mean()), 4) if int(end_fu.sum()) > 0 else 0.0

    win_req = (tc >= 3000.0) & (tc < 7000.0)
    uncached_per_req = round(float((prompt[win_req] - cached[win_req]).mean()), 1) if int(win_req.sum()) > 0 else 0.0

    st_r = np.sort(rq["t_send"].dropna().to_numpy(float))
    en_r = np.sort(rq["t_complete"].fillna(np.inf).to_numpy(float))
    tt_end = np.arange(max(0.0, t_end - 300.0), t_end, 1.0)
    out_end = round(float((np.searchsorted(st_r, tt_end, side="right") - np.searchsorted(en_r, tt_end, side="right")).mean()), 2)

    st_s = np.sort(ses["arrival_s"].dropna().to_numpy(float))
    en_s = np.sort(ses["t_end"].fillna(np.inf).to_numpy(float))
    tt_sl = np.arange(3000.0, 8700.0, 1.0)
    n_sl = np.searchsorted(st_s, tt_sl, side="right") - np.searchsorted(en_s, tt_sl, side="right")
    nb = len(tt_sl) // 10
    means = n_sl[: nb * 10].reshape(nb, 10).mean(axis=1)
    centres = 3000.0 + 10.0 * (np.arange(nb) + 0.5)
    slope = round(float(np.polyfit(centres, means, 1)[0]), 6)

    # Arrival-clocked latency for base sessions arriving in [3000, 7000) s (gate wait included)
    if "origin" in ses.columns:
        base_ses = ses[(ses["origin"] != "burst") & (ses["arrival_s"] >= 3000.0) & (ses["arrival_s"] < 7000.0)]
    else:
        base_ses = ses[(ses["arrival_s"] >= 3000.0) & (ses["arrival_s"] < 7000.0)]
    arr = base_ses["arrival_s"].to_numpy(float)
    tend = base_ses["t_end"].to_numpy(float)
    fin_mask = np.isfinite(tend)
    fin_frac = round(float(fin_mask.mean()), 4)
    lower = np.sort(np.where(fin_mask, tend - arr, np.maximum(0.0, t_end - arr)))
    upper = np.sort(np.where(fin_mask, tend - arr, np.inf))
    n_w = len(lower)
    med_lo = round(float(np.median(lower)), 2)
    med_hi: Optional[float] = round(float(np.median(upper)), 2) if math.isfinite(float(np.median(upper))) else None
    idx95 = max(0, math.ceil(0.95 * n_w) - 1)
    p95_lo = round(float(lower[idx95]), 2)
    p95_hi: Optional[float] = round(float(upper[idx95]), 2) if math.isfinite(float(upper[idx95])) else None

    gw = base_ses["gate_wait_s"].fillna(0.0).to_numpy(float) if "gate_wait_s" in base_ses.columns else np.zeros(n_w)
    waited_mask = gw > 1.0
    wait_pct = round(100.0 * float(waited_mask.mean()), 2)
    wait_med = round(float(np.median(gw[waited_mask])), 2) if int(waited_mask.sum()) > 0 else 0.0

    high_hit = bool(fu_hit_end > 0.80 and out_end < 20.0)
    return dict(
        tier=tier,
        condition=cond,
        seed=seed,
        t_end_s=round(t_end, 2),
        fu_hit_end=fu_hit_end,
        out_end=out_end,
        high_hit_state=high_hit,
        slope_sessions_per_s=slope,
        uncached_tok_per_req=uncached_per_req,
        n_base_window=n_w,
        completed_frac=fin_frac,
        med_lat_lower_s=med_lo,
        med_lat_upper_s="" if med_hi is None else med_hi,
        p95_lat_lower_s=p95_lo,
        p95_lat_upper_s="" if p95_hi is None else p95_hi,
        gate_wait_gt1s_pct=wait_pct,
        gate_wait_gt1s_med_s=wait_med,
    )


def _opt_float(v: Any) -> Optional[float]:
    if v in (None, ""):
        return None
    return float(v)


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(rows) != 32:
        raise ValueError(f"Expected 32 paired HiCache/GPU rows, got {len(rows)}")
    cells: Dict[str, Any] = {}
    for tier in ("gpu_300k", "hicache_32gib"):
        for cond in ("NB", "B60", "B200", "CAP24"):
            sub = sorted(
                (r for r in rows if r["tier"] == tier and r["condition"] == cond),
                key=lambda r: int(r["seed"]),
            )
            if [int(r["seed"]) for r in sub] != list(SEEDS):
                raise ValueError(f"Missing seeds for {tier}/{cond}")
            n = len(sub)
            k_hi = sum(1 for r in sub if str(r["high_hit_state"]).lower() in ("true", "1"))
            med_los = [float(r["med_lat_lower_s"]) for r in sub]
            med_his = [_opt_float(r["med_lat_upper_s"]) for r in sub]
            p95_los = [float(r["p95_lat_lower_s"]) for r in sub]
            p95_his = [_opt_float(r["p95_lat_upper_s"]) for r in sub]
            cells[f"{tier}_{cond}"] = dict(
                tier=tier,
                condition=cond,
                n_seeds=n,
                n_high_hit=k_hi,
                high_hit_ci=list(clopper_pearson(k_hi, n)),
                fu_hit_end_median=round(median(float(r["fu_hit_end"]) for r in sub), 4),
                out_end_median=round(median(float(r["out_end"]) for r in sub), 2),
                slope_median=round(median(float(r["slope_sessions_per_s"]) for r in sub), 6),
                uncached_tok_per_req_median=round(median(float(r["uncached_tok_per_req"]) for r in sub), 1),
                completed_frac_median=round(median(float(r["completed_frac"]) for r in sub), 4),
                med_lat_lower_median_s=round(median(med_los), 2),
                med_lat_upper_median_s=None if any(v is None for v in med_his) else round(median(v for v in med_his if v is not None), 2),
                p95_lat_lower_median_s=round(median(p95_los), 2),
                p95_lat_upper_median_s=None if any(v is None for v in p95_his) else round(median(v for v in p95_his if v is not None), 2),
                gate_wait_gt1s_pct_median=round(median(float(r["gate_wait_gt1s_pct"]) for r in sub), 2),
                gate_wait_gt1s_med_s_median=round(median(float(r["gate_wait_gt1s_med_s"]) for r in sub), 2),
            )
    return dict(
        experiment="HiCache_32GiB_HostDRAM_vs_GPUonly_300k_A40_paired_2x4",
        platform="SGLang 0.5.22, Qwen2.5-7B-Instruct, 48 GB A40, 300,000 GPU KV tokens (+ 32 GiB Host-DRAM L2 in HiCache tier)",
        rate_mult=1.65,
        duration_s=8700,
        n_total_runs=32,
        seeds=list(SEEDS),
        cells=cells,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta-root", type=Path, default=None, help="Directory holding runs_* folders")
    ap.add_argument("--check", action="store_true", help="Verify summary JSON against per-run CSV offline")
    args = ap.parse_args()

    if args.check:
        with PER_RUN_CSV.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        expected = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        actual = summarize(rows)
        if actual != expected:
            raise SystemExit(f"HiCache summary mismatch:\nactual={actual}\nexpected={expected}")
        print("HiCache 32-run paired summary matches per-run records.")
        return

    if args.delta_root is None:
        raise SystemExit("Pass --delta-root /path/to/records or --check")

    found: Dict[tuple[str, str, int], Path] = {}
    for rdir in sorted(args.delta_root.glob("runs_*/*/*")):
        if not (rdir / "meta.json").is_file():
            continue
        rname = rdir.parent.name
        if "-s" not in rname:
            continue
        stem, seed_part = rname.rsplit("-s", 1)
        if stem not in CELL_MAP or not seed_part.isdigit():
            continue
        seed = int(seed_part)
        if seed not in SEEDS:
            continue
        tier, cond = CELL_MAP[stem]
        found[(tier, cond, seed)] = rdir

    rows: List[Dict[str, Any]] = []
    for tier in ("gpu_300k", "hicache_32gib"):
        for cond in ("NB", "B60", "B200", "CAP24"):
            for seed in SEEDS:
                key = (tier, cond, seed)
                if key not in found:
                    raise SystemExit(f"Missing run folder for {key}")
                rows.append(extract_run(found[key], tier, cond, seed))

    summary = summarize(rows)
    HERE.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with PER_RUN_CSV.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with SUMMARY_JSON.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

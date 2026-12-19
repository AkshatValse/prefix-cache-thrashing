"""Prepare data/trajectories_series.csv for fig_trajectories and record its sha256 in data/SOURCES.csv.

Reads:
  1. FLEET scored runs F-E4-s820..822 and F-EC4-s820..822 from fleet-reg FLEET_CRITERIA.json (100 s completion bins,
     follow-up turns >= 2 with status == "ok" and moved == 0, matching hit_frac_followup_nomoved of params.yaml).
  2. T8 TP4 Qwen2.5-32B runs t8_s1901..1904 (noburst, burst, rescue) from analysis_2026-11-30/t8_celle/t8_summary.json
     and t8celle_pulls (100 s completion bins, follow-up turns >= 2 with status == "ok").

Writes data/trajectories_series.csv (87 bins of 100 s over [0, 8,700) s per panel and series: median, min, max across
seeds/replicas) and updates data/SOURCES.csv idempotently.
"""
import csv
import hashlib
import json
import os
import subprocess
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
V4 = os.path.dirname(HERE)
WT = os.path.dirname(os.path.dirname(V4))
NRW = os.path.dirname(WT)

FLEET_JSON = os.path.join(os.environ.get("NV_FLEET", os.path.join(NRW, "fleet-reg")), "paper_icml", "fleet_2026-12-03", "score", "FLEET_CRITERIA.json")
FLEET_SHA = "a48a3a528c8c56d8ffdb7b62df85e04ad55c154502a9f1e16b3cad7cfe9e5da0"
T8_JSON = os.path.join(V4, "analysis_2026-11-30", "t8_celle", "t8_summary.json")
T8_SHA = "edb96c5f176952d6b3f78f463fe1b4c9f8d55fc98c115150381ed75de81f87a1"
T8_PULLS = os.environ.get("T8_PULLS", os.path.expanduser("~/delta_record_files/t8celle_pulls"))

BIN = 100.0
RUN_LEN = 8700.0
N_BINS = int(RUN_LEN / BIN)
HIT_THRESH = 0.5
MIN_FU = 5


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def bin_curve(df_fu):
    hit = (df_fu["cached_tokens"].to_numpy(dtype=float) / df_fu["prompt_tokens"].to_numpy(dtype=float)) > HIT_THRESH
    k = np.floor(df_fu["t_complete"].to_numpy(dtype=float) / BIN).astype(int)
    keep = (k >= 0) & (k < N_BINS)
    fn = np.bincount(k[keep], minlength=N_BINS).astype(float)
    fh = np.bincount(k[keep], weights=hit[keep].astype(float), minlength=N_BINS)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(fn >= MIN_FU, fh / fn, np.nan)


def summarize(curves):
    arr = np.vstack(curves)
    with np.errstate(all="ignore"):
        med = np.nanmedian(arr, axis=0)
        lo = np.nanmin(arr, axis=0)
        hi = np.nanmax(arr, axis=0)
    return med, lo, hi


def main():
    assert sha256(FLEET_JSON) == FLEET_SHA, "FLEET_CRITERIA.json sha256 mismatch"
    assert sha256(T8_JSON) == T8_SHA, "t8_summary.json sha256 mismatch"
    with open(FLEET_JSON, encoding="utf-8") as f:
        fs = json.load(f)
    with open(T8_JSON, encoding="utf-8") as f:
        ts = json.load(f)

    rows = []

    # Panel A: 4-replica A100 cluster (E4 vs EC4, target e0 vs peers e1..e3, seeds 820..822)
    for arm in ("E4", "EC4"):
        runs = sorted([r for r in fs["runs"] if r["arm"] == arm], key=lambda x: x["seed"])
        assert [r["seed"] for r in runs] == [820, 821, 822], arm
        e0_curves, peer_curves = [], []
        for r in runs:
            req = pd.read_csv(
                os.path.join(r["run_dir"], "requests.csv"),
                usecols=["turn", "status", "t_complete", "prompt_tokens", "cached_tokens", "engine", "moved"],
            )
            moved = pd.to_numeric(req["moved"], errors="coerce").fillna(0) == 1
            fu = req[(req["status"] == "ok") & (req["turn"] >= 2) & (~moved)]
            e0_curves.append(bin_curve(fu[fu["engine"] == "e0"]))
            for eng in ("e1", "e2", "e3"):
                peer_curves.append(bin_curve(fu[fu["engine"] == eng]))
        for grp, curves in (("e0", e0_curves), ("peers", peer_curves)):
            med, lo, hi = summarize(curves)
            for b in range(N_BINS):
                rows.append({
                    "panel": "fleet",
                    "series": f"{arm}_{grp}",
                    "bin_idx": b,
                    "t0_s": b * BIN,
                    "t_mid_s": b * BIN + 0.5 * BIN,
                    "n_trajectories": len(curves),
                    "fu_hit_median": "" if np.isnan(med[b]) else f"{med[b]:.6f}",
                    "fu_hit_min": "" if np.isnan(lo[b]) else f"{lo[b]:.6f}",
                    "fu_hit_max": "" if np.isnan(hi[b]) else f"{hi[b]:.6f}",
                })

    # Panel B: Four-GPU TP4 Qwen2.5-32B (noburst, burst, rescue, seeds 1901..1904)
    for arm in ("noburst", "burst", "rescue"):
        runs = sorted([r for r in ts["per_run_score"] if r["arm"] == arm], key=lambda x: x["seed"])
        assert [r["seed"] for r in runs] == [1901, 1902, 1903, 1904], arm
        curves = []
        for r in runs:
            sub = r["dir"].split("agentload_e2_burst/")[-1]
            rdir = os.path.join(T8_PULLS, f"t8_s{r['seed']}_{r['slurm_job']}", "agentload_e2_burst", sub)
            req = pd.read_csv(
                os.path.join(rdir, "requests.csv"),
                usecols=["turn", "status", "t_complete", "prompt_tokens", "cached_tokens"],
            )
            fu = req[(req["status"] == "ok") & (req["turn"] >= 2)]
            curves.append(bin_curve(fu))
        med, lo, hi = summarize(curves)
        for b in range(N_BINS):
            rows.append({
                "panel": "t8",
                "series": arm,
                "bin_idx": b,
                "t0_s": b * BIN,
                "t_mid_s": b * BIN + 0.5 * BIN,
                "n_trajectories": len(curves),
                "fu_hit_median": "" if np.isnan(med[b]) else f"{med[b]:.6f}",
                "fu_hit_min": "" if np.isnan(lo[b]) else f"{lo[b]:.6f}",
                "fu_hit_max": "" if np.isnan(hi[b]) else f"{hi[b]:.6f}",
            })

    out_name = "trajectories_series.csv"
    out_path = os.path.join(DATA, out_name)
    cols = ["panel", "series", "bin_idx", "t0_s", "t_mid_s", "n_trajectories", "fu_hit_median", "fu_hit_min", "fu_hit_max"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    f_sha = sha256(out_path)
    f_bytes = os.path.getsize(out_path)
    head = subprocess.run(["git", "-C", WT, "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()

    src_csv = os.path.join(DATA, "SOURCES.csv")
    src_df = pd.read_csv(src_csv, dtype=str).fillna("")
    src_df = src_df[src_df["file"] != out_name]
    new_row = pd.DataFrame([{
        "work_tree_head": head,
        "file": out_name,
        "made": "written by prep_fig_trajectories.py",
        "source": f"fleet-reg FLEET_CRITERIA.json ({FLEET_SHA[:8]}, F-E4/EC4 s820..822) and t8_summary.json ({T8_SHA[:8]}, t8 s1901..1904)",
        "sha256_source": T8_SHA,
        "sha256_file": f_sha,
        "bytes": str(f_bytes),
        "used_for": "fig_trajectories: 100 s follow-up hit trajectories for 4-replica fleet (a) and TP4 32B rescue (b)",
    }])
    src_df = pd.concat([src_df, new_row], ignore_index=True)
    src_df.to_csv(src_csv, index=False, lineterminator="\n")
    print(f"wrote {out_path} ({len(rows)} rows, {f_bytes} bytes, sha256={f_sha[:12]}) and updated SOURCES.csv")


if __name__ == "__main__":
    main()

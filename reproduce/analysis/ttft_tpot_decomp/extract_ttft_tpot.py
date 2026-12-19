import hashlib
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

TARGET_METRICS = {
    "sglang:time_to_first_token_seconds_sum",
    "sglang:time_to_first_token_seconds_count",
    "sglang:e2e_request_latency_seconds_sum",
    "sglang:e2e_request_latency_seconds_count",
    "sglang:request_time_per_output_token_seconds_sum",
    "sglang:request_time_per_output_token_seconds_count",
    "sglang:queue_time_seconds_sum",
    "sglang:queue_time_seconds_count",
    "sglang:per_stage_req_latency_seconds_sum",
    "sglang:evicted_tokens_total",
}


def extract_window_metrics(csv_path, t0, t1):
    df = pd.read_csv(csv_path, usecols=["t_s", "name", "labels", "value"])
    df = df[df["name"].isin(TARGET_METRICS)]
    ts = np.sort(df["t_s"].unique())
    ta = ts[np.argmin(np.abs(ts - t0))]
    tb = ts[np.argmin(np.abs(ts - t1))]
    dfa = df[df["t_s"] == ta]
    dfb = df[df["t_s"] == tb]

    def get_val(sub, nm, req_lbl=None):
        m = sub[sub["name"] == nm]
        if req_lbl is not None:
            m = m[m["labels"].astype(str).str.contains(req_lbl, regex=False)]
        return float(m["value"].sum())

    def delta(nm, req_lbl=None):
        return get_val(dfb, nm, req_lbl) - get_val(dfa, nm, req_lbl)

    dt = float(tb - ta)
    return {
        "dt": dt,
        "ttft_sum": delta("sglang:time_to_first_token_seconds_sum"),
        "ttft_cnt": delta("sglang:time_to_first_token_seconds_count"),
        "e2e_sum": delta("sglang:e2e_request_latency_seconds_sum"),
        "e2e_cnt": delta("sglang:e2e_request_latency_seconds_count"),
        "tpot_sum": delta("sglang:request_time_per_output_token_seconds_sum"),
        "tpot_cnt": delta("sglang:request_time_per_output_token_seconds_count"),
        "q_sum": delta("sglang:queue_time_seconds_sum", 'tp_rank="0"'),
        "q_cnt": delta("sglang:queue_time_seconds_count", 'tp_rank="0"'),
        "pf_sum": delta("sglang:per_stage_req_latency_seconds_sum", 'stage="prefill_forward",tp_rank="0"')
        + delta("sglang:per_stage_req_latency_seconds_sum", 'stage="chunked_prefill",tp_rank="0"'),
        "ev_tok": delta("sglang:evicted_tokens_total", 'tp_rank="0"'),
    }


def summarize_raw(d):
    cnt = max(d["ttft_cnt"], 1.0)
    q_cnt = max(d["q_cnt"], 1.0)
    e2e_mean = d["e2e_sum"] / max(d["e2e_cnt"], 1.0)
    ttft_mean = d["ttft_sum"] / cnt
    # Approximate residual of independently sampled window means, not a matched request latency.
    decode_mean = max(e2e_mean - ttft_mean, 0.0)
    tpot_ms = 1000.0 * d["tpot_sum"] / max(d["tpot_cnt"], 1.0)
    q_mean = d["q_sum"] / q_cnt
    pf_mean = d["pf_sum"] / q_cnt
    ev_per_s = d["ev_tok"] / max(d["dt"], 1.0)
    return {
        "req_count": int(round(cnt)),
        "e2e_s": float(e2e_mean),
        "ttft_s": float(ttft_mean),
        "queue_s": float(q_mean),
        "prefill_s": float(pf_mean),
        "decode_s": float(decode_mean),
        "tpot_ms": float(tpot_ms),
        "ttft_pct_of_e2e": float(100.0 * ttft_mean / max(e2e_mean, 1e-6)),
        "evicted_tok_per_s": float(ev_per_s),
    }


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Rebuild the 91 telemetry windows from archived raw scrapes.")
    parser.add_argument("--delta-root", type=Path, required=True,
                        help="Directory containing runs_<job> and t8celle_pulls")
    parser.add_argument("--fleet-root", type=Path, required=True,
                        help="Directory containing <job>/F-<arm>-s<seed>/<timestamp>/metrics_e*.csv")
    parser.add_argument("--out", type=Path, default=here.parents[2] / "results/telemetry")
    args = parser.parse_args()
    delta_rec = args.delta_root
    if not delta_rec.is_dir() or not args.fleet_root.is_dir():
        parser.error("Both roots must be existing directories containing the archived run logs.")

    per_run_rows = []
    summary = {"window_single_and_tp4_s": [3000.0, 7000.0], "window_fleet_s": [1800.0, 7000.0], "cells": {}}

    # 1. Single-GPU 48 GB A40: T1 SPREAD (jobs 25165445, 25165453; 8 seeds/arm at 1.65 lref)
    a40_t1 = {}
    for jid in ("25165445", "25165453"):
        for mf in sorted((delta_rec / f"runs_{jid}").rglob("metrics.csv")):
            tag = mf.parent.parent.name  # e.g. T1S-B1-s1401
            parts = tag.split("-")
            arm = "-".join(parts[:-1])  # T1S-NB, T1S-B1, T1S-B10, T1S-B30
            seed = int(parts[-1].lstrip("s"))
            s = summarize_raw(extract_window_metrics(mf, 3000.0, 7000.0))
            row = {"cell": "a40_7b_165", "arm": arm, "seed": seed, "slurm_job": int(jid), **s}
            per_run_rows.append(row)
            a40_t1.setdefault(arm, []).append(row)
    summary["cells"]["a40_7b_165"] = {
        arm: {
            "n_seeds": len(rows),
            "median": pd.DataFrame(rows).median(numeric_only=True).drop(labels=["seed", "slurm_job"]).to_dict(),
        }
        for arm, rows in sorted(a40_t1.items())
    }

    # 2. Single-GPU 48 GB A40: B6 RESCUE-RATES (jobs 25180649, 25180691; 8 seeds/arm at 1.35 and 2.0 lref)
    a40_rr = {}
    for jid in ("25180649", "25180691"):
        for mf in sorted((delta_rec / f"runs_{jid}").rglob("metrics.csv")):
            tag = mf.parent.parent.name  # e.g. RR-L-BU-s1801
            parts = tag.split("-")
            arm = "-".join(parts[:-1])  # RR-L-BU, RR-L-CP, RR-H-BU, RR-H-CP
            seed = int(parts[-1].lstrip("s"))
            s = summarize_raw(extract_window_metrics(mf, 3000.0, 7000.0))
            row = {"cell": "a40_7b_rescue", "arm": arm, "seed": seed, "slurm_job": int(jid), **s}
            per_run_rows.append(row)
            a40_rr.setdefault(arm, []).append(row)
    summary["cells"]["a40_7b_rescue"] = {
        arm: {
            "n_seeds": len(rows),
            "median": pd.DataFrame(rows).median(numeric_only=True).drop(labels=["seed", "slurm_job"]).to_dict(),
        }
        for arm, rows in sorted(a40_rr.items())
    }

    # 3. 4-GPU TP4 Qwen2.5-32B (T8, 4 seeds/arm at 1.50 lref)
    t8_json = here.parent / "t8_celle" / "t8_summary.json"
    ts = json.loads(t8_json.read_text(encoding="utf-8"))
    t8_root = delta_rec / "t8celle_pulls"
    tp4_32b = {}
    for arm in ("noburst", "burst", "rescue"):
        rows = []
        for r in sorted([x for x in ts["per_run_score"] if x["arm"] == arm], key=lambda x: x["seed"]):
            sub = Path(r["dir"].replace("\\", "/")).name
            mcsv = t8_root / f"t8_s{r['seed']}_{r['slurm_job']}" / "agentload_e2_burst" / sub / "metrics.csv"
            s = summarize_raw(extract_window_metrics(mcsv, 3000.0, 7000.0))
            row = {"cell": "tp4_32b_150", "arm": arm, "seed": int(r["seed"]), "slurm_job": int(r["slurm_job"]), **s}
            per_run_rows.append(row)
            rows.append(row)
        tp4_32b[arm] = {
            "n_seeds": len(rows),
            "median": pd.DataFrame(rows).median(numeric_only=True).drop(labels=["seed", "slurm_job"]).to_dict(),
        }
    summary["cells"]["tp4_32b_150"] = tp4_32b

    # 4. 4-Replica A100 Mixed-Traffic Cluster (FLEET, 3 seeds/arm pooled across e0..e3)
    # S2 was excluded from this telemetry comparison. All arms enter the fleet cost analysis.
    flt = {}
    for arm in ("N", "S4", "E2", "E4", "EC4", "LO", "G"):
        rows = []
        for seed in ((820,) if arm in ("N", "LO", "G") else (820, 821, 822)):
            dirs = list(args.fleet_root.glob(f"*/F-{arm}-s{seed}/*/metrics_e0.csv"))
            if len(dirs) != 1:
                raise ValueError(f"Expected one archived F-{arm}-s{seed} run, found {len(dirs)}")
            agg = None
            for eng in ("e0", "e1", "e2", "e3"):
                d = extract_window_metrics(dirs[0].with_name(f"metrics_{eng}.csv"), 1800.0, 7000.0)
                if agg is None:
                    agg = dict(d)
                else:
                    for k in d:
                        if k != "dt":
                            agg[k] += d[k]
            s = summarize_raw(agg)
            row = {"cell": "fleet_4xa100", "arm": arm, "seed": seed, "slurm_job": 0, **s}
            per_run_rows.append(row)
            rows.append(row)
        flt[arm] = {
            "n_seeds": len(rows),
            "median": pd.DataFrame(rows).median(numeric_only=True).drop(labels=["seed", "slurm_job"]).to_dict(),
        }
    summary["cells"]["fleet_4xa100"] = flt

    expected = pd.read_csv(here / "ttft_tpot_per_run.csv")
    keys = ["cell", "arm", "seed", "slurm_job"]
    frame = pd.DataFrame(per_run_rows)
    if len(frame) != 91 or frame.duplicated(keys).any():
        raise ValueError("Expected 91 distinct telemetry runs")
    pd.testing.assert_frame_equal(frame.set_index(keys).sort_index(), expected.set_index(keys).sort_index(),
                                  check_exact=False, rtol=1e-8, atol=1e-6)
    print("All 91 windows agree with the distributed telemetry summary.")
    args.out.mkdir(parents=True, exist_ok=True)
    per_run_csv = args.out / "ttft_tpot_per_run.csv"
    pd.DataFrame(per_run_rows).to_csv(per_run_csv, index=False, lineterminator="\n")

    sum_json = args.out / "ttft_tpot_summary.json"
    sum_bytes = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    sum_json.write_bytes(sum_bytes)
    sha = hashlib.sha256(sum_bytes).hexdigest()
    print(f"Wrote {per_run_csv} ({len(per_run_rows)} runs)")
    print(f"Wrote {sum_json} (sha256={sha})")


if __name__ == "__main__":
    main()

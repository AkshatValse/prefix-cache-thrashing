"""Recompute queue shares from the manuscript's per-run telemetry summary.

Run python -I -B verify_queue.py [path to ttft_tpot_per_run.csv].
The JSON reports percentages as numbers from 0 to 100.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def check(source):
    groups = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["arm"]].append(row)
    result = {}
    for arm, baseline, count in [("T1S-B1", "T1S-NB", 8), ("burst", "noburst", 4), ("E4", "N", 3)]:
        group = groups[arm]
        if len(group) != count or not groups[baseline]:
            raise ValueError(f"Check the arm or baseline for {arm}")
        record = {"runs": len(group), "baseline": baseline, "baseline_runs": len(groups[baseline])}
        for a, b in (("ttft", "e2e"), ("queue", "e2e"), ("queue", "ttft")):
            record[f"{a}_over_{b}_pct"] = median(100*float(r[a+"_s"])/float(r[b+"_s"]) for r in group)
        prefill = median(float(r["prefill_s"]) for r in group)
        record["prefill_ratio"] = prefill / median(float(r["prefill_s"]) for r in groups[baseline])
        result[arm] = record
    return result


if __name__ == "__main__":
    default = Path(__file__).with_name("ttft_tpot_per_run.csv")
    print(json.dumps(check(Path(sys.argv[1]) if len(sys.argv)>1 else default), indent=2, allow_nan=False))

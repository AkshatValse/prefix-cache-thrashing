"""Rebuild the fleet table from sessions.csv and requests.csv using Python 3.

python extract_fleet_cost.py PATH_TO_RUNS
python extract_fleet_cost.py --check [PATH_TO_RUNS]

Each run is stored at PATH_TO_RUNS/*/F-ARM-sSEED/*/{sessions,requests}.csv.
With no raw data, --check recomputes all arm statistics and ratios from the
included per-seed counts and latency order statistics. The resulting JSON
contains no raw session identifiers, job identifiers or machine paths.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

SUMMARY = Path(__file__).with_name("fleet_session_cost.json")
ARRIVAL = (3000, 7000)
TAIL = (3000, 8700)
GPUS = 4
ARMS = ("N", "S2", "E2", "S4", "E4", "EC4", "LO", "G")
SEEDS = ("s820", "s821", "s822")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def arrivals(sessions):
    """Match sessions before admission. Leave the gate wait in the clock."""
    return [r for r in sessions if r["origin"] == "base"
            and ARRIVAL[0] <= float(r["arrival_s"]) < ARRIVAL[1]]


def latency(cohort):
    """Median bounds at the observed censoring times and at infinity."""
    done, censored = [], []
    for r in cohort:
        start, end = float(r["arrival_s"]), float(r["t_end"])
        if not start <= end:
            raise ValueError("Invalid session times")
        if r["status"] == "completed" and end <= TAIL[1]:
            done.append(end - start)
        elif r["status"] in ("cancelled", "completed") and end >= TAIL[1] - 1:
            censored.append(min(end, TAIL[1]) - start)
        else:
            raise ValueError("Unexpected session failure or early censoring")
    upper = median(done + [math.inf] * len(censored))
    return {"n": len(cohort), "completed": len(done),
            "never_admitted": sum(r["gate_censored"] == "1" for r in cohort),
            "completed_only_s": median(done) if done else None,
            "lower_s": median(done + censored),
            "upper_s": upper if math.isfinite(upper) else None}


def gate(cohort):
    """Arrivals held at an admission gate for more than one second."""
    waits, unadmitted = [], 0
    for r in cohort:
        if r["gate_censored"] == "1":
            unadmitted += 1
        elif r["t_admit"] not in ("", None):
            wait = float(r["t_admit"]) - float(r["arrival_s"])
            if wait > 1:
                waits.append(wait)
    return {"waited": len(waits) + unadmitted,
            "median_wait_s": median(waits) if waits else None,
            "max_wait_s": max(waits) if waits else None}


def request_cost(requests):
    n = total = 0
    for r in requests:
        if r["status"] != "ok" or not TAIL[0] <= float(r["t_send"]) < TAIL[1]:
            continue
        prompt = int(r["prompt_tokens"] or r["prompt_tokens_client"])
        cached = int(r["cached_tokens"])
        if not 0 <= cached <= prompt:
            raise ValueError("Invalid cached-token count")
        total += prompt - cached
        n += 1
    return {"requests": n, "uncached_tokens": total}


def extract(root):
    records = {arm: [] for arm in ARMS}
    reference = {}
    for src in sorted(root.glob("*/F-*-s*/*/sessions.csv")):
        _, arm, seed = src.parent.parent.name.split("-")
        sessions = list(rows(src))
        cohort = arrivals(sessions)
        keys = sorted((r["idx"], r["arrival_s"], r["n_turns"], r["session_class"]) for r in cohort)
        if len({k[0] for k in keys}) != len(keys) or keys != reference.setdefault(seed, keys):
            raise ValueError(f"Duplicate or unmatched planned arrivals for {arm}/{seed}")
        completed = sum(r["status"] == "completed" and TAIL[0] <= float(r["t_end"]) < TAIL[1]
                        for r in sessions)
        records[arm].append({"seed": seed, "all": latency(cohort), "gate": gate(cohort),
                             "agent": latency([r for r in cohort if r["session_class"] == "agent"]),
                             "sessions_finished": completed, **request_cost(rows(src.with_name("requests.csv")))})
    return aggregate(records)


def identified(stats):
    """An unreached or only partially identified median has no point estimate."""
    if not 0 <= stats["completed"] <= stats["n"] - stats["never_admitted"] <= stats["n"]:
        raise ValueError("Inconsistent completion and gate counts")
    if stats["upper_s"] is not None and stats["upper_s"] < stats["lower_s"]:
        raise ValueError("Invalid median bounds")
    return stats["lower_s"] if stats["lower_s"] == stats["upper_s"] else None


def aggregate(records):
    if set(records) != set(ARMS):
        raise ValueError("Expected all eight fleet arms")
    arms = {}
    for arm in ARMS:
        data = sorted(records[arm], key=lambda row: row["seed"])
        expected = SEEDS[:1] if arm in {"N", "LO", "G"} else SEEDS
        if tuple(r["seed"] for r in data) != expected:
            raise ValueError(f"Missing or duplicate seed in {arm}")
        out = arms[arm] = {"n_seeds": len(data), "per_seed": data}
        for group in ("all", "agent"):
            vals = [identified(r[group]) for r in data]
            out[f"median_{group}_s"] = median(vals) if None not in vals else None
            out[f"median_{group}_unfin_pct"] = median(
                100 * (r[group]["n"] - r[group]["completed"]) / r[group]["n"] for r in data)
        out["gate_waited_pct"] = 100 * sum(r["gate"]["waited"] for r in data) / sum(r["all"]["n"] for r in data)
        waits = [r["gate"]["median_wait_s"] for r in data]
        out["gate_median_wait_s"] = median(waits) if None not in waits else None
        out["median_uncached_tok"] = median(r["uncached_tokens"]/r["requests"] for r in data)
        out["median_sess_per_gpuh"] = median(
            r["sessions_finished"] * 3600 / ((TAIL[1] - TAIL[0]) * GPUS) for r in data)
    ratios = {}
    for left, right in (("E4", "N"), ("E4", "EC4"), ("S4", "EC4"), ("G", "EC4")):
        for name, field in (("all_lat", "median_all_s"), ("agent_lat", "median_agent_s"),
                            ("tok", "median_uncached_tok")):
            x, y = arms[left][field], arms[right][field]
            ratios[f"{left}_over_{right}_{name}"] = x/y if x is not None and y else None
    by_seed = [identified(x["all"]) / identified(y["all"])
               for x, y in zip(arms["E4"]["per_seed"], arms["EC4"]["per_seed"])]
    ratios["E4_over_EC4_all_lat_seed_min"] = min(by_seed)
    ratios["E4_over_EC4_all_lat_seed_max"] = max(by_seed)
    return {"window_s": list(ARRIVAL), "tail_s": list(TAIL), "n_gpus": GPUS,
            "clock": "arrival_s to t_end including gate wait, shared base arrivals, half-open windows",
            "null": "No point estimate. Upper latency bound is unbounded when upper_s is null.",
            "arms": arms, "ratios": ratios}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="?", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=SUMMARY)
    args = parser.parse_args()
    if args.check:
        doc = json.loads(args.output.read_text(encoding="utf-8"))
        rebuilt = extract(args.runs) if args.runs else aggregate(
            {k: v["per_seed"] for k, v in doc["arms"].items()})
        if rebuilt != doc:
            raise SystemExit("Fleet summary differs from the recomputation")
        print("Fleet summary matches", "the raw logs" if args.runs else "the per-seed records")
    elif args.runs:
        data = extract(args.runs)
        args.output.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    else:
        parser.error("Specify a run directory or use --check")


if __name__ == "__main__":
    main()

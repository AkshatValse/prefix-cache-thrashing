"""Verify all distributed input tables, plotted cohorts and embedded figure fonts offline."""
import argparse
import csv
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from prepare_type1 import FIGURES, check

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PRODUCTION = HERE.parent / "analysis/regime/results/production"


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def check_regime():
    seen = set()
    groups = defaultdict(list)
    planned = Counter()
    capped = done = 0
    for r in rows(PRODUCTION / "runs.csv"):
        require(r["run_id"] not in seen, "Duplicate simulation run")
        seen.add(r["run_id"])
        key = r["arm"], r["trace"] or "poisson", r["pool"], float(r["level"]), r["cap"]
        planned[key] += 1
        if r["status"] == "infeasible":
            continue
        require(r["status"] == "done", "Unexpected status")
        done += 1
        groups[key].append(float(r["frac_trapped"]))
        if int(r["cap"]):
            capped += 1
            require(r["any_trap"] == "False" and float(r["frac_trapped"]) == 0, r["run_id"])
    require((len(seen), done, capped) == (25920, 25470, 12735), "Simulation coverage")
    checked = set()
    for r in rows(PRODUCTION / "cells.csv"):
        if r["source"] == "burstgpt_ge50k":
            continue  # Additional subcohort requires the original trace and is not plotted.
        key = r["arm"], r["source"], r["pool"], float(r["level"]), r["cap"]
        require(key not in checked and key in planned, f"Unexpected simulation cell {key}")
        require(planned[key] == int(r["n_planned"]) and len(groups[key]) == int(r["n_done"]), str(key))
        if groups[key]:
            require(math.isclose(fmean(groups[key]), float(r["frac_mean"]), abs_tol=1e-12), str(key))
        checked.add(key)
    require(checked == set(planned), "Missing simulation cells")
    print(f"Regime: {len(checked)} cells, {done:,} completed, {capped:,} capped and no capped trap.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=Path, default=HERE.parents[1] / "results/redrawn")
    parser.add_argument("--strict", action="store_true", help="require byte identity to reference PDFs")
    args = parser.parse_args()
    records = list(rows(DATA / "SOURCES.csv"))
    names = {r["file"] for r in records}
    require(len(records) == len(names) == 17, "Figure manifest coverage")
    for r in records:
        require(Path(r["file"]).name == r["file"], "Unexpected relative path")
        source = (DATA / r["file"]).read_bytes()
        # The manifest contains a mix of LF and CRLF files. Git checkouts
        # can change line endings, so compare both representations as well.
        lf = source.replace(b"\r\n", b"\n")
        require(any(len(b) == int(r["bytes"]) and hashlib.sha256(b).hexdigest() == r["sha256_file"]
                    for b in (source, lf, lf.replace(b"\n", b"\r\n"))), r["file"])
    burst = list(rows(DATA / "burst_per_run.csv"))
    require(burst == list(rows(DATA / "latency_per_run.csv")), "Two views of operator data diverge")
    for arm in ("burst", "noburst", "capped"):
        subset = [r for r in burst if r["arm"] == arm]
        require(len({(r["cell"], r["rate"], r["seed"]) for r in subset}) == len(subset) == 30, arm)
        for r in subset:
            hit = float(r["end_hit_followup"])
            require(hit == 0 if arm == "burst" else hit > .8, "End-hit state " + arm)
    life = Counter(r["run_id"] for r in rows(DATA / "life_series.csv") if r["plotted"] == "yes")
    require(len(life) == 15 and set(life.values()) == {288}, "Lifetime bins")
    require(set(life) == {r["run_id"] for r in rows(DATA / "life_runs.csv")}, "Lifetime IDs")
    series = defaultdict(set)
    for r in rows(DATA / "trajectories_series.csv"):
        values = [float(r[k]) for k in ("fu_hit_min", "fu_hit_median", "fu_hit_max")]
        require(0 <= values[0] <= values[1] <= values[2] <= 1, "Trajectory envelope")
        series[r["panel"], r["series"]].add(int(r["bin_idx"]))
    require(len(series) == 7 and all(len(v) == 87 for v in series.values()), "Trajectory bins")
    cuts = [r for r in rows(DATA / "cut_counts.csv") if not r["label"].startswith("burst tests")]
    require(len(cuts) == 8 and sum(int(r["n"]) for r in cuts) == 33, "Cut-test counts")
    changed = []
    for stem in FIGURES:
        data = (args.figures / (stem + ".pdf")).read_bytes()
        require(check(data), f"Type 1 fonts: {stem}")
        if data != (HERE.parents[1] / "paper/figures" / (stem + ".pdf")).read_bytes():
            changed.append(stem)
    print(f"{len(FIGURES)-len(changed)}/{len(FIGURES)} PDFs match paper/figures byte for byte.")
    if changed:
        print("Different PDFs:", ", ".join(changed))
        require(not args.strict, "PDF byte mismatch")
    print(f"Figures: {len(records)} inputs, {len(FIGURES)} PDFs, 90 burst-test runs, 33 rate cuts, 15 lifetimes.")
    check_regime()


if __name__ == "__main__":
    main()

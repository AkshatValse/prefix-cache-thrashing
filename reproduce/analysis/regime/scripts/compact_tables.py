"""Compact views of results/<name>/cells.csv for RESULTS.md (no new numbers: a re-layout of tabulate.py's cells).

    python -I compact_tables.py CONFIG_NAME > (stdout, markdown)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
SRC = [("poisson", "Poisson"), ("copilot", "Copilot"), ("azure24_code", "Azure code"), ("azure24_conv", "Azure conv"),
       ("burstgpt", "BurstGPT"), ("burstgpt_ge50k", "BurstGPT >=50k days")]
EDGE = {300000: 2.0, 955757: 6.5}
CAP = {300000: 20, 955757: 64}


def fnum(x, nd=2):
    return "n/a" if x in ("", None) else f"{float(x):.{nd}f}"


def main(name: str) -> None:
    rows = list(csv.DictReader(open(STUDY / "results" / name / "cells.csv", encoding="utf-8")))
    idx = {(r["arm"], r["source"], int(r["pool"]), float(r["level"]), int(r["cap"])): r for r in rows}
    pools = sorted({int(r["pool"]) for r in rows})
    for pool in pools:
        levels = sorted({float(r["level"]) for r in rows if int(r["pool"]) == pool})
        print(f"\n**Fraction of the scored day trapped, no cap, pool {pool:,}** (mean [95% bootstrap]; P(any trap) in braces; "
              f"n = 80 runs per cell, 20 for the BurstGPT >=50k sub-row)\n")
        print("| level (x all-miss) | util. of C_on | " + " | ".join(lab for _, lab in SRC) + " |")
        print("|---:|---:|" + "---|" * len(SRC))
        for lv in levels:
            cells = []
            for s, _ in SRC:
                arm = "poisson" if s == "poisson" else "primary"
                c = idx.get((arm, s, pool, lv, 0))
                cells.append("" if c is None else f"{fnum(c['frac_mean'])} [{fnum(c['frac_lo'])}, {fnum(c['frac_hi'])}] {{{fnum(c['p_any'])}}}")
            print(f"| {lv:g} | {lv / EDGE[pool]:.2f} | " + " | ".join(cells) + " |")
        print(f"\n**Cap {CAP[pool]} (static FIFO gate), pool {pool:,}**: fraction trapped (mean) / wait to first admission, "
              f"P50 over runs of the per-run mean, s / sessions in system at end of day, P50\n")
        print("| level | " + " | ".join(lab for _, lab in SRC) + " |")
        print("|---:|" + "---|" * len(SRC))
        for lv in levels:
            cells = []
            for s, _ in SRC:
                arm = "poisson" if s == "poisson" else "primary"
                c = idx.get((arm, s, pool, lv, 1))
                cells.append("" if c is None else f"{fnum(c['frac_mean'])} / {fnum(c['wait_p50'], 0)} / {fnum(c['endq_p50'], 0)}")
            print(f"| {lv:g} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "production")

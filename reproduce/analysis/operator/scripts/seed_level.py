"""OPERATOR (5): the burst tests with the seed value as the unit (POST HOC, 2026-11-30).

Reads only ../out/per_run.csv (written by operator_metrics.py from the scored burst-test runs). Per seed value: in how many of
its 10 (configuration, rate) pairs the burst run ends at zero follow-up hits over [5,700, 8,700) s while the no-burst run keeps
them (> 0.8), and the capped run keeps them while the burst run is at zero. This end-state check stands beside the record's
classes (burst at zero hits 30/30, no burst good 30/30, capped recovered 30/30); it does not replace them.
Exact one-sided sign test with the seed value as the unit: k seed values all agreeing gives p = 2^-k.

Run: <venv python> seed_level.py   (writes ../out/seed_level.txt)
"""
import os
from fractions import Fraction
from math import comb

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "out")


def sign_one_sided(k_for, k_against):
    n = k_for + k_against
    return Fraction(sum(comb(n, j) for j in range(k_for, n + 1)), 2 ** n)


def main():
    r = pd.read_csv(os.path.join(OUT, "per_run.csv"))
    r = r[r.arm.isin(["burst", "noburst", "capped"])]
    w = r.pivot_table(index=["seed", "cell", "rate"], columns="arm", values="end_hit_followup").reset_index()
    w["bn"] = (w["burst"] < 0.2) & (w["noburst"] > 0.8)
    w["cb"] = (w["capped"] > 0.8) & (w["burst"] < 0.2)
    lines = ["Burst tests with the seed value as the unit (post hoc)", ""]
    lines.append(f"configurations: {w.cell.nunique()} ({', '.join(sorted(w.cell.unique()))}); configuration-rate pairs: "
                 f"{len(w.groupby(['cell', 'rate']))}; seed values: {w.seed.nunique()} ({', '.join(map(str, sorted(w.seed.unique())))}); "
                 f"pairs: {len(w)}")
    agree_bn = agree_cb = 0
    for s, g in w.groupby("seed"):
        lines.append(f"seed {s}: burst at zero and no burst good in {int(g.bn.sum())} of {len(g)}; capped good and burst at zero "
                     f"in {int(g.cb.sum())} of {len(g)}; burst end hit max {g['burst'].max():.4f}, no-burst min "
                     f"{g['noburst'].min():.4f}, capped min {g['capped'].min():.4f}")
        agree_bn += int(g.bn.all())
        agree_cb += int(g.cb.all())
    k = w.seed.nunique()
    p_bn, p_cb = sign_one_sided(agree_bn, k - agree_bn), sign_one_sided(agree_cb, k - agree_cb)
    lines.append("")
    lines.append(f"seed values agreeing in all their pairs: burst/no burst {agree_bn} of {k}, exact one-sided p = {p_bn} "
                 f"(two-sided {min(1, 2 * p_bn)}); capped/burst {agree_cb} of {k}, p = {p_cb}")
    lines.append(f"floor with {k} units: {Fraction(1, 2 ** k)}; with the 5 configurations as units: 1/32; on the 30 pairs: 2^-30 "
                 "(the existing keys PAIRE2SEED, PAIRE2CELL, PAIRE2; the 30 pairs share 3 seed values and are not independent)")
    txt = "\n".join(lines) + "\n"
    open(os.path.join(OUT, "seed_level.txt"), "w", encoding="utf-8", newline="\n").write(txt)
    print(txt)


if __name__ == "__main__":
    main()

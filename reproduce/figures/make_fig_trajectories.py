"""fig_trajectories: Two-panel real-engine trajectory figure for Section 3.3 (multi-replica cascade and TP4 32B rescue).

Panel (a): Four-replica SGLang A100 cluster (300,000-token pool/replica, mixed traffic at 1.35 times all-miss rate per
replica, 400-session coding-agent burst aimed at replica e0 in [1,200, 1,260) s; 3 seeds 820-822, 100 s completion bins).
Compares uncapped escape routing (E4: e0 and peers e1-e3 cascade to zero hits) against escape routing with per-replica
session cap 32 (EC4: peers e1-e3 hold 1.0 hits throughout while e0 dips briefly during burst drain and recovers to 1.0).

Panel (b): Four-GPU tensor-parallel Qwen2.5-32B-Instruct (TP4 on 4x A100, 1.50 times all-miss rate, 200-session burst in
[1,200, 1,260) s; 4 seeds 1901-1904, 100 s completion bins). Compares no-burst baseline, uncapped burst (collapses to 0
hits permanently), and mid-overload pausing cap 18 engaged at 1,800 s (restores >0.9 hits immediately and auto-releases
across 4,810-5,320 s).

Reads only data/trajectories_series.csv (prepared by prep_fig_trajectories.py). Writes fig_trajectories.pdf (+ .png,
_grey.png) and fig_trajectories_plotted.csv.
Run:  <venv python> make_fig_trajectories.py [--out DIR]
"""
import argparse
import os
import sys

import pandas as pd
from matplotlib.ticker import FuncFormatter

import figstyle as S

RUN_LEN = 8700.0
T_BURST = (1200.0, 1260.0)
T_ON = 1800.0
T_REL = (4810.0, 5320.0)

FLEET_SERIES = [
    ("E4_e0", "uncapped escape, e0", S.C_TRAP, "-", 1.35, True),
    ("E4_peers", "uncapped escape, e1-e3", S.C_TRAP, (0, (1.5, 1.2)), 1.3, True),
    ("EC4_peers", "cap 32, e1-e3", S.C_HITS, "-", 1.15, False),
    ("EC4_e0", "cap 32, e0", S.C_CAP, (0, (3.6, 1.5)), 1.35, True),
]

T8_SERIES = [
    ("burst", "uncapped burst", S.C_TRAP, "-", 1.4, True),
    ("noburst", "no burst", S.C_HITS, "-", 1.0, False),
    ("rescue", "pausing cap 18", S.C_CAP, (0, (3.6, 1.5)), 1.4, True),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    plt = S.setup()

    d = pd.read_csv(os.path.join(S.DATA, "trajectories_series.csv"))
    if len(d) != 7 * 87:
        sys.exit("expected 609 rows in trajectories_series.csv, got %d" % len(d))

    H = 2.18
    fig = plt.figure(figsize=(S.W, H))
    gs = fig.add_gridspec(
        2, 1, height_ratios=[1.0, 1.0], hspace=0.42,
        left=0.165, right=0.975, top=1 - 0.20 / H, bottom=0.34 / H
    )
    axa = fig.add_subplot(gs[0])
    axb = fig.add_subplot(gs[1], sharex=axa)

    # Panel (a): 4-replica fleet
    dfa = d[d["panel"] == "fleet"]
    for key, _lbl, col, ls, lw, band in FLEET_SERIES:
        g = dfa[dfa["series"] == key].sort_values("t_mid_s")
        x = g["t_mid_s"].to_numpy(dtype=float)
        y = g["fu_hit_median"].to_numpy(dtype=float)
        lo = g["fu_hit_min"].to_numpy(dtype=float)
        hi = g["fu_hit_max"].to_numpy(dtype=float)
        if band:
            axa.fill_between(x, lo, hi, color=col, alpha=0.13, lw=0, zorder=1)
        axa.plot(x, y, color=col, ls=ls, lw=lw, solid_capstyle="butt", dash_capstyle="butt", zorder=3)

    axa.axvspan(T_BURST[0], T_BURST[1], color=S.BAND, lw=0, zorder=0)
    S.open_axes(axa)
    axa.set_xlim(0, RUN_LEN)
    axa.set_ylim(-0.07, 1.10)
    axa.set_yticks([0, 0.5, 1.0])
    axa.set_yticklabels(["0", "0.5", "1"])
    axa.set_ylabel("Follow-up\nhit ratio", labelpad=3)
    axa.tick_params(labelbottom=False)
    axa.text(-0.14, 1.05, "(a) 4-replica A100: escape cascade vs. cap 32",
             transform=axa.transAxes, ha="left", va="bottom", fontsize=S.FS_LAB, color=S.INK)
    axa.annotate(
        "cap 32: e1-e3 (solid)\n& e0 (dashed)", xy=(7600, 0.98), xytext=(8600, 0.62),
        fontsize=S.FS, ha="right", va="center", linespacing=0.95, color=S.INK,
        arrowprops=dict(arrowstyle="-", lw=0.45, color=S.SOFT, shrinkA=1.5, shrinkB=1.5),
    )
    axa.text(8600, 0.06, "uncapped escape:\ne0 & e1-e3 (dotted)",
             ha="right", va="bottom", fontsize=S.FS, linespacing=0.95, color=S.INK)

    # Panel (b): TP4 32B mid-overload pausing-cap rescue
    dfb = d[d["panel"] == "t8"]
    for key, _lbl, col, ls, lw, band in T8_SERIES:
        g = dfb[dfb["series"] == key].sort_values("t_mid_s")
        x = g["t_mid_s"].to_numpy(dtype=float)
        y = g["fu_hit_median"].to_numpy(dtype=float)
        lo = g["fu_hit_min"].to_numpy(dtype=float)
        hi = g["fu_hit_max"].to_numpy(dtype=float)
        if band:
            axb.fill_between(x, lo, hi, color=col, alpha=0.14, lw=0, zorder=1)
        axb.plot(x, y, color=col, ls=ls, lw=lw, solid_capstyle="butt", dash_capstyle="butt", zorder=3)

    axb.axvspan(T_BURST[0], T_BURST[1], color=S.BAND, lw=0, zorder=0)
    axb.axvspan(T_REL[0], T_REL[1], color="0.90", lw=0, zorder=0)
    axb.axvline(T_ON, color=S.SOFT, lw=0.65, ls=(0, (2.2, 1.6)), zorder=2)
    S.open_axes(axb)
    axb.set_ylim(-0.07, 1.10)
    axb.set_yticks([0, 0.5, 1.0])
    axb.set_yticklabels(["0", "0.5", "1"])
    axb.set_ylabel("Follow-up\nhit ratio", labelpad=3)
    axb.set_xticks([0, 2000, 4000, 6000, 8000])
    axb.xaxis.set_major_formatter(FuncFormatter(S.thousands))
    axb.set_xlabel("Time since start of run (s)", labelpad=2)
    axb.text(-0.14, 1.05, "(b) 4-GPU TP4 32B: mid-overload pausing cap 18",
             transform=axb.transAxes, ha="left", va="bottom", fontsize=S.FS_LAB, color=S.INK)
    axb.text(T_ON + 190, 0.25, "cap 18\non", ha="left", va="center", fontsize=S.FS, linespacing=0.92, color=S.INK)
    axb.text(0.5 * (T_REL[0] + T_REL[1]), 0.44, "auto-\nrelease", ha="center", va="center",
             fontsize=S.FS, linespacing=0.92, color=S.INK)
    axb.text(8600, 0.87, "no burst & cap 18 (dashed)", ha="right", va="top", fontsize=S.FS, color=S.INK)
    axb.text(8600, 0.08, "uncapped burst", ha="right", va="bottom", fontsize=S.FS, color=S.INK)

    fig.align_ylabels([axa, axb])
    out = a.out or S.HERE
    d.to_csv(os.path.join(out, "fig_trajectories_plotted.csv"), index=False, lineterminator="\n")
    S.save(fig, "fig_trajectories", a.out)


if __name__ == "__main__":
    main()

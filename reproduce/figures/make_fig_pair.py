"""fig_pair: one same-seed pair over time on the standard configuration (blueprint Sec. 5).

The standard configuration (Qwen2.5-7B, SGLang, one A100, 300,000-token pool) at 1.65 times the all-miss rate, one seed
value (default 0, the first of the three): the same session plan run without the burst, with the burst of 200 sessions
in [1,200, 1,260) s, and with the burst under the cap. Top: the hit fraction of follow-ups per 60 s bin (by completion
time; a hit is more than half the prompt cached). Bottom: the requests outstanding (sent and not completed) at the middle
of each 60 s bin. Runs of 8,700 s.

Reads only data/pair_series.csv (written by prep_data.py from the three run folders with the existing reader's binning,
and checked there against fig1_lean_data.csv and fig1_data.csv). Every plotted value is a row of that file; nothing is
smoothed or averaged.

Run:  <venv python> make_fig_pair.py [--seed 0|1|2] [--out DIR]
"""
import argparse
import os
import sys

import pandas as pd
from matplotlib.ticker import FuncFormatter

import figstyle as S

BIN = 60.0
T_BURST = (1200.0, 1260.0)
RUN_LEN = 8700.0
# drawing order: the burst first, the run without it last, so that the lines near 1 (top) and near 0 (bottom) stay visible
ARMS = [("burst", "burst", S.C_TRAP, "-", 1.5),
        ("noburst", "no burst", S.C_HITS, "-", 0.9),
        ("capped", "burst under the cap", S.C_CAP, (0, (3.2, 1.6)), 1.3)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    plt = S.setup()
    d = pd.read_csv(os.path.join(S.DATA, "pair_series.csv"))
    d = d[d["seed"] == a.seed]
    if sorted(d["arm"].unique()) != ["burst", "capped", "noburst"] or len(d) != 3 * 145:
        sys.exit("seed %s: expected three runs of 145 bins" % a.seed)

    H = 1.98   # stage P (2026-12-06, STYLE_BRIEF Sec. 8): smaller; standard axis words; series "burst under the cap"
    fig = plt.figure(figsize=(S.W, H))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.8, 1.0], hspace=0.14, left=0.175, right=0.975,
                          top=1 - 0.24 / H, bottom=0.36 / H)
    axh = fig.add_subplot(gs[0])
    axo = fig.add_subplot(gs[1], sharex=axh)
    for arm, label, col, ls, lw in ARMS:
        g = d[d["arm"] == arm].sort_values("t_s")
        x = g["t_s"].values + BIN / 2
        axh.plot(x, g["fu_hit"].values, color=col, ls=ls, lw=lw, solid_capstyle="butt", dash_capstyle="butt")
        axo.plot(x, g["requests_outstanding"].values, color=col, ls=ls, lw=lw, solid_capstyle="butt", dash_capstyle="butt")
        print("%-8s job %s: hit fraction %.3f to %.3f, last bin %.3f; requests outstanding at most %d"
              % (arm, g["job"].iloc[0], g["fu_hit"].min(), g["fu_hit"].max(), g["fu_hit"].iloc[-1],
                 g["requests_outstanding"].max()))
    for ax in (axh, axo):
        ax.axvspan(T_BURST[0], T_BURST[1], color=S.BAND, lw=0, zorder=0)
        S.open_axes(ax)
    axh.set_xlim(0, RUN_LEN)
    axh.set_ylim(-0.06, 1.08)
    axh.set_yticks([0, 0.5, 1.0])
    axh.set_yticklabels(["0", "0.5", "1"])
    axh.set_ylabel("Hit ratio of\nfollow-ups", labelpad=3)
    axh.tick_params(labelbottom=False)
    ymax = d["requests_outstanding"].max()
    axo.set_ylim(-14, 100 * (int(ymax) // 100 + 1))        # room below zero, so that the lines near zero are not clipped
    axo.set_yticks(range(0, 100 * (int(ymax) // 100 + 1) + 1, 100))
    axo.set_ylabel("Queue length\n(requests)", labelpad=3)
    axo.set_xticks([0, 2000, 4000, 6000, 8000])
    axo.xaxis.set_major_formatter(FuncFormatter(S.thousands))
    axo.set_xlabel("Time since the start of the run (s)", labelpad=2)
    fig.align_ylabels([axh, axo])
    # stage T (2026-12-06, PLAN_T_ADDENDA B3): direct labels on the series instead of a legend, and the arrival rate
    # named on the plot. Same data; only the text changes.
    fig.text(0.575, 1 - 0.03 / H, "Arrivals at 1.65 times the all-miss rate", ha="center", va="top", fontsize=S.FS_LAB)
    axh.annotate("burst of 200 sessions", xy=(T_BURST[1], 0.32), xytext=(T_BURST[1] + 520, 0.32), fontsize=S.FS,
                 ha="left", va="center", color=S.INK,
                 arrowprops=dict(arrowstyle="-", lw=0.5, color=S.SOFT, shrinkA=1.5, shrinkB=0))
    axh.text(8600, 0.86, "no burst", ha="right", va="top", fontsize=S.FS, color=S.C_HITS)
    # stage FX (2026-12-09, FAULTS_RANKED m31): 0.70 -> 0.63, so that this label no longer touches "no burst" above it
    axh.text(8600, 0.63, "burst under the cap (dashed)", ha="right", va="top", fontsize=S.FS, color=S.C_CAP)
    axh.text(8600, 0.08, "burst", ha="right", va="bottom", fontsize=S.FS, color=S.C_TRAP)
    axo.text(6200, 300, "burst", ha="right", va="bottom", fontsize=S.FS, color=S.C_TRAP)
    # stage FX finisher (checkers' findings, m31 bottom panel): 85 -> 120, so that "no burst" no longer almost touches the
    # cap's label below it
    axo.text(8600, 120, "no burst", ha="right", va="bottom", fontsize=S.FS, color=S.C_HITS)
    axo.text(8600, 25, "burst under the cap (dashed)", ha="right", va="bottom", fontsize=S.FS, color=S.C_CAP)
    S.save(fig, "fig_pair", a.out)


if __name__ == "__main__":
    main()

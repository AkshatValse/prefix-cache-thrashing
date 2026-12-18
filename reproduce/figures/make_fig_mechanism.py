"""fig_mechanism: the work-per-second picture of the model alone (prototype C, 2026-12-01). It is panel (a) of
make_fig_theory.py, drawn by itself, from the same data file and with the same lines, so that Sec. 3 (the mechanism)
can show it before any engine result; panel (b) is drawn by make_fig_drain.py for Sec. 4.

The model, under the paper's unit convention (lambda_miss = lambda_ref, a unit-rate server mu_* = 1), so its threshold
mu_* lambda_miss falls at 1 on the axis by that convention, not by a measurement; the title says so. y is the work that
arrives per second, in seconds of server time per second. If every follow-up misses, it is x; if every follow-up hits,
it is x / (the all-hit capacity of model_capacities.csv). The server does 1. Shaded: x > 1, where Theorem 1 (ii) makes
the trap permanent in the model (finished sessions stay cached).

Reads only data/model_capacities.csv. Writes fig_mechanism.pdf and fig_mechanism_plotted.csv.
Run:  <venv python> make_fig_mechanism.py [--out DIR]
"""
import argparse
import math
import os
import sys

import pandas as pd
from matplotlib.patches import Rectangle

import figstyle as S

XMAX = 3.6
YMAX = 1.9
SHADE = "0.91"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    plt = S.setup()
    cap = pd.read_csv(os.path.join(S.DATA, "model_capacities.csv"))
    capv = dict(zip(cap["quantity"], cap["value"].astype(float)))
    x_miss = capv["all_miss_capacity_times_all_miss_rate"]
    x_hit = capv["all_hit_capacity_times_all_miss_rate"]
    if x_miss != 1.0 or not 3.0 < x_hit < XMAX:
        sys.exit("model_capacities.csv: unexpected capacities %s, %s" % (x_miss, x_hit))

    W = S.W
    left, right = 0.50, 0.06
    title_in, band_in, main_in, bot_a = 0.30, 0.27, 0.86, 0.30
    H = title_in + band_in + main_in + bot_a
    fig = plt.figure(figsize=(W, H))
    fs = S.FS
    fig.text(0.02 / W, 1 - 0.01 / H, "Model picture, not a measurement. A unit convention\n"
             "places the model's threshold at the all-miss rate (untested).", ha="left", va="top", fontsize=S.FS,
             linespacing=1.05, color=S.INK)
    y_a = H - title_in - band_in - main_in
    ax = fig.add_axes([left / W, y_a / H, (W - left - right) / W, main_in / H])
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, YMAX)
    band = band_in / main_in * YMAX
    ax.add_patch(Rectangle((x_miss, 0), XMAX - x_miss, YMAX + band, facecolor=SHADE, edgecolor="none", zorder=0,
                           clip_on=False))
    ax.text(x_miss / 2, YMAX + band / 2, "Theorem 1:\ntraps drain", ha="center", va="center", fontsize=fs,
            linespacing=1.0)
    ax.text((x_miss + XMAX) / 2, YMAX + band / 2, "Theorem 1: the trap is permanent\n(finished sessions cached)",
            ha="center", va="center", fontsize=fs, linespacing=1.0)
    ax.plot([0, YMAX], [0, YMAX], color=S.C_TRAP, lw=1.4, zorder=3, solid_capstyle="butt")
    ax.plot([0, XMAX], [0, XMAX / x_hit], color=S.C_HITS, lw=1.4, zorder=3, solid_capstyle="butt")
    ax.plot([0, XMAX], [1, 1], color=S.INK, lw=0.9, ls=(0, (3, 2)), zorder=2)
    for xc in (x_miss, x_hit):
        ax.plot([xc, xc], [0, 1], color=S.SOFT, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
        ax.plot([xc], [1], ls="none", marker="o", ms=4.5, mfc=S.INK, mec=S.INK, zorder=4)
    ax.text(x_miss - 0.06, 1.05, "threshold", ha="right", va="bottom", fontsize=fs)
    ax.text(XMAX - 0.04, 1.30, "all-hit capacity:\n%.2f × threshold" % x_hit, ha="right", va="bottom", fontsize=fs,
            linespacing=1.0)
    ax.plot([x_hit, x_hit], [1, 1.27], color=S.SOFT, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    ax.text(2.10, 1.05, "what the server does", ha="center", va="bottom", fontsize=fs)
    ax.text(1.28, 1.66, "work if every\nfollow-up misses", ha="right", va="center", fontsize=fs, linespacing=1.0)
    p0 = ax.transData.transform((0, 0))
    p1 = ax.transData.transform((XMAX, XMAX / x_hit))
    ang = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    ax.text(2.00, 2.00 / x_hit - 0.06, "work if every follow-up hits", ha="center", va="top", fontsize=fs,
            rotation=ang, rotation_mode="anchor")
    S.open_axes(ax)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["0", "1"])
    ax.set_ylabel("Work arriving\n(server-s per s)", linespacing=1.0, labelpad=3)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["0", "1", "2", "3"])
    ax.set_xlabel("Arrival rate (× all-miss rate)", labelpad=1)
    S.save(fig, "fig_mechanism", a.out)

    out = a.out or S.HERE
    rows = [dict(kind="curve all follow-ups miss", x=YMAX, y=YMAX),
            dict(kind="curve all follow-ups hit", x=XMAX, y=round(XMAX / x_hit, 6)),
            dict(kind="server", x=XMAX, y=1),
            dict(kind="all-miss capacity", x=x_miss, y=1),
            dict(kind="all-hit capacity", x=x_hit, y=1),
            dict(kind="shaded from", x=x_miss, y="")]
    pd.DataFrame(rows, columns=["kind", "x", "y"]).to_csv(os.path.join(out, "fig_mechanism_plotted.csv"),
                                                         index=False, lineterminator="\n")
    print("all-miss capacity %.2f, all-hit capacity %.2f" % (x_miss, x_hit))


if __name__ == "__main__":
    main()

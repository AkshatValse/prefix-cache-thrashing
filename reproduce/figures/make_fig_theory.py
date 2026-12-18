"""fig_theory: the boundary on one rate axis (round 8h, step G): (a) borrowed capacity in the model, drawn under the
paper's unit convention, and (b) every cut test of the engines, both with the arrival rate in multiples of the engine's
measured all-miss rate (one column). Until round 8h, (a) was in units of the model's threshold with "Whether the two
units agree is not tested." between the panels, and the paper's Figure 6 (make_fig_cuts.py, a grid) drew the cut tests
a second time; (b) now carries every item of that grid, and the main text no longer reads fig_cuts.pdf.

(a) The model, under the paper's unit convention (lambda_miss = lambda_ref, a unit-rate server mu_* = 1), so its threshold
mu_* lambda_miss falls at 1 on the axis by that convention, not by a measurement; the panel title says so. y is the work
that arrives per second, in seconds of server time per second. If every follow-up misses, it is x; if every follow-up
hits, it is x / 3.26184 (the all-hit capacity, printed as 3.26). The server does 1. Shaded: x > 1, where Theorem 1 (ii)
makes the trap permanent in the model (finished sessions stay cached); below it Theorem 1 (i) drains every trap.
(b) The engines, measured (all lanes SGLang; the title says so since theory6, 2026-12-04). x is the arrival rate after the cut. Four rows, the four configurations of the cut tests (as
the rows of the grid of make_fig_cuts.py): the default (300,000-token) pool with 10,800-s runs (deep cut), with 12-hour
runs (bracket) and with 8,700-s runs (cut test; dagger: not drained by the end of the run), and the engine's own pool
with 12-hour runs ("Own pool", as in Figure 3). One marker per tested row and level, "k/n" above it (runs drained of runs): filled blue if all n
drained within the run, outlined vermillion if none did (the script stops on any other count); a small grey cross at a
level that row did not test. Grey band: the paper's bracket of the boundary, from the highest level at which every
12-hour run drained (0.80) to the lowest at which no 12-hour run drained (1.15), both computed from cut_counts.csv.
The x range of (b) is 0 to 1.3, of (a) 0 to 3.6; the unit is the same.

Reads only CSV files of data/:
  model_capacities.csv  the two capacities, in units of the all-miss rate (paper's App. B, calibrated model)
  cut_counts.csv        runs drained (k_out) of n per cut test, level and pool, and the run length (the paper's counts)
Writes fig_theory_plotted.csv: one row per drawn marker (round 8h: the lane p300 split into deep and long, so the
eight markers are the eight groups of cut_counts.csv, the same 33 runs and counts as before; a column k added), one row
per untested row and level (kind "not tested", round 8h), and the model's rows and the band's two rows as before.

Run:  <venv python> make_fig_theory.py [--out DIR]
"""
import argparse
import math
import os
import sys

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import figstyle as S

# group of cut_counts.csv -> row (the same eight groups and four rows as make_fig_cuts.py)
GROUPS = {
    "deep cut to 0.15": "deep",
    "deep cut to 0.30": "deep",
    "bracket 0.80 at 300k": "long",
    "bracket 1.15 at 300k": "long",
    "cut test 0.85": "short",
    "cut test 1.15": "short",
    "bracket 0.80 own pool": "own",
    "bracket 1.15 own pool": "own",
}
RUN_LEN = {"deep": 10800, "long": 43200, "short": 8700, "own": 43200}
LANES = [("deep", "Default pool,\n10,800-s runs"), ("long", "Default pool,\n12-hour runs"),
         ("short", "Default pool,\n8,700-s runs†"), ("own", "Native pool,\n12-hour runs")]
LONG_S = 43200           # the 12-hour runs, which set the band
XMAX = 3.6
YMAX = 1.9
XB = 1.3                 # panel (b): x range
MS = 5.5
SHADE = "0.91"
BAND = "0.86"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    plt = S.setup()
    cap = pd.read_csv(os.path.join(S.DATA, "model_capacities.csv"))
    cnt = pd.read_csv(os.path.join(S.DATA, "cut_counts.csv"))
    capv = dict(zip(cap["quantity"], cap["value"].astype(float)))
    x_miss = capv["all_miss_capacity_times_all_miss_rate"]
    x_hit = capv["all_hit_capacity_times_all_miss_rate"]
    if x_miss != 1.0 or not 3.0 < x_hit < XMAX:
        sys.exit("model_capacities.csv: unexpected capacities %s, %s" % (x_miss, x_hit))
    cnt = cnt[cnt["label"].isin(GROUPS)]
    if len(cnt) != len(GROUPS):
        sys.exit("cut_counts.csv does not hold the eight groups of the cut tests")

    # one marker per group: each row and level holds one group
    marks = {}
    for _, r in cnt.iterrows():
        k, n, x = int(r["k_out"]), int(r["n"]), float(r["rate_lo"])
        lane = GROUPS[r["label"]]
        if float(r["rate_hi"]) != x or k not in (0, n):
            sys.exit("%s: the level or the count does not fix each run's outcome" % r["label"])
        if int(r["run_length_s"]) != RUN_LEN[lane]:
            sys.exit("%s: unexpected run length" % r["label"])
        if (lane, x) in marks:
            sys.exit("%s: two groups in one row and level" % r["label"])
        marks[(lane, x)] = dict(lane=lane, rate_after_cut=x, drained=(k == n), k=k, runs=n, groups=r["label"])
    levels = sorted({x for (_, x) in marks})
    untested = [(lane, x) for lane, _ in LANES for x in levels if (lane, x) not in marks]

    # the band: the paper's bracket, from the 12-hour runs only
    lg = cnt[cnt["run_length_s"].astype(int) == LONG_S]
    lo = max(float(r["rate_lo"]) for _, r in lg.iterrows() if int(r["k_out"]) == int(r["n"]))
    hi = min(float(r["rate_lo"]) for _, r in lg.iterrows() if int(r["k_out"]) == 0)
    if not lo < hi or any(lo < float(r["rate_lo"]) < hi for _, r in lg.iterrows()):
        sys.exit("the 12-hour runs do not bracket the boundary")
    if (lo, hi) != (0.80, 1.15):
        sys.exit("the band %.2f to %.2f is not the paper's bracket 0.80 to 1.15" % (lo, hi))

    # layout (inches, from the top): (a) title, the band with the two readings of Theorem 1, the model, its axis;
    # a rule; (b) title, the band's label, the rows, the axis, the legend, the foot line
    W = S.W
    left, right = 0.50, 0.06
    title_in, band_in, main_in, bot_a = 0.16, 0.27, 0.80, 0.29
    between_in = 0.08
    left_b = 0.95
    top_b, lane_in, bot_b, leg_in, foot_in = 0.17, 0.27, 0.27, 0.15, 0.13
    nl = len(LANES)
    strip_in = lane_in * nl
    H = title_in + band_in + main_in + bot_a + between_in + title_in + top_b + strip_in + bot_b + leg_in + foot_in
    if H > 3.6:
        sys.exit("figure height %.2f in is above 3.6 in" % H)
    fig = plt.figure(figsize=(W, H))
    axw = (W - left - right) / W
    fs = S.FS

    # (a) the model, under the convention
    fig.text(0.02 / W, 1 - 0.01 / H, "(a) Model, unit-rate server (not measured)", ha="left", va="top",
             fontsize=S.FS_LAB, fontweight="bold")
    y_a = H - title_in - band_in - main_in
    ax = fig.add_axes([left / W, y_a / H, axw, main_in / H])
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, YMAX)
    band = band_in / main_in * YMAX                      # the band above the axes, in data units
    ax.add_patch(Rectangle((x_miss, 0), XMAX - x_miss, YMAX + band, facecolor=SHADE, edgecolor="none", zorder=0,
                           clip_on=False))
    ax.text(x_miss / 2, YMAX + band / 2, "Theorem 1:\ntraps drain", ha="center", va="center", fontsize=fs,
            linespacing=1.0)
    ax.text((x_miss + XMAX) / 2, YMAX + band / 2, "Theorem 1: the trap is permanent\n(model; finished sessions cached)",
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

    # between the panels: a rule
    y_rule = (y_a - bot_a - between_in / 2) / H
    fig.add_artist(Line2D([0.02 / W, 1 - 0.02 / W], [y_rule, y_rule], transform=fig.transFigure, color=S.SOFT, lw=0.6))

    # (b) the engines, measured
    y_bt = y_a - bot_a - between_in
    # theory6 (2026-12-04, ruling A5 / check F3): every lane here is an SGLang test; the cut test on vLLM (VCUT) is not
    # drawn (this script reads data/cut_counts.csv, not the plotted csv), so the title names the engine
    fig.text(0.02 / W, (y_bt - 0.01) / H, "(b) SGLang, measured: every test of a lower rate", ha="left", va="top",
             fontsize=S.FS_LAB, fontweight="bold")
    y_strip = foot_in + leg_in + bot_b
    axs = fig.add_axes([left_b / W, y_strip / H, (W - left_b - right) / W, (strip_in + top_b) / H])
    lane_units = (strip_in + top_b) / lane_in            # rows are 1 unit high
    axs.set_xlim(0, XB)
    axs.set_ylim(-0.5, lane_units - 0.5)
    yl = {name: nl - 1 - i for i, (name, _) in enumerate(LANES)}
    y_band_top = nl - 0.5
    axs.add_patch(Rectangle((lo, -0.5), hi - lo, y_band_top + 0.5, facecolor=BAND, edgecolor="none", zorder=0))
    for xx in (lo, hi):
        axs.plot([xx, xx], [-0.5, y_band_top], color=S.SOFT, lw=0.5, zorder=1)
    axs.text(hi, y_band_top + 0.06, "boundary: between %.2f and %.2f (12-hour runs)" % (lo, hi), ha="right",
             va="bottom", fontsize=fs)
    dy = 0.17
    for (lane, x), m in sorted(marks.items()):
        col = S.C_HITS if m["drained"] else S.C_TRAP
        axs.plot(x, yl[lane] - dy, ls="none", marker="o", ms=MS, mew=1.0, mec=col, mfc=col if m["drained"] else "white",
                 zorder=3, clip_on=False)
        axs.text(x, yl[lane] - dy + 0.17, "%d/%d" % (m["k"], m["runs"]), ha="center", va="bottom", fontsize=S.FS - 0.5,
                 color=S.INK, zorder=4)
    for lane, x in untested:
        axs.plot(x, yl[lane] - dy, ls="none", marker="x", ms=2.8, mew=0.7, mec="0.62", zorder=2, clip_on=False)
    for sp in ("top", "right", "left"):
        axs.spines[sp].set_visible(False)
    axs.set_yticks([yl[name] - dy for name, _ in LANES])
    axs.set_yticklabels([label for _, label in LANES], linespacing=1.0)
    axs.tick_params(axis="y", length=0, pad=3)
    axs.set_xticks([0, 0.5, 1.0])
    axs.set_xticklabels(["0", "0.5", "1"])
    axs.set_xlabel("Rate after the cut (× all-miss rate)", labelpad=1)
    h = [Line2D([], [], ls="none", marker="o", ms=MS, mew=1.0, mec=S.C_HITS, mfc=S.C_HITS, label="all recovered"),
         Line2D([], [], ls="none", marker="o", ms=MS, mew=1.0, mec=S.C_TRAP, mfc="white", label="none recovered"),
         Line2D([], [], ls="none", marker="x", ms=2.8, mew=0.7, mec="0.62", label="not tested")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, foot_in / H), ncol=3, columnspacing=1.4,
               handletextpad=0.2, borderaxespad=0.0)
    fig.text(0.02 / W, 0.01 / H, "k/n: runs recovered of runs. † Not recovered by the run's end.",
             ha="left", va="bottom", fontsize=fs)
    S.save(fig, "fig_theory", a.out)

    out = a.out or S.HERE
    rows = [dict(kind="marker", lane=m["lane"], x=m["rate_after_cut"], y="", drained=m["drained"], k=m["k"],
                 runs=m["runs"], groups=m["groups"]) for _, m in sorted(marks.items())]
    rows += [dict(kind="not tested", lane=lane, x=x, y="", drained="", k="", runs="", groups="") for lane, x in untested]
    e = dict(lane="", y="", drained="", k="", runs="", groups="")
    rows += [dict(e, kind="curve all follow-ups miss", x=YMAX, y=YMAX),
             dict(e, kind="curve all follow-ups hit", x=XMAX, y=round(XMAX / x_hit, 6)),
             dict(e, kind="server", x=XMAX, y=1),
             dict(e, kind="all-miss capacity", x=x_miss, y=1),
             dict(e, kind="all-hit capacity", x=x_hit, y=1),
             dict(e, kind="shaded from", x=x_miss),
             dict(e, kind="band from (12-hour runs: every run drained)", x=lo),
             dict(e, kind="band to (12-hour runs: no run drained)", x=hi)]
    pd.DataFrame(rows, columns=["kind", "lane", "x", "y", "drained", "k", "runs", "groups"]).to_csv(
        os.path.join(out, "fig_theory_plotted.csv"), index=False, lineterminator="\n")
    print("markers: %d (%d drained, %d not), runs %d; not tested %d; band %.2f to %.2f" % (
        len(marks), sum(m["drained"] for m in marks.values()), sum(not m["drained"] for m in marks.values()),
        sum(m["runs"] for m in marks.values()), len(untested), lo, hi))


if __name__ == "__main__":
    main()

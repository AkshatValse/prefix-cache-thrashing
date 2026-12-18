"""fig_drain: every engine test that lowered the arrival rate after a burst (prototype C, 2026-12-01). It is panel (b)
of make_fig_theory.py, simplified and drawn by itself for Sec. 4: the same data file, the same eight groups, the same
33 runs and counts. Changed from panel (b): no crosses at untested levels, no dagger (the legend says that an open
marker means no run drained by its end, which is what the dagger said), the bracket named in the legend, and a legend
that reads without the caption.

x is the arrival rate after the cut, in multiples of the configuration's measured all-miss rate. Four rows, as in
make_fig_theory.py. One marker per tested row and level, "k/n" beside it (runs drained of runs): filled blue if all n
drained within the run, open vermillion if none did (the script stops on any other count). Grey band: the bracket of
the boundary from the 12-hour runs (0.80 to 1.15), computed from cut_counts.csv.

Reads only data/cut_counts.csv. Writes fig_drain.pdf and fig_drain_plotted.csv.
Run:  <venv python> make_fig_drain.py [--out DIR]
"""
import argparse
import os
import sys

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import figstyle as S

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
         ("short", "Default pool,\n8,700-s runs"), ("own", "Own pool,\n12-hour runs")]
LONG_S = 43200
XB = 1.3
MS = 5.5
BAND = "0.86"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    plt = S.setup()
    cnt = pd.read_csv(os.path.join(S.DATA, "cut_counts.csv"))
    cnt = cnt[cnt["label"].isin(GROUPS)]
    if len(cnt) != len(GROUPS):
        sys.exit("cut_counts.csv does not hold the eight groups of the cut tests")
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
    lg = cnt[cnt["run_length_s"].astype(int) == LONG_S]
    lo = max(float(r["rate_lo"]) for _, r in lg.iterrows() if int(r["k_out"]) == int(r["n"]))
    hi = min(float(r["rate_lo"]) for _, r in lg.iterrows() if int(r["k_out"]) == 0)
    if (lo, hi) != (0.80, 1.15):
        sys.exit("the band %.2f to %.2f is not the paper's bracket 0.80 to 1.15" % (lo, hi))

    W = S.W
    left_b, right = 0.95, 0.10
    lane_in, top_in, bot_in, leg_in = 0.27, 0.06, 0.29, 0.34
    nl = len(LANES)
    H = top_in + lane_in * nl + bot_in + leg_in
    fig = plt.figure(figsize=(W, H))
    axs = fig.add_axes([left_b / W, (bot_in + leg_in) / H, (W - left_b - right) / W, (lane_in * nl) / H])
    axs.set_xlim(0, XB)
    axs.set_ylim(-0.5, nl - 0.5)
    yl = {name: nl - 1 - i for i, (name, _) in enumerate(LANES)}
    axs.add_patch(Rectangle((lo, -0.5), hi - lo, nl, facecolor=BAND, edgecolor="none", zorder=0))
    for (lane, x), m in sorted(marks.items()):
        col = S.C_HITS if m["drained"] else S.C_TRAP
        axs.plot(x, yl[lane], ls="none", marker="o", ms=MS, mew=1.0, mec=col, mfc=col if m["drained"] else "white",
                 zorder=3, clip_on=False)
        axs.text(x + 0.035, yl[lane], "%d/%d" % (m["k"], m["runs"]), ha="left", va="center", fontsize=S.FS - 0.5,
                 color=S.INK, zorder=4)
    for sp in ("top", "right", "left"):
        axs.spines[sp].set_visible(False)
    axs.set_yticks([yl[name] for name, _ in LANES])
    axs.set_yticklabels([label for _, label in LANES], linespacing=1.0)
    axs.tick_params(axis="y", length=0, pad=3)
    axs.set_xticks([0, 0.5, 0.8, 1.0, 1.15])
    axs.set_xticklabels(["0", "0.5", "0.8", "1", "1.15"])
    axs.set_xlabel("Arrival rate after the burst (× all-miss rate)", labelpad=1)
    h = [Line2D([], [], ls="none", marker="o", ms=MS, mew=1.0, mec=S.C_HITS, mfc=S.C_HITS,
                label="every run drained"),
         Line2D([], [], ls="none", marker="o", ms=MS, mew=1.0, mec=S.C_TRAP, mfc="white",
                label="no run drained by its end"),
         Patch(facecolor=BAND, edgecolor="none", label="boundary (12-h runs)"),
         Line2D([], [], ls="none", marker=None, label="k/n: runs drained, of runs")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, columnspacing=0.8,
               handletextpad=0.3, borderaxespad=0.1, labelspacing=0.25)
    S.save(fig, "fig_drain", a.out)

    out = a.out or S.HERE
    rows = [dict(kind="marker", lane=m["lane"], x=m["rate_after_cut"], drained=m["drained"], k=m["k"],
                 runs=m["runs"], groups=m["groups"]) for _, m in sorted(marks.items())]
    e = dict(lane="", drained="", k="", runs="", groups="")
    rows += [dict(e, kind="band from (12-hour runs: every run drained)", x=lo),
             dict(e, kind="band to (12-hour runs: no run drained)", x=hi)]
    pd.DataFrame(rows, columns=["kind", "lane", "x", "drained", "k", "runs", "groups"]).to_csv(
        os.path.join(out, "fig_drain_plotted.csv"), index=False, lineterminator="\n")
    print("markers: %d (%d drained, %d not), runs %d; band %.2f to %.2f" % (
        len(marks), sum(m["drained"] for m in marks.values()), sum(not m["drained"] for m in marks.values()),
        sum(m["runs"] for m in marks.values()), lo, hi))


if __name__ == "__main__":
    main()

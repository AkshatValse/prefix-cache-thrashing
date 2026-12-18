"""fig_cuts: the cut tests as a grid (round 7d, decision D2: version Q of the figure review of 2026-12-01).

After the burst, arrivals were cut at 2,400 s to a fixed level. Rows: the four configurations of the cut tests, pool and
run length: the default (300,000-token) pool in the deep-cut test (10,800-s runs, cut to 0.15 and 0.30), in the bracket
test (12-hour runs, 0.80 and 1.15) and in the cut test (8,700-s runs, 0.85 and 1.15; its label carries a dagger and a
foot line: its runs were not drained by the end of the run, shorter runs than the others); the engine's own pool
(12-hour runs, 0.80 and 1.15). Columns: the levels after the cut, in multiples of the configuration's all-miss rate. A
tested cell prints "k of n drained": filled blue if all n drained within the run, outlined vermillion if none did; a
blank dashed cell was not tested. A thin rule between the columns 0.85 and 1.15 marks 1.0, the all-miss rate.
Round 7d: the dashed line of the earlier versions (the drain rate of a simpler all-miss fluid model, 1.004 times the
all-miss rate on the default configuration) is no longer drawn; the paper reports that rate in its appendix on the
methods (sections/lean/appMethods.tex, "Lowering the arrival rate"). fluid_threshold.csv is still read, and the script
stops unless it holds that value.

Reads only CSV files of data/:
  cut_counts.csv             runs drained (k_out) of n per test, level and pool, and the run length (the paper's counts)
  cut_runs_300k.csv          one row per run at the 300,000-token pool: seed, job, the scored hit-return time
  bracket_own_pool_seeds.csv the seed values of the six runs at the engine's own pool
  fluid_threshold.csv        the fluid model's drain rate (checked, not drawn)
A cell is filled if and only if its group's count is n of n; the script stops unless every group is n of n or 0 of n,
unless the number of runs listed equals n, and unless, at the 300,000-token pool, the runs with a scored hit-return time
are exactly the runs of the drained groups. Writes fig_cuts_plotted.csv (one row per run, as before round 7d: each run
lies in the cell of its lane and level).

Run:  <venv python> make_fig_cuts.py [--out DIR]
"""
import argparse
import os
import sys

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import figstyle as S

# group of cut_counts.csv -> (lane, the level name of cut_runs_300k.csv, or None for the engine's own pool)
GROUPS = {
    "deep cut to 0.15": ("deep", "cut 0.15"),
    "deep cut to 0.30": ("deep", "cut 0.30"),
    "cut test 0.85": ("short", "cut 0.85"),
    "cut test 1.15": ("short", "cut 1.15"),
    "bracket 0.80 at 300k": ("long", "BRACKET P300 0.80"),
    "bracket 1.15 at 300k": ("long", "BRACKET P300 1.15"),
    "bracket 0.80 own pool": ("own", None),
    "bracket 1.15 own pool": ("own", None),
}
RUN_LEN = {"deep": (10800,), "short": (8700,), "long": (43200,), "own": (43200,)}
# rows from the top: lane and label (pool and run length); the dagger marks the shorter runs of the cut test
ROWS = [("deep", "Default pool,\n10,800-s runs"), ("long", "Default pool,\n12-hour runs"),
        ("short", "Default pool,\n8,700-s runs†"), ("own", "Engine's\nown pool,\n12-hour runs")]
FLUID_PRINTED = 1.004    # sections/lean/appMethods.tex: "it drains below 1.004 lambda_ref on the default configuration"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    plt = S.setup()
    cnt = pd.read_csv(os.path.join(S.DATA, "cut_counts.csv"))
    runs = pd.read_csv(os.path.join(S.DATA, "cut_runs_300k.csv"))
    own = pd.read_csv(os.path.join(S.DATA, "bracket_own_pool_seeds.csv"))
    thr = pd.read_csv(os.path.join(S.DATA, "fluid_threshold.csv"))
    if float(thr["threshold_times_all_miss_rate"].iloc[0]) != FLUID_PRINTED:
        sys.exit("fluid_threshold.csv no longer holds the value the appendix prints")
    cnt = cnt[cnt["label"].isin(GROUPS)]
    if len(cnt) != len(GROUPS):
        sys.exit("cut_counts.csv does not hold the eight groups of the cut tests")

    marks, cells = [], {}
    for _, r in cnt.iterrows():
        lane, level = GROUPS[r["label"]]
        k, n, x = int(r["k_out"]), int(r["n"]), float(r["rate_lo"])
        if float(r["rate_hi"]) != x or int(r["run_length_s"]) not in RUN_LEN[lane]:
            sys.exit("%s: unexpected level or run length" % r["label"])
        if k not in (0, n):
            sys.exit("%s: %d of %d drained, so the count does not fix each run's outcome" % (r["label"], k, n))
        if level is not None:
            g = runs[runs["level"] == level].sort_values("seed")
            seeds, jobs = list(g["seed"]), [str(j) for j in g["job"]]
            has_time = g["score_t_hit80_obs_s"].notna()
            if (k == n and not has_time.all()) or (k == 0 and has_time.any()):
                sys.exit("%s: the scored hit-return times do not agree with the count" % r["label"])
        else:
            g = own[own["label"] == r["label"]].sort_values("seed")
            seeds, jobs = list(g["seed"]), [""] * len(g)
        if len(seeds) != n:
            sys.exit("%s: %d runs listed, the count says %d" % (r["label"], len(seeds), n))
        if (lane, x) in cells:
            sys.exit("%s: two groups in one cell" % r["label"])
        cells[(lane, x)] = (k, n)
        for i, (seed, job) in enumerate(zip(seeds, jobs)):
            marks.append(dict(group=r["label"], lane=lane, rate_after_cut=x, seed=int(seed), job=job,
                              run_length_s=int(r["run_length_s"]), drained=(k == n), stack=i, n=n))
    m = pd.DataFrame(marks)
    # every cell's count is the count of the runs listed in it
    for (lane, x), (k, n) in cells.items():
        g = m[(m["lane"] == lane) & (m["rate_after_cut"] == x)]
        if len(g) != n or int(g["drained"].sum()) != k:
            sys.exit("cell %s %.2f: the runs listed do not give %d of %d" % (lane, x, k, n))

    # layout (inches): the axis title and the levels on top, the grid, then the rule's label and two foot lines
    levels = sorted(m["rate_after_cut"].unique())
    nr, nc = len(ROWS), len(levels)
    cw, ch = 0.47, 0.40
    left = 0.86
    title_in, head_in, under_in, foot_in = 0.17, 0.16, 0.16, 0.27
    W = S.W
    H = title_in + head_in + nr * ch + under_in + foot_in
    fig = plt.figure(figsize=(W, H))
    y_grid = under_in + foot_in
    ax = fig.add_axes([left / W, y_grid / H, nc * cw / W, nr * ch / H])
    ax.set_xlim(0, nc)
    ax.set_ylim(nr, 0)
    for i, (lane, _) in enumerate(ROWS):
        for j, v in enumerate(levels):
            c = cells.get((lane, v))
            if c is None:
                ax.add_patch(Rectangle((j + 0.05, i + 0.05), 0.90, 0.90, fill=False, edgecolor="0.80", lw=0.5,
                                       ls=(0, (2, 2))))
                continue
            k, n = c
            ok = k == n
            col = S.C_HITS if ok else S.C_TRAP
            ax.add_patch(Rectangle((j + 0.05, i + 0.05), 0.90, 0.90, facecolor=col if ok else "white", edgecolor=col,
                                   lw=1.0))
            # round 7e: the cell text 0.5 pt below the figure's text size, so that "drained" clears the cell's border
            ax.text(j + 0.5, i + 0.5, "%d of %d\ndrained" % (k, n), ha="center", va="center", fontsize=S.FS - 0.5,
                    linespacing=1.0, color="white" if ok else S.INK)
    # the all-miss rate: a thin rule between the last level below 1 and the first above it, from the levels' row to
    # the label under the grid
    below = max(j for j, v in enumerate(levels) if v < 1.0)
    above = min(j for j, v in enumerate(levels) if v > 1.0)
    if above != below + 1:
        sys.exit("the levels below and above 1.0 are not neighbours")
    xr = (left + above * cw) / W
    y_lo = (y_grid - under_in + 0.03) / H
    y_hi = (y_grid + nr * ch + head_in) / H
    fig.add_artist(Line2D([xr, xr], [y_lo, y_hi], transform=fig.transFigure, color=S.INK, lw=0.6))
    fig.text(xr - 0.03 / W, y_lo, "1.0 = all-miss rate", ha="right", va="bottom", fontsize=S.FS)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_yticks([i + 0.5 for i in range(nr)])
    ax.set_yticklabels([l for _, l in ROWS], linespacing=1.0)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.xaxis.tick_top()
    ax.set_xticks([j + 0.5 for j in range(nc)])
    ax.set_xticklabels(["%.2f" % v for v in levels])
    ax.tick_params(axis="x", length=0, pad=1.5)
    fig.text((left + nc * cw / 2) / W, 1 - 0.01 / H, "Arrival rate after the cut (× all-miss rate)", ha="center",
             va="top", fontsize=S.FS_LAB)
    fig.text(0.02 / W, 0.02 / H, "† runs of 8,700 s: not drained by the end of the run\n"
             "blank: not tested", ha="left", va="bottom", fontsize=S.FS, linespacing=1.05)
    S.save(fig, "fig_cuts", a.out)
    out = a.out or S.HERE
    m.drop(columns=["stack", "n"]).to_csv(os.path.join(out, "fig_cuts_plotted.csv"), index=False, lineterminator="\n")
    print("cells: %d tested of %d; runs %d; drained %d, not drained %d" % (
        len(cells), nr * nc, len(m), int(m["drained"].sum()), int((~m["drained"]).sum())))
    print(m.groupby(["lane", "rate_after_cut", "drained"]).size().to_string())


if __name__ == "__main__":
    main()

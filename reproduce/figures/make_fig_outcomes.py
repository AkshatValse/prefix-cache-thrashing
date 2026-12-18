"""fig_outcomes: the per-run outcomes of the burst tests (blueprint Sec. 5).

Rows: the 10 pairs of a configuration and an arrival rate (5 configurations, 2 rates each). Columns: the run without the
burst, with the burst, and with the burst under the cap. One marker per run, three per cell, placed by seed value (0, 1, 2
from the left; since the figure review of 2026-12-01 the seed values are not printed). Filled: the run kept its hits to
the end; open: no hits at the end. Under each column, in place of a legend, its outcome and count ("30 of 30 kept hits").

Reads only data/burst_per_run.csv (a byte copy of paper_icml/v4/analysis_2026-11-30/operator/out/per_run.csv). The value
behind each marker is that file's end_hit_followup, the hit fraction of follow-ups over [5,700, 8,700) s of the run:
filled above 0.8, open below 0.2, the two thresholds of operator/scripts/seed_level.py. The script stops if any run lies
between them or if a cell does not hold exactly one run per seed value. Writes fig_outcomes_plotted.csv (one row per
marker) beside the figure.

Run:  <venv python> make_fig_outcomes.py [--out DIR]
"""
import argparse
import os
import sys

import matplotlib
import matplotlib.ticker
import matplotlib.transforms as mtransforms
from matplotlib.lines import Line2D
import pandas as pd

import figstyle as S

# round 6: the standard configuration is labelled "Default" (the paper's new name, decision E2)
# the record's order and names of the five configurations (Table of every test: "standard 1.35, 1.65; own pool 2.5, 4.0;
# vLLM 0.32.0 1.35, 1.65; Llama-3.1-8B 1.35, 1.65; H200 NVL, 600k, 1.5, 2.0"); each differs from the standard one
# (Qwen2.5-7B, SGLang, one A100, 300,000-token pool) in what its name says
CELLS = [("standard", "Default"), ("own_pool", "Native pool"), ("vllm", "vLLM"), ("llama", "Llama-3.1-8B"),
         ("h200_600k", "H200, 600k pool")]
ARMS = [("noburst", "no burst", S.C_HITS), ("burst", "burst", S.C_TRAP), ("capped", "burst\nwith cap", S.C_CAP)]
SEEDS = [0, 1, 2]
KEPT, LOST = 0.8, 0.2
# round 6 (2026-12-01, readability): markers and text larger than the shared style (figstyle.FS 7.5, FS_LAB 8.0)
MS_A, MEW_A = 7.0, 1.2       # panel (a), was 5.2 and 1.1
MS_B, MEW_B = 5.0, 0.9       # panel (b), was 3.4 and 0.8
FS, FS_LAB = 8.0, 8.5
FS_SUB = 7.0                 # round 7d: the subscript of lambda_ref in the rate column's title
LEG = 0.15                   # round 7d: a row on top for the one-line legend (in)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    plt = S.setup()
    plt.rcParams.update({"font.size": FS, "axes.labelsize": FS_LAB, "axes.titlesize": FS_LAB,
                         "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS})
    d = pd.read_csv(os.path.join(S.DATA, "burst_per_run.csv"))
    d = d[d["arm"].isin([x[0] for x in ARMS])]
    if len(d) != 90 or (d["status"] != "finished").any():
        sys.exit("expected the 90 finished runs of the burst tests, found %d" % len(d))

    # rows: configuration and rate, in the record's order; a gap between configurations
    rows, y, ypos = [], 0.0, {}
    for ci, (cell, name) in enumerate(CELLS):
        rates = sorted(d[d["cell"] == cell]["rate"].unique())
        if len(rates) != 2:
            sys.exit("configuration %s: expected 2 rates, found %s" % (cell, rates))
        for r in rates:
            ypos[(cell, r)] = y
            rows.append((cell, name, r, y))
            y += 1.0
        y += 0.45
    y_top, y_bot = -0.75, y - 0.45 - 0.25

    # panel (b) block under panel (a): axes B_AX, its title B_TTL, the column labels B_LAB (inches); 1.10 in in all
    H_A, B_AX, B_TTL, B_LAB = 2.80 + LEG, 0.66, 0.22, 0.32
    H_B = B_AX + B_TTL + B_LAB
    H = H_A + H_B
    fig = plt.figure(figsize=(S.W, H))
    # figure review (2026-12-01): the seed values under the columns, the axis title "Seed value" and the legend are gone;
    # under each column one direct label says the outcome and its count (FOOT in), so the rows get the freed height
    FOOT = 0.34
    ax = fig.add_axes([0.42, (H_B + FOOT) / H, 0.56, (H_A - LEG - FOOT - 0.36) / H])
    dx = 0.22                                             # distance between the seed values of one cell (column = 1)
    plotted = []
    for ai, (arm, label, col) in enumerate(ARMS):
        for cell, name, r, yy in rows:
            g = d[(d["cell"] == cell) & (d["rate"] == r) & (d["arm"] == arm)]
            if sorted(g["seed"]) != SEEDS:
                sys.exit("%s %s %s: expected one run per seed value 0, 1, 2" % (cell, r, arm))
            for si, seed in enumerate(SEEDS):
                run = g[g["seed"] == seed].iloc[0]
                v = float(run["end_hit_followup"])
                if v > KEPT:
                    kept = True
                elif v < LOST:
                    kept = False
                else:
                    sys.exit("%s %s %s seed %s: end hit fraction %.3f is between the two thresholds" % (cell, r, arm, seed, v))
                ax.plot(ai + (si - 1) * dx, yy, ls="none", marker="o", ms=MS_A, mew=MEW_A, mec=col,
                        mfc=col if kept else "white", zorder=3)
                plotted.append(dict(configuration=cell, rate=r, variant=arm, seed=seed, job=int(run["job"]),
                                    end_hit_followup=v, marker="filled (kept its hits)" if kept else "open (no hits at the end)"))
    # thin rules between configurations
    for (cell, name, r, yy), nxt in zip(rows[:-1], rows[1:]):
        if nxt[0] != cell:
            ax.axhline((yy + nxt[3]) / 2, color="0.85", lw=0.5, zorder=1)

    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(y_bot, y_top)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    # y: the rate at each row (tick labels) and the configuration's name once per pair of rows
    ax.set_yticks([r[3] for r in rows])
    ax.set_yticklabels([("%.2f" % r[2]) if round(r[2] * 100) % 10 else ("%.1f" % r[2]) for r in rows])
    ax.tick_params(axis="y", length=0, pad=6)
    tr = ax.get_yaxis_transform()
    for cell, name in CELLS:
        ys = [r[3] for r in rows if r[0] == cell]
        ax.text(-0.72, sum(ys) / 2, name, transform=tr, ha="left", va="center", fontsize=FS)
    # round 7d: on the line of "Rate", so that the unit's line under it has room
    ax.text(-0.72, y_top - 0.30, "Configuration", transform=mtransforms.offset_copy(tr, fig=fig, x=0.0,
            y=FS_LAB * 1.15, units="points"), ha="left", va="baseline", fontsize=FS_LAB)
    # round 7d (decision D3): the rate column says its unit, in the paper's symbol (lambda_ref). The subscript is set
    # as its own text of FS_SUB pt, lowered, so that no glyph is below 7 pt; the pieces are placed right to left.
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pieces = [(")", FS_LAB, 0.0), ("ref", FS_SUB, -2.2), ("× λ", FS_LAB, 0.0)]
    dx_pt = 0.0
    for txt, size, dy_pt in pieces:
        t = ax.text(-0.035, y_top - 0.30, txt, transform=mtransforms.offset_copy(
            tr, fig=fig, x=-dx_pt, y=dy_pt, units="points"), ha="right", va="baseline", fontsize=size)
        dx_pt += t.get_window_extent(rend).width * 72.0 / fig.dpi
    ax.text(-0.035, y_top - 0.30, "(", transform=mtransforms.offset_copy(
        tr, fig=fig, x=-dx_pt, y=0.0, units="points"), ha="right", va="baseline", fontsize=FS_LAB)
    ax.text(-0.035, y_top - 0.30, "Rate", transform=mtransforms.offset_copy(tr, fig=fig, x=0.0, y=FS_LAB * 1.15,
            units="points"), ha="right", va="baseline", fontsize=FS_LAB)
    # one line of legend above the columns: what a filled and a hollow marker are (in ink: the colour is the column's)
    leg = [Line2D([], [], ls="none", marker="o", ms=MS_A * 0.85, mew=MEW_A, mec=S.INK, mfc=S.INK,
                  label="filled: hit state"),
           Line2D([], [], ls="none", marker="o", ms=MS_A * 0.85, mew=MEW_A, mec=S.INK, mfc="white",
                  label="hollow: no hits")]
    fig.legend(handles=leg, loc="upper right", bbox_to_anchor=(0.995, 1 - 0.015 / H), ncol=2, columnspacing=1.0,
               handletextpad=0.1, fontsize=FS)
    # x: the three kinds of run on top; the seed values under each column
    top = ax.secondary_xaxis("top")
    top.set_xticks([0, 1, 2])
    top.set_xticklabels([x[1] for x in ARMS], fontsize=FS_LAB, linespacing=0.95)
    top.tick_params(length=0, pad=3)
    top.spines["top"].set_visible(False)
    ax.set_xticks([])
    # under each column: its runs' outcome at the end and their count, from the markers just drawn
    pl = pd.DataFrame(plotted)
    tr_x = ax.get_xaxis_transform()
    for ai, (arm, label, col) in enumerate(ARMS):
        g = pl[pl["variant"] == arm]
        k = int(g["marker"].str.startswith("filled").sum())
        words = "hit state" if k == len(g) else ("no hits" if k == 0 else None)
        if words is None:
            sys.exit("%s: the runs of one column differ in outcome" % arm)
        ax.text(ai, -0.03, "%d of %d\n%s" % (len(g), len(g), words), transform=tr_x, ha="center", va="top",
                fontsize=FS, linespacing=1.0)
    # round 7d (decision D3): the footer names the runs and their seed values; each column keeps its count and outcome
    ax.text(-0.72, -0.03, "Runs at the end\n(3 seed values)", transform=ax.transAxes, ha="left", va="top",
            fontsize=FS_LAB, linespacing=1.0)
    fig.text(0.005, (H - 0.10) / H, "(a)", ha="left", va="center", fontsize=FS_LAB)

    # panel (b): the latency view. One marker per run: the run's 95th percentile of the first complete reply (arrival of
    # a session to the completion of its first turn, gate wait included; not a time to first token), log axis, same
    # columns and colours as panel (a). Reads data/latency_per_run.csv.
    lat = pd.read_csv(os.path.join(S.DATA, "latency_per_run.csv"))
    lat = lat[lat["arm"].isin([x[0] for x in ARMS])]
    if len(lat) != 90 or lat["W1_fr_p95"].isna().any() or (lat["status"] != "finished").any():
        sys.exit("panel (b): expected 90 finished runs with a first-reply percentile, found %d" % len(lat))
    axb = fig.add_axes([0.42, B_LAB / H, 0.56, B_AX / H])
    offs = [-0.33, -0.22, -0.11, 0.0, 0.11, 0.22, 0.33]
    lat_plotted = []
    for ai, (arm, label, col) in enumerate(ARMS):
        g = lat[lat["arm"] == arm].sort_values(["W1_fr_p95", "cell", "rate", "seed"]).reset_index(drop=True)
        if len(g) != 30:
            sys.exit("panel (b): arm %s has %d runs, expected 30" % (arm, len(g)))
        for i, run in g.iterrows():
            axb.plot(ai + offs[i % len(offs)], run["W1_fr_p95"], ls="none", marker="o", ms=MS_B, mew=MEW_B, mec=col,
                     mfc="white" if arm == "burst" else col, zorder=3)
            lat_plotted.append(dict(arm=arm, cell=run["cell"], rate=run["rate"], seed=int(run["seed"]),
                                    W1_fr_p95_s=run["W1_fr_p95"]))
    axb.set_yscale("log")
    axb.set_ylim(0.5, 2500)
    axb.set_xlim(-0.5, 2.5)
    axb.set_yticks([1, 10, 100, 1000])
    axb.set_yticklabels(["1", "10", "100", "1,000"])
    axb.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    S.open_axes(axb)
    axb.set_xticks([0, 1, 2])
    axb.set_xticklabels([x[1] for x in ARMS], linespacing=0.95)
    axb.tick_params(axis="x", length=0, pad=2)
    fig.text(0.005, (B_LAB + B_AX + 0.12) / H, "(b) First complete reply, 95th percentile of a run (s)", ha="left",
             va="center", fontsize=FS_LAB)
    S.save(fig, "fig_outcomes", a.out)
    out = a.out or S.HERE
    p = pd.DataFrame(plotted)
    p.to_csv(os.path.join(out, "fig_outcomes_plotted.csv"), index=False, lineterminator="\n")
    pd.DataFrame(lat_plotted).to_csv(os.path.join(out, "fig_outcomes_latency_plotted.csv"), index=False,
                                     lineterminator="\n")
    t = p.groupby(["variant", "marker"]).size()
    print("markers: %d (rows %d, columns 3, seed values %s)" % (len(p), len(rows), SEEDS))
    print(t.to_string())


if __name__ == "__main__":
    main()

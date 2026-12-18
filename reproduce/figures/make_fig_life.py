"""fig_life: the lifetime test's 15 runs (blueprint Sec. 5; the existing figures/fig3_life, simplified).

No burst, from an empty cache, 28,800 s (8 hours), five session plans (seed values 101, 108, 127, 128, 129) in three
panels: (a) the 300,000-token pool at 2.0 times the all-miss rate, (b) the same pool at 2.5 times it, (c) a
600,000-token pool at 2.5 times it on the plans of (b). One line per run: the hit fraction of follow-ups per 100 s bin
(every bin of every run holds at least 20 follow-ups). Triangles in (b): the time from which the run had lost its hits
for the rest of the run, as scored.

Against the existing figure: the same series and the same triangles; the sentences inside the panels are gone (the
caption carries them), the time axis is in hours, runs that kept their hits are blue and runs that lost them vermillion,
and the dotted line at 3,000 s is drawn only with --line3000. Integration of 2026-12-01: each panel carries one line
with its outcome ("5 of 5 kept their hits", "5 of 5 lost their hits"), counted from the scored states of
life_runs.csv; the counts are those of Sec. 3.3 of the paper.

Reads only data/life_series.csv and data/life_runs.csv (byte copies of figures/fig3_life/fig3_data.csv and
fig3_marks.csv). Every plotted value is a row of those files.

Run:  <venv python> make_fig_life.py [--line3000] [--out DIR]
"""
import argparse
import os
import sys

import pandas as pd
from matplotlib.lines import Line2D

import figstyle as S

T_END = 28800.0
PANELS = [("A", "(a) 300,000 tokens, rate 2.0×"),
          ("B", "(b) 300,000 tokens, rate 2.5×"),
          ("C", "(c) 600,000 tokens, rate 2.5×")]
SEEDS = [101, 108, 127, 128, 129]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--line3000", action="store_true", help="draw the dotted line at 3,000 s of the existing figure")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    plt = S.setup()
    d = pd.read_csv(os.path.join(S.DATA, "life_series.csv"))
    r = pd.read_csv(os.path.join(S.DATA, "life_runs.csv"))
    if len(r) != 15 or len(d) != 15 * 288 or (d["plotted"] != "yes").any() or (r["checks"] != "pass").any():
        sys.exit("expected 15 runs of 288 valid bins, each with the existing figure's checks passed")

    # 2026-12-01 (round 2): 1.80 in instead of 2.30; the two panels in which every run kept its hits are 0.6 of the height
    # of the panel in which they lost them; the outcome is in the panel title, not floating in the panel
    # round 8h (2026-12-01, step G): 2.05 in, to fill the white space the figure left in its column; nothing else changed
    H, TOP, BOT, GAP = 2.05, 0.17, 0.30, 0.18
    P = H - TOP - BOT - 2 * GAP
    fig, axes = plt.subplots(3, 1, figsize=(S.W, H), sharex=True,
                             gridspec_kw=dict(height_ratios=[0.6, 1.0, 0.6], hspace=GAP / (P / 3), left=0.125,
                                              right=0.975, top=1 - TOP / H, bottom=BOT / H))
    for ax, (arm, title) in zip(axes, PANELS):
        rr = r[r["arm"] == arm]
        if sorted(rr["seed"]) != SEEDS:
            sys.exit("panel %s: expected the five seed values" % arm)
        for _, run in rr.iterrows():
            lost = run["score_state"] == "TIPPED"
            if not lost and run["score_state"] != "GOOD":
                sys.exit("%s: state %s" % (run["run_id"], run["score_state"]))
            g = d[d["run_id"] == run["run_id"]].sort_values("bin_start_s")
            x = (g["bin_start_s"].values + g["bin_end_s"].values) / 2 / 3600.0
            ax.plot(x, g["fu_hit"].values, color=S.C_TRAP if lost else S.C_HITS, lw=0.7, alpha=0.9,
                    solid_capstyle="butt", solid_joinstyle="miter", zorder=3)
        if a.line3000:
            ax.axvline(3000.0 / 3600.0, color=S.SOFT, lw=0.6, ls=(0, (1.2, 1.4)), zorder=1)
        tips = sorted(rr["score_tip_time_s"].dropna())
        # the panel's outcome, counted from the scored states (integration of 2026-12-01)
        n_kept = int((rr["score_state"] == "GOOD").sum())
        msg = ("%d of %d kept their hits" % (n_kept, len(rr))) if n_kept == len(rr) else (
            "%d of %d lost their hits" % (len(rr) - n_kept, len(rr)) if n_kept == 0 else None)
        if msg is None:
            sys.exit("panel %s: neither all runs kept their hits nor all lost them" % arm)
        if tips:
            ax.plot([t / 3600.0 for t in tips], [-0.17] * len(tips), ls="none", marker="^", ms=5.0, mfc=S.INK, mec="white",
                    mew=0.25, clip_on=False, zorder=6)
            ax.legend(handles=[Line2D([], [], ls="none", marker="^", ms=5.0, mfc=S.INK, mec="white", mew=0.25,
                                      label="hits lost from here on")],
                      loc="center right", bbox_to_anchor=(1.0, 0.52), handletextpad=0.1)
        print("panel %s: %d runs, %d kept their hits, %d lost them%s" % (
            arm, len(rr), int((rr["score_state"] == "GOOD").sum()), len(tips),
            " at " + ", ".join(format(int(t), ",") for t in tips) + " s" if tips else ""))
        ax.set_ylim(-0.28 if tips else -0.10, 1.08)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "0.5", "1"])
        ax.set_xlim(0, T_END / 3600.0)
        S.open_axes(ax)
        ax.set_title(title, loc="left", pad=2.0, fontsize=S.FS)
        ax.set_title(msg, loc="right", pad=2.0, fontsize=S.FS)
    axes[1].set_ylabel("Hit fraction of follow-ups", labelpad=3, fontsize=S.FS)
    axes[2].set_xticks(range(0, 9))
    axes[2].set_xlabel("Time since the start of the run (hours)", labelpad=2)
    S.save(fig, "fig_life", a.out)


if __name__ == "__main__":
    main()

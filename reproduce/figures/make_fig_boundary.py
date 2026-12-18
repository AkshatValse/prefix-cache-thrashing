"""fig_boundary: Figure 2 of the paper pass of 2026-12-06 (PLAN_PASS.md Sec. 3, floats list; item A3).

Panel (a), the saturation test (SAT): the engine's all-miss work rate, in multiples of the all-miss rate lref, of every
valid run at 256 and 512 outstanding requests, cache on (filled) and cache off (open), at the 300,000-token pool and at
the engine's native pool. The band is the 95% interval of x_* at the 300,000-token pool (the mean of the 7 cache-on
runs; criterion S there: SATURATED). At the native pool criterion S is UNDECIDED for cache on, so no x_* is drawn.

Panel (b), the cut tests: one row per engine and pool, one mark per cut level after a burst. The text is "k/N": runs
whose hits came back (recovered) of the runs at that level. Filled blue: every run recovered; open vermillion: none did;
half-filled: some did. On the replay the second line gives the runs whose outstanding requests fell (at 0.80) or rose
(at 1.15). The band is x_*'s 95% interval, drawn over the 300,000-token row of SGLang only (where it was measured).
Stage T removed the row of the finer levels from this form. The labels "bracket ..." and "... own pool" below are the
row names of data/cut_counts.csv (data, not printed).

Two modes:
  --prep   reads the score files (sha256 checked), writes data/boundary_sat_runs.csv, data/boundary_sat_summary.csv and
           data/boundary_cuts.csv. The SGLang counts come from data/cut_counts.csv (a byte copy listed in SOURCES.csv).
  default  reads only those CSV files and draws fig_boundary.pdf (+ .png, _grey.png).
Sources and sha256: data/README_boundary.md.

Stage B (2026-12-08) made the default drawing draw_b: stage P's four panels plus a top row for the fine cut test (FINE).

Run (from the directory of this script, figures/):  <venv python> make_fig_boundary.py --prep ; <venv python> make_fig_boundary.py

Stage T (2026-12-06, PLAN_T Sec. 1.7) made the default drawing draw_t: four panels (SGLang 300k, SGLang native pool,
vLLM, replay), y = share of runs whose hits came back, x = arrival rate after the cut, k/N beside each mark, 95%
Clopper-Pearson bars where N >= 4, the x_* band once with its number of runs; no running row, no fill code. The stage A
forms above stay reachable with --stage-a / --only-b. Same data (boundary_cuts.csv, boundary_sat_summary.csv).
"""
import argparse
import csv
import hashlib
import json
import os
import sys

import figstyle as S

HERE = S.HERE
V4 = os.path.dirname(HERE)
NRW = os.path.dirname(os.path.dirname(os.path.dirname(V4)))   # .../Nova-Research-wt
SAT_JSON = os.path.join(V4, "plan", "score_files_2026-12-06", "score_sat.json")
TRACE_JSON = os.path.join(V4, "plan", "score_files_2026-12-06", "score_trace.json")
FINE_JSON = os.path.join(V4, "plan", "score_files_2026-12-08", "score_fine.json")
VCUT_JSON = os.path.join(NRW, "vcut-reg", "paper_icml", "vcut_2026-12-02", "score_vcut.json")
SHA = {
    SAT_JSON: "54c6d4b92232c19d60cc7ca4cc2faca3aebb57010022fe14b89f837bfcfe1a54",
    TRACE_JSON: "3bcdd82c23da86d03c51763b6a4283b384c55e0574b6f1e4e3161627f1b917ba",
    FINE_JSON: "189d45dab1019b3712e0942bb4ec309677eb981c9b55bd180a96a7291e2b8d7e",
    VCUT_JSON: "9faecedaca88747029afd21ddae22abdde3bc64d093569c50b16d7b6840e9377",
}
# cut_counts.csv label -> (row of panel (b), level)
SGL = {
    "deep cut to 0.15": ("sgl300", 0.15), "deep cut to 0.30": ("sgl300", 0.30),
    "bracket 0.80 at 300k": ("sgl300", 0.80), "cut test 0.85": ("sgl300", 0.85),
    "cut test 1.15": ("sgl300", 1.15), "bracket 1.15 at 300k": ("sgl300", 1.15),
    "bracket 0.80 own pool": ("sglnat", 0.80), "bracket 1.15 own pool": ("sglnat", 1.15),
}
ROWS = [("sgl300", "SGLang\n300k"), ("sglnat", "SGLang\nnative"),
        ("vllm", "vLLM\n300k"), ("replay", "replay\n300k")]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def load(path):
    got = sha(path)
    if got != SHA[path]:
        sys.exit("sha256 of %s is %s, expected %s" % (path, got, SHA[path]))
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_csv(name, header, rows):
    with open(os.path.join(S.DATA, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print("wrote data/%s (%d rows)" % (name, len(rows)))


def prep():
    sat = load(SAT_JSON)
    runs = [r for r in sat["runs"] if r["arm"] in ("ON", "OFF") and r["valid"]]
    write_csv("boundary_sat_runs.csv", ["run_id", "pool", "arm", "n", "seed", "x"],
              [[r["run_id"], r["pool"], r["arm"], r["n"], r["seed"], "%.6f" % r["x"]] for r in sorted(
                  runs, key=lambda r: (r["pool"], r["arm"], r["n"], r["seed"]))])
    summ = []
    for pool in ("300k", "native"):
        p = sat["pools"][pool]
        xs = p["x_star"]
        summ.append([pool, xs["name"], "%.6f" % xs["c"], "%.6f" % xs["lo"], "%.6f" % xs["hi"], xs["k"],
                     p["S_ON"]["status"], p["S_OFF"]["status"]])
    write_csv("boundary_sat_summary.csv", ["pool", "name", "c", "lo", "hi", "k", "S_ON", "S_OFF"], summ)

    rows = []
    agg = {}
    with open(os.path.join(S.DATA, "cut_counts.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["label"] not in SGL:
                continue
            key = SGL[r["label"]]
            a = agg.setdefault(key, [0, 0, set()])
            a[0] += int(r["k_out"])
            a[1] += int(r["n"])
            a[2].add(r["run_length_s"])
    for (row, lvl), (k, n, lens) in sorted(agg.items()):
        rows.append([row, "%.2f" % lvl, n, k, "", "", "+".join(sorted(lens)), "data/cut_counts.csv", ""])
    vc = load(VCUT_JSON)
    for lvl in (0.8, 1.15):
        rr = [r for r in vc["per_run"] if r["level"] == lvl and r["valid"] and r["complete"]]
        k = sum(1 for r in rr if r["measure"]["recovered"])
        rows.append(["vllm", "%.2f" % lvl, len(rr), k, "", "", "43200", "score_vcut.json per_run[*].measure.recovered", ""])
    tr = load(TRACE_JSON)
    per = tr["cut"]["per_run"]
    for lvl in ("0.80", "1.15"):
        rr = [v for v in per.values() if v["level"] == lvl and v["V1"] and v["complete"]]
        k = sum(1 for v in rr if v["hits_back"])
        fell = sum(1 for v in rr if v["cls"] == "BELOW")
        rose = sum(1 for v in rr if v["cls"] == "ABOVE")
        rows.append(["replay", lvl, len(rr), k, fell, rose, "43200", "score_trace.json cut.per_run[*].hits_back, cls", ""])
    # FINE (the fine cut test): per level and pool, from the sha-checked copy of score_fine.json (paper pass, stage B).
    # k_recovered = runs with measure.hits_back (within the 12 h run); k_fell = cls BELOW; k_rose = cls ABOVE;
    # k_other = every other class (UNDECIDED).
    fine = load(FINE_JSON)
    for half, row in (("P300", "fine300"), ("NAT", "finenat")):
        for lvl in sorted({r["level"] for r in fine["per_run"] if r["half"] == half}):
            rr = [r for r in fine["per_run"] if r["half"] == half and r["level"] == lvl]
            kb = sum(1 for r in rr if r["measure"]["hits_back"])
            kf = sum(1 for r in rr if r["cls"] == "BELOW")
            ku = sum(1 for r in rr if r["cls"] == "ABOVE")
            lens = {int(round(r["measure"]["t_end_run"], -2)) for r in rr}
            if lens != {43200}:
                sys.exit("FINE run lengths at %s %s: %r" % (half, lvl, lens))
            rows.append([row, "%.2f" % lvl, len(rr), kb, kf, ku, "43200",
                         "score_fine.json per_run[*].measure.hits_back, cls", len(rr) - kf - ku])
    write_csv("boundary_cuts.csv", ["row", "level", "n", "k_recovered", "k_fell", "k_rose", "run_length_s", "source",
                                    "k_other"], rows)
    L4 = fine["L4"]
    write_csv("boundary_fine_summary.csv", ["name", "centre", "lo", "hi", "n_decided", "status"],
              [["L4 (Firth)", "%.4f" % L4["centre"], "%.4f" % L4["interval"][0], "%.4f" % L4["interval"][1],
                L4["n_decided"], L4["status"]]])


def read_csv(name):
    with open(os.path.join(S.DATA, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def clopper_pearson(k, n, a=0.05):
    """Two-sided 95% Clopper-Pearson interval of k successes in n trials."""
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


# Stage T (2026-12-06, PLAN_T Sec. 1.7): one panel per engine and pool; the panel title is the series' direct label.
# The 300,000-token SGLang series (the only one with deep cuts and the measured x_*) has the full top row.
PANELS = [("sgl300", "SGLang, 300,000-token pool"), ("sglnat", "SGLang,\nnative pool"),
          ("vllm", "vLLM,\n300,000 tokens"), ("replay", "Replay,\nSGLang 300,000")]


def draw_t(out):
    """Fig. 2 of stage T: share of runs whose hits came back against the arrival rate after the cut; k/N beside each
    mark; 95% Clopper-Pearson bars where N >= 4; the measured x_* band once (SGLang, 300,000 tokens, where it was
    measured), labelled with its number of runs. No running test is drawn; no fill code."""
    plt = S.setup()
    from matplotlib.patches import Rectangle
    summ = {r["pool"]: r for r in read_csv("boundary_sat_summary.csv")}
    cuts = read_csv("boundary_cuts.csv")
    xs = summ["300k"]
    if xs["name"] != "x_*" or xs["S_ON"] != "SATURATED":
        sys.exit("the 300k summary is not an x_* with S SATURATED")
    lo, hi, nx = float(xs["lo"]), float(xs["hi"]), int(xs["k"])
    fig = plt.figure(figsize=(S.W, 2.55))
    gs = fig.add_gridspec(2, 3, hspace=0.75, wspace=0.12, left=0.125, right=0.985, top=0.93, bottom=0.135)

    def t(x):
        """Plot position of a level: linear from 0.70 up; the deep cuts 0.15 and 0.30 sit in a compressed stretch
        left of a break mark on the axis."""
        return x if x >= 0.70 else 0.36 + (x - 0.15) * (0.16 / 0.15)

    def series(ax, row):
        pts = sorted(((float(r["level"]), int(r["k_recovered"]), int(r["n"])) for r in cuts if r["row"] == row))
        if not pts:
            sys.exit("no cut rows for %s" % row)
        ax.plot([t(p[0]) for p in pts], [p[1] / p[2] for p in pts], color=S.SOFT, lw=0.6, zorder=1)
        for x, k, n in pts:
            y, px = k / n, t(x)
            col = S.C_HITS if k > 0 else S.C_TRAP
            top = y
            if n >= 4:
                a, b = clopper_pearson(k, n)
                top = b
                ax.plot([px, px], [a, b], color=col, lw=0.9, zorder=2)
                for e in (a, b):
                    ax.plot([px - 0.015, px + 0.015], [e, e], color=col, lw=0.9, zorder=2)
            ax.plot([px], [y], "o" if k > 0 else "s", ms=3.6, color=col, mec=col, zorder=3)
            lab = "%d/%d" % (k, n)
            if abs(x - 0.85) < 1e-9:              # the 8,700 s cut test, next to the 0.80 level
                ax.text(px - 0.03, 0.0, "at 0.85: " + lab, ha="right", va="center", fontsize=S.FS)
            elif y > 0.5 or x > 1.0:               # above the mark, or above its bar
                ax.text(px, top + 0.07, lab, ha="center", va="bottom", fontsize=S.FS)
            else:
                ax.text(px - 0.04, y, lab, ha="right", va="center", fontsize=S.FS)

    for i, (row, title) in enumerate(PANELS):
        ax = fig.add_subplot(gs[0, :] if i == 0 else gs[1, i - 1])
        S.open_axes(ax)
        series(ax, row)
        ax.set_ylim(-0.12, 1.35)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "0.5", "1"] if i <= 1 else [])
        if i == 0:
            ax.add_patch(Rectangle((lo, -0.12), hi - lo, 1.47, color=S.BAND, lw=0, zorder=0))
            ax.annotate("measured all-miss work\nrate (95%%, %d runs)" % nx, xy=(lo, 0.36),
                        xytext=(0.315, 0.30), ha="left", va="center", fontsize=S.FS, linespacing=0.95,
                        arrowprops=dict(arrowstyle="-|>", lw=0.5, color=S.INK, mutation_scale=5,
                                        shrinkA=1, shrinkB=0))
            ax.set_xlim(0.30, 1.24)
            ax.set_xticks([t(v) for v in (0.15, 0.30, 0.80, 0.85, 1.15)])
            ax.set_xticklabels(["0.15", "0.30", "0.80", "", "1.15"])
            tr = ax.get_xaxis_transform()            # break mark between the deep cuts and 0.80
            for dx in (-0.006, 0.006):
                ax.plot([0.62 + dx - 0.005, 0.62 + dx + 0.005], [-0.04, 0.04], transform=tr, color=S.INK,
                        lw=0.6, clip_on=False, zorder=4)
            ax.set_title(title, fontsize=S.FS, pad=1.0)
        else:
            ax.set_xlim(0.62, 1.33)
            ax.set_xticks([0.80, 1.15])
            ax.set_xticklabels(["0.80", "1.15"])
            ax.set_title(title, fontsize=S.FS, pad=1.0, linespacing=0.95)
    fig.text(0.555, 0.005, "arrival rate after the cut (× all-miss rate)", ha="center", va="bottom",
             fontsize=S.FS)
    fig.text(0.005, 0.53, "share of runs whose hits came back", rotation=90, ha="left", va="center", fontsize=S.FS)
    S.save(fig, "fig_boundary", out)


# Stage P (2026-12-06, SP/STYLE_BRIEF.md Sec. 8): four panels in a 2 x 2 grid on one LINEAR x axis 0 to 1.2 (no broken
# axis), the same in every panel; filled circles = share of replications back in the hit state, k/N beside each;
# 95% Clopper-Pearson bars where N >= 4; on the replay, open diamonds = share whose number of active sessions
# decreased; a dotted line at the all-miss rate (1) in every panel; the measured saturated service rate's 95% band only
# in the panel where it was measured (SGLang, 300,000 tokens). Shape and a legend carry the meaning, not colour.
PANELS_P = [("sgl300", "SGLang, pool 300,000"), ("sglnat", "SGLang, native pool"),
            ("vllm", "vLLM, pool 300,000"), ("replay", "Replay (SGLang)")]


def draw_p(out):
    plt = S.setup()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    summ = {r["pool"]: r for r in read_csv("boundary_sat_summary.csv")}
    cuts = read_csv("boundary_cuts.csv")
    xs = summ["300k"]
    if xs["name"] != "x_*" or xs["S_ON"] != "SATURATED":
        sys.exit("the 300k summary is not an x_* with S SATURATED")
    lo, hi, nx = float(xs["lo"]), float(xs["hi"]), int(xs["k"])
    H = 2.62
    fig = plt.figure(figsize=(S.W, H))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.10, left=0.13, right=0.985, top=1 - 0.17 / H,
                          bottom=0.70 / H)
    col = S.C_HITS
    axes = []
    for i, (row, title) in enumerate(PANELS_P):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        axes.append(ax)
        S.open_axes(ax)
        ax.axvline(1.0, color=S.SOFT, lw=0.6, ls=(0, (1, 1.5)), zorder=0)
        if row == "sgl300":
            ax.add_patch(Rectangle((lo, -0.2), hi - lo, 1.6, color=S.BAND, lw=0, zorder=0))
        pts = sorted(((float(r["level"]), int(r["k_recovered"]), int(r["n"]),
                       r["k_fell"]) for r in cuts if r["row"] == row))
        if not pts:
            sys.exit("no cut rows for %s" % row)
        ax.plot([p[0] for p in pts], [p[1] / p[2] for p in pts], color=S.SOFT, lw=0.6, zorder=1)
        for x, k, n, kf in pts:
            y = k / n
            top = y
            if n >= 4:
                a, b = clopper_pearson(k, n)
                top = b
                ax.plot([x, x], [a, b], color=col, lw=0.8, zorder=2)
                for e in (a, b):
                    ax.plot([x - 0.025, x + 0.025], [e, e], color=col, lw=0.8, zorder=2)
            ax.plot([x], [y], "o", ms=3.8, color=col, mec=col, zorder=3)
            lab = "%d/%d" % (k, n)
            if abs(x - 0.85) < 1e-9:                    # next to 0.80: label below-right of the mark
                ax.text(x + 0.05, y + 0.02, lab, ha="left", va="bottom", fontsize=S.FS)
            elif row == "replay" and abs(x - 0.80) < 1e-9:
                ax.text(x - 0.05, y, lab, ha="right", va="center", fontsize=S.FS)
            elif row == "sgl300" and abs(x - 0.30) < 1e-9:   # beside 0.15: label right of the mark
                ax.text(x + 0.04, y + 0.07, lab, ha="left", va="bottom", fontsize=S.FS)
            elif y > 0.5:
                ax.text(x, min(top, 1.0) + 0.07, lab, ha="center", va="bottom", fontsize=S.FS)
            else:
                ax.text(x, top + 0.07, lab, ha="center", va="bottom", fontsize=S.FS)
            if row == "replay" and kf != "":
                kf = int(kf)
                yf = kf / n
                ax.plot([x], [yf], "D", ms=4.2, mfc="white", mec=S.INK, mew=0.8, zorder=4)
                ax.text(x - 0.07, yf + (0.13 if kf == 0 else 0.0), "%d/%d" % (kf, n), ha="right",
                        va="center", fontsize=S.FS, color=S.INK)
        ax.set_xlim(0.0, 1.27)
        # round 2 (SP/revise_R2.md): the ticks are the cut levels that were run, so each mark's level is read off
        ax.set_xticks([0, 0.3, 0.8, 1.15])
        ax.set_xticklabels(["0", "0.3", "0.8", "1.15"] if i >= 2 else [])
        ax.set_ylim(-0.12, 1.32)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "0.5", "1"] if i % 2 == 0 else [])
        ax.set_title(title, fontsize=S.FS, pad=1.5)
    fig.text(0.56, 0.40 / H, "Arrival rate after the cut (× all-miss rate)", ha="center",
             va="bottom", fontsize=S.FS)
    fig.text(0.005, 0.5 * (1 - 0.17 / H + 0.70 / H), "Share of replications back in hit state",
             rotation=90, ha="left", va="center", fontsize=S.FS)
    handles = [Line2D([], [], marker="o", ls="", ms=3.8, color=col, label="back in the hit state"),
               Line2D([], [], marker="D", ls="", ms=4.2, mfc="white", mec=S.INK, mew=0.8,
                      label="active sessions decreased"),
               Line2D([], [], color=S.SOFT, lw=0.6, ls=(0, (1, 1.5)), label="all-miss rate"),
               Patch(color=S.BAND, lw=0, label="boundary, 95%")]
    print("band: measured saturated service rate, 95%% interval [%.3f, %.3f] from %d runs" % (lo, hi, nx))
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.53, 0.0), fontsize=S.FS,
               columnspacing=0.8, handlelength=1.2, borderaxespad=0.1)
    S.save(fig, "fig_boundary", out)


# Stage B (2026-12-08, WORKLIST F7, rulings B1 and B12): the fine cut test (FINE) is added as a top row of two panels on a
# zoomed x axis (0.87 to 1.13 at the 300,000-token pool; 0.97 to 1.08 at the native pool), where the levels lie 0.05
# apart. Class marks and hits-back marks are drawn apart: filled circle = share of runs with hits back within the 12 h
# run; open diamond = share of runs classed below (hits back, or the number of sessions in the system falling). The
# counts k/N of each kind are printed in two lines above each level (diamond line, then circle line), so that a level
# where 6 of 6 runs are classed below but hits came back in 1 of 6 shows both. The interval of the fine test's boundary
# (L4: Firth centre and 95% profile interval, as the record prints them) is a bracket under the 300,000-token panel. The
# four panels below are those of stage P (draw_p), unchanged but for the legend and the y label.
def draw_b(out, name="fig_boundary"):
    plt = S.setup()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    summ = {r["pool"]: r for r in read_csv("boundary_sat_summary.csv")}
    cuts = read_csv("boundary_cuts.csv")
    fsum = read_csv("boundary_fine_summary.csv")[0]
    xs = summ["300k"]
    if xs["name"] != "x_*" or xs["S_ON"] != "SATURATED":
        sys.exit("the 300k summary is not an x_* with S SATURATED")
    lo, hi, nx = float(xs["lo"]), float(xs["hi"]), int(xs["k"])
    l4c, l4lo, l4hi = float(fsum["centre"]), float(fsum["lo"]), float(fsum["hi"])
    H = 4.05
    fig = plt.figure(figsize=(S.W, H))
    top, bot, left, right = 1 - 0.34 / H, 0.95 / H, 0.13, 0.985
    gs = fig.add_gridspec(3, 1, height_ratios=[1.55, 1.0, 1.0], hspace=0.50, left=left, right=right, top=top,
                          bottom=bot)
    gs0 = gs[0].subgridspec(1, 2, width_ratios=[1.7, 1.0], wspace=0.12)
    gs1 = gs[1:].subgridspec(2, 2, hspace=0.42, wspace=0.10)
    col = S.C_HITS
    ylab_x = 0.005

    # ---- top row: the fine cut test
    fine_panels = [("fine300", "SGLang, pool 300,000: fine cuts", (0.87, 1.13), [0.90, 0.95, 1.00, 1.05, 1.10]),
                   ("finenat", "SGLang native,\nfine cuts", (0.965, 1.085), [1.00, 1.05])]
    ymin, ymax = -0.50, 1.62
    for i, (row, title, xl, ticks) in enumerate(fine_panels):
        ax = fig.add_subplot(gs0[0, i])
        S.open_axes(ax)
        ax.axvline(1.0, color=S.SOFT, lw=0.6, ls=(0, (1, 1.5)), zorder=0)
        span = xl[1] - xl[0]
        if row == "fine300":
            ax.add_patch(Rectangle((lo, ymin), hi - lo, 1.0 - ymin + 0.1, color=S.BAND, lw=0, zorder=0))
        pts = sorted(((float(r["level"]), int(r["n"]), int(r["k_recovered"]), int(r["k_fell"]))
                      for r in cuts if r["row"] == row))
        if not pts:
            sys.exit("no cut rows for %s" % row)
        off = 0.028 * span
        ax.plot([p[0] + off for p in pts], [p[3] / p[1] for p in pts], color=S.SOFT, lw=0.6, zorder=1)
        ax.plot([p[0] - off for p in pts], [p[2] / p[1] for p in pts], color=S.SOFT, lw=0.6, ls=(0, (3, 1.5)),
                zorder=1)
        for x, n, kb, kf in pts:
            ax.plot([x - off], [kb / n], "o", ms=3.8, color=col, mec=col, zorder=3)
            ax.plot([x + off], [kf / n], "D", ms=4.2, mfc="white", mec=S.INK, mew=0.8, zorder=4)
            ax.text(x, 1.40, "%d/%d" % (kf, n), ha="center", va="center", fontsize=S.FS)
            ax.text(x, 1.17, "%d/%d" % (kb, n), ha="center", va="center", fontsize=S.FS)
        # keys of the two count lines, at the left of the panel
        ax.plot([xl[0] + 0.018 * span], [1.40], "D", ms=4.2, mfc="white", mec=S.INK, mew=0.8, clip_on=False)
        ax.plot([xl[0] + 0.018 * span], [1.17], "o", ms=3.8, color=col, mec=col, clip_on=False)
        if row == "fine300":
            by = -0.32
            ax.plot([l4lo, l4hi], [by, by], color=S.INK, lw=1.0, zorder=4)
            for e in (l4lo, l4hi):
                ax.plot([e, e], [by - 0.08, by + 0.08], color=S.INK, lw=1.0, zorder=4)
            ax.plot([l4c], [by], "|", ms=7, mew=1.4, color=S.INK, zorder=5)
        ax.set_xlim(*xl)
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(ticks)
        ax.set_xticklabels(["%.2f" % v for v in ticks])
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "0.5", "1"] if i == 0 else [])
        ax.spines["left"].set_bounds(0, 1)
        ax.set_title(title, fontsize=S.FS, pad=1.5, linespacing=0.95)

    # ---- the four panels of stage P
    for i, (row, title) in enumerate(PANELS_P):
        ax = fig.add_subplot(gs1[i // 2, i % 2])
        S.open_axes(ax)
        ax.axvline(1.0, color=S.SOFT, lw=0.6, ls=(0, (1, 1.5)), zorder=0)
        if row == "sgl300":
            ax.add_patch(Rectangle((lo, -0.2), hi - lo, 1.6, color=S.BAND, lw=0, zorder=0))
        pts = sorted(((float(r["level"]), int(r["k_recovered"]), int(r["n"]),
                       r["k_fell"]) for r in cuts if r["row"] == row))
        if not pts:
            sys.exit("no cut rows for %s" % row)
        ax.plot([p[0] for p in pts], [p[1] / p[2] for p in pts], color=S.SOFT, lw=0.6, zorder=1)
        for x, k, n, kf in pts:
            y = k / n
            top_ = y
            if n >= 4:
                a, b = clopper_pearson(k, n)
                top_ = b
                ax.plot([x, x], [a, b], color=col, lw=0.8, zorder=2)
                for e in (a, b):
                    ax.plot([x - 0.025, x + 0.025], [e, e], color=col, lw=0.8, zorder=2)
            ax.plot([x], [y], "o", ms=3.8, color=col, mec=col, zorder=3)
            lab = "%d/%d" % (k, n)
            if abs(x - 0.85) < 1e-9:
                ax.text(x + 0.05, y + 0.02, lab, ha="left", va="bottom", fontsize=S.FS)
            elif row == "replay" and abs(x - 0.80) < 1e-9:
                ax.text(x - 0.05, y, lab, ha="right", va="center", fontsize=S.FS)
            elif row == "sgl300" and abs(x - 0.30) < 1e-9:
                ax.text(x + 0.04, y + 0.07, lab, ha="left", va="bottom", fontsize=S.FS)
            elif y > 0.5:
                ax.text(x, min(top_, 1.0) + 0.07, lab, ha="center", va="bottom", fontsize=S.FS)
            else:
                ax.text(x, top_ + 0.07, lab, ha="center", va="bottom", fontsize=S.FS)
            if row == "replay" and kf != "":
                kf = int(kf)
                yf = kf / n
                ax.plot([x], [yf], "D", ms=4.2, mfc="white", mec=S.INK, mew=0.8, zorder=4)
                ax.text(x - 0.07, yf + (0.13 if kf == 0 else 0.0), "%d/%d" % (kf, n), ha="right",
                        va="center", fontsize=S.FS, color=S.INK)
        ax.set_xlim(0.0, 1.27)
        ax.set_xticks([0, 0.3, 0.8, 1.15])
        ax.set_xticklabels(["0", "0.3", "0.8", "1.15"] if i >= 2 else [])
        ax.set_ylim(-0.12, 1.32)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "0.5", "1"] if i % 2 == 0 else [])
        ax.set_title(title, fontsize=S.FS, pad=1.5)
    fig.text(0.56, 0.64 / H, "Arrival rate after the cut (× cache-off rate)", ha="center", va="bottom",
             fontsize=S.FS)
    fig.text(ylab_x, 0.5 * (top + bot), "Share of runs", rotation=90, ha="left", va="center", fontsize=S.FS)
    handles = [Line2D([], [], marker="o", ls="", ms=3.8, color=col, label="hits back"),
               Line2D([], [], marker="D", ls="", ms=4.2, mfc="white", mec=S.INK, mew=0.8,
                      label="classed below"),
               Line2D([], [], color=S.SOFT, lw=0.6, ls=(0, (1, 1.5)), label="cache-off rate"),
               Line2D([], [], color=S.INK, lw=1.0, marker="|", ms=7, mew=1.4, label="fine-test boundary, 95%"),
               Patch(color=S.BAND, lw=0, label="deep-queue throughput, 95%")]   # stage FX m16: was "measured boundary"
    print("band: measured saturated service rate, 95%% interval [%.3f, %.3f] from %d runs" % (lo, hi, nx))
    print("bracket: fine test centre %.4f, interval [%.4f, %.4f]" % (l4c, l4lo, l4hi))
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.53, 0.0), fontsize=S.FS,
               columnspacing=0.8, handlelength=1.5, borderaxespad=0.1)
    S.save(fig, name, out)


def draw_two(out, coarse=False):
    """Fig. 3. Default: the fine cuts at the 300,000-token pool alone, printed height 1.34 in: per nominal level the
    share of runs classed below (open diamond) and the share with hits back (filled circle), k/N; the fitted boundary
    (bar), the band of the deep-queue throughput, the cache-off rate (dotted). With coarse=True a panel (a) with the
    coarse cuts stands above it (one row per test, round marks filled by the share of runs whose hits came back, k/N;
    the replay's classed-below mark as an open diamond), printed height 2.75 in; the appendix figure
    fig_boundary_full shows those cuts in every case."""
    plt = S.setup()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    summ = {r["pool"]: r for r in read_csv("boundary_sat_summary.csv")}
    cuts = read_csv("boundary_cuts.csv")
    fsum = read_csv("boundary_fine_summary.csv")[0]
    xs = summ["300k"]
    if xs["name"] != "x_*" or xs["S_ON"] != "SATURATED":
        sys.exit("the 300k summary is not an x_* with S SATURATED")
    lo, hi = float(xs["lo"]), float(xs["hi"])
    l4c, l4lo, l4hi = float(fsum["centre"]), float(fsum["lo"]), float(fsum["hi"])
    H = 2.75 if coarse else 1.34
    yb0 = 1.02 if coarse else 0.74          # bottom of the fine-cut axes, inches
    fig = plt.figure(figsize=(S.W, H))
    left, right = 0.16, 0.965

    def ax_at(y0, h):
        return fig.add_axes([left, y0 / H, right - left, h / H])
    axb = ax_at(yb0, 0.56)
    ink, soft = S.INK, S.SOFT
    if coarse:
        # ---- panel (a): a grid of counts. Rows = the four tests, columns = the cut levels that occur (equally spaced
        # categories, increasing). A cell with runs: one round mark whose filled share is the share of runs with hits back
        # (k_recovered / n) and the count k/N beside it; where the data file holds a classed-below count (k_fell) that differs
        # from the hits-back count, also an open diamond with its own k/N, right of the round mark. An empty cell stays empty.
        from matplotlib.patches import Wedge
        from matplotlib.transforms import ScaledTranslation
        GRID = [("sgl300", "SGLang (300k)"), ("sglnat", "SGLang (native)"), ("vllm", "vLLM (300k)"),
                ("replay", "replay (SGLang)")]
        LEVELS = sorted({float(r["level"]) for r in cuts if r["row"] in dict(GRID)})
        ax = fig.add_axes([0.305, 1.98 / H, right - 0.305, 0.75 / H])
        S.open_axes(ax)
        ax.spines["left"].set_visible(False)
        RAD = 0.052                       # radius of the round mark, inches
        col = S.C_HITS
        nrow = len(GRID)
        for ri, (row, _name) in enumerate(GRID):
            y = nrow - 1 - ri
            for r in cuts:
                if r["row"] != row:
                    continue
                ci = LEVELS.index(float(r["level"]))
                n, k = int(r["n"]), int(r["k_recovered"])
                kf = r["k_fell"]
                dual = kf != "" and int(kf) != k
                # stage FX (2026-12-09, FAULTS_RANKED m17): a cell with both marks (the replay at 0.80) keeps the pair
                # centred on its own tick (circle at -0.62, diamond at +0.16), so that neither mark nor count drifts toward
                # the next level's column (was -0.55 and +0.34)
                cx = ci - (0.62 if dual else 0.30)
                ring = Wedge((0, 0), RAD, 0, 360, facecolor="white", edgecolor=col, lw=0.8,
                             transform=fig.dpi_scale_trans + ScaledTranslation(cx, y, ax.transData), clip_on=False,
                             zorder=3)
                ax.add_patch(ring)
                if k > 0:
                    share = k / n
                    wd = Wedge((0, 0), RAD, 90 - 360 * share, 90, facecolor=col, edgecolor=col, lw=0.8,
                               transform=fig.dpi_scale_trans + ScaledTranslation(cx, y, ax.transData), clip_on=False,
                               zorder=4)
                    ax.add_patch(wd)
                ax.text(cx + 0.16, y, "%d/%d" % (k, n), ha="left", va="center", fontsize=S.FS, color=ink)
                if dual:
                    qx = ci + 0.16
                    ax.plot([qx], [y], "D", ms=4.2, mfc="white", mec=ink, mew=0.8, zorder=4, clip_on=False)
                    ax.text(qx + 0.15, y, "%d/%d" % (int(kf), n), ha="left", va="center", fontsize=S.FS, color=ink)
        ax.axvline(3.5, ymin=0.0, ymax=0.80, color=soft, lw=0.6, ls=(0, (1, 1.5)), zorder=0)
        ax.text(3.5, nrow - 0.35, "cache-off rate", ha="center", va="bottom", fontsize=S.FS, color=ink)
        ax.set_xlim(-0.55, 4.95)
        ax.set_ylim(-0.6, nrow + 0.65)
        ax.set_xticks(range(len(LEVELS)))
        ax.set_xticklabels(["%.2f" % v for v in LEVELS])
        ax.set_yticks(range(nrow))
        ax.set_yticklabels([name for _r, name in reversed(GRID)])
        ax.tick_params(axis="y", length=0, pad=3)
        ax.set_xlabel("arrival rate after the cut (× cache-off rate)", fontsize=S.FS, labelpad=1.0)
        fig.text(0.005, 1.0 - 0.02, "(a)", fontsize=S.FS_LAB, fontweight="bold", ha="left", va="top")

    # ---- panel (b). One rule for the labels: the count of an open "classed below" mark stands above it, the count of a
    # filled "hits back" mark stands under it, each clear of the lines; the exceptions (nudged sideways) are listed in LAB.
    ax = axb
    S.open_axes(ax)
    ymin, ymax = -1.45, 1.85
    ax.axvline(1.0, color=soft, lw=0.6, ls=(0, (1, 1.5)), zorder=0)
    ax.add_patch(Rectangle((lo, ymin), hi - lo, 1.0 - ymin + 0.1, color=S.BAND, lw=0, zorder=0))
    pts = sorted(((float(r["level"]), int(r["n"]), int(r["k_recovered"]), int(r["k_fell"]))
                  for r in cuts if r["row"] == "fine300"))
    off = 0.0085
    ax.plot([p[0] + off for p in pts], [p[3] / p[1] for p in pts], color=soft, lw=0.6, zorder=1)
    ax.plot([p[0] - off for p in pts], [p[2] / p[1] for p in pts], color=soft, lw=0.6, ls=(0, (3, 1.5)), zorder=1)
    # nudges (data units, x) of a label from the centre of its mark: the circle label at 0.90 and at 1.00 stands to the
    # left of the dotted line, the diamond label at 1.00 stands to the right of the grey band
    DX = {("o", 0.90): -0.006, ("o", 1.00): -0.006, ("D", 1.00): 0.0}
    for x, n, kb, kf in pts:
        yb, yf = kb / n, kf / n
        ax.plot([x - off], [yb], "o", ms=3.8, color=S.C_HITS, mec=S.C_HITS, zorder=3)
        ax.plot([x + off], [yf], "D", ms=4.2, mfc="white", mec=ink, mew=0.8, zorder=4)
        ax.text(x - off + DX.get(("o", round(x, 2)), 0.0), yb - 0.20, "%d/%d" % (kb, n), ha="center", va="top",
                fontsize=S.FS)
        if abs(x - 1.00) < 1e-9:
            # the diamond at 1.00 sits on the left edge of the band: its count stands right of the band, joined by a thin line
            ax.plot([x + off + 0.002, hi + 0.003], [yf + 0.12, yf + 0.50], color=soft, lw=0.4, zorder=1)
            ax.text(hi + 0.004, yf + 0.50, "%d/%d" % (kf, n), ha="left", va="center", fontsize=S.FS)
        else:
            ax.text(x + off + (0.006 if abs(x - 1.05) < 1e-9 else 0.0), yf + 0.20, "%d/%d" % (kf, n), ha="center",
                    va="bottom", fontsize=S.FS)
    by = -1.12
    ax.plot([l4lo, l4hi], [by, by], color=ink, lw=1.0, zorder=4)
    for e in (l4lo, l4hi):
        ax.plot([e, e], [by - 0.16, by + 0.16], color=ink, lw=1.0, zorder=4)
    ax.plot([l4c], [by], "|", ms=7, mew=1.4, color=ink, zorder=5)
    ax.set_xlim(0.858, 1.125)
    ax.set_ylim(ymin, ymax)
    ax.set_xticks([0.90, 0.95, 1.00, 1.05, 1.10])
    ax.set_xticklabels(["0.90", "0.95", "1.00", "1.05", "1.10"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["0", "1"])
    ax.spines["left"].set_bounds(0, 1)
    ax.set_xlabel("arrival rate after the cut (× cache-off rate)", fontsize=S.FS, labelpad=1.0)
    ax.set_ylabel("share" + chr(10) + "of runs", fontsize=S.FS, labelpad=2, linespacing=0.95)
    ax.yaxis.set_label_coords(-0.115, 0.38)
    if coarse:
        fig.text(0.005, (yb0 + 0.56) / H, "(b)", fontsize=S.FS_LAB, fontweight="bold", ha="left", va="top")

    # ---- one legend for the marks
    col = S.C_HITS
    wide = coarse
    handles = [Line2D([], [], marker="o", ls="", ms=3.8, color=col,
                      label="hits back within\nthe run" if wide else "hits back in the run"),
               Line2D([], [], marker="D", ls="", ms=4.2, mfc="white", mec=ink, mew=0.8,
                      label="classed below: hits back,\nor backlog falling" if wide else "classed below"),
               Line2D([], [], color=soft, lw=0.6, ls=(0, (1, 1.5)), label="cache-off rate"),
               Line2D([], [], color=ink, lw=1.0, marker="|", ms=7, mew=1.4,
                      label="boundary of the fine\ncuts, 95%" if wide else "fitted boundary, 95%"),
               Patch(color=S.BAND, lw=0,
                     label="deep-queue\nthroughput, 95%" if wide else "deep-queue throughput, 95%")]
    fig.legend(handles=[handles[0], handles[2], handles[4], handles[1], handles[3]] if wide else
               [handles[0], handles[1], handles[2], handles[3], handles[4]], loc="lower left", ncol=2,
               bbox_to_anchor=(0.0, 0.0), fontsize=S.FS, columnspacing=1.0, handlelength=1.5, borderaxespad=0.1,
               labelspacing=0.22)
    S.save(fig, "fig_boundary", out)


def draw(out, only_b=False):
    plt = S.setup()
    from matplotlib.patches import Rectangle
    runs = read_csv("boundary_sat_runs.csv")
    summ = {r["pool"]: r for r in read_csv("boundary_sat_summary.csv")}
    cuts = read_csv("boundary_cuts.csv")
    xs = summ["300k"]
    if xs["name"] != "x_*" or xs["S_ON"] != "SATURATED":
        sys.exit("the 300k summary is not an x_* with S SATURATED")
    lo, hi = float(xs["lo"]), float(xs["hi"])

    if only_b:   # cut order item (1), PLAN_PASS.md Sec. 3: panel (a) leaves the paper; panel (b) alone
        fig = plt.figure(figsize=(S.W, 1.62))
        gs = fig.add_gridspec(1, 1, left=0.20, right=0.985, top=0.95, bottom=0.20)
    else:
        fig = plt.figure(figsize=(S.W, 2.80))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.5], hspace=0.55, wspace=0.10,
                              left=0.20, right=0.985, top=0.93, bottom=0.105)
    # ---- panel (a)
    axa = [] if only_b else [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    ylo, yhi = 0.99, 1.085
    for i, (pool, title) in enumerate((("300k", "300,000-token pool"), ("native", "native pool"))):
        if only_b:
            break
        ax = axa[i]
        S.open_axes(ax)
        if pool == "300k":
            ax.add_patch(Rectangle((0.5, lo), 2.0, hi - lo, color=S.BAND, lw=0, zorder=0))
            ax.text(2.47, lo - 0.001, "x*", ha="right", va="top", fontsize=S.FS)
        for arm, dx in (("ON", -0.12), ("OFF", 0.12)):
            for j, n in enumerate(("256", "512")):
                ys = sorted(float(r["x"]) for r in runs if r["pool"] == pool and r["arm"] == arm and r["n"] == n)
                xv = [1 + j + dx + 0.045 * (k - (len(ys) - 1) / 2) for k in range(len(ys))]
                if arm == "ON":
                    ax.plot(xv, ys, "o", ms=3.4, mfc=S.INK, mec=S.INK, mew=0.6, ls="none", zorder=3)
                else:
                    ax.plot(xv, ys, "s", ms=3.2, mfc="white", mec=S.INK, mew=0.7, ls="none", zorder=3)
        ax.set_xlim(0.5, 2.5)
        ax.set_ylim(ylo, yhi)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["256", "512"])
        ax.set_title(title, fontsize=S.FS, pad=2)
        ax.set_yticks([1.00, 1.02, 1.04, 1.06])
        if i == 0:
            ax.set_ylabel("work rate\n(x all-miss rate)", fontsize=S.FS)
            ax.set_yticklabels(["1.00", "1.02", "1.04", "1.06"])
        else:
            ax.set_yticklabels([])
    if not only_b:
        fig.text(0.59, 0.585, "outstanding requests", ha="center", fontsize=S.FS)
    h_on = plt.Line2D([], [], marker="o", ms=3.4, mfc=S.INK, mec=S.INK, ls="none")
    h_off = plt.Line2D([], [], marker="s", ms=3.2, mfc="white", mec=S.INK, mew=0.7, ls="none")
    if not only_b:
        axa[1].legend([h_on, h_off], ["cache on", "cache off"], loc="upper right", ncol=1, handletextpad=0.2,
                      bbox_to_anchor=(1.0, 1.0))
        fig.text(0.005, 0.99, "(a)", fontsize=S.FS_LAB, fontweight="bold", va="top")

    # ---- panel (b)
    ax = fig.add_subplot(gs[0, 0] if only_b else gs[1, :])
    S.open_axes(ax)
    ax.spines["left"].set_visible(False)
    ypos = {r: len(ROWS) - 1 - i for i, (r, _) in enumerate(ROWS)}
    top = ypos["sgl300"] + 0.42
    ax.add_patch(Rectangle((lo, ypos["sgl300"] - 0.42), hi - lo, 0.84,
                           color=S.BAND, lw=0, zorder=0))
    ax.text((lo + hi) / 2, top + 0.02, "x*", ha="center", va="bottom", fontsize=S.FS)
    for r in cuts:
        y = ypos[r["row"]]
        x = float(r["level"])
        n, k = int(r["n"]), int(r["k_recovered"])
        fill = "full" if k == n else ("none" if k == 0 else "left")
        col = S.C_HITS if k > 0 else S.C_TRAP
        ax.plot([x], [y], "o", ms=5.0, color=col, mec=col, mew=0.9, fillstyle=fill,
                markerfacecoloralt="white", zorder=3)
        lab = "%d/%d" % (k, n)
        if r["row"] == "replay":
            lab += (" (fell %s/%d)" % (r["k_fell"], n) if x < 1 else " (rose %s/%d)" % (r["k_rose"], n))
        is080 = r["row"] == "sgl300" and abs(x - 0.80) < 1e-9
        is085 = r["row"] == "sgl300" and abs(x - 0.85) < 1e-9
        if r["row"] == "replay":
            ax.text(0.86 if x < 1 else 0.95, y + 0.22, lab, ha="right" if x < 1 else "left", va="bottom",
                    fontsize=S.FS)
        elif is085:
            ax.text(x + 0.035, y, lab, ha="left", va="center", fontsize=S.FS)
        elif is080:
            ax.text(x - 0.035, y, lab, ha="right", va="center", fontsize=S.FS)
        else:
            ax.text(x, y + 0.22, lab, ha="center", va="bottom", fontsize=S.FS)
    ax.set_yticks([ypos[r] for r, _ in ROWS])
    ax.set_yticklabels([lab for _, lab in ROWS], linespacing=0.95)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.45, len(ROWS) - 0.25)
    ax.set_xlim(0.05, 1.30)
    ax.set_xticks([0.15, 0.30, 0.80, 1.00, 1.15])
    ax.set_xticklabels(["0.15", "0.30", "0.80", "1.00", "1.15"])
    ax.set_xlabel("rate after the cut (x all-miss rate)", fontsize=S.FS, labelpad=1.5)
    if not only_b:
        fig.text(0.01, 0.555, "(b)", fontsize=S.FS_LAB, fontweight="bold", va="top")
    S.save(fig, "fig_boundary", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only-b", action="store_true", help="stage A form: panel (b) alone (cut order item 1)")
    ap.add_argument("--stage-a", action="store_true", help="the stage A two-panel form (SAT panel and row plot)")
    ap.add_argument("--stage-t", action="store_true", help="the stage T form (broken axis)")
    ap.add_argument("--stage-p", action="store_true", help="the stage P form (four panels, no fine cut test)")
    ap.add_argument("--stage-b", action="store_true", help="the stage B seven-panel form, written as fig_boundary")
    ap.add_argument("--with-coarse", action="store_true", help="Fig. 3 with the coarse-cut panel (a) above the fine cuts")
    a = ap.parse_args()
    if a.prep:
        prep()
    elif a.stage_a or a.only_b:
        draw(a.out, a.only_b)
    elif a.stage_t:
        draw_t(a.out)
    elif a.stage_p:
        draw_p(a.out)
    elif a.stage_b:
        draw_b(a.out)
    else:
        draw_two(a.out, a.with_coarse)
        draw_b(a.out, "fig_boundary_full")


if __name__ == "__main__":
    main()

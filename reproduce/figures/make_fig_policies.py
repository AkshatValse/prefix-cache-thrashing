"""fig_policies: Figure 3 of stage P (2026-12-06, SP/STYLE_BRIEF.md Sec. 8): on-time throughput against first-reply latency.

One mark per policy of the BASE test at 1.65 times the all-miss rate after the burst (default configuration): x = the
95th percentile of the time to a session's first reply (log scale), y = on-time throughput (sessions arriving in the
scoring window that finished within twice the no-burst 95th-percentile service time, per second). Both are means over
the 4 replications. Filled: the policy kept the hit state; hollow: it ended in the trap. The run without the burst is
drawn as the reference (a star). Policy names in words beside the marks.

No new data: the script reads ONLY the printed values of the keys BST<ARM>GP and BST<ARM>FR95 in ../paper/labels.tex
(the generated key file; score_base.json sha256 208767f2 behind it) and the end state of each arm as the keys
BSTPREVK / BSTFAILK say (PREVENTED: CAP, SHED, SHEDLAT, HEADROOM, AIMD, AIMDS, PARK; trapped: NONE, TTLS, TTLH; the
record appI:tab-base). It writes fig_policies_plotted.csv with every plotted value.

Run:  <venv python> make_fig_policies.py [--out DIR]
"""
import argparse
import csv
import os
import re
import sys

import figstyle as S

LABELS = os.path.join(os.path.dirname(S.HERE), "paper", "labels.tex")
# arm key, name in words, kept the hit state, label position (x, y in data units), label alignment
ARMS = [
    ("NOBURST", "no burst (reference)", True, (1.25, 0.134), "left"),
    ("SHED", "shed at n", True, (2.6, 0.112), "left"),
    ("SHEDLAT", "shed on latency", True, (12.0, 0.104), "left"),
    ("PARK", "parking", True, (1150, 0.111), "center"),
    ("HEADROOM", "headroom admission", True, (430, 0.089), "right"),
    ("CAP", "session cap", True, (430, 0.079), "right"),
    ("AIMDS", "AIMD window, scaled", True, (430, 0.064), "right"),
    ("AIMD", "AIMD window", True, (430, 0.050), "right"),
    ("NONE", None, False, None, None),
    ("TTLS", None, False, None, None),
    ("TTLH", None, False, None, None),
]


def read_keys():
    vals = {}
    pat = re.compile(r"\\setnum\{(BST[A-Z]+?)(GP|FR95)\}\{([^%]*)\}%")
    with open(LABELS, encoding="utf-8") as f:
        for line in f:
            m = pat.match(line)
            if m:
                raw = m.group(3)
                num = raw.replace("{,}", "").replace("\\,s", "").strip()
                vals[(m.group(1)[3:], m.group(2))] = float(num)
    return vals


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    vals = read_keys()
    for arm, *_ in ARMS:
        if (arm, "GP") not in vals or (arm, "FR95") not in vals:
            sys.exit("labels.tex has no GP or FR95 key for %s" % arm)
    plt = S.setup()
    H = 1.98
    fig = plt.figure(figsize=(S.W, H))
    ax = fig.add_axes([0.175, 0.40 / H, 0.805, 1 - 0.50 / H])
    S.open_axes(ax)
    rows = []
    for arm, name, kept, pos, ha in ARMS:
        x, y = vals[(arm, "FR95")], vals[(arm, "GP")]
        rows.append([arm, name or "trapped group", "kept" if kept else "trapped", x, y])
        if arm == "NOBURST":
            ax.plot([x], [y], "*", ms=7.5, color=S.INK, mec=S.INK, zorder=4)
        elif kept:
            ax.plot([x], [y], "o", ms=4.6, color=S.C_HITS, mec=S.C_HITS, zorder=3)
        else:
            ax.plot([x], [y], "o", ms=4.6, mfc="white", mec=S.C_TRAP, mew=1.0, zorder=3)
        if name:
            ax.annotate(name, xy=(x, y), xytext=pos, ha=ha, va="center", fontsize=S.FS,
                        arrowprops=dict(arrowstyle="-", lw=0.4, color=S.SOFT, shrinkA=1, shrinkB=2.5))
    trapped = [(vals[(k, "FR95")], vals[(k, "GP")]) for k in ("NONE", "TTLS", "TTLH")]
    tx = sum(p[0] for p in trapped) / 3
    ty = max(p[1] for p in trapped)
    ax.annotate("no control and both TTL pins\n(trapped; three marks overlap)", xy=(tx, ty), xytext=(1.6, 0.036),
                ha="left", va="center", fontsize=S.FS, linespacing=0.95,
                arrowprops=dict(arrowstyle="-", lw=0.4, color=S.SOFT, shrinkA=1, shrinkB=2.5))
    ax.set_xscale("log")
    ax.set_xlim(1.0, 3000)
    ax.set_xticks([1, 10, 100, 1000])
    ax.set_xticklabels(["1", "10", "100", "1,000"])
    ax.set_ylim(0, 0.14)
    ax.set_yticks([0, 0.04, 0.08, 0.12])
    ax.set_yticklabels(["0", "0.04", "0.08", "0.12"])
    ax.set_xlabel("First-reply latency, 95th percentile (s, log scale)", labelpad=2)
    ax.set_ylabel("On-time throughput\n(sessions/s)", labelpad=3)
    ax.text(2900, 0.141, "filled: hit state kept\nhollow: trapped", ha="right", va="top", linespacing=0.95, fontsize=S.FS)
    out = a.out or S.HERE
    with open(os.path.join(out, "fig_policies_plotted.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "name", "end_state", "first_reply_p95_s", "on_time_sessions_per_s"])
        w.writerows(rows)
    for r in rows:
        print("%-9s %-8s FR95 %8.2f s  on-time %.4f /s" % (r[0], r[2], r[3], r[4]))
    S.save(fig, "fig_policies", a.out)


if __name__ == "__main__":
    main()

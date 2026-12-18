"""fig_regimes: what Theorems 1 and 2 establish in the calibrated default model, drawn on one rate axis.

No data. The three numbers are the printed values of the keys CNWHINVN (all-hit capacity), CSRB956 and CSRB300
(certified rates of the pool-sized cap at the native and the 300,000-token pool) of the paper's labels.tex, all in
multiples of the cache-off rate. They are written below and compared with ../paper/labels.tex whenever that file is
present, so a figure with stale values cannot be drawn in the paper tree. Row 1 is first-come, first-served admission (Theorem 1: stable below 1, hits stop
above it). Rows 2 and 3 are the pool-sized session cap under processor sharing (Theorem 2: a positive hit share at
every rate, and a gate queue that keeps emptying below the certified rate).

Run:  <venv python> make_fig_regimes.py [--out DIR]
"""
import argparse
import os
import re

import figstyle as S
from matplotlib.patches import Patch, Rectangle

LABELS = os.path.join(os.path.dirname(S.HERE), "paper", "labels.tex")
VALUES = {"CNWHINVN": "3.26", "CSRB956": "2.804", "CSRB300": "1.239"}
XMAX = 3.6


def key(name, text):
    if text is not None:
        m = re.search(r"\\setnum\{%s\}\{([0-9.]+)\}" % re.escape(name), text)
        if not m or m.group(1) != VALUES[name]:
            raise SystemExit("labels.tex prints %s for %s, this script has %s"
                             % (m.group(1) if m else "nothing", name, VALUES[name]))
    return float(VALUES[name]), VALUES[name]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    text = None
    if os.path.exists(LABELS):
        with open(LABELS, encoding="utf-8") as f:
            text = f.read()
    allhit, allhit_s = key("CNWHINVN", text)
    cap_native, cap_native_s = key("CSRB956", text)
    cap_300, cap_300_s = key("CSRB300", text)
    if not 1.0 < cap_300 < cap_native < allhit < XMAX:
        raise SystemExit("unexpected order of the three rates")

    plt = S.setup()
    fig, ax = plt.subplots(figsize=(S.W, 1.72))
    fig.subplots_adjust(left=0.335, right=0.975, top=0.87, bottom=0.44)
    S.open_axes(ax)
    ax.spines["left"].set_visible(False)
    h = 0.56
    rows = [(2.0, "FCFS admission\n(Theorem 1)", 1.0, S.C_TRAP, None),
            (1.0, "Cap, native pool\n(Theorem 2)", cap_native, S.C_CAP, cap_native_s),
            (0.0, "Cap, 300,000-token\npool (Theorem 2)", cap_300, S.C_CAP, cap_300_s)]
    for y, name, edge, colour, edge_s in rows:
        ax.add_patch(Rectangle((0.0, y - h / 2), edge, h, facecolor=S.C_HITS, edgecolor="none"))
        ax.add_patch(Rectangle((edge, y - h / 2), XMAX - edge, h, facecolor="white", edgecolor=colour, lw=0.0,
                               hatch="////" if colour == S.C_TRAP else "...."))
        ax.add_patch(Rectangle((0.0, y - h / 2), XMAX, h, facecolor="none", edgecolor=S.INK, lw=0.5))
        ax.plot([edge, edge], [y - h / 2, y + h / 2], color=S.INK, lw=0.9)
        ax.text(-0.09, y, name, ha="right", va="center", fontsize=S.FS, linespacing=1.0)
        if edge_s:
            ax.text(edge + 0.05, y, edge_s, ha="left", va="center", fontsize=S.FS,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.plot([allhit, allhit], [-h / 2, 2.0 + h / 2 + 0.16], color=S.INK, lw=0.8, ls=(0, (1.2, 1.6)))
    ax.text(XMAX, 2.0 + h / 2 + 0.2, "all-hit capacity " + allhit_s, ha="right", va="bottom", fontsize=S.FS)
    ax.set_xlim(0.0, XMAX)
    ax.set_ylim(-h / 2 - 0.05, 2.0 + h / 2 + 0.2)
    ax.set_yticks([])
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("Arrival rate (\u00d7 cache-off rate)", labelpad=1.5)
    handles = [Patch(facecolor=S.C_HITS, edgecolor="none", label="hits persist and the queue keeps emptying"),
               Patch(facecolor="white", edgecolor=S.C_TRAP, hatch="////", lw=0.0,
                     label="hits stop after a finite time; backlog grows"),
               Patch(facecolor="white", edgecolor=S.C_CAP, hatch="....", lw=0.0,
                     label="hits persist; gate queue not certified to empty")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.0), ncol=1, handlelength=1.6,
               handleheight=0.8, labelspacing=0.25, borderpad=0.0)
    S.save(fig, "fig_regimes", a.out)


if __name__ == "__main__":
    main()

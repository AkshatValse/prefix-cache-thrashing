"""fig_certificate: Figure 3 of the paper pass of 2026-12-06 (PLAN_PASS.md Sec. 3 floats list, Sec. 4.4 Step 1; item A3).

A schematic of the miss certificate, no data. The cache is drawn as one bar in LRU order: most recently used on the
left, least recently used (evicted first) on the right. When a follow-up is sent, the contexts of the requests of other
sessions that are outstanding and admitted first under FCFS are more recent than the follow-up's own entry, each at
least one first prompt long. If together with the own entry they exceed the pool M, the own entry lies past M: it is
evicted first and the follow-up misses, whatever else the cache holds. Block widths are illustrative, not measured.

Run:  <venv python> make_fig_certificate.py [--out DIR]
"""
import argparse

from matplotlib.patches import FancyArrowPatch, Rectangle

import figstyle as S

# illustrative widths of the other sessions' contexts (arbitrary units; each at least XMIN)
WIDTHS = [1.6, 1.0, 2.3, 1.0, 1.4, 1.1, 1.9, 1.0, 1.3]
XMIN = 1.0
OWN = 1.5
M = 13.3


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if min(WIDTHS) < XMIN:
        raise SystemExit("a context below the first prompt's length")
    plt = S.setup()
    fig, ax = plt.subplots(figsize=(S.W, 1.12))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.03)
    ax.set_axis_off()
    y0, h = 0.0, 1.0
    x = 0.0
    for w in WIDTHS:
        ax.add_patch(Rectangle((x, y0), w, h, facecolor="0.86", edgecolor=S.INK, lw=0.6))
        x += w
    comp_end = x
    ax.add_patch(Rectangle((x, y0), OWN, h, facecolor="white", edgecolor=S.C_TRAP, lw=1.1, hatch="////"))
    own_mid = x + OWN / 2
    total = x + OWN
    if not (comp_end < M < total):
        raise SystemExit("the pool line must fall inside the own entry")
    # pool line M
    ax.plot([M, M], [y0 - 0.2, y0 + h + 0.25], color=S.INK, lw=1.0, ls=(0, (3, 2)))
    ax.text(M, y0 + h + 0.30, "pool M", ha="center", va="bottom", fontsize=S.FS)
    ax.text(total, y0 - 0.42, "own entry:\nevicted, miss", ha="right", va="top", fontsize=S.FS,
            linespacing=1.0)
    # bracket under the other sessions' contexts
    ax.annotate("", xy=(0.0, y0 - 0.25), xytext=(comp_end, y0 - 0.25),
                arrowprops=dict(arrowstyle="|-|", lw=0.6, color=S.INK, shrinkA=0, shrinkB=0,
                                mutation_scale=2.5))
    ax.text(0.0, y0 - 0.42,
            "contexts of other sessions' requests in\nthe system, admitted first (FCFS); each\nat least one first prompt long",
            ha="left", va="top", fontsize=S.FS, linespacing=1.0)
    # LRU order arrow above the bar
    arr = FancyArrowPatch((0.0, y0 + h + 0.45), (M - 2.0, y0 + h + 0.45), arrowstyle="-|>", mutation_scale=6,
                          lw=0.7, color=S.INK)
    ax.add_patch(arr)
    ax.text(0.0, y0 + h + 0.55, "LRU order: most recent to evicted first", ha="left", va="bottom", fontsize=S.FS)
    ax.set_xlim(-0.2, total + 0.3)
    ax.set_ylim(-1.62, 1.92)
    S.save(fig, "fig_certificate", a.out)


if __name__ == "__main__":
    main()

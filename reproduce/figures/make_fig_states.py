"""fig_states: a schematic of the two states at one arrival rate above the all-miss rate, and of the cap (round 6,
decision E6; one column, no numbers, no data).

(a) The state with hits: the queue is short; the pool holds the contexts of the sessions in tool calls besides the
requests being served, and a follow-up finds its own context (a hit). (b) The trap: a backlog of waiting requests; the
requests served ahead of a follow-up have pushed its context out of the pool, so it misses (its turn costs more and the
backlog stays). (c) The cap: a gate holds new sessions back, so the queue stays short and the contexts stay (a hit).
Colours as in the other figures: blue, the state with hits; vermillion, no hits; orange, the cap. Grey: requests (dark,
being served, each holding its context in the pool; light, waiting). Text is never drawn in a series colour.
Reads no file.

Run:  <venv python> make_fig_states.py [--out DIR]
"""
import argparse

from matplotlib.patches import FancyArrowPatch, Rectangle

import figstyle as S

H = 1.46                 # figure height (in)
PW = 1.04                # panel width (in)
PX = [0.02, 0.02 + PW + 0.03, 0.02 + 2 * (PW + 0.03)]
POOL = (0.44, 0.40, 0.58, 0.60)         # x, y, w, h within a panel (in)
CW, CH = 0.15, 0.115                    # one context in the pool
SQ = 0.075                              # one waiting request
SERVED = "0.30"
WAITING = "0.68"
QY = 0.66                               # centre line of the queues


def cell_xy(x0, c, r):
    px, py, pw, ph = POOL
    return x0 + px + 0.035 + c * (CW + 0.035), py + ph - 0.04 - CH - r * (CH + 0.025)


def pool(ax, x0, served, gone=(), edge=S.C_HITS):
    """The pool: 3 x 4 places; `served` hold a request being served (dark grey), `gone` the follow-up's context that
    was pushed out (dashed, with a cross), the others a cached context (open, outlined in `edge`)."""
    px, py, pw, ph = POOL
    ax.add_patch(Rectangle((x0 + px, py), pw, ph, facecolor="white", edgecolor=S.INK, lw=0.8, zorder=1))
    for r in range(4):
        for c in range(3):
            i = r * 3 + c
            x, y = cell_xy(x0, c, r)
            if i in served:
                ax.add_patch(Rectangle((x, y), CW, CH, facecolor=SERVED, edgecolor=SERVED, lw=0.8, zorder=2))
            elif i in gone:
                ax.add_patch(Rectangle((x, y), CW, CH, facecolor="white", edgecolor=S.C_TRAP, lw=0.8,
                                       ls=(0, (2, 1.2)), zorder=2))
                ax.plot([x + 0.04, x + CW - 0.04], [y + 0.025, y + CH - 0.025], color=S.INK, lw=0.9, zorder=6)
                ax.plot([x + 0.04, x + CW - 0.04], [y + CH - 0.025, y + 0.025], color=S.INK, lw=0.9, zorder=6)
            else:
                ax.add_patch(Rectangle((x, y), CW, CH, facecolor="white", edgecolor=edge, lw=0.9, zorder=2))


def queue(ax, n, x_right, rows=1):
    for r in range(rows):
        for i in range(n):
            x = x_right - SQ - i * (SQ + 0.022)
            y = QY - SQ / 2 + (r - (rows - 1) / 2) * (SQ + 0.03)
            ax.add_patch(Rectangle((x, y), SQ, SQ, facecolor=WAITING, edgecolor="0.45", lw=0.5, zorder=2))


def follow_up(ax, x0, target, label):
    tx, ty = cell_xy(x0, *target)
    ax.add_patch(FancyArrowPatch((x0 + 0.08, H - 0.34), (tx + CW / 2, ty + CH), arrowstyle="-|>", mutation_scale=7,
                                 lw=0.9, color=S.INK, connectionstyle="arc3,rad=-0.35", zorder=5, shrinkA=0, shrinkB=1))
    ax.text(x0 + 0.03, H - 0.40, label, ha="left", va="top", fontsize=S.FS)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    plt = S.setup()
    fig = plt.figure(figsize=(S.W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, S.W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fs = S.FS
    px = POOL[0]
    for x0, t in zip(PX, ["(a) hit state", "(b) trap", "(c) cap"]):
        ax.text(x0 + 0.01, H - 0.03, t, ha="left", va="top", fontsize=S.FS_LAB)

    # (a) the state with hits: a short queue; the follow-up finds its context
    x0 = PX[0]
    pool(ax, x0, served=(0, 7))
    queue(ax, 1, x0 + px - 0.06)
    follow_up(ax, x0, (2, 0), "hit")

    # (b) the trap: a backlog; the requests served ahead of the follow-up pushed its context out
    x0 = PX[1]
    pool(ax, x0, served=(0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11), gone=(4,), edge=S.C_TRAP)
    queue(ax, 4, x0 + px - 0.04, rows=2)
    follow_up(ax, x0, (1, 1), "miss")
    ax.text(x0 + 0.21, QY + SQ + 0.06, "backlog", ha="center", va="bottom", fontsize=fs)

    # (c) the cap: a gate holds new sessions back; the contexts stay
    x0 = PX[2]
    pool(ax, x0, served=(0, 7))
    gx = x0 + 0.215
    ax.add_patch(Rectangle((gx, QY - 0.17), 0.035, 0.34, facecolor=S.C_CAP, edgecolor=S.C_CAP, lw=0.5, zorder=3))
    queue(ax, 2, gx - 0.015)
    queue(ax, 1, x0 + px - 0.04)
    follow_up(ax, x0, (2, 0), "hit")
    ax.text(gx + 0.0175, QY - 0.20, "gate", ha="center", va="top", fontsize=fs)

    # key and the common condition
    ky, kx = 0.215, 0.04
    items = [("box", SERVED, SERVED, "request served"), ("box", "white", S.C_HITS, "cached context"),
             ("sq", WAITING, "0.45", "request waiting")]
    for kind, fc, ec, txt in items:
        w, h = (CW * 0.8, CH * 0.8) if kind == "box" else (SQ, SQ)
        ax.add_patch(Rectangle((kx, ky - h / 2), w, h, facecolor=fc, edgecolor=ec, lw=0.8, zorder=2))
        t = ax.text(kx + w + 0.05, ky, txt, ha="left", va="center", fontsize=fs)
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(ax.transData.inverted())
        kx = bb.x1 + 0.12
    ax.text(S.W / 2, 0.02, "All three at one arrival rate, above the all-miss rate", ha="center", va="bottom",
            fontsize=fs)
    S.save(fig, "fig_states", a.out)


if __name__ == "__main__":
    main()

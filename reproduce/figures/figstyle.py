"""Shared style of the four figures (blueprint Sec. 5): one column, 3.25 in wide, drawn at the printed size.

Three colours, one meaning each in all four figures (Okabe and Ito; their greys 0.299 R + 0.587 G + 0.114 B are 0.34, 0.47
and 0.64, and every pair of marks that must be told apart in grey also differs in fill or in line style):
  C_HITS  blue        the state with hits: a run without the burst, a run that kept or regained its hits, a drained run
  C_TRAP  vermillion  no hits: a run with the burst, a run that lost its hits, a run not drained
  C_CAP   orange      a run with the burst under the cap
Text is never drawn in a series colour. Fonts: DejaVu Sans, 7.5 pt (ticks and legends) and 8 pt (axis labels); no
subscripts or superscripts, so no glyph is below 7 pt at the printed width. PDF text is embedded as TrueType (type 42).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

W = 3.25                 # ICML column width (in)
C_HITS = "#0072B2"
C_TRAP = "#D55E00"
C_CAP = "#E69F00"
INK = "0.15"
SOFT = "0.45"
BAND = "0.78"            # the time of the burst
FS = 7.5                 # ticks, legends, annotations
FS_LAB = 8.0             # axis labels and panel titles


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": FS, "axes.labelsize": FS_LAB, "axes.titlesize": FS_LAB,
        "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
        "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.default": "regular",
        "legend.frameon": False, "legend.handletextpad": 0.5, "legend.borderaxespad": 0.0,
        "savefig.dpi": 300,
    })
    return plt


def open_axes(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def thousands(v, _pos=None):
    return format(int(round(v)), ",")


def save(fig, name, out=None):
    """Write the vector PDF, a 300 dpi PNG and a greyscale PNG (to look at the print in grey). Stops if any drawn text
    is below 7 pt or reaches outside the page."""
    import sys
    from matplotlib.text import Text
    from PIL import Image
    out = out or HERE
    os.makedirs(out, exist_ok=True)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    wpx, hpx = fig.get_size_inches() * fig.dpi
    sizes, outside = [], []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        sizes.append(t.get_fontsize())
        bb = t.get_window_extent(rend)
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > wpx + 0.5 or bb.y1 > hpx + 0.5:
            outside.append(t.get_text())
    if min(sizes) < 7.0:
        sys.exit("%s: a text of %.1f pt is below 7 pt" % (name, min(sizes)))
    if outside:
        sys.exit("%s: text outside the page: %r" % (name, outside))
    # no creation date in the PDF, so that a rebuild from the same data gives the same bytes
    fig.savefig(os.path.join(out, name + ".pdf"), metadata={"CreationDate": None, "Creator": None, "Producer": None})
    png = os.path.join(out, name + ".png")
    fig.savefig(png, dpi=300)
    Image.open(png).convert("L").save(os.path.join(out, name + "_grey.png"))
    print("wrote %s.pdf, .png and _grey.png (%.2f in by %.2f in; %d texts, %.1f to %.1f pt, none outside the page)"
          % (name, fig.get_figwidth(), fig.get_figheight(), len(sizes), min(sizes), max(sizes)))

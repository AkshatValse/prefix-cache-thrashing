"""Smallest printed text in each figure PDF that the paper or the supplement includes (round 6, readability check).

For each PDF: the printed width (3.25 in at \\columnwidth, 6.75 in at \\textwidth), the scale = printed width / PDF page
width, and the font sizes of its text operators ("/F.. s Tf" in the page's content streams, which matplotlib writes
with no scaling matrix around text), times the scale. Needs pdfinfo on the path. Reads no data.

Run:  <venv python> measure_glyphs.py
"""
import os
import re
import subprocess
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
# (pdf, printed width in inches, where it is printed)
FIGS = [
    ("fig_pair.pdf", 3.25, "paper, Sec. 1"),
    ("fig_outcomes.pdf", 3.25, "paper, Sec. 3"),
    ("fig_life.pdf", 3.25, "paper, Sec. 3"),
    ("fig_cuts.pdf", 3.25, "paper, Sec. 4"),
    ("fig_theory.pdf", 3.25, "paper, Sec. 4 (new)"),
    ("fig_states.pdf", 3.25, "paper (new)"),
    ("fig1_cut_series/fig1_cut_series.pdf", 6.75, "supplement, App. E"),
    ("regime/regime_production.pdf", 6.75, "supplement, regime appendix"),
]


def font_sizes(path):
    raw = open(path, "rb").read()
    sizes = []
    for m in re.finditer(rb"stream\r?\n", raw):
        start = m.end()
        end = raw.find(b"endstream", start)
        chunk = raw[start:end]
        try:
            data = zlib.decompress(chunk)
        except zlib.error:
            data = chunk
        sizes += [float(s) for s in re.findall(rb"/[A-Za-z0-9_.+-]+\s+([\d.]+)\s+Tf", data)]
        if re.search(rb"\bcm\b[^Q]*BT", data) and b"Tf" in data:
            pass
    return sizes


def main():
    for f, w_in, where in FIGS:
        p = os.path.join(HERE, f)
        info = subprocess.run(["pdfinfo", p], capture_output=True, text=True).stdout
        wpt = float(re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info).group(1))
        scale = w_in * 72.0 / wpt
        s = font_sizes(p)
        if not s:
            print("%-38s no text operators found" % f)
            continue
        print("%-38s printed %.2f in (scale %.3f): %3d text runs, font sizes %.2f to %.2f pt printed  [%s]"
              % (f, w_in, scale, len(s), min(s) * scale, max(s) * scale, where))


if __name__ == "__main__":
    main()

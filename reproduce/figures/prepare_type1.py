"""Embed the manuscript plots as searchable Type 1 vector PDFs.

After drawing the native Matplotlib PDFs, run python prepare_type1.py.
Run python prepare_type1.py --check to validate the finished files without writing.
Requires fontTools and Matplotlib for conversion. The check uses only Python.

This handles only our one-page Matplotlib 3.x PDFs with Latin-1 text in
Identity-H TrueType subsets. It is deliberately not a general PDF editor.
The original graphics commands and text layout stay in place. PDF strings
are recoded and the font programs use the same glyphs as the original plots.
"""

import argparse
import hashlib
import io
import re
import zlib
from pathlib import Path

FIGURES = ("fig_pair", "fig_regimes", "fig_boundary", "fig_boundary_full", "fig_life",
           "fig_certificate", "fig_trajectories", "regime/regime_production")


def objects(data):
    """Read the single cross-reference table in a Matplotlib PDF."""
    pos = int(data.rsplit(b"startxref\n", 1)[1].splitlines()[0])
    table, trailer = data[pos:].split(b"trailer\n", 1)
    header, bounds, free, *rows = table.splitlines()
    if header != b"xref" or bounds != b"0 %d" % (len(rows) + 1):
        raise ValueError("Expected a single, complete xref table")
    spans = sorted((int(row[:10]), i) for i, row in enumerate(rows, 1))
    out = {}
    for (offset, i), (end, _) in zip(spans, spans[1:] + [(pos, 0)]):
        block = data[offset:end].strip()
        tag = b"%d 0 obj\n" % i
        if not block.startswith(tag) or not block.endswith(b"endobj"):
            raise ValueError(f"Unexpected PDF object {i}")
        out[i] = block[len(tag):-6].strip()
    return out, trailer.split(b"startxref\n", 1)[0]


def serialize(parts, trailer):
    data = bytearray(b"%PDF-1.4\n%\xac\xdc \xab\xba\n")
    rows = [b"0000000000 65535 f \n"]
    for i in range(1, len(parts) + 1):
        rows.append(b"%010d 00000 n \n" % len(data))
        data += b"%d 0 obj\n" % i + parts[i] + b"\nendobj\n"
    xref = len(data)
    data += b"xref\n0 %d\n" % len(rows) + b"".join(rows)
    return bytes(data) + b"trailer\n" + trailer + b"startxref\n%d\n" % xref + b"%%EOF\n"


def read_stream(obj):
    head, content = obj.split(b"stream\n", 1)
    if b"/FlateDecode" not in head:
        raise ValueError("Expected a compressed stream")
    return zlib.decompress(content)


def stream(content, extra=b""):
    compressed = zlib.compress(content, 9)
    return (b"<< /Filter /FlateDecode /Length %d " % len(compressed)
            + extra + b">>\nstream\n" + compressed + b"\nendstream")


def type1(ttf, face):
    from fontTools.agl import UV2AGL
    from fontTools.misc.eexec import encrypt
    from fontTools.misc.psCharStrings import T1CharString
    from fontTools.pens.basePen import BasePen
    from fontTools.ttLib import TTFont
    from matplotlib import get_data_path

    font = TTFont(io.BytesIO(ttf))
    cmap = font.getBestCmap()
    if not cmap or not all(32 <= cp <= 255 for cp in cmap):
        raise ValueError("Only Latin-1 figure labels are supported")
    glyphs = font.getGlyphSet()
    scale = 1000 / font["head"].unitsPerEm
    widths = {c: round(glyphs[g].width * scale) for c, g in cmap.items()}
    by_code = {cp: UV2AGL[cp] for cp in sorted(cmap)}

    class CharPen(BasePen):
        """BasePen converts quadratic curves to equivalent cubic curves."""
        def __init__(self, width):
            super().__init__(glyphs)
            self.xy = (0, 0)
            self.code = [0, width, "hsbw"]

        def point(self, pt):
            x, y = (round(v * scale) for v in pt)
            self.code.extend((x - self.xy[0], y - self.xy[1]))
            self.xy = x, y

        def _moveTo(self, pt):
            self.point(pt)
            self.code.append("rmoveto")

        def _lineTo(self, pt):
            self.point(pt)
            self.code.append("rlineto")

        def _curveToOne(self, a, b, c):
            for pt in (a, b, c):
                self.point(pt)
            self.code.append("rrcurveto")

        def _closePath(self):
            self.code.append("closepath")

    chars = {".notdef": (".notdef", 0)}
    chars.update({name: (cmap[c], widths[c]) for c, name in by_code.items()})
    private = bytearray(b"""dup /Private 8 dict dup begin
/RD {string currentfile exch readstring pop} executeonly def
/ND {noaccess def} executeonly def
/BlueValues [] def
/MinFeature {16 16} def
/password 5839 def
/Subrs 0 array def
2 index /CharStrings %d dict dup begin
""" % len(chars))
    for name, (gid, width) in chars.items():
        pen = CharPen(width)
        if gid != ".notdef":
            glyphs[gid].draw(pen)
        cs = T1CharString(program=pen.code + ["endchar"])
        cs.compile()
        enc = encrypt(b"fig1" + cs.bytecode, 4330)[0]
        private += b"/%s %d RD " % (name.encode(), len(enc)) + enc + b" ND\n"
    private += (b"end\nend\nreadonly put\nnoaccess put\n"
                b"dup /FontName get exch definefont pop\nmark currentfile closefile\n")
    body = encrypt(b"fig1" + bytes(private), 55665)[0]
    license_file = Path(get_data_path()) / "fonts/ttf/LICENSE_DEJAVU"
    notice = b"".join(b"% " + ln + b"\n" for ln in license_file.read_bytes().splitlines())
    header = (b"%!PS-AdobeFont-1.0: " + face + b" 1.0\n" + notice
              + b"11 dict begin\n/FontName /" + face + b" def\n"
              b"/FontType 1 def\n/PaintType 0 def\n/FontMatrix [0.001 0 0 0.001 0 0] readonly def\n"
              b"/FontBBox {-1100 -500 2100 1300} readonly def\n/Encoding StandardEncoding def\n"
              b"currentdict end\ncurrentfile eexec\n")
    tail = b"\n" + (b"0" * 64 + b"\n") * 8 + b"cleartomark\n"
    program = stream(header + body + tail, b"/Length1 %d /Length2 %d /Length3 %d "
                     % (len(header), len(body), len(tail)))
    return program, widths, by_code


def convert(data):
    parts, trailer = objects(data)
    if check(data):
        return data
    if b"/Contents 9 0 R" not in parts[11] or parts[2].count(b"/Count 1") != 1:
        raise ValueError("Expected the one-page Matplotlib layout")
    refs = re.findall(rb"/F\d+ (\d+) 0 R", parts[3])
    if not refs:
        raise ValueError("No figure fonts")
    for ref in refs:
        idx = int(ref)
        font = parts[idx]
        child = int(re.search(rb"/DescendantFonts \[ (\d+) 0 R", font)[1])
        desc = int(re.search(rb"/FontDescriptor (\d+) 0 R", parts[child])[1])
        old_map = int(re.search(rb"/CIDToGIDMap (\d+) 0 R", parts[child])[1])
        unicode_map = int(re.search(rb"/ToUnicode (\d+) 0 R", font)[1])
        file_id = int(re.search(rb"/FontFile2 (\d+) 0 R", parts[desc])[1])
        width_id = int(re.search(rb"/W (\d+) 0 R", parts[child])[1])
        old_face = re.search(rb"/BaseFont /(\S+)", font)[1]
        if b"/Identity-H" not in font or b"DejaVuSans" not in old_face:
            raise ValueError("Unexpected source font")
        ttf = read_stream(parts[file_id])
        tag = bytes(65 + x % 26 for x in hashlib.sha256(ttf).digest()[:6])
        face = tag + b"+PlotSans" + (b"-Bold" if b"Bold" in old_face else b"")
        parts[file_id], widths, names = type1(ttf, face)
        parts[desc] = parts[desc].replace(b"/FontFile2", b"/FontFile").replace(old_face, face)
        parts[child] = parts[old_map] = b"null"
        low, high = min(widths), max(widths)
        parts[width_id] = b"[ " + b" ".join(str(widths.get(c, 0)).encode()
                                           for c in range(low, high + 1)) + b" ]"
        diffs = b" ".join(b"%d /%s" % (c, name.encode()) for c, name in names.items())
        parts[idx] = (b"<< /Type /Font /Subtype /Type1 /BaseFont /" + face
                      + b" /FirstChar %d /LastChar %d /Widths %d 0 R" % (low, high, width_id)
                      + b" /Encoding << /Type /Encoding /Differences [ " + diffs + b" ] >>"
                      + b" /FontDescriptor %d 0 R /ToUnicode %d 0 R >>" % (desc, unicode_map))
        parts[unicode_map] = stream(b"""/CIDInit /ProcSet findresource begin
12 dict begin begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /PlotLatinToUnicode def
/CMapType 2 def
1 begincodespacerange <00> <FF> endcodespacerange
1 beginbfrange <00> <FF> <0000> endbfrange
endcmap CMapName currentdict /CMap defineresource pop end end
""")

    def recode(match):
        buf = re.sub(rb"\\([()\\])", rb"\1", match[1])
        text = buf.decode("utf-16-be").encode("latin-1")
        return b"<" + text.hex().encode() + b">"

    commands = read_stream(parts[9])
    old_count = commands.count(b"TJ")
    commands = re.sub(rb"\(((?:[^()\\]|\\.)*)\)", recode, commands)
    if not old_count or b"\x00" in commands or b"Tj" in commands:
        raise ValueError("Unexpected text encoding")
    packed = zlib.compress(commands, 9)
    parts[9] = b"<< /Length 12 0 R /Filter /FlateDecode >>\nstream\n" + packed + b"\nendstream"
    parts[12] = str(len(packed)).encode()
    return serialize(parts, trailer)


def check(data):
    parts, _ = objects(data)
    fonts = [v for v in parts.values() if re.search(rb"/Type /Font\b", v)]
    programs = [v for v in parts.values() if b"/Length3 " in v]
    return (bool(fonts) and len(fonts) == len(programs)
            and all(b"/Subtype /Type1 " in f and b"/ToUnicode " in f for f in fonts)
            and all(read_stream(f).startswith(b"%!PS-AdobeFont-1.0:") for f in programs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    outputs = {}
    for stem in FIGURES:
        path = root / (stem + ".pdf")
        old = path.read_bytes()
        new = old if args.check else convert(old)
        if not args.check:
            # Blank volatile Matplotlib metadata without changing xref offsets.
            new = re.sub(rb"/(?:Creator|Producer|CreationDate|ModDate)\s*\([^()\r\n]*\)",
                         lambda match: b" " * len(match[0]), new)
        if not check(new):
            raise ValueError(f"{stem}.pdf requires embedded Type 1 fonts")
        if new != old:
            outputs[path] = new
        print(stem, len(new), hashlib.sha256(new).hexdigest()[:12])
    for path, data in outputs.items():
        path.write_bytes(data)


if __name__ == "__main__":
    main()

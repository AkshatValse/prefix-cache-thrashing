"""Checks of the six figures and their data (fig_theory and fig_states: round 6, check 2c). Reads data/, the figures and (for the sha256 of the sources) the work tree.

  1. every byte copy of data/ still has the sha256 of its source in the work tree and the one recorded in SOURCES.csv;
     the files written by prep_data.py have the sha256 recorded in SOURCES.csv;
  2. the plotted markers agree with the counts the paper prints: fig_outcomes 30 filled (no burst), 30 open (burst), 30
     filled (cap), on 10 rows and seed values 0, 1, 2; fig_cuts the eight groups of cut_counts.csv, marker by marker;
  3. each PDF is one page, 3.25 in wide, with embedded TrueType fonts only, and its text holds none of the words the
     paper may not use (pdfinfo, pdffonts and pdftotext must be on the path);
  4. each make_fig script opens no file outside data/ (its source is searched for other paths).

Run:  <venv python> check_figs.py [--tree <work tree>]
"""
import argparse
import hashlib
import os
import re
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
TREE_DEFAULT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FIGS = ["fig_outcomes", "fig_pair", "fig_cuts", "fig_life", "fig_theory", "fig_states"]
NO_DATA = {"fig_states"}     # a schematic: reads no file
BANNED = ["confirmed", "validated", "preregistered", "at the predicted time", "registered", "post hoc", "stuck",
          "variant", "plan", "trapped", "link"]
FAILS = []


def fail(msg):
    FAILS.append(msg)
    print("CHECK FAILED: " + msg)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tree", default=TREE_DEFAULT)
    a = ap.parse_args()

    # 1. data files against their sources
    src = pd.read_csv(os.path.join(DATA, "SOURCES.csv")).fillna("")
    n_copy = 0
    for _, r in src.iterrows():
        got = sha256(os.path.join(DATA, r["file"]))
        if got != r["sha256_file"]:
            fail("data/%s: sha256 differs from SOURCES.csv" % r["file"])
        if r["made"] == "byte copy":
            n_copy += 1
            if sha256(os.path.join(a.tree, r["source"])) != got:
                fail("data/%s differs from its source %s" % (r["file"], r["source"]))
    listed = set(src["file"]) | {"SOURCES.csv"}
    extra = sorted(set(os.listdir(DATA)) - listed)
    if extra:
        fail("files of data/ not in SOURCES.csv: %s" % extra)
    print("1. data: %d files in SOURCES.csv, sha256 as recorded; %d byte copies equal their sources in the work tree"
          % (len(src), n_copy))

    # 2. markers against the paper's counts
    o = pd.read_csv(os.path.join(HERE, "fig_outcomes_plotted.csv"))
    t = o.groupby(["variant", "marker"]).size().to_dict()
    want = {("noburst", "filled (kept its hits)"): 30, ("burst", "open (no hits at the end)"): 30,
            ("capped", "filled (kept its hits)"): 30}
    if t != want or len(o.groupby(["configuration", "rate"])) != 10 or sorted(o["seed"].unique()) != [0, 1, 2]:
        fail("fig_outcomes markers: %s" % t)
    # fig_outcomes panel (b): 30 runs an arm, min and max equal to the registry keys OPFRP95NOBURST, OPFRP95BURST and
    # OPFRP95CAPPED (read from the keys file the registry is built from: operator/out/keys_proposed.tsv in the work tree)
    lp = pd.read_csv(os.path.join(HERE, "fig_outcomes_latency_plotted.csv"))
    if lp.groupby("arm").size().to_dict() != {"burst": 30, "capped": 30, "noburst": 30}:
        fail("fig_outcomes panel (b): runs an arm: %s" % lp.groupby("arm").size().to_dict())
    raw = pd.read_csv(os.path.join(DATA, "latency_per_run.csv"))
    raw = raw[raw["arm"].isin(["noburst", "burst", "capped"])]
    if (len(lp) != 90 or abs(lp["W1_fr_p95_s"].sum() - raw["W1_fr_p95"].sum()) > 1e-6):
        fail("fig_outcomes panel (b): the plotted values are not the 90 values of latency_per_run.csv")
    keys = {}
    with open(os.path.join(a.tree, "paper_icml/v4/analysis_2026-11-30/operator/out/keys_proposed.tsv"), encoding="utf-8") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) > 1:
                keys[p[0]] = p[1]
    for arm, key in (("noburst", "OPFRP95NOBURST"), ("burst", "OPFRP95BURST"), ("capped", "OPFRP95CAPPED")):
        v = lp[lp["arm"] == arm]["W1_fr_p95_s"]
        txt = keys[key].replace(r"\,s", "").replace("{,}", "")
        lo_t, hi_t = txt.split("--")
        def at_places(x, token):
            # the value rounded to as many decimals as the key prints it with
            return round(x, len(token.split(".")[1]) if "." in token else 0) == float(token)
        if not (at_places(v.min(), lo_t) and at_places(v.max(), hi_t)):
            fail("panel (b) %s: min %.4g and max %.4g against %s = %s" % (arm, v.min(), v.max(), key, keys[key]))
    print("2b. fig_outcomes panel (b): 90 markers, 30 an arm; min and max of each arm equal OPFRP95NOBURST, OPFRP95BURST, "
          "OPFRP95CAPPED (%s; %s; %s)" % (keys["OPFRP95NOBURST"], keys["OPFRP95BURST"], keys["OPFRP95CAPPED"]))
    c = pd.read_csv(os.path.join(HERE, "fig_cuts_plotted.csv"))
    cnt = pd.read_csv(os.path.join(DATA, "cut_counts.csv"))
    cnt = cnt[~cnt["label"].str.startswith("burst tests")]
    for _, r in cnt.iterrows():
        g = c[c["group"] == r["label"]]
        if len(g) != int(r["n"]) or int(g["drained"].sum()) != int(r["k_out"]) or g["seed"].duplicated().any():
            fail("fig_cuts group %s: %d markers, %d filled; the count is %d of %d" % (
                r["label"], len(g), int(g["drained"].sum()), int(r["k_out"]), int(r["n"])))
    if len(c) != int(cnt["n"].sum()):
        fail("fig_cuts: %d markers, the counts sum to %d" % (len(c), int(cnt["n"].sum())))
    print("2. markers: fig_outcomes 90 (30 filled, 30 open, 30 filled; 10 rows; seed values 0, 1, 2); fig_cuts %d in %d "
          "groups (%d filled, %d open), each group as cut_counts.csv" % (len(c), len(cnt), int(c["drained"].sum()),
                                                                         int((~c["drained"]).sum())))

    # 2c. fig_theory (round 6): its markers are the groups of fig_cuts, one per lane and level, with the same outcome;
    # its two capacities are those of data/model_capacities.csv
    th = pd.read_csv(os.path.join(HERE, "fig_theory_plotted.csv"))
    tm = th[th["kind"] == "marker"]
    # round 8h: fig_theory's rows are fig_cuts's four lanes (the lane p300 split into deep and long), and every lane and
    # level that fig_cuts leaves blank is a row "not tested"
    lane_of = {"deep": "deep", "long": "long", "short": "short", "own": "own"}
    nt = {(r["lane"], round(float(r["x"]), 4)) for _, r in th[th["kind"] == "not tested"].iterrows()}
    lv = sorted({round(float(x), 4) for x in c["rate_after_cut"]})
    tested = {(ln, round(float(x), 4)) for ln, x in zip(c["lane"], c["rate_after_cut"])}
    if nt != {(ln, x) for ln in lane_of for x in lv} - tested:
        fail("fig_theory: the rows not tested are not the blank cells of fig_cuts")
    cc = c.assign(tlane=c["lane"].map(lane_of)).groupby(["tlane", "rate_after_cut"])["drained"].agg(["all", "any", "size"])
    want_t = {(ln, round(x, 4)): (bool(r["all"]), int(r["size"])) for (ln, x), r in cc.iterrows() if r["all"] == r["any"]}
    got_t = {(r["lane"], round(float(r["x"]), 4)): (str(r["drained"]) == "True", int(r["runs"])) for _, r in tm.iterrows()}
    if len(want_t) != len(cc) or got_t != want_t:
        fail("fig_theory markers differ from fig_cuts: %s against %s" % (got_t, want_t))
    capd = pd.read_csv(os.path.join(DATA, "model_capacities.csv"))
    capv = dict(zip(capd["quantity"], capd["value"].astype(float)))
    drawn = {r["kind"]: float(r["x"]) for _, r in th.iterrows() if r["kind"] in ("all-miss capacity", "all-hit capacity")}
    if drawn != {"all-miss capacity": capv["all_miss_capacity_times_all_miss_rate"],
                 "all-hit capacity": capv["all_hit_capacity_times_all_miss_rate"]}:
        fail("fig_theory capacities %s differ from data/model_capacities.csv" % drawn)
    print("2c. fig_theory: %d markers (%d runs), one per lane and level of fig_cuts, same outcomes; capacities %s"
          % (len(tm), int(tm["runs"].astype(int).sum()), drawn))

    # 3. the PDFs
    for f in FIGS:
        p = os.path.join(HERE, f + ".pdf")
        info = run(["pdfinfo", p])
        m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info)
        pages = re.search(r"Pages:\s+(\d+)", info)
        if not m or abs(float(m.group(1)) - 234.0) > 0.01 or not pages or pages.group(1) != "1":
            fail("%s.pdf: page size or page count (%s)" % (f, m.group(0) if m else "pdfinfo gave nothing"))
        fonts = [l for l in run(["pdffonts", p]).splitlines()[2:] if l.strip()]
        bad = [l for l in fonts if "TrueType" not in l or " yes " not in l]
        if not fonts or bad:
            fail("%s.pdf: fonts not all embedded TrueType: %s" % (f, bad or "none listed"))
        text = " ".join(run(["pdftotext", "-layout", p, "-"]).split())
        hit = [w for w in BANNED if re.search(r"\b" + re.escape(w), text, flags=re.I)]
        if hit:
            fail("%s.pdf: words not to be drawn: %s" % (f, hit))
        print("3. %s.pdf: %s x %s pt, %d font(s) embedded TrueType; text: %s" % (
            f, m.group(1) if m else "?", m.group(2) if m else "?", len(fonts), text))

    # 4. the figure scripts read data/ only
    for f in FIGS:
        with open(os.path.join(HERE, "make_" + f + ".py"), encoding="utf-8") as fh:
            code = fh.read()
        body = code.split('"""', 2)[2]
        reads = re.findall(r"read_csv\((.*?)\)\n", body)
        if f in NO_DATA:
            if reads or "read_csv" in body:
                fail("make_%s.py: reads a file, but it is listed as reading none" % f)
        elif not reads or any("S.DATA" not in x for x in reads):
            fail("make_%s.py: a read outside data/: %s" % (f, reads))
        if re.search(r"Nova-Research|results/nova|open\(", body):
            fail("make_%s.py: opens a path outside data/" % f)
    print("4. the make_fig scripts read only CSV files of data/ (%s: none)" % ", ".join(sorted(NO_DATA)))

    if FAILS:
        print("%d check(s) failed" % len(FAILS))
        sys.exit(1)
    print("all checks pass")


if __name__ == "__main__":
    main()

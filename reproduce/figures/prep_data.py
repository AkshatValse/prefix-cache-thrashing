"""Data for the four figures of the readability rewrite (blueprint Sec. 5). Reads the work tree, writes only data/.

What it does (the work tree is read only):
  1. copies, byte for byte, the existing data files the figures draw from into data/ under a new name;
  2. extracts data/pair_series.csv from the nine run folders of the registered burst test on the standard configuration at
     1.65 times the all-miss rate (three variants on three seed values), with the binning of the existing reader
     (load_run of paper_icml/v4/figures/fig1_cut_series/make_fig1.py, copied below, not imported: that module reads
     another work tree when it is imported);
  3. checks the extraction against values the tree already holds (fig1_lean_data.csv: hit fraction and sessions in the
     system of all nine runs; fig1_data.csv: requests outstanding of the three runs with the burst);
  4. writes data/bracket_own_pool_seeds.csv (the seed values of the bracket test at the engine's own pool, which no data
     file of the tree lists run by run) after finding the sentence it copies them from in the supplement's test record;
  5. writes data/SOURCES.csv: for each file of data/ its source path in the work tree, the sha256 of the source and of the
     copy, and how it was made; and data/pair_inputs.csv: the sha256 of every run file the extraction read.

  6. writes data/model_capacities.csv (fig_theory: the calibrated model's all-miss and all-hit capacities, in units of
     the all-miss rate) after finding the two sentences it copies them from in the paper's appendix.

Run:  <venv python> prep_data.py [--tree <work tree>]
      <venv python> prep_data.py --only-model [--tree <work tree>]   (step 6 alone; every other file of data/ is kept)
No statistic is computed here that the existing reader does not compute.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
TREE_DEFAULT = "C:/Users/Akshat/Desktop/Claude Code/Nova-Research-wt/icml-cut8"

# (name in data/, path in the work tree, what the figures use it for)
COPIES = [
    ("burst_per_run.csv", "paper_icml/v4/analysis_2026-11-30/operator/out/per_run.csv",
     "fig_outcomes: one row per run of the burst tests (and of the rescue test, not drawn); column end_hit_followup"),
    ("cut_counts.csv", "paper_icml/v4/figures/fig1_lean/outcomes.csv",
     "fig_cuts: runs drained (k_out) of n per cut test, level and pool; the counts the paper prints"),
    ("cut_runs_300k.csv", "paper_icml/v4/figures/fig1_cut_series/fig1_marks.csv",
     "fig_cuts: one row per run of the cut tests at the 300,000-token pool (seed, job, the scored hit-return time)"),
    ("life_series.csv", "paper_icml/v4/figures/fig3_life/fig3_data.csv",
     "fig_life: follow-up hit fraction per 100 s bin of the lifetime test's 15 runs"),
    ("life_runs.csv", "paper_icml/v4/figures/fig3_life/fig3_marks.csv",
     "fig_life: one row per run (scored state and the time the hits were lost)"),
]

# the existing reader's constants (make_fig1.py)
BIN = 60.0
HIT_THRESH = 0.5
MIN_FU = 5
RUN_LEN = 8700.0
ARM_OF_LEAN = {"burst": "burst", "noburst": "no burst", "capped": "cap n = 20"}   # group names of fig1_lean_data.csv


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_run(run_dir, run_len):
    """The series of make_fig1.py's load_run (same code; the waiting-queue gauge, which no figure here draws, left out).
    Follow-up = turn index 2 or more; ok turns only; a hit = more than half the prompt cached; by completion time, 60 s
    bins from 0; a bin is blank below 5 follow-ups. Sessions in the system and requests outstanding are counts at the
    middle of each bin (arrived and not ended; sent and not completed)."""
    n = int(np.ceil(run_len / BIN))
    centers = np.arange(n) * BIN + BIN / 2
    req = pd.read_csv(os.path.join(run_dir, "requests.csv"),
                      usecols=["turn", "status", "t_send", "t_complete", "prompt_tokens", "cached_tokens"])
    ok = req[req["status"] == "ok"]
    fu = ok[ok["turn"] >= 2]
    hit = (fu["cached_tokens"] / fu["prompt_tokens"]) > HIT_THRESH
    k = np.floor(fu["t_complete"].values / BIN).astype(int)
    keep = (k >= 0) & (k < n)
    fu_n = np.bincount(k[keep], minlength=n).astype(float)
    fu_h = np.bincount(k[keep], weights=hit.values[keep].astype(float), minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        fu_hit = np.where(fu_n >= MIN_FU, fu_h / fu_n, np.nan)
    ses = pd.read_csv(os.path.join(run_dir, "sessions.csv"), usecols=["arrival_s", "t_end"])
    arr = np.sort(ses["arrival_s"].values)
    end = np.sort(ses["t_end"].fillna(np.inf).values)
    sessions = np.searchsorted(arr, centers, side="right") - np.searchsorted(end, centers, side="right")
    snd = np.sort(req["t_send"].values)
    cmp_ = np.sort(req["t_complete"].fillna(np.inf).values)
    outstanding = np.searchsorted(snd, centers, side="right") - np.searchsorted(cmp_, centers, side="right")
    return dict(centers=centers, fu_hit=fu_hit, fu_n=fu_n, sessions=sessions.astype(float),
                outstanding=outstanding.astype(float))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tree", default=TREE_DEFAULT)
    a = ap.parse_args()
    tree = a.tree
    os.makedirs(DATA, exist_ok=True)
    head = subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    src_rows = []

    # 1. copies
    for name, rel, use in COPIES:
        src = os.path.join(tree, rel)
        dst = os.path.join(DATA, name)
        shutil.copyfile(src, dst)
        s1, s2 = sha256(src), sha256(dst)
        if s1 != s2:
            sys.exit("copy of %s differs from its source" % rel)
        src_rows.append(dict(file=name, made="byte copy", source=rel, sha256_source=s1, sha256_file=s2,
                             bytes=os.path.getsize(dst), used_for=use))

    # 2. the pair series: the standard configuration at 1.65, three variants, seeds 0 to 2 (run folders from per_run.csv)
    pr = pd.read_csv(os.path.join(DATA, "burst_per_run.csv"))
    sel = pr[(pr["cell"] == "standard") & (np.isclose(pr["rate"], 1.65)) & pr["arm"].isin(["noburst", "burst", "capped"])]
    if len(sel) != 9:
        sys.exit("expected 9 runs of the standard configuration at 1.65, found %d" % len(sel))
    rows, inputs = [], []
    for _, r in sel.sort_values(["seed", "arm"]).iterrows():
        d = os.path.join(tree, r["run_dir"])
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        job = str(meta["slurm_env"]["SLURM_JOB_ID"])
        if job != str(r["job"]):
            sys.exit("%s: meta.json job %s, per_run.csv job %s" % (r["run_dir"], job, r["job"]))
        s = load_run(d, RUN_LEN)
        for i, t in enumerate(s["centers"]):
            rows.append(dict(arm=r["arm"], seed=int(r["seed"]), job=job, t_s=t - BIN / 2, fu_n=int(s["fu_n"][i]),
                             fu_hit=s["fu_hit"][i], sessions_in_system=s["sessions"][i],
                             requests_outstanding=s["outstanding"][i]))
        for fn in ("requests.csv", "sessions.csv", "meta.json"):
            p = os.path.join(d, fn)
            inputs.append(dict(arm=r["arm"], seed=int(r["seed"]), job=job, file=r["run_dir"] + "/" + fn,
                               sha256=sha256(p), bytes=os.path.getsize(p)))
    pair = pd.DataFrame(rows)
    pair_path = os.path.join(DATA, "pair_series.csv")
    pair.to_csv(pair_path, index=False, float_format="%.6g", lineterminator="\n")
    pd.DataFrame(inputs).to_csv(os.path.join(DATA, "pair_inputs.csv"), index=False, lineterminator="\n")

    # 3. checks of the extraction against values the tree holds
    pair = pd.read_csv(pair_path)
    lean = pd.read_csv(os.path.join(tree, "paper_icml/v4/figures/fig1_lean/fig1_lean_data.csv"))
    lean = lean[lean["panel"] == "a"]
    n_cmp = 0
    for (arm, seed), g in pair.groupby(["arm", "seed"]):
        ref = lean[(lean["group"] == ARM_OF_LEAN[arm]) & (lean["seed"] == seed)].sort_values("t_s")
        g = g.sort_values("t_s")
        if str(ref["job"].iloc[0]) != str(g["job"].iloc[0]) or len(ref) != len(g):
            sys.exit("check failed: %s seed %s is not the run of fig1_lean_data.csv" % (arm, seed))
        if not np.allclose(ref["fu_hit"].values, g["fu_hit"].values, rtol=0, atol=1e-12, equal_nan=True):
            sys.exit("check failed: hit fraction of %s seed %s differs from fig1_lean_data.csv" % (arm, seed))
        if not np.array_equal(ref["sessions"].values, g["sessions_in_system"].values):
            sys.exit("check failed: sessions of %s seed %s differ from fig1_lean_data.csv" % (arm, seed))
        n_cmp += len(g)
    cut = pd.read_csv(os.path.join(tree, "paper_icml/v4/figures/fig1_cut_series/fig1_data.csv"), low_memory=False)
    cut = cut[(cut["level"] == "uncut 1.65") & (cut["series"] == "run")]
    n_out = 0
    for seed, g in pair[pair["arm"] == "burst"].groupby("seed"):
        ref = cut[cut["seed"].astype(str) == str(seed)].sort_values("t_s")
        g = g.sort_values("t_s")
        if str(int(ref["job"].iloc[0])) != str(g["job"].iloc[0]) or len(ref) != len(g):
            sys.exit("check failed: burst seed %s is not the run of fig1_data.csv" % seed)
        if not np.array_equal(pd.to_numeric(ref["requests_outstanding"]).values, g["requests_outstanding"].values):
            sys.exit("check failed: requests outstanding of burst seed %s differ from fig1_data.csv" % seed)
        if not np.array_equal(pd.to_numeric(ref["fu_n"]).values, g["fu_n"].values):
            sys.exit("check failed: follow-up counts of burst seed %s differ from fig1_data.csv" % seed)
        n_out += len(g)
    print("pair_series.csv: %d rows (9 runs x %d bins); hit fraction and sessions equal fig1_lean_data.csv in %d of %d "
          "rows; requests outstanding of the 3 runs with the burst equal fig1_data.csv in %d of %d rows"
          % (len(pair), len(pair) // 9, n_cmp, len(pair), n_out, len(pair) // 3))
    src_rows.append(dict(file="pair_series.csv", made="extracted by prep_data.py (the existing reader's binning)",
                         source="results/nova/e2_170933xx_pulled_20261025-144558/results/agentload_e2_burst/ "
                                "(9 run folders; each file read is in pair_inputs.csv)",
                         sha256_source="", sha256_file=sha256(pair_path), bytes=os.path.getsize(pair_path),
                         used_for="fig_pair: hit fraction of follow-ups and requests outstanding per 60 s bin; "
                                  "standard configuration, 1.65 times the all-miss rate, seeds 0 to 2"))
    p = os.path.join(DATA, "pair_inputs.csv")
    src_rows.append(dict(file="pair_inputs.csv", made="written by prep_data.py", source="the run files read for pair_series.csv",
                         sha256_source="", sha256_file=sha256(p), bytes=os.path.getsize(p),
                         used_for="record only: sha256 of every run file read"))

    # 4. the seed values of the bracket test at the engine's own pool (from the supplement's test record)
    rec = "paper_icml/v4/paper/sections/appG.tex"
    quote = "the cuts are to 0.80 and 1.15 (seeds 48 to 50 each)"
    with open(os.path.join(tree, rec), encoding="utf-8") as f:
        txt = f.read()
    if quote not in txt:
        sys.exit("the sentence with the own-pool seed values was not found in " + rec)
    own = os.path.join(DATA, "bracket_own_pool_seeds.csv")
    with open(own, "w", newline="\n", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "cut_level", "seed", "source"])
        for label, lvl in (("bracket 0.80 own pool", "0.80"), ("bracket 1.15 own pool", "1.15")):
            for seed in (48, 49, 50):
                w.writerow([label, lvl, seed, rec + ": '" + quote + "'"])
    src_rows.append(dict(file="bracket_own_pool_seeds.csv", made="written by prep_data.py from one sentence of the record",
                         source=rec + " ('" + quote + "')", sha256_source=sha256(os.path.join(tree, rec)),
                         sha256_file=sha256(own), bytes=os.path.getsize(own),
                         used_for="fig_cuts: the seed values of the six runs at the engine's own pool"))

    # 5. the fluid model's threshold on the standard configuration, as the main text prints it (no data file holds it)
    rec = "paper_icml/v4/paper/sections/sec4.tex"
    quote = "drains below $1.004\\,\\lref$"  # round 6 after the check: the sentence on the default configuration
    with open(os.path.join(tree, rec), encoding="utf-8") as f:
        txt = f.read()
    if quote not in txt:
        sys.exit("the fluid model's threshold was not found in " + rec)
    thr = os.path.join(DATA, "fluid_threshold.csv")
    with open(thr, "w", newline="\n", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["configuration", "pool_tokens", "threshold_times_all_miss_rate", "source"])
        w.writerow(["standard", 300000, "1.004", rec + ": '" + quote + "'"])
    src_rows.append(dict(file="fluid_threshold.csv", made="written by prep_data.py from one sentence of the main text",
                         source=rec + " ('" + quote + "')", sha256_source=sha256(os.path.join(tree, rec)),
                         sha256_file=sha256(thr), bytes=os.path.getsize(thr),
                         used_for="fig_cuts: the dashed line (300,000-token pool only; the paper prints no value for the "
                                  "engine's own pool)"))

    # 6. the two capacities of the calibrated model, as the paper's appendix prints them (fig_theory)
    write_model_capacities(tree, src_rows)

    out = pd.DataFrame(src_rows)
    out.insert(0, "work_tree_head", head)
    out.to_csv(os.path.join(DATA, "SOURCES.csv"), index=False, lineterminator="\n")
    print("work tree head %s; %d files in data/ (SOURCES.csv lists each)" % (head, len(out) + 1))


# Step 6 (round 6, 2026-12-01; fig_theory). The calibrated model (paper's App. B, "Numbers in the calibrated model"): a
# unit-rate server whose all-miss rate equals the measured all-miss rate (lambda_miss = lambda_ref), and whose all-hit
# capacity is 1/(W_h lambda_ref) = 3.26184 times it. No data file of the tree holds these; the sentences are found first.
MODEL_REC = "paper_icml/v4/paper/sections/lean/appB.tex"
MODEL_QUOTES = [
    ("all_miss_capacity_times_all_miss_rate", "1",
     "In the calibrated model $\\lmiss=\\lref$, and every number below is for the unit-rate server"),
    ("all_hit_capacity_times_all_miss_rate", "3.26184", "$1/(W_h\\lref)=3.26184$ to four decimals"),
]


def write_model_capacities(tree, src_rows):
    with open(os.path.join(tree, MODEL_REC), encoding="utf-8") as f:
        txt = f.read()
    for _, _, quote in MODEL_QUOTES:
        if quote not in txt:
            sys.exit("the sentence '%s' was not found in %s" % (quote, MODEL_REC))
    p = os.path.join(DATA, "model_capacities.csv")
    with open(p, "w", newline="\n", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "value", "source"])
        for q, v, quote in MODEL_QUOTES:
            w.writerow([q, v, MODEL_REC + ": '" + quote + "'"])
    src_rows.append(dict(file="model_capacities.csv", made="written by prep_data.py from two sentences of the appendix",
                         source=MODEL_REC + " ('" + "'; '".join(x[2] for x in MODEL_QUOTES) + "')",
                         sha256_source=sha256(os.path.join(tree, MODEL_REC)), sha256_file=sha256(p),
                         bytes=os.path.getsize(p),
                         used_for="fig_theory: the two capacities of the calibrated model (default configuration, "
                                  "300,000 tokens), in units of the all-miss rate"))


def only_model(tree):
    """prep_data.py --only-model: step 6 alone; replaces or adds its row of data/SOURCES.csv, leaves every other file."""
    head = subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rows = []
    write_model_capacities(tree, rows)
    sp = os.path.join(DATA, "SOURCES.csv")
    old = pd.read_csv(sp, dtype=str, keep_default_na=False)
    old = old[old["file"] != "model_capacities.csv"]
    new = pd.DataFrame(rows).astype(str)
    new.insert(0, "work_tree_head", head)
    pd.concat([old, new], ignore_index=True).to_csv(sp, index=False, lineterminator="\n")
    print("wrote data/model_capacities.csv and its row of SOURCES.csv (work tree head %s)" % head)


if __name__ == "__main__":
    if "--only-model" in sys.argv:
        i = sys.argv.index("--tree") + 1 if "--tree" in sys.argv else None
        only_model(sys.argv[i] if i else TREE_DEFAULT)
    else:
        main()

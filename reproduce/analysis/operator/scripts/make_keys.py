"""OPERATOR: the generator keys and the Markdown tables of RESULTS.md, from ../out/*.csv only (POST HOC, 2026-11-30).

Every key: name, printed form (TeX), value with its derivation, source (this script and the out/ file it reads), note.
v4/plan/make_claims.py reads ../out/keys_proposed.tsv (with a frozen sha256) and passes every key to labels.tex.

Rounding: ratios and seconds as printed by fr()/fs(); a bound printed as "at most" is rounded up, "at least" down.
Second version (2026-11-30, after the check): the table keys OPT-*, the closed-population keys OPCL-*, OPCLHITCAPMIN,
OPCLHITLOST300, OPCLHITLOSTALL (replacing OPCLHIT32MAX), the counts of pairs below 1 (OPN1*), the criteria totals with
the two rows added to count_criteria.py and the alternative readings; ratios at most three significant digits.

Run after operator_metrics.py, count_criteria.py and seed_level.py:  <venv python> make_keys.py
Writes ../out/keys_proposed.tsv and ../out/tables.md.
"""
import csv
import math
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "out")
sys.path.insert(0, HERE)
import side_rules  # noqa: E402  the one list of the side rules

SRC = "v4/analysis_2026-11-30/operator/scripts/make_keys.py"
CELLNAME = {"standard": "300k (SGLang, A100)", "own_pool": "own pool 955,757", "vllm": "vLLM, 300k", "llama": "Llama-3.1-8B, 300k",
            "h200_600k": "H200, 600k"}
CELLTAG = {"standard": "STD", "own_pool": "OWN", "vllm": "VLLM", "llama": "LLAMA", "h200_600k": "H200"}
ORDER = ["standard", "own_pool", "vllm", "llama", "h200_600k"]
P300 = ["standard", "vllm", "llama"]
# the grid point from which the hits were lost, per configuration (the smallest n with hit fraction below 0.6 on the
# grid; the same as the smallest n below 0.5 except at the standard 300k configuration, where n = 32 has 0.54)
LOSTFROM = {"standard": 32, "vllm": 32, "llama": 32, "h200_600k": 80, "own_pool": 96}


def f2(x):
    return f"{x:.2f}"


def thou(s):
    return s.replace(",", "{,}")


def fs(x):
    """seconds, rates and other absolute values"""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if math.isinf(x):
        return "inf"
    if abs(x) >= 100:
        return thou(f"{x:,.0f}")
    if abs(x) >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"


def fr(x):
    """ratios: two decimals below 1.1, else three significant digits (two below 10)"""
    if abs(x) < 1.1:
        return f"{x:.2f}"
    if abs(x) < 10:
        return f"{x:.1f}"
    if abs(x) < 1000:
        return f"{x:.3g}"
    return thou(f"{x:,.0f}")


def up2(x):
    return f"{math.ceil(x * 100 - 1e-9) / 100:.2f}"


def dn2(x):
    return f"{math.floor(x * 100 + 1e-9) / 100:.2f}"


def rtag(rate):
    return f"{rate:g}".replace(".", "")


def main():
    pr = pd.read_csv(os.path.join(OUT, "per_run.csv"))
    pairs = pd.read_csv(os.path.join(OUT, "pairs.csv"))
    sm = pd.read_csv(os.path.join(OUT, "summary.csv"))
    cl = pd.read_csv(os.path.join(OUT, "closed_loop.csv"))
    cls = pd.read_csv(os.path.join(OUT, "closed_loop_summary.csv"))
    crit_all = pd.read_csv(os.path.join(OUT, "criteria_count.csv"))
    side_rules.check_registry(crit_all[["id", "code"]].to_dict("records"))
    side = side_rules.side_tally(crit_all.to_dict("records"))
    crit = crit_all[~crit_all.id.isin(side_rules.SIDE_IDS)]   # the two side rules' rows are in no count (stage CR)
    keys = []

    def K(name, printed, value, source, note="post hoc"):
        assert name not in {k[0] for k in keys}, name
        keys.append((name, printed, value, f"{SRC} <- out/{source}", note))

    # ---------------- same-plan pair ratios
    def pstat(pair, metric):
        g = pairs[(pairs.pair == pair) & (pairs.metric == metric)]
        return g.ratio.median(), g.ratio.min(), g.ratio.max(), len(g), g.seed.nunique(), int((g.ratio < 1).sum())

    for pair, tag in (("burst/noburst", "BN"), ("capped/noburst", "CN"), ("rescue/burst", "RB"), ("rescue/noburst", "RN")):
        for metric, mt in (("M2_W1", "GPUT"), ("M2_W1_base", "GPUTP"), ("M1_W1_base", "DONEP"), ("out_tok_after", "OTOK"),
                           ("unc_tok_after", "UTOK"), ("fr_p50_W1", "FR50"), ("fr_p95_W1", "FR95"),
                           ("fr_p50_W1_base", "FR50P")):   # FR50P added 2026-11-30: shared sessions only (post hoc)
            med, lo, hi, n, ns, nb = pstat(pair, metric)
            K(f"OP{mt}{tag}", f"{fr(med)} ({fr(lo)}--{fr(hi)})",
              f"{pair} ratio of {metric}: median {med:.6g}, min {lo:.6g}, max {hi:.6g} over {n} same-plan pairs on {ns} seed values; "
              f"{nb} of {n} below 1", "pairs.csv")
            K(f"OPN1{mt}{tag}", f"{nb} of {n}", f"{pair} ratio of {metric}: pairs below 1", "pairs.csv")

    # ---------------- absolute first-response ranges (per run, W1) and gate shares by variant
    for arm in ("noburst", "burst", "capped", "rescue"):
        g = pr[pr.arm == arm]
        for q in ("p50", "p95"):
            x = g[f"W1_fr_{q}"].astype(float)
            K(f"OPFR{q.upper()}{arm.upper()}", f"{fs(x.min())}--{fs(x.max())}\\,s",
              f"per-run W1 session first-response {q} of the {arm} runs: min {x.min():.6g} s, max {x.max():.6g} s ({len(g)} runs)",
              "per_run.csv")
        x = g["W1_share_waited"].astype(float)
        K(f"OPWAIT{arm.upper()}", f"{100 * x.min():.0f}--{100 * x.max():.0f}\\%",
          f"share of W1 sessions that waited at the gate, {arm} runs: min {x.min():.4f}, max {x.max():.4f}", "per_run.csv")
    # added 2026-11-30 after the check of the cost sentence (post hoc): the same per-run median over the shared (Poisson)
    # sessions only (window tag W1base), so that the burst runs and the runs without it count the same planned sessions
    for arm in ("noburst", "burst"):
        g = pr[pr.arm == arm]
        x = g["W1base_fr_p50"].astype(float)
        K(f"OPFRP50P{arm.upper()}", f"{fs(x.min())}--{fs(x.max())}\\,s",
          f"per-run W1 first-response p50 over the shared (Poisson) sessions only, {arm} runs: min {x.min():.6g} s, "
          f"max {x.max():.6g} s ({len(g)} runs; censored sessions {int(g.W1base_fr_censored.sum())})", "per_run.csv")
    b = pd.read_csv(os.path.join(OUT, "latency_target_B.csv"))
    K("OPBRANGE", f"{b.B_s.min():.0f}--{b.B_s.max():.0f}\\,s",
      f"latency target B = 2 x p95 of the no-burst completed W1 service times pooled over 3 runs, per configuration and rate: "
      f"min {b.B_s.min():.6g} s, max {b.B_s.max():.6g} s", "latency_target_B.csv")

    # ---------------- table keys: per configuration and rate (medians over the 3 seeds of summary.csv)
    def trip(cell, rate, col, fmt=fs):
        v = []
        for arm in ("noburst", "burst", "capped"):
            r = sm[(sm.cell == cell) & (sm.rate == rate) & (sm.arm == arm)].iloc[0]
            v.append(r[col])
        return " / ".join(fmt(x) for x in v), "no burst / burst / capped medians over 3 seeds: " + ", ".join(f"{x:.6g}" for x in v)

    for cell in ORDER:
        for rate in sorted(sm[sm.cell == cell].rate.unique()):
            t = f"OPT-{CELLTAG[cell]}{rtag(rate)}"
            r0 = sm[(sm.cell == cell) & (sm.rate == rate) & (sm.arm == "noburst")].iloc[0]
            K(f"{t}-B", f"{r0.B_s:.0f}", f"{cell} {rate}: latency target B = {r0.B_s:.6g} s", "summary.csv")
            for col, c in (("W1_M2_per_h_med", "GPUT"), ("W1base_M2_per_h_med", "GPUTP"), ("W1_fr_p50_med", "FR50"),
                           ("W1_fr_p95_med", "FR95"), ("out_tok_s_after_med", "OTOK")):
                p, v = trip(cell, rate, col)
                K(f"{t}-{c}", p, f"{cell} {rate} {col}: {v}", "summary.csv")
            rc = sm[(sm.cell == cell) & (sm.rate == rate) & (sm.arm == "capped")].iloc[0]
            K(f"{t}-WAIT", f"{100 * rc.W1_share_waited_med:.0f}",
              f"{cell} {rate}: share of W1 sessions that waited at the gate, capped runs, median {rc.W1_share_waited_med:.4f}",
              "summary.csv")
            rr = sm[(sm.cell == cell) & (sm.rate == rate) & (sm.arm == "rescue")]
            if len(rr):
                rr = rr.iloc[0]
                for col, c in (("W1_M2_per_h_med", "GPUT"), ("W1base_M2_per_h_med", "GPUTP"), ("W1_fr_p50_med", "FR50"),
                               ("W1_fr_p95_med", "FR95"), ("out_tok_s_after_med", "OTOK")):
                    K(f"{t}R-{c}", fs(rr[col]), f"{cell} {rate} rescue {col}: median over 3 seeds {rr[col]:.6g}", "summary.csv")
                K(f"{t}R-WAIT", f"{100 * rr.W1_share_waited_med:.0f}",
                  f"{cell} {rate} rescue: share of W1 sessions that waited, median {rr.W1_share_waited_med:.4f}", "summary.csv")

    # ---------------- closed population
    for cell in ORDER:
        g = cl[cl.cell == cell].sort_values("n")
        r = cls[cls.cell == cell].iloc[0]
        t = f"OPCL-{CELLTAG[cell]}"
        K(f"{t}-GRID", "; ".join(f"{int(x.n)}: {x.mu_over_lref:.2f} ({x.hit_frac_followup:.2f})" for x in g.itertuples()),
          f"{cell}: n: mu(n)/lambda_ref (follow-up hit fraction) for every n run; equal to prereg mu_curve.json: {r.all_match_registered}",
          "closed_loop.csv")
        K(f"{t}-CAP", f"{int(r.cap)} ({r.hit_at_cap:.3f})", f"{cell}: cap {int(r.cap)}, hit fraction there {r.hit_at_cap:.6g}",
          "closed_loop_summary.csv")
        K(f"{t}-KEEP", str(int(r.largest_n_hit_ge_0p9)), f"{cell}: largest n with hit fraction >= 0.9", "closed_loop_summary.csv")
        K(f"{t}-LOSE", str(int(r.smallest_n_hit_lt_0p5)), f"{cell}: smallest n with hit fraction < 0.5", "closed_loop_summary.csv")
        K(f"{t}-MIN", f"{r.min_mu_over_lref:.2f} ($n={int(r.n_at_min_mu)}$)",
          f"{cell}: lowest mu(n)/lambda_ref {r.min_mu_over_lref:.6g} at n = {int(r.n_at_min_mu)}", "closed_loop_summary.csv")
        K(f"{t}-MU300", f"{r.mu_at_300_over_lref:.2f}", f"{cell}: mu(300)/lambda_ref {r.mu_at_300_over_lref:.6g}",
          "closed_loop_summary.csv")
    capmin = min(float(cl[(cl.cell == c) & (cl.n <= int(cls[cls.cell == c].cap.iloc[0]))].hit_frac_followup.min()) for c in ORDER)
    K("OPCLHITCAPMIN", dn2(capmin), f"smallest follow-up hit fraction at any n at or below the cap, over the 5 configurations: "
      f"{capmin:.6g} (rounded down: an 'at least')", "closed_loop.csv")
    lost300 = float(cl[cl.cell.isin(P300) & (cl.n >= 32)].hit_frac_followup.max())
    K("OPCLHITLOST300", up2(lost300), f"largest follow-up hit fraction at n >= 32 over the three 300k configurations: {lost300:.6g} "
      "(rounded up: an 'at most')", "closed_loop.csv")
    K("OPCLFROM300", "32", "the grid point n = 32 of the three 300k configurations (LOSTFROM in this script)", "closed_loop.csv")
    lostall = max(float(cl[(cl.cell == c) & (cl.n >= LOSTFROM[c])].hit_frac_followup.max()) for c in ORDER)
    K("OPCLHITLOSTALL", up2(lostall), f"largest follow-up hit fraction at n >= LOSTFROM (32 at 300k, 80 on the H200, 96 at the own "
      f"pool) over the 5 configurations: {lostall:.6g} (rounded up)", "closed_loop.csv")
    m300 = cls[cls.cell.isin(P300)]
    K("OPCLMUMIN300", f"{m300.min_mu_over_lref.min():.2f}--{m300.min_mu_over_lref.max():.2f}",
      f"lowest mu(n)/lambda_ref in each 300k configuration: {', '.join(f'{x:.6g}' for x in m300.min_mu_over_lref)} at n = "
      f"{', '.join(str(int(x)) for x in m300.n_at_min_mu)}; mu also fell below lambda_ref at the own pool (n = 128, "
      f"OPCL-OWN-MIN), not on the H200",
      "closed_loop_summary.csv")

    # ---------------- criteria (count_criteria.py)
    c = crit[crit.counted == "yes"]

    def tri(g):
        return len(g), int((g.verdict == "met").sum()), int((g.verdict == "not met").sum()), int((g.verdict == "partial").sum())

    for kind, tag in (("OUTCOME", "OUT"), ("TIMING_PREDICTION", "TIM"), ("MODEL", "MOD")):
        n, met, nm, pa = tri(c[c.kind == kind])
        K(f"OPCRIT{tag}N", str(n), f"{kind}: items counted", "criteria_count.csv")
        K(f"OPCRIT{tag}MET", str(met), f"{kind}: met", "criteria_count.csv")
        K(f"OPCRIT{tag}NOT", str(nm + pa), f"{kind}: not met in full (not met {nm} + partial {pa})", "criteria_count.csv")
        K(f"OPCRIT{tag}NM", str(nm), f"{kind}: not met", "criteria_count.csv")
        K(f"OPCRIT{tag}PART", str(pa), f"{kind}: partial", "criteria_count.csv")
    n, met, nm, pa = tri(c[c.kind.isin(["OUTCOME", "TIMING_PREDICTION"])])
    K("OPCRITRULN", str(n), "OUTCOME + TIMING_PREDICTION: the tests' own criteria, counted", "criteria_count.csv")
    K("OPCRITRULMET", str(met), "OUTCOME + TIMING_PREDICTION: met", "criteria_count.csv")
    K("OPCRITRULNOT", str(nm + pa), "OUTCOME + TIMING_PREDICTION: not met (not met + partial)", "criteria_count.csv")
    K("OPCRITRULNM", str(nm), "OUTCOME + TIMING_PREDICTION: not met", "criteria_count.csv")
    K("OPCRITRULPART", str(pa), "OUTCOME + TIMING_PREDICTION: partial", "criteria_count.csv")
    n, met, nm, pa = tri(c)
    K("OPCRITALLN", str(n), "all kinds: counted", "criteria_count.csv")
    K("OPCRITALLMET", str(met), "all kinds: met", "criteria_count.csv")
    K("OPCRITALLNM", str(nm), "all kinds: not met", "criteria_count.csv")
    K("OPCRITALLPART", str(pa), "all kinds: partial", "criteria_count.csv")
    K("OPCRITEXCL", str(int((crit.counted != "yes").sum())),
      "items listed but not counted (fixed after a run started or ended, or no verdict): " + ", ".join(crit[crit.counted != "yes"].id),
      "criteria_count.csv")
    mod = c[c.kind == "MODEL"]
    assert (crit.id == "C079").any() and crit[crit.id == "C079"].scope.iloc[0].startswith("9 rates")
    for k, v in side.items():
        K(k, str(v), "the two side rules' registry rows (side_rules.py), left out of every count above: " + k, "criteria_count.csv")
    K("OPCRITMODSPLITN", str(len(mod) + 8), "MODEL with C079 split into its 9 rates: counted", "criteria_count.csv")
    K("OPCRITMODSPLITMET", str(int((mod.verdict == "met").sum()) + 8), "MODEL with C079 split into its 9 rates: held",
      "criteria_count.csv")

    with open(os.path.join(OUT, "keys_proposed.tsv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["key", "printed", "value", "source", "note"])
        w.writerows(keys)

    # ---------------- tables for RESULTS.md
    T = []
    T.append("### T1. Per configuration, rate and variant (median over the 3 seeds; min to max in summary.csv)\n")
    T.append("| configuration | rate | variant | B (s) | completed/h W1 | goodput/h W1 (all) | goodput/h W1 (Poisson only) | "
             "first response p50 / p95 / p99 (s) | per-turn p95 (s) | waited | output tok/s after | uncached prompt tok/s after | "
             "end hit | engine TTFT p50 / p99 bucket bound (s), whole run |")
    T.append("|" + "---|" * 14)
    for cell in ORDER:
        for rate in sorted(sm[sm.cell == cell].rate.unique()):
            for arm in ("noburst", "burst", "capped", "rescue"):
                r = sm[(sm.cell == cell) & (sm.rate == rate) & (sm.arm == arm)]
                if not len(r):
                    continue
                r = r.iloc[0]
                T.append(f"| {CELLNAME[cell]} | {rate} | {arm} | {r.B_s:.0f} | {fs(r.W1_M1_per_h_med)} | {fs(r.W1_M2_per_h_med)} | "
                         f"{fs(r.W1base_M2_per_h_med)} | {fs(r.W1_fr_p50_med)} / {fs(r.W1_fr_p95_med)} / {fs(r.W1_fr_p99_med)} | "
                         f"{fs(r.W1_turn_p95_med)} | {100 * r.W1_share_waited_med:.0f}% | {fs(r.out_tok_s_after_med)} | "
                         f"{fs(r.unc_tok_s_after_med)} | {r.end_hit_followup_min:.3f}-{r.end_hit_followup_max:.3f} | "
                         f"{fs(r.eng_ttft_p50_med)} / {fs(r.eng_ttft_p99_med)} |")
    T.append("")
    T.append("### T2/T3. Same-plan pairs: ratio variant / reference (pair = unit; 3 seed values)\n")
    T.append("| pair | metric | pairs | seed values | median | min | max | pairs below 1 | per-seed medians |")
    T.append("|---|---|---|---|---|---|---|---|---|")
    ps = pd.read_csv(os.path.join(OUT, "pairs_summary.csv"))
    for r in ps.itertuples():
        if r.metric.startswith("eng_"):
            continue
        T.append(f"| {r.pair} | {r.metric} | {r.n_pairs} | {r.n_seed_values} | {r.median:.3g} | {r.min:.3g} | {r.max:.3g} | "
                 f"{r.n_below_1} | {r.seed_medians} |")
    T.append("")
    T.append("### T4. Closed population: mu(n) / lambda_ref and follow-up hit fraction against n (one 2,700 s run per n, seed 0, 900 s warm-up)\n")
    T.append("| configuration | cap used | n: mu/lambda_ref (hit) |")
    T.append("|---|---|---|")
    for cell in ORDER:
        g = cl[cl.cell == cell].sort_values("n")
        T.append(f"| {CELLNAME[cell]} | {int(g.cap.iloc[0])} | " +
                 "; ".join(f"{int(r.n)}: {r.mu_over_lref:.2f} ({r.hit_frac_followup:.2f})" for r in g.itertuples()) + " |")
    T.append("")
    T.append("| configuration | largest n with hits >= 0.9 | smallest n with hits < 0.5 | peak n (mu/lambda_ref) | cap (hits there) | "
             "lowest mu/lambda_ref (at n) | mu(300)/lambda_ref | matches registered mu_curve.json |")
    T.append("|---|---|---|---|---|---|---|---|")
    for cell in ORDER:
        r = cls[cls.cell == cell].iloc[0]
        T.append(f"| {CELLNAME[cell]} | {int(r.largest_n_hit_ge_0p9)} | {int(r.smallest_n_hit_lt_0p5)} | {int(r.n_peak)} "
                 f"({r.mu_peak_over_lref:.2f}) | {int(r.cap)} ({r.hit_at_cap:.3f}) | {r.min_mu_over_lref:.2f} ({int(r.n_at_min_mu)}) | "
                 f"{r.mu_at_300_over_lref:.2f} | {r.all_match_registered} |")
    T.append("")
    open(os.path.join(OUT, "tables.md"), "w", encoding="utf-8", newline="\n").write("\n".join(T) + "\n")
    for k in keys:
        print("\t".join(k[:2]))
    print(len(keys), "keys")


if __name__ == "__main__":
    main()

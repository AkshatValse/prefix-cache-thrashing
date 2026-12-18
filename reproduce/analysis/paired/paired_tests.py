"""Paired exact tests and units of evidence for the counts the paper prints (post hoc, 2026-11-30).

Input: nothing but the counts the paper prints and the pairing its design states. No run file is read.
  - Counts: paper/sections/sec3.tex and table1.tex, and the test record paper/sections/appG.tex (Table appG:tab-times,
    Sec. appG:rules).
  - Pairing: Sec. 2 ("The paired protocol") and App. K ("The three arms of a paired test share one plan of arrivals,
    turn counts and tool times"); a plan is fixed by cell, rate (and cut) and seed.
  - Seeds: the registrations of the burst tests (configs/agentload_prereg_2026-10-24.yaml, _2026-10-25_native,
    _2026-10-30_llama31, _2026-10-30_vllm, _2026-10-31_h200_p600k: seeds 0, 1, 2), of the rescue test
    (_2026-10-31_rescue, _rescue_native: 0, 1, 2), of the trace-fitted cell (_2026-11-08_mswe: 0 to 3), of the cut test
    (_2026-11-05_cut_a115, _cut_b085: 0, 1, 2); the deep-cut, bracket and lifetime seeds as App. G (appG:rules) prints them.
  - What a seed shares across rates and cells: in the client (src/agentload/workload.py, build_open_plan and
    session_spec) a session's turn count and tool times depend only on (seed, origin, index) and the burst times only on
    the seed, while the Poisson arrival times depend on seed and rate. So runs with one seed value at different rates or
    cells are different plans that share their sessions' turn counts and tool times: they are not independent draws.

Tests: an exact sign test (McNemar's exact test) on same-plan or same-seed pairs whose two arms are scored on the same
binary outcome; with k discordant pairs all in the predicted direction, the one-sided p is 2^-k. A cluster version
takes each cell (or each seed value) as one unit. Nothing here was fixed before the runs: every value is post hoc.

Run: python paired_tests.py   (writes paired_tests_output.txt next to this file and prints it)
"""
import os
from fractions import Fraction
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))


def sign_test(n_for, n_against):
    """Exact sign test on discordant pairs: one-sided P(X >= n_for), X ~ Bin(n, 1/2); two-sided = min(1, 2 * one-sided)."""
    n = n_for + n_against
    one = Fraction(sum(comb(n, j) for j in range(n_for, n + 1)), 2 ** n)
    return one, min(Fraction(1), 2 * one)


def fisher_one_sided(a, n1, c, n2):
    """One-sided Fisher exact test that arm 1 has more successes (a of n1) than arm 2 (c of n2)."""
    k, n = a + c, n1 + n2
    tot = comb(n, k)
    return Fraction(sum(comb(n1, x) * comb(n2, k - x) for x in range(a, min(n1, k) + 1)), tot)


def clopper_pearson_exact_ends(k, n):
    """The two closed-form cases the paper prints (k = 0 or k = n): 95% two-sided."""
    if k == n:
        return (0.025 ** (1.0 / n), 1.0)
    if k == 0:
        return (0.0, 1 - 0.025 ** (1.0 / n))
    return None


def fmt(fr):
    """A fraction as 1/m when it is one, else a decimal with three significant digits rounded up."""
    if fr.numerator == 1:
        d = fr.denominator
        if d > 1024 and d & (d - 1) == 0:
            return "2^-%d" % (d.bit_length() - 1)
        return "1/%d" % d
    x = float(fr)
    from math import ceil, floor, log10
    e = floor(log10(x)) - 2
    return "%.3g" % (ceil(x / 10 ** e) * 10 ** e)


# ---------------------------------------------------------------- the design, as the paper and registrations state it
BURST_CELLS = {  # cell: rates (times its own all-miss rate); seeds 0..2 at each rate (registrations)
    "standard (Qwen2.5-7B, SGLang, A100, 300k)": (1.35, 1.65),
    "own pool (955,757 tokens)": (2.5, 4.0),
    "vLLM 0.32.0": (1.35, 1.65),
    "Llama-3.1-8B": (1.35, 1.65),
    "H200 NVL, 600k": (1.5, 2.0),
}
BURST_SEEDS = (0, 1, 2)
TRACE = {"rates": (1.35, 1.65), "seeds": (0, 1, 2, 3)}
RESCUE = [("standard", 1.35), ("standard", 1.65), ("own pool", 4.0)]  # cap 20, 20, 64; seeds 0..2
DEEP = {"levels": (0.15, 0.30), "seeds": tuple(range(6))}
CUT = {"levels": (0.85, 1.15), "seeds": (0, 1, 2)}
BRACKET = {"300k": {0.80: (6, 7, 8, 9, 46, 47), 1.15: (6, 7, 8)}, "own": {0.80: (48, 49, 50), 1.15: (48, 49, 50)}}
LIFE_SEEDS = (101, 108, 127, 128, 129)

lines = []
P = lines.append

P("Units of evidence and paired exact tests (post hoc; computed 2026-11-30 from printed counts only)")
P("")
P("1. Units behind each count the paper prints")
P("count | runs | distinct plans | distinct seed values | what the plans share")

burst_plans = [(c, r, s) for c, rs in BURST_CELLS.items() for r in rs for s in BURST_SEEDS]
P("burst arm at zero hits 30/30; no-burst good 30/30; capped recovered 30/30; called trapped 23/30 | 30 per arm | %d "
  "(each shared by the three arms) | %d (0, 1, 2) | one seed value gives the same turn counts, tool times and burst "
  "times in all five cells and both rates" % (len(burst_plans), len(BURST_SEEDS)))
trace_plans = [(r, s) for r in TRACE["rates"] for s in TRACE["seeds"]]
P("trace-fitted cell 8/8 per arm | 8 per arm | %d | %d (0 to 3) | as above, within the cell" % (len(trace_plans), len(TRACE["seeds"])))
P("rescued 9/9 | 9 | 9 (the burst plans of standard 1.35, 1.65 and own pool 4.0) | 3 (0, 1, 2) | the same plans as 9 of "
  "the 30 burst-arm runs")
P("deep cut drained 6/6 at 0.15 and 6/6 at 0.30 | 12 | 12 | 6 (0 to 5) | the two levels share each seed's plan up to "
  "the cut")
P("cut test in place 3/3 at 0.85 and 3/3 at 1.15 | 6 | 6 | 3 (0, 1, 2) | as the deep cut; the same seed values as the "
  "burst tests")
nb = sum(len(v) for h in BRACKET.values() for v in h.values())
nseed_b = len({s for h in BRACKET.values() for v in h.values() for s in v})
P("bracket: 300k 0.80 drained 6/6, 1.15 in place 3/3; own pool 3/3 and 3/3 | %d | %d | %d (6 to 9, 46 to 50) | at 300k "
  "seeds 6 to 8 carry both cuts; at the own pool seeds 48 to 50 carry both" % (nb, nb, nseed_b))
P("lifetime: 300k 2.0 lost 0/5, 2.5 lost 5/5; 600k 2.5 lost 0/5 | 15 | 15 (the 600k arm reuses the 2.5 plans) | 5 "
  "(101, 108, 127, 128, 129) | each seed carries one run in every arm")
P("")
all_seeds = set(BURST_SEEDS) | set(TRACE["seeds"]) | set(DEEP["seeds"]) | set(CUT["seeds"]) | set(LIFE_SEEDS) | \
    {s for h in BRACKET.values() for v in h.values() for s in v}
P("Distinct seed values over all these tests: %d. Seeds 0 to 2 carry the burst, rescue, cut and (with 3 to 5) the "
  "deep-cut counts." % len(all_seeds))
P("")

P("2. Paired exact tests (same plan or same seed; outcome binary; one-sided in the direction the design names)")
results = {}

def report(key, label, n_for, n_against, extra=""):
    one, two = sign_test(n_for, n_against)
    results[key] = (one, two)
    P("%s | discordant pairs %d for, %d against | one-sided p = %s (two-sided %s)%s"
      % (label, n_for, n_against, fmt(one), fmt(two), extra))

# Burst against no-burst: every pair has the burst arm stuck and the no-burst arm good (30/30 and 30/30).
report("E2-BN", "burst tests, burst arm (zero hits) against no-burst arm (good), 30 same-plan pairs", 30, 0)
report("E2-BC", "burst tests, capped arm (recovered) against burst arm (zero hits), 30 same-plan pairs", 30, 0)
report("E2-CELL", "burst tests with each of the 5 cells as one unit (all 6 pairs of a cell agree)", 5, 0)
report("E2-SEED", "burst tests with each seed value as one unit (all 10 pairs of a seed agree)", 3, 0,
       "  <- the floor when the seed value is the unit")
report("TRACE", "trace-fitted cell, burst against no-burst arm, 8 same-plan pairs", 8, 0)
report("RESCUE", "rescue against the burst arm on the same plan, 9 pairs", 9, 0)
report("BRK-300", "bracket 300k, 0.80 drained and 1.15 in place, same seeds 6 to 8", 3, 0)
report("BRK-OWN", "bracket own pool, 0.80 drained and 1.15 in place, same seeds 48 to 50", 3, 0)
report("BRK-BOTH", "bracket, both pools, 6 same-seed pairs", 6, 0)
report("LIFE-R", "lifetime 300k, 2.5 lost and 2.0 kept, 5 same-seed pairs", 5, 0)
report("LIFE-P", "lifetime at 2.5, 300k lost and 600k kept, 5 same-plan pairs", 5, 0)
P("deep cut (0.15 against 0.30) and cut test (0.85 against 1.15): no discordant pair, so no contrast to test.")
P("")
P("For comparison, unpaired one-sided Fisher tests on the same counts:")
fl = fisher_one_sided(5, 5, 0, 5)
fb = fisher_one_sided(6, 6, 0, 3)
P("lifetime 5/5 against 0/5: %s (= %.4f; the registered value printed is 0.0040)" % (fmt(fl), float(fl)))
P("bracket 300k 6/6 against 0/3: %s" % fmt(fb))
P("")
P("3. Floors: with k same-seed pairs the one-sided sign test cannot go below 2^-k: 3 pairs 1/8, 5 pairs 1/32, 6 pairs 1/64.")
P("")
P("4. Clopper-Pearson 95% intervals of the printed all-or-none counts (as if runs were independent; appendix only):")
for k, n in ((3, 3), (6, 6), (8, 8), (9, 9), (30, 30), (0, 5), (5, 5)):
    lo, hi = clopper_pearson_exact_ends(k, n)
    P("  %d/%d: %.4f to %.4f" % (k, n, lo, hi))

text = "\n".join(lines) + "\n"
with open(os.path.join(HERE, "paired_tests_output.txt"), "w", encoding="utf-8", newline="\n") as f:
    f.write(text)
print(text)

"""OPERATOR (4): every criterion or recorded prediction of a scored test, fixed before its runs, with met or not met, as the
test record states it (POST HOC tally, 2026-11-30). Source: paper_icml/v4/paper/sections/appG.tex at 0d42f6c4 ONLY; the
line numbers are of that file. Nothing else is read; no run file. Exception (2026-12-01): rows C113 to C118, the probe
of both engines (PROBE), were scored after this tally; they come from its plan and score file (named at the rows); so do
rows C119 to C122 (2026-12-01), the cap test (CAP-T), and rows C123 to C125 (VCUT) and C126 to C128 (RESCUE-T),
added 2026-12-04; and the rows added later, each block naming its plan and score file (C164 to C173, 2026-12-08, paper
pass stage C2: POOL, BASE's C0 at 1.35, CAPRULE; C174 to C176, 2026-12-09, paper pass stage C2b: RESCUE2; C177 to C184, 2026-12-12, paper pass stage CB: cell B; C185 to C196, 2026-12-12, paper pass stage LW: the per-request and per-run rules on cell B's runs; the last: C197 to C199, 2026-12-13, paper pass stage NS: NS1 SPREAD-NOVA).

Unit: one item as the record lists it (a criterion at one rate, pool or level when the record gives a verdict there; one
prediction item of the Part 3 lists). Kinds: OUTCOME (arm-state outcome tests: trap, prevention, rescue, drain, no-drain,
loss), TIMING_PREDICTION (timing, prediction, rule and estimator criteria of a test's own registration), MODEL (predictions of
the simulator and of the first-principles model, and bands recorded before the runs). fixed_before_runs: yes; yes-blind-in-time
(fixed after submission, before any run started); no (the record says fixed after a run started or ended: listed, not counted).
Verdict: met, not met, partial (held in part; counted with not met in the conservative total), no verdict (not counted).

Run: <venv python> count_criteria.py   (writes ../out/criteria_count.csv and ../out/criteria_totals.txt)
"""
import csv
import hashlib
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "out")
APPG = os.path.join(HERE, "..", "..", "..", "paper", "sections", "appG.tex")

Y, YT, N = "yes", "yes-blind-in-time", "no"
O, T, M = "OUTCOME", "TIMING_PREDICTION", "MODEL"
# (test, code, criterion, scope, kind, fixed_before_runs, verdict, appG lines, note)
ROWS = [
    # ---- Part 1: burst tests (trap rule per rate)
    *[("Burst tests", "E2", "trap rule: burst arm stuck with growing backlog, no-burst good, capped recovered", f"{c} {r}", O,
       (Y + " (committed 37 s before submission, pushed after; d2)") if c == "vLLM" else Y,
       "not met" if (c, r) == ("Llama-3.1-8B", "1.35") else "met", "79-82",
       "slope clause in 1 of 3" if (c, r) == ("Llama-3.1-8B", "1.35") else "")
      for c, rs in (("standard 300k", ("1.35", "1.65")), ("own pool", ("2.5", "4.0")), ("vLLM", ("1.35", "1.65")),
                    ("Llama-3.1-8B", ("1.35", "1.65")), ("H200 600k", ("1.5", "2.0"))) for r in rs],
    ("Burst tests", "E2 vLLM", "mechanism check", "vLLM", T, Y + " (d2: bands chosen on SGLang and exploratory vLLM runs)",
     "not met", "82, 300-304", ""),
    # trace-fitted cell
    ("Trace-fitted cell", "E2 trace cell", "trap rule in 3 of 4 seeds", "1.35", O, Y, "met", "86-88", ""),
    ("Trace-fitted cell", "E2 trace cell", "trap rule in 3 of 4 seeds", "1.65", O, Y, "met", "86-88", ""),
    ("Trace-fitted cell", "E2 trace cell", "token rate by a registered estimator in its band", "both rates", T, Y, "met", "86-87",
     "8 of 8 in its band"),
    *[("Trace-fitted cell", "simulator", "simulator prediction", f"item {i}", M, Y, "not met", "88", "3 simulator predictions missed")
      for i in (1, 2, 3)],
    ("Trace-fitted cell", "simulator", "simulator prediction", "item 4", M, Y, "partial", "88", "missed in part"),
    ("Trace-fitted cell", "simulator", "simulator band for the token rate", "8 runs", M, Y, "partial", "88", "held in 6 of 8"),
    # rescue
    ("Rescue test", "R1, R4", "the cap rescues an established trap, no session shed", "1.35, 1.65, own pool 4.0", O, Y + " (d7)",
     "met", "92-94", "rescued 9/9"),
    # arrival stop
    ("Arrival-stop test", "SHED", "a stop of 600 s leaves the trap", "1.35", O, Y, "met", "98-100", "stuck 2/2"),
    ("Arrival-stop test", "SHED", "a stop of 3,600 s clears it", "1.35", O, Y, "met", "98-100", "good 2/2"),
    # earlier burst-size
    ("Earlier burst-size test", "BASIN-1", "burst of 100 stuck in at least 2 of 3", "1.65", O, Y, "met", "104-106", ""),
    ("Earlier burst-size test", "BASIN-1", "burst of 25 good in at least 2 of 3", "1.65", O, Y, "met", "104-106", ""),
    # completion reversal
    ("Completion-reversal test", "MIRROR", "reversal in at least 2 of 3 seeds (per-seed stuck, blackout, wave time, lull, slope)",
     "1.65", T, Y + " (d11)", "met", "110-112", "3/3"),
    ("Completion-reversal test", "MIRROR", "reversal in at least 2 of 3 seeds", "1.35", T, Y + " (d11)", "met", "110-112",
     "3/3; seed 2 0.7 below the lull ceiling"),
    ("Completion-reversal test", "MIRROR", "secondary calibrated wave time", "6 seed-rates", T, Y + " (d11)", "not met", "112",
     "not met in 1 of 6 (1.65, seed 2)"),
    # tool slowdowns
    ("15-minute tool slowdown", "TOOLSLOW", "trap if at least 2 of 3 stuck", "1.35", O, Y, "not met", "117-119",
     "+30 s: 1 of 3; +10 s: 0 of 3"),
    ("30-minute tool slowdown", "TOOLSLOW-W", "trap if at least 2 of 3 stuck", "1.35", O, Y + " (d10: blind in outcome only)",
     "met", "123-125", "3 of 3"),
    ("30-minute tool slowdown", "TOOLSLOW-W", "per-run slope check", "4 trapped runs", T, Y + " (d10)", "not met", "125",
     "failed in 2 of 4"),
    ("Tool slowdowns (30-minute and 1.65)", "TOOLSLOW-W, TOOLSLOW-D15", "model F's trap-state scores", "5 pooled", M,
     Y + " (d10)", "partial", "123-125", "4 of 5 pooled; may overlap with the Part 3 item 'the 30 s tool slowdown'"),
    ("Tool slowdown at 1.65", "TOOLSLOW-D15", "primary call from the simulator on the exact plans (trap, no trap, mixed)", "1.65",
     M, Y + " (d10)", "met", "129-131", "no trap, right"),
    ("Tool slowdown at 1.65", "TOOLSLOW-D15", "the fluid verdict fixed before the runs (a trap)", "1.65", M, Y + " (d10)",
     "not met", "131", ""),
    # burst-size prediction
    ("Burst-size prediction", "BASIN-2", "primary: plan-conditional forecast beats the plan-free baseline by Brier", "1.65", T,
     Y + " (d8)", "not met", "135-137", "Brier 0.174 against 0.096"),
    ("Burst-size prediction", "BASIN-2", "secondary: level crossing", "9 runs", T, Y + " (d8)", "met", "135-137", "9 of 9"),
    # level-crossing predictor
    ("Level-crossing predictor", "pool sweep", "the edge at the pool's level crossing", "600k", T, YT + " (d8)", "met", "140-143", ""),
    ("Level-crossing predictor", "pool sweep", "the edge at the pool's level crossing", "150k", T, YT + " (d8)", "not met",
     "140-143", ""),
    # edge replications
    ("Replications of the from-empty edge", "fresh-seed edge", "2.0 stable in 3 of 3 and 2.5 unstable in at least 2 of 3",
     "fresh seeds 3-5", O, Y, "not met", "147-149", "2.5 stable 3/3"),
    ("Replications of the from-empty edge", "REPLICATE-EDGE", "each plan repeats its original's outcome (exploratory; predictions fixed before)",
     "plans of seeds 0 and 4", T, Y, "met", "147-149", "as predicted"),
    ("Escape test", "P2 engine test", "speed agreement across seeds within 5%", "", T, Y, "no verdict", "151-155",
     "stopped; no result (not counted)"),
    # ---- Part 2
    ("Fresh-seed test of the per-run rule", "F7B", "at most 1 wrong clear call and fewer than the best constant call", "1.65",
     T, Y + " (d15)", "met", "174-176", "1 wrong of 12"),
    ("Fresh-seed test of the per-run rule", "F7B", "at most 1 wrong clear call and fewer than the best constant call", "1.35",
     T, Y + " (d15)", "not met", "174-176", "2 wrong of 13"),
    ("Fresh-seed test of the per-run rule", "F7B", "ranking", "both blocks", T, Y, "met", "174-176", "AUC 0.941"),
    ("Fresh-seed test of the per-run rule", "F7B", "pool-fill comparison", "both blocks", T, Y, "met", "174-176", "22 of 25 against 17"),
    ("Fresh-seed test of the per-run rule", "F7B", "controls", "2 runs", O, Y, "met", "174-176", "good 2/2"),
    ("Fresh-seed test of the per-run rule", "F7B", "repeat pairs", "2 clear pairs", T, Y, "not met", "174-176", "1 of 2 split"),
    ("Fresh-seed test of the per-run rule", "F7B", "level crossing", "", T, Y, "no verdict", "176", "not read (not counted)"),
    *[("Per-request criteria", "law criteria", f"({k})", "fresh-seed runs", T, Y, "met", "178-182", "")
      for k in "abcd"],
    *[("Per-request criteria", "law criteria", f"({k})", "bracket 300k half", T, Y + " (d20: reported beside the bracket's conclusion)",
       "met", "181", "") for k in "abcd"],
    *[("Per-request criteria", "law criteria", f"({k})", "bracket own-pool half", T, Y + " (d20: reported beside the bracket's conclusion)",
       "not met" if k == "b" else "met", "181-182", "0.8875 against 0.8455" if k == "b" else "") for k in "abcd"],
    ("Per-request criteria", "law criteria", "(a) to (d)", "deep-cut runs", T, N, "met", "181, 385-387",
     "d20: decided after those runs existed; no criterion of that test (listed, not counted)"),
    ("Cut test", "CUT-A", "closest to model F's backlog slope in at least 2 of 3 seeds, with its sign clause", "1.15", T,
     Y + " (rule fixed after the predictions were read; d9)", "met", "187-189", "closest 3 of 3; sign clause 2 of 3"),
    ("Cut test", "CUT-B", "closest to model F's backlog slope in at least 2 of 3 seeds, with its sign clause", "0.85", T,
     Y + " (rule fixed after the predictions were read; d9)", "met", "187-189", "closest 3 of 3"),
    ("Deep-cut test", "RECOVER", "drain criterion (at least 4 of 6 at 0.15)", "0.15", O, Y + " (d16)", "met", "193-195", "6/6"),
    ("Deep-cut test", "RECOVER", "prediction criterion (every counted run at 0.30)", "0.30", T, Y + " (d16)", "met", "193-195", ""),
    ("Deep-cut test", "RECOVER", "timing criterion (at least 4 of 6)", "0.15", T, Y + " (d16)", "not met", "193-195", "3/6"),
    ("Deep-cut test", "RECOVER", "timing criterion (at least 4 of 6)", "0.30", T, Y + " (d16)", "met", "193-195", "5/6"),
    ("Bracket test", "BRACKET P300", "drain criterion at 0.80 (at least 5 of 6)", "300k", O, Y + " (d17)", "met", "199-201", "6/6"),
    ("Bracket test", "BRACKET NAT", "drain criterion at 0.80 (3 of 3)", "own pool", O, Y + " (d17)", "met", "199-201", "3/3"),
    ("Bracket test", "BRACKET P300", "no-drain criterion at 1.15 (3 of 3 stuck)", "300k", O, Y + " (d17)", "met", "199-201", "3/3"),
    ("Bracket test", "BRACKET NAT", "no-drain criterion at 1.15 (3 of 3 stuck)", "own pool", O, Y + " (d17)", "met", "199-201", "3/3"),
    ("Bracket test", "BRACKET NAT", "model F: the backlog grows at 1.15", "own pool", M, Y, "met", "442-443", "it grew"),
    ("Bracket test", "BRACKET NAT", "a rate band measured post hoc on earlier runs: the backlog falls at 1.15", "own pool", M, Y,
     "not met", "201, 442-443", "it did not"),
    ("Lifetime test", "LIFE", "late-loss", "300k", O, Y + " (d18)", "met", "205-207", "with 3 runs"),
    ("Lifetime test", "LIFE", "rate (more lost at 2.5 than at 2.0)", "300k", O, Y + " (d18)", "met", "205-207", "5/5 against 0/5"),
    ("Lifetime test", "LIFE", "pool (more lost at 300k than at 600k)", "2.5", O, Y + " (d18)", "met", "205-207", "5/5 against 0/5"),
    *[("Lifetime test", "LIFE", "simulator: runs that lose their hits", a, M, Y, "met", "454-455", f"predicted {p}, measured {x}")
      for a, p, x in (("2.0 at 300k", "0 to 3", "0"), ("2.5 at 300k", "4 to 5", "5"), ("2.5 at 600k", "0", "0"))],
    # ---- Part 3: simulator
    ("Simulator predictions", "simulator rounds", "predicted pass of each paired test", "9 rates other than Llama-3.1-8B 1.35",
     M, Y + " (d5)", "met", "227", "the own pool's at its own test points"),
    ("Simulator predictions", "simulator rounds", "predicted pass of a paired test", "Llama-3.1-8B 1.35", M, Y, "not met", "228", ""),
    ("Simulator predictions", "simulator rounds", "earlier burst-size test", "6 runs", M, Y, "met", "227", "6 of 6"),
    ("Simulator predictions", "simulator rounds", "rescue: pass", "rescue test", M, Y, "met", "227", ""),
    ("Simulator predictions", "simulator rounds", "R1 releases within 600 s", "6 runs", M, Y, "met", "227", "6 of 6"),
    ("Simulator predictions", "simulator rounds", "fresh-seed edge stable", "6 runs", M, Y, "met", "227", "6 of 6"),
    ("Simulator predictions", "simulator rounds", "LPM-INF: no collapse on the two seeds where stock LPM collapsed", "LPM-INF", M, Y,
     "met", "227", "exploratory cell"),
    ("Simulator predictions", "simulator rounds", "Llama-3.1-8B from-empty edge and registered rates", "Llama-3.1-8B", M,
     Y + " (d6)", "not met", "228", "one grid step high"),
    ("Simulator predictions", "simulator rounds", "LPM-INF token hit level", "LPM-INF", M, Y, "not met", "228", "0.08-0.10 against 0.59, 0.42"),
    ("Simulator predictions", "simulator rounds", "LPM-INF call of trapped", "LPM-INF", M, Y, "not met", "228", "no run trapped"),
    ("Simulator predictions", "simulator rounds", "vLLM trapped token rates", "vLLM", M, Y, "not met", "228", "0.948-1.018 against 0.99-1.07"),
    ("Simulator predictions", "simulator rounds", "cliff of the closed curve", "300k", M, Y, "not met", "228", "peak level within 9%"),
    ("Simulator predictions", "simulator rounds", "cliff of the closed curve", "vLLM", M, N, "not met", "228, 313",
     "d5: vLLM closed curve pushed 22 min after its runs started (listed, not counted)"),
    ("Simulator predictions", "simulator rounds", "own pool's from-empty edge", "own pool", M, N, "not met", "228, 312",
     "d5: pushed 23 min after its runs started (listed, not counted)"),
    ("Simulator predictions", "simulator rounds", "R4 releases", "own pool rescue", M, Y, "not met", "228", "800-1,750 s late"),
    # ---- Part 3: first-principles model
    ("First-principles model", "theory predictions", "rescue calls", "rescue test", M, Y, "met", "233", ""),
    ("First-principles model", "theory predictions", "arrival stop", "SHED", M, N, "met", "100, 233",
     "row SHED: model F's numbers computed after the runs (listed, not counted)"),
    ("First-principles model", "theory predictions", "burst-size rule", "earlier burst-size test (BASIN-1)", M, N, "met", "233, 317-318",
     "d6: pushed after some of its runs had ended (listed, not counted)"),
    ("First-principles model", "theory predictions", "burst-size rule", "burst-size prediction (BASIN-2)", M, Y, "met", "233", ""),
    ("First-principles model", "theory predictions", "600k A100 pool", "pool sweep", M, YT + " (d6)", "met", "233", ""),
    ("First-principles model", "theory predictions", "600k H200 registration", "H200 600k", M, YT + " (d6)", "met", "233", ""),
    ("First-principles model", "theory predictions", "H200 from-empty edge", "H200 300k", M, Y, "met", "233", ""),
    ("First-principles model", "theory predictions", "peak ratio", "150k", M, YT + " (d6)", "not met", "234", "11.5% high"),
    ("First-principles model", "theory predictions", "from-empty edge", "150k", M, YT + " (d6)", "not met", "234", "two grid steps"),
    ("First-principles model", "theory predictions", "tail past the peak", "H200 300k", M, Y + " (d6: closed-curve values up to 32 seen before the freeze)",
     "not met", "234, 318-319", ""),
    ("First-principles model", "theory predictions", "tail past the peak", "H200 600k", M, YT + " (d6)", "not met", "234",
     "0.5-hit crossing 4.4 sessions late"),
    ("First-principles model", "theory predictions", "trapped token ratios within +-0.03", "H200 600k", M, YT + " (d6)", "not met",
     "234", "outside in 5 of 6"),
    ("First-principles model", "theory predictions", "trapped token ratios", "Llama-3.1-8B", M, YT + " (d6)", "not met", "234",
     "0.031-0.046 low in 3 of 6"),
    ("First-principles model", "theory predictions", "from-empty edge", "Llama-3.1-8B", M, YT + " (d6)", "not met", "234", "one grid step high"),
    ("First-principles model", "theory predictions", "seed 0's burst-size probabilities", "40 and 50", M, Y, "not met", "234", ""),
    ("First-principles model", "theory predictions", "release times", "rescue, 9 runs", M, Y, "not met", "94, 234",
     "4 of 9 off by more than 15%; the same item as the rescue row's 'release times missed'"),
    ("First-principles model", "theory predictions", "the 30 s tool slowdown", "TOOLSLOW", M, Y, "not met", "234",
     "may overlap with the trap-state scores line above"),
    # ---- added 2026-11-30 after the check (appended so that C001 to C110 keep their ids)
    ("Simulator level test", "simulator", "declared level test: simulated throughput within 15% of the engine's in each of 8 "
     "closed-population cells", "both batching modes", M, Y, "not met", "31-33",
     "mixed: one cell missed by 42%; separate: two cells (from the record's definition of the simulator)"),
    ("Shared-prefix cell", "SPC (sp8k)", "calibration range fixed before the runs: cache-off uncached token rate in [10,700, 11,250] tokens/s",
     "calibration", T, Y, "not met", "260, 388-391",
     "10,659.97 tokens/s; the cell's test has no result yet (Part 4), but the record prints this miss, so it is counted"),
    # ---- added 2026-12-01 (appended so that C001 to C112 keep their ids): the probe of both engines, PROBE. Not in
    # appG.tex: source Nova-Research-wt/probe-reg/paper_icml/probe_2026-12-01/ (branch icml/engine-probe): PLAN_PROBE.md
    # Sec. 4 (the six expectations and their pass rule; plan commit faefaf80, pushed 2026-12-01 07:59 CST, before the
    # jobs 18014508 SGLang and 18014509 vLLM), score_probe.json at 36fe8d4f (scored once, 08:38). Pass rule of each: at
    # least 3 valid repetitions and every valid repetition reads as stated. Kind T, as the totals of 2026-12-01 count it.
    *[("Probe of both engines", "PROBE", crit, eng, T, Y, "met", "--", note)
      for eng, rows in (
          ("SGLang 0.5.22", (
              ("K (keep): the repeat of a finished 4,104-token prompt reports at least 4,104 - 64 tokens cached",
               "5 of 5 valid repetitions; deficit 1 token each time; score_probe.json at 36fe8d4f"),
              ("O (order): the one context that loses tokens when the pool must evict is the least recently used",
               "5 of 5 valid repetitions; score_probe.json at 36fe8d4f"),
              ("U (unit): the evicted context keeps a prefix, 64 <= kept < its touch count (tail first)",
               "5 of 5 valid repetitions; 8,192 of 16,392 tokens kept each time; score_probe.json at 36fe8d4f"))),
          ("vLLM 0.32.0", (
              ("K (keep): the repeat of a finished 4,104-token prompt reports at least 4,104 - 64 tokens cached",
               "5 of 5 valid repetitions; deficit 8 tokens each time; score_probe.json at 36fe8d4f"),
              ("O (order): the one context that loses tokens when the pool must evict is the least recently used",
               "5 of 5 valid repetitions; score_probe.json at 36fe8d4f"),
              ("U (unit): the evicted context keeps a prefix (tail first) within 12,224 +- 512 tokens",
               "5 of 5 valid repetitions; 12,256 of 16,392 tokens kept each time; score_probe.json at 36fe8d4f"))))
      for crit, note in rows],
    # ---- added 2026-12-01 (appended so that C001 to C118 keep their ids): the cap test, CAP-T (the theorem's cap of 12
    # at 1.40 lref, the engine's own pool of 955,757 tokens; capped and uncapped arms on seeds 400 to 403). In appG.tex
    # only as a test without results; source Nova-Research-wt/seeds-reg/paper_icml/capt_2026-11-30/ (branch
    # icml/seeds-burst): PLAN_CAPT.md Sec. 7 (T1, T2 and the T3 bands; plan commit 6e773b88, pushed 2026-11-30 14:56
    # CST, before the 8 jobs 18001341-18001354), score_capt.json at 3c8638b1 (all 8 runs valid; reading NO CONTRAST),
    # nova_submit/SUBMISSION_CAPT.md (last section). T1 and T2 are outcome criteria; the two T3 bands are bands around
    # the gated model's values, recorded before the runs (kind M). d24: the design changed before the criteria were fixed.
    ("Cap test", "CAP-T", "T1 (prevention): capped run valid and good in at least 3 of 4 seeds",
     "own pool, cap 12, 1.40", O, Y + " (d24)", "met", "--",
     "3 of 4 (seeds 401-403 good, 400 neither); score_capt.json at 3c8638b1"),
    ("Cap test", "CAP-T", "T2 (the trap is there without the cap): uncapped run valid and trapped in at least 3 of 4 seeds",
     "own pool, no cap, 1.40", O, Y + " (d24)", "not met", "--",
     "1 of 4 (seed 400 trapped, 401-403 good); reading NO CONTRAST: T1 reported, not called prevention; score_capt.json at 3c8638b1"),
    ("Cap test", "CAP-T", "T3 band: capped goodput, median of the seeds, in [0.90, 1.10] x the gated model's 1.4845 lref",
     "own pool, cap 12, 1.40", M, Y + " (d24)", "not met", "--",
     "1.759 against [1.3360, 1.6330] (above); score_capt.json at 3c8638b1"),
    ("Cap test", "CAP-T", "T3 band: capped mean gate wait per session, median of the seeds, in [0.5, 2.0] x the gated model's 340.8 s",
     "own pool, cap 12, 1.40", M, Y + " (d24)", "met", "--",
     "554.9 s against [170.4, 681.6]; score_capt.json at 3c8638b1"),
    # ---- added 2026-12-04 (theory6, task T; appended so that C001 to C122 keep their ids): the cut test on vLLM, VCUT
    # (burst at 1.65, cut at 2,400 s to 0.80 and 1.15 of vLLM's own lref; 300k pool; seeds 710 to 713 at each level).
    # Source Nova-Research-wt/vcut-reg/paper_icml/vcut_2026-12-02/ (branch icml/vcut-vllm): PLAN_VCUT.md Sec. 5.1 and 6
    # (plan commit 4cc584b9, repair f2109ef3, both pushed 2026-12-02 07:42 CST, before the jobs 18035809 and
    # 18057933-18057939), score_vcut.json at 72f0296a (scored once 2026-12-04 18:00; V1, V2, V3 MET),
    # nova_submit/SUBMISSION_VCUT.md (record commit 2142cbe8). All three are OUTCOME rows; V3 is the validity criterion
    # (ruling A2: the registry has the plan's three criteria). d27 (departures in the running: memory request, step-5 tests,
    # pilot look, cut checks by hand) is not marked here: CAP-T's "(d24)" marks a departure in the design before the
    # criteria were fixed, not one in the running (ruling A4).
    ("Cut test on vLLM", "VCUT",
     "V1 (drain at 0.80): 4 runs counted at 0.80 and at least 3 of them BELOW (hits back, or backlog slope below "
     "-0.0005 sessions/s)",
     "vLLM 0.32.0, 300k, 0.80", O, Y, "met", "--",
     "4 of 4 BELOW (0 ABOVE, 0 UNDECIDED, 0 NO CLASS); plan 4cc584b9 / f2109ef3; score_vcut.json at 72f0296a"),
    ("Cut test on vLLM", "VCUT",
     "V2 (no drain at 1.15): 4 runs counted at 1.15, at least 3 of them ABOVE (no hits back and backlog slope above "
     "+0.0005 sessions/s), and none BELOW",
     "vLLM 0.32.0, 300k, 1.15", O, Y, "met", "--",
     "4 of 4 ABOVE, 0 BELOW; plan 4cc584b9 / f2109ef3; score_vcut.json at 72f0296a"),
    ("Cut test on vLLM", "VCUT",
     "V3 (validity): at each level the 4 counted runs all VALID (T, P, B, D) and complete, using at most one reserve "
     "run per level",
     "vLLM 0.32.0, 300k, 0.80 and 1.15", O, Y, "met", "--",
     "8 of 8 valid and complete, no reserve run (seed 714 not run); plan 4cc584b9 / f2109ef3; score_vcut.json at 72f0296a"),
    # ---- added 2026-12-04 (theory6, task T): the certified-cap rescue, RESCUE-T (own pool of 955,757 tokens; burst at 2.5,
    # cut to 1.15 lref at 2,400 s, cap 12 switched on at the cut against no cap; seeds 731, 732, 48, 49, 50). Source
    # Nova-Research-wt/rescuet-reg/paper_icml/rescuet_2026-12-02/ (branch icml/rescue-certified): PLAN_RESCUET.md Sec. 3
    # and 5 (plan commit 465dbd10, repair 6a1ed009, both pushed 2026-12-02 07:42 CST, before the jobs 18046186-18046192;
    # the uncapped runs of seeds 48 to 50 are the bracket test's jobs 17807891, 17807893, 17807895, known before),
    # score_rescuet.json at f90b7406 (scored once 2026-12-04 07:22; R1, R2, R3 met: RESCUE SHOWN). d28: R2's growth
    # statistic was set after the three known uncapped runs were read (before the push); R2 and R3 carry it (ruling A4).
    ("Certified-cap rescue", "RESCUE-T",
     "R1: capped run RECOVERED (FU-hit over the last 2 h at least 0.5 and the gate queue empty once from tau) in at "
     "least 4 of 5 seeds",
     "SGLang 0.5.22, own pool, cut to 1.15, cap 12", O, Y, "met", "--",
     "5 of 5; plan 465dbd10 / 6a1ed009; score_rescuet.json at f90b7406"),
    ("Certified-cap rescue", "RESCUE-T",
     "R2: uncapped run TRAPPED (FU-hit over the last 2 h below 0.02, growth g at least -0.0005 sessions/s) in at least "
     "4 of 5",
     "SGLang 0.5.22, own pool, cut to 1.15, no cap", O, Y + " (d28)", "met", "--",
     "5 of 5 (3 known before: the bracket test's runs of seeds 48-50); plan 465dbd10 / 6a1ed009; score_rescuet.json at f90b7406"),
    ("Certified-cap rescue", "RESCUE-T",
     "R3: paired contrast, capped run RECOVERED and uncapped run TRAPPED on the same seed, in at least 4 of 5",
     "SGLang 0.5.22, own pool, cut to 1.15, cap 12 against no cap", O, Y + " (d28)", "met", "--",
     "5 of 5; sign test p 0.03125 (n+ 5, n- 0) reported, no level; plan 465dbd10 / 6a1ed009; score_rescuet.json at f90b7406"),
    # ---- added 2026-12-06 (paper pass, stage A0; rows C129 on, appended so that C001 to C128 keep their ids): TRACE, BASE at
    # 1.65 and SAT. Rule as for VCUT: one row per criterion of the test's own plan that its record prints with a verdict at a
    # rate, pool or level; the model predictions of PRED (SAT-1 to SAT-4, TRACE-1 to TRACE-3) are NOT rows here (counted apart,
    # as the VCUT prediction lines were), and the validity lines of the scorers (smoke, calibration runs, rule) are checks, not
    # rows. Sources: TR = Nova-Research-wt/trace-reg/paper_icml/trace_2026-11-30/ (plan commit 7adf4428, score_trace.json at
    # 3bcdd82c, scored once 2026-12-05 05:31); BA = base-reg/paper_icml/base_2026-11-30/ (plan commit d9569f58, score_base.json at
    # 208767f2, scored once 2026-12-05 04:57; then only the 1.65 block was scored, and C0 at 1.35 read NOT MET only because no
    # run existed and was not a row. 2026-12-08 (stage C2): the 1.35 block is scored in the second call of step 8,
    # score_base_135.json at 361c974e (both rates; its 1.65 lines and blocks equal the first call's): C0 at 1.35 is row C166
    # below, and C135's scope and note now name both rates. P and G are classes (PREVENTS, WORSE, ...) the record does not
    # print as met or not met, so they are not rows; the printed MET / NOT MET lines are C0 and the summary rule); SA = sat-reg/paper_icml/sat_2026-11-30/ (plan commit
    # e6467bb0, score_sat.json at 54c6d4b9, scored once 2026-12-05 11:21; J is NOT AVAILABLE YET and has no row until FINE is
    # scored). Copies of the score files: plan/score_files_2026-12-06/.
    ("Length-and-timing replay", "TRACE", "T1 (trap): BURST TRAPPED in at least 3 of 4 seed values",
     "SGLang 0.5.22, 300k, R 2.00 lref", O, Y, "met", "--", "4 of 4; plan 7adf4428; score_trace.json at 3bcdd82c"),
    ("Length-and-timing replay", "TRACE", "T2 (the burst is the cause): NOBURST GOOD in at least 3 of 4 and BURST TRAPPED with NOBURST GOOD in the same seed in at least 3 of 4",
     "SGLang 0.5.22, 300k, R 2.00 lref", O, Y, "met", "--",
     "3 of 4 and 3 of 4 pairs, at its limit (seed 304 NOBURST indeterminate); plan 7adf4428; score_trace.json at 3bcdd82c"),
    ("Length-and-timing replay", "TRACE", "T3 (prevention): CAPPED RECOVERED with gate-queue slope at most +0.0005/s in at least 3 of 4 seed values",
     "SGLang 0.5.22, 300k, cap 12 from t = 0", O, Y, "met", "--", "4 of 4; drain check met; plan 7adf4428; score_trace.json at 3bcdd82c"),
    ("Length-and-timing replay", "TRACE", "T4 (drain below the all-miss rate): at 0.80, at least 4 decidable runs BELOW and none ABOVE",
     "SGLang 0.5.22, 300k, 0.80", O, Y, "met", "--",
     "5 of 5 BELOW (hits back in 1, seed 301; four by slope alone); plan 7adf4428; score_trace.json at 3bcdd82c"),
    ("Length-and-timing replay", "TRACE", "T5 (trap persists above): at 1.15, at least 4 decidable runs ABOVE and none BELOW",
     "SGLang 0.5.22, 300k, 1.15", O, Y, "met", "--", "5 of 5 ABOVE; plan 7adf4428; score_trace.json at 3bcdd82c"),
    ("Cap against other remedies", "BASE", "C0 (the control is valid): NONE TRAPPED in at least 3 of 4 and NOBURST GOOD in at least 3 of 4",
     "SGLang 0.5.22, 300k, 1.65", O, Y, "met", "--", "4 of 4 and 4 of 4; plan d9569f58; score_base.json at 208767f2"),
    ("Cap against other remedies", "BASE", "summary rule: the cap is at least as good as every baseline (G BETTER or EQUIVALENT against every baseline, at both rates)",
     "SGLang 0.5.22, 300k, 1.65 and 1.35 scored", O, Y, "not met", "--",
     "G WORSE against SHED, SHED-LAT, PARK at 1.65 (score_base.json at 208767f2) and against SHED, HEADROOM, PARK at 1.35 "
     "(score_base_135.json at 361c974e, the second call, whose 1.65 lines are unchanged); against_the_cap 19 entries; "
     "score_base_printed_20261208-2134.txt L21; plan d9569f58"),
    ("Saturated work rate", "SAT", "S (cache on): the work rate saturates between 256 and 512 outstanding sessions (|d| <= 0.03, interval inside +-0.06)",
     "SGLang 0.5.22, 300k", T, Y, "met", "--", "SATURATED, d 0.007 [-0.029, 0.044]; plan e6467bb0; score_sat.json at 54c6d4b9"),
    ("Saturated work rate", "SAT", "S (cache on): the work rate saturates between 256 and 512 outstanding sessions",
     "SGLang 0.5.22, native pool 955,757", T, Y, "no verdict", "--",
     "UNDECIDED, d -0.006 [-0.061, 0.049]; not a criterion not met (the plan names it a possible outcome); listed, not counted; plan e6467bb0; score_sat.json at 54c6d4b9"),
    ("Saturated work rate", "SAT", "D: cache-on minus cache-off work rate at 512 within 0.05 lref",
     "SGLang 0.5.22, 300k", T, Y, "met", "--", "0.002 [-0.013, 0.017]; plan e6467bb0; score_sat.json at 54c6d4b9"),
    ("Saturated work rate", "SAT", "D: cache-on minus cache-off work rate at 512 within 0.05 lref",
     "SGLang 0.5.22, native pool 955,757", T, Y, "met", "--", "0.010 [-0.010, 0.031]; plan e6467bb0; score_sat.json at 54c6d4b9"),
    # ---- added 2026-12-08 (paper pass, stage B, owner R; rows C140 on, appended so that C001 to C139 keep their ids): FINE,
    # SEEDS, LPM and PGATE. Rule as for TRACE: one row per criterion the test's record prints with a verdict; a reading the
    # record prints without a verdict (FINE's O, LPM's LS) and J at the native pool (UNDECIDED) are listed, not counted (as
    # C137); the model predictions (PRED's FINE-1 to FINE-4, PGATE's M1 to M5) are NOT rows (counted apart, ruling B10). J has
    # one row per pool, under FINE (ruling B3); SAT's rows stay as they are. FINE's K1 and K2 are a dated addition of
    # 2026-12-01 (PLAN_FINE.md L250-270), made after 5 of the 33 jobs had ended and before any was read: "before scoring"
    # (ruling B4), the one fixed_before_runs value of this kind. Sources: FN = fine-reg/paper_icml/fine_2026-11-30/ (plan
    # commit 3aa4d464, pushed 2026-11-30 12:28 CST; K: fade2f66, 2026-12-01 14:11; score_fine.json at 189d45da,
    # score_fine_K.json at de76d3a4); SE = seeds-reg/paper_icml/seeds_2026-11-30/ (plan 6e773b88, pushed 2026-11-30 14:56;
    # score_seeds.json at a9c2d863); LP = lpm-reg/paper_icml/lpm_2026-12-01/ (plan 453464f8, pushed 2026-12-01 04:04;
    # score_lpm.json at 09c96d1f); PG = pgate-reg/paper_icml/pgate_2026-12-04/ (plan 0e66d7da, criteria fixed 2026-12-04 18:45;
    # score_pgate.json at 54755b11). Copies: plan/score_files_2026-12-08/. DRIFT (DR1, DR2) was not entered by owner R (its
    # "Fixed" value was not ruled); ruling B18 ruled it and the integration step entered it below (C159, C160).
    ("Fine cut test", "FINE", "L1 (lower side): at 0.95 at least 5 of 6 BELOW and at most 1 ABOVE, and at 0.90 all 3 BELOW",
     "SGLang 0.5.22, 300k, 0.90 and 0.95", O, Y, "met", "--",
     "0.95: 6 BELOW, 0 ABOVE; 0.90: 3 of 3 BELOW; not contrary; hits back 3 of 3 at 0.90, 1 of 6 at 0.95; SUBMISSION_FINE.md L68; "
     "plan 3aa4d464; score_fine.json at 189d45da"),
    ("Fine cut test", "FINE", "L2 (upper side): at 1.05 at least 5 of 6 ABOVE and at most 1 BELOW, and at 1.10 all 3 ABOVE",
     "SGLang 0.5.22, 300k, 1.05 and 1.10", O, Y, "met", "--",
     "1.05: 6 ABOVE, 0 BELOW; 1.10: 3 of 3 ABOVE; SUBMISSION_FINE.md L69; plan 3aa4d464; score_fine.json at 189d45da"),
    ("Fine cut test", "FINE", "L3 (order): at least 12 decided runs, 3 of each class, and at most 2 on the wrong side of the best cut",
     "SGLang 0.5.22, 300k", T, Y, "met", "--",
     "23 decided, 10 BELOW, 13 ABOVE; m* = 2 at the cut 0.98515; SUBMISSION_FINE.md L70; plan 3aa4d464; score_fine.json at 189d45da"),
    ("Fine cut test", "FINE", "L4 (location): L4a, an interval exists and is at most 0.10 lref wide, and L4b, it lies inside [0.95, 1.07] lref; L4 met iff both",
     "SGLang 0.5.22, 300k", T, Y, "met", "--",
     "L4a MET, L4b MET, L4 MET; Firth, centre 1.0055, interval [0.9709, 1.0371], width 0.0662; SUBMISSION_FINE.md L71; plan 3aa4d464; "
     "score_fine.json at 189d45da"),
    ("Fine cut test", "FINE", "J (with SAT): the intervals of x_* and of L4 overlap and their centres differ by at most 0.04 lref",
     "SGLang 0.5.22, 300k", T, Y, "met", "--",
     "J_300k MET, difference 0.014, overlap; score_fine_printed_20261206-0928_sat.txt L8, SUBMISSION_FINE.md L100; plan 3aa4d464; "
     "score_fine.json at 189d45da"),
    ("Fine cut test", "FINE", "J (with SAT): x_* >= 1.05 and O DRAIN SIDE, or x_* < 1.03 and O GROWTH SIDE",
     "SGLang 0.5.22, native pool 955,757", T, Y, "no verdict", "--",
     "J_own_pool UNDECIDED (SAT gives no x_* at the native pool; O UNDECIDED); listed, not counted; "
     "score_fine_printed_20261206-0928_sat.txt L9; plan 3aa4d464; score_fine.json at 189d45da"),
    ("Fine cut test", "FINE", "O (a reading): at 1.05 GROWTH SIDE iff at least 4 of 6 ABOVE, DRAIN SIDE iff at least 4 of 6 BELOW",
     "SGLang 0.5.22, native pool 955,757, 1.05", O, Y, "no verdict", "--",
     "UNDECIDED (3 BELOW, 3 ABOVE); a reading, listed, not counted; SUBMISSION_FINE.md L72; plan 3aa4d464; score_fine.json at 189d45da"),
    ("Fine cut test", "FINE", "K1 (the slope coefficient): the fitted ratio r = b / lref lies in [0.70, 1.30]",
     "SGLang 0.5.22, 300k, 20 runs entering",
     T, "before scoring (dated addition of 2026-12-01, after five of the 33 jobs had ended, before any was read)", "not met", "--",
     "r 0.502 [0.2835, 0.7206]; SUBMISSION_FINE.md L84, score_fine_K_printed_20261206-0929_sat.txt L3; PLAN_FINE.md L250-268 "
     "(K, dated); score_fine_K.json at de76d3a4"),
    ("Fine cut test", "FINE", "K2 (the zero): x_0 bounded, at most 0.10 lref wide, and |x_0 - x_*| <= 0.04 lref",
     "SGLang 0.5.22, 300k, 20 runs entering",
     T, "before scoring (dated addition of 2026-12-01, after five of the 33 jobs had ended, before any was read)", "met", "--",
     "x_0 - x_* = -0.0292; Fieller [0.9427, 1.0156]; score_fine_K_printed_20261206-0929_sat.txt L4-6, SUBMISSION_FINE.md L102; "
     "PLAN_FINE.md L250-268 (K, dated); score_fine_K.json at de76d3a4"),
    ("Burst test at ten new seeds", "SEEDS", "P (burst): burst arm TRAPPED and no-burst arm GOOD, both valid, in at least 9 of 10 seeds",
     "SGLang 0.5.22, 300k, 1.65, seeds 500-502 and 504-510", O, Y, "met", "--",
     "10 of 10, one-sided p = 1/1024; burst arms called trapped by the slope clause 6 of 10 (reported); "
     "score_seeds_printed_20261206-0956.txt L1; plan 6e773b88; score_seeds.json at a9c2d863"),
    ("Burst test at ten new seeds", "SEEDS", "C (cap): capped arm GOOD and burst arm TRAPPED, both valid, in at least 9 of 10 seeds",
     "SGLang 0.5.22, 300k, 1.65, cap 20 at 1,800 s", O, Y, "met", "--",
     "10 of 10, one-sided p = 1/1024; score_seeds_printed_20261206-0956.txt L2; plan 6e773b88; score_seeds.json at a9c2d863"),
    ("Longest-prefix-match as shipped", "LPM", "LS (a reading): LPM-BURST runs TRAPPED, with the exact 95% interval",
     "SGLang 0.5.22 LPM, 300k, 1.65, SEEDS' seeds", O, Y, "no verdict", "--",
     "DID NOT PREVENT: 8 of 10 TRAPPED (0.444 to 0.975; 502 NEITHER, 506 GOOD); a reading, listed, not counted (ruling B8); "
     "score_lpm_printed_20261206-0957_seeds.txt L1; plan 453464f8; score_lpm.json at 09c96d1f"),
    ("Longest-prefix-match as shipped", "LPM", "LX (the fallback): at least 3 TRAPPED runs, every one crossed the 128-request queue first, at most one crossing run not TRAPPED",
     "SGLang 0.5.22 LPM, 300k, 1.65", T, Y, "met", "--",
     "table [[8, 0], [0, 2]], crossed first 8 of 8; score_lpm_printed_20261206-0957_seeds.txt L2; plan 453464f8; score_lpm.json at 09c96d1f"),
    ("Longest-prefix-match as shipped", "LPM", "LN (no burst): LPM-NOBURST valid and GOOD in at least 9 of 10 seeds",
     "SGLang 0.5.22 LPM, 300k, 1.65", O, Y, "met", "--",
     "10 of 10; score_lpm_printed_20261206-0957_seeds.txt L3; plan 453464f8; score_lpm.json at 09c96d1f"),
    ("Longest-prefix-match as shipped", "LPM", "LI (fallback disabled): at most 2 valid LPMINF-BURST runs TRAPPED (counting runs missing)",
     "SGLang 0.5.22 LPM without the fallback, 300k, 1.65", O, Y, "met", "--",
     "0 of 10 TRAPPED, all 10 NEITHER, 0 recovered by the rule; beside b = 8 and 7 with the queue above 128; "
     "score_lpm_printed_20261206-0957_seeds.txt L4-5; plan 453464f8; score_lpm.json at 09c96d1f"),
    ("Potential-gate engine test", "PGATE", "C1 HITS HOLD (G): misses at most 0.01 and follow-up hits at least 0.5, in at least 4 of 5 runs",
     "SGLang 0.5.22, native pool, 2.5, gate", O, Y, "met", "--",
     "5 of 5; score_pgate_printed_20261207-0100.txt L29; plan 0e66d7da; score_pgate.json at 54755b11"),
    ("Potential-gate engine test", "PGATE", "C2 QUEUE CLEARS (G): gate queue empty by 7,700 s and small after, in at least 4 of 5 runs",
     "SGLang 0.5.22, native pool, 2.5, gate", O, Y, "met", "--",
     "5 of 5; score_pgate_printed_20261207-0100.txt L30; plan 0e66d7da; score_pgate.json at 54755b11"),
    # 2026-12-08 (stage B repair, finding B1): C3 and C4 use the no-gate runs, three of which are October runs read with C3's
    # measures on 2026-12-04 before the push (PLAN_PGATE L66-68, L117-118): "yes (d29)", as RESCUE-T's C127, C128 (d28)
    ("Potential-gate engine test", "PGATE", "C3 CONTRAST (U): run without a gate TRAPPED in at least 4 of 5",
     "SGLang 0.5.22, native pool, 2.5, no gate", O, Y + " (d29)", "met", "--",
     "4 of 5 (3 of the 5 U runs are recorded October runs scored before; s801 NOT TRAPPED); "
     "score_pgate_printed_20261207-0100.txt L31; plan 0e66d7da; score_pgate.json at 54755b11"),
    ("Potential-gate engine test", "PGATE", "C4 PAIRS: G meets C1's call and U TRAPPED on the same seed, in at least 4 of 5",
     "SGLang 0.5.22, native pool, 2.5, gate against no gate", O, Y + " (d29)", "met", "--",
     "4 of 5; sign test n+ 4, n- 0, p 0.0625, reported, no level; outcome GATE HOLDS WHERE NO GATE TRAPS; "
     "score_pgate_printed_20261207-0100.txt L32-35; plan 0e66d7da; score_pgate.json at 54755b11"),
    # ---- added 2026-12-08 (paper pass, stage B, integration step, ruling B18; R's draft of REGISTRY.md Sec. 0): DRIFT's DR1
    # and DR2 (C159, C160). Plan and scorer pushed 2026-12-04 03:30:40 CST (d4e647e9, PLAN_DRIFT.md L9-11), before any run of
    # set C was pulled or scored; some of those runs had ended by then (FINE's 300k 1.05 runs s51, s52 by 2026-12-01 13:24,
    # PLAN_FINE.md L259-261; the records give no count for the whole set): "before scoring", with the note of Table
    # tab:critfixed (note c), word for word. Set C scored once 2026-12-06 09:21 (33fe3818); DR = drift-reg/paper_icml/drift_2026-12-04/.
    ("End-of-run drift test", "DRIFT", "DR1: no assessed run of set C DRAINING at its end",
     "300k, FINE 1.05/1.10 and TRACE CUT 1.15", T,
     "before scoring (fixed on 2026-12-04, before any of its runs was pulled or scored, after some had ended)", "met", "--",
     "MET, assessed 14 of 14; growing 5, draining 0; DR/out/drift_new.md L3-4; PLAN_DRIFT.md L140-143; plan d4e647e9; "
     "drift_new.json at 8e3d6000"),
    ("End-of-run drift test", "DRIFT", "DR2: every assessed run of set C with a level ended with W_end above it",
     "300k, FINE 1.05/1.10 and TRACE CUT 1.15", T,
     "before scoring (fixed on 2026-12-04, before any of its runs was pulled or scored, after some had ended)", "met", "--",
     "MET, with a level 14; W_end / level 5.79 to 11.58 (formula, 9), 12.79 to 16.51 (pool, 5); DR/out/drift_new.md L3-6; "
     "PLAN_DRIFT.md L144-145; plan d4e647e9; drift_new.json at 8e3d6000"),
    # ---- added 2026-12-08 (paper pass, stage C1, owner KR; ruling C3): DOSE's B1, B2, B3 (C161 to C163). Plan commit 312e73ab
    # pushed 2026-12-01 04:28 CST and its fill-in commit c26c3efc (P) 04:28:58; the 25 jobs were submitted 04:36:29 to 04:36:34
    # at P; scorer, plan and run list unchanged from P to the scoring (SUBMISSION_DOSE.md L113 and its data-commit section): "yes". The plan says
    # the ladder, criteria and the simulator's number were fixed with the October burst-size outcomes known (PLAN_DOSE.md
    # Sec. 1, 3, 10); the two node failures and their reruns are provided for by PLAN_DOSE.md Sec. 9: no deviation for them. The ladder chosen from the October outcomes is (d30) (lead, after the independent check): "Fixed" is "yes (d30)". B1 and B2
    # are OUTCOME criteria (as SEEDS' P and C); B3 (the simulator's B50 inside the engine's bracket) is a TIMING_PREDICTION-kind
    # criterion (a prediction of the simulator, a criterion of the test, counted in the totals as RUL, as SAT's S and D).
    # DO = dose-reg/paper_icml/dose_2026-12-01/; score_dose.json at 1d44699b (committed e8dbab1d).
    ("Burst-size ladder", "DOSE", "B1 (trend): exact one-sided stratified permutation test over five seeds, p at most 0.05",
     "SGLang 0.5.22, 300k, 1.65, bursts of 25, 40, 50, 60, 100, seeds 600-604", O, Y + " (d30)", "met", "--",
     "T = 1010, one-sided p = 1/6250 (0.00016), 5 informative seeds; score_dose_printed_20261208-0449.txt L1; plan 312e73ab, P c26c3efc; "
     "score_dose.json at 1d44699b"),
    ("Burst-size ladder", "DOSE", "B2 (threshold): at most 1 of 5 runs trapped at a burst of 25 and at least 4 of 5 at 100",
     "SGLang 0.5.22, 300k, 1.65, bursts of 25 and 100", O, Y + " (d30)", "met", "--",
     "0 of 5 trapped at 25, 5 of 5 at 100; score_dose_printed_20261208-0449.txt L2; plan 312e73ab, P c26c3efc; score_dose.json at 1d44699b"),
    ("Burst-size ladder", "DOSE", "B3 (the simulator's critical burst): its B50 of 50 lies inside the closed bracket of the engine's switch",
     "SGLang 0.5.22, 300k, 1.65, the ladder 25 to 100", T, Y + " (d30)", "not met", "--",
     "bracket [25, 40], B50 = 50 outside it (within one ladder step: reported only, True); simulator 3, 16, 28, 37, 45 of 45 at 25, 40, 50, 60, 100; "
     "score_dose_printed_20261208-0449.txt L3; plan 312e73ab, P c26c3efc; score_dose.json at 1d44699b"),
    # ---- added 2026-12-08 (paper pass, stage C2, owner R; WORKLIST_C2.md Sec. 7, LEAD_RULINGS_C2.md): C164 to C173, appended so
    # that C001 to C163 keep their ids, in the order the scores came in (POOL, BASE at 1.35, CAPRULE). Rule as for DOSE: one row
    # per criterion the record prints with MET / NOT MET; classes, reported lines and model numbers are not rows.
    # POOL: PO = pool-reg/paper_icml/pool_2026-12-01/ (plan 5d76b75d pushed 2026-12-01 04:26:29 CST, before the first job at
    # 04:39:55; P 5182cd72, the plan header commit pushed right after; scorer and plan unchanged from P to the scoring, SUBMISSION_
    # POOL.md L144-145; the six reruns of record are provided for by PLAN_POOL.md Sec. 9: no deviation); score_pool.json at
    # d7f044d6 (committed a3925276), scored once 2026-12-08 19:07. G1 OUTCOME (as DOSE's B1); G2 TIMING_PREDICTION (the length is
    # the simulator's, a prediction made before the runs and a criterion of the test, as DOSE's B3 and SAT's S and D).
    ("Lifetime at five more pool sizes", "POOL",
     "G1 (longer with a larger pool): exact one-sided stratified permutation test, p at most 0.05 over the seven pools and over the six ladder pools",
     "SGLang 0.5.22, 2.5 lref, no burst, from empty, 28,800 s, pools 250k to 600k (LIFE's 300k and 600k in), plans 101, 108, 127, 128, 129",
     O, Y, "met", "--",
     "p 4.2509e-14 over the seven pools, 9.9229e-12 over the six ladder pools; outcome GROWTH AT THE MODEL'S LENGTH; valid new runs 25 of 25; "
     "score_pool_printed_20261208-1907.txt L1; plan 5d76b75d, P 5182cd72; score_pool.json at d7f044d6"),
    ("Lifetime at five more pool sizes", "POOL",
     "G2 (exponential growth at the model's length): in the seven-pool and the six-pool fit, finite, profile interval of 1/L excluding 0, "
     "L in [14,051.5, 56,206] tokens",
     "SGLang 0.5.22, 2.5 lref, no burst, from empty, 28,800 s, pools 250k to 600k (LIFE's 300k and 600k in), plans 101, 108, 127, 128, 129",
     T, Y, "met", "--",
     "L 31,185.7 tokens [23,701.9, 44,322.0] (seven pools), 31,195.9 [23,704.0, 44,427.9] (six ladder pools); both intervals hold 42,111; "
     "favours exponential False (reported; the paper says 'consistent with'); score_pool_printed_20261208-1907.txt L1; plan 5d76b75d, "
     "P 5182cd72; score_pool.json at d7f044d6"),
    # BASE at 1.35: BA = base-reg/paper_icml/base_2026-11-30/ (plan d9569f58; the 1.35 block submitted 2026-12-05, before the 1.65
    # block was scored; second call of step 8, 2026-12-08 21:34, score_base_135.json at 361c974e, committed 001014ba). C0 at 1.35
    # is the one new printed MET / NOT MET line; the summary rule stays C135 (edited above).
    ("Cap against other remedies", "BASE", "C0 (the control is valid): NONE TRAPPED in at least 3 of 4 and NOBURST GOOD in at least 3 of 4",
     "SGLang 0.5.22, 300k, 1.35", O, Y, "met", "--",
     "4 of 4 and 4 of 4; score_base_printed_20261208-2134.txt L1 (second call, both rates); plan d9569f58; score_base_135.json at 361c974e"),
    # CAPRULE: CR = caprule-reg/paper_icml/caprule_2026-12-06/ (plan 1c9275fc, 2026-12-06 08:38 CST, before any run; the fix commit
    # 19215c36, 11:01, moved the configs and seeds' paths before any run, rules and scorer unchanged; score_caprule.json at 8c2e01d0,
    # committed 8e35d5e4, scored once 2026-12-08 21:21). One row per predicted arm (7); CAP32 and CAP20 are reported only and get
    # no row; the two cell-pattern lines are no rows (they would count the arms twice) and both are NOT MET: cell N of the kind
    # "no loss to prevent" (NONE's H MIXED, so the P and H lines of its capped arms carry no claim and each stands on its K
    # line), cell S with CAP7's K MIXED. Kind TIMING_PREDICTION: each criterion is a prediction of the model's rule fixed before
    # the runs and a criterion of the test (worklist Sec. 7's recommendation; precedent DOSE B3, SAT S and D).
    ("Cap at other sizes", "CAPRULE", "N NONE: H = HITS LOST (hit_end at most 0.8 in at least 3 of 4)",
     "SGLang 0.5.22, native pool 955,757, 1.65, no cap, seeds 624-627", T, Y, "not met", "--",
     "H MIXED: hit_end 0.000 at 625 and 627, above 0.8 at 624 and 626 (P MIXED: 2 TRAPPED, 2 RECOVERED; K MIXED); so cell N has no loss "
     "to prevent; cell N pattern NOT MET (no loss to prevent); score_caprule.txt L2-3; plan 1c9275fc, P 19215c36; score_caprule.json at 8c2e01d0"),
    ("Cap at other sizes", "CAPRULE", "N CAP8: K = GROWS (slope of the sessions in the system over 1,800-8,700 s above 0.05 lref in at least 3 of 4)",
     "SGLang 0.5.22, native pool 955,757, 1.65, cap 8, seeds 624-627", T, Y, "met", "--",
     "K GROWS, 4 of 4 above the level 0.0035899; P MIXED and H HITS KEPT carry no claim (no loss to prevent); score_caprule.txt L4-5; "
     "plan 1c9275fc, P 19215c36; score_caprule.json at 8c2e01d0"),
    ("Cap at other sizes", "CAPRULE", "N CAP12: P = PREVENTS (RECOVERED in at least 3 of 4) and K = KEEPS UP (slope at most 0.05 lref in at least 3 of 4)",
     "SGLang 0.5.22, native pool 955,757, 1.65, cap 12, seeds 624-627", T, Y, "met", "--",
     "met by its K line alone (no loss to prevent: P MIXED, all four NEITHER, carries no claim); K KEEPS UP 4 of 4; score_caprule.txt L6-7; "
     "plan 1c9275fc, P 19215c36; score_caprule.json at 8c2e01d0"),
    ("Cap at other sizes", "CAPRULE", "N CAP21: P = PREVENTS (RECOVERED in at least 3 of 4) and K = KEEPS UP (slope at most 0.05 lref in at least 3 of 4)",
     "SGLang 0.5.22, native pool 955,757, 1.65, cap 21, seeds 624-627", T, Y, "met", "--",
     "met by its K line alone (no loss to prevent: P PREVENTS, 4 of 4 RECOVERED, carries no claim); K KEEPS UP 4 of 4; score_caprule.txt L8-9; "
     "plan 1c9275fc, P 19215c36; score_caprule.json at 8c2e01d0"),
    ("Cap at other sizes", "CAPRULE", "S NONE: H = HITS LOST (hit_end at most 0.8 in at least 3 of 4)",
     "SGLang 0.5.22, 300k, 1.15, no cap, seeds 624-627", T, Y, "met", "--",
     "H HITS LOST 4 of 4 (P FAILS TO PREVENT and K GROWS, reported); score_caprule.txt L15-16; plan 1c9275fc, P 19215c36; "
     "score_caprule.json at 8c2e01d0"),
    ("Cap at other sizes", "CAPRULE", "S CAP5: K = GROWS (slope of the sessions in the system over 1,800-8,700 s above 0.05 lref in at least 3 of 4)",
     "SGLang 0.5.22, 300k, 1.15, cap 5, seeds 624-627", T, Y, "met", "--",
     "K GROWS, 4 of 4 above the level 0.0035767 (H HITS KEPT, P MIXED, reported); score_caprule.txt L17-18; plan 1c9275fc, P 19215c36; "
     "score_caprule.json at 8c2e01d0"),
    ("Cap at other sizes", "CAPRULE", "S CAP7: H = HITS KEPT (hit_end above 0.8 in at least 3 of 4) and K = KEEPS UP (slope at most 0.05 lref in at least 3 of 4)",
     "SGLang 0.5.22, 300k, 1.15, cap 7, seeds 624-627", T, Y, "not met", "--",
     "H HITS KEPT 4 of 4 (met) but K MIXED (slope at or below the level at 624 and 626, above it at 625 and 627); P MIXED (decides "
     "nothing for CAP7); cell S pattern NOT MET; score_caprule.txt L19-20; plan 1c9275fc, P 19215c36; score_caprule.json at 8c2e01d0"),
    # ---- added 2026-12-09 (paper pass, stage C2b; ruling C2b-1 of stageC2b/LEAD_RULINGS_C2b.md; WORKLIST_C2.md Sec. 7): RESCUE2's
    # C-CAP, C-PARK, C-HEADROOM (C174 to C176), appended so that C001 to C173 keep their ids. Rule as for DOSE: one row per
    # criterion the record prints with MET / NOT MET; the seed lines and the reported lines are not rows. R2 =
    # rescue2-reg/paper_icml/rescue2_2026-12-08/ (branch icml/rescue2): plan 35061b29 pushed 2026-12-08 10:55 CST, before the smoke
    # jobs (11:18) and the batch (18:20); P cdfb5edf, the plan's head block, pushed at the same time; the 40 batch jobs
    # 18198478-18198517 all COMPLETED 0:0, no rerun; plan rules, scorer and run list unchanged from P to the scoring
    # (SUBMISSION_RESCUE2.md L39); score_rescue2.json at ad3a3647 (committed 75ff3dfd), scored once 2026-12-09 05:01. "Fixed": yes.
    # Kind OUTCOME (arm-state outcomes, as SEEDS' P and C). For the lead (not a row field): the seed check on Nova printed "used:
    # unknown" (six queued jobs of BASE and CAPRULE not read; their seeds, 414 and 627, read from their run lists on the PC), and
    # the lead's ruling of 2026-12-08 took seeds 900-911 as unused (SUBMISSION_RESCUE2.md L5-11); no deviation is entered here.
    # The gates' forms: the cap in its rescue form (SEEDS' capped arm repeated: it pauses sessions at turn boundaries and releases
    # itself); parking and headroom admission in the form of the policy comparison (no release; headroom admits new arrivals by
    # its gauges and pauses nobody). The three lines are three results: no ranking of gates (plan Sec. 8, 10).
    ("Parking and headroom inside the trap", "RESCUE2",
     "C-CAP: the cap's run GOOD and the same seed's burst run TRAPPED, both valid, in at least 9 of 10 seeds (SEEDS' C repeated)",
     "SGLang 0.5.22, 300k, 1.65, cap 20 switched on at 1,800 s (rescue form), seeds 900-901 and 903-910", O, Y, "met", "--",
     "10 of 10, one-sided p = 1/1024; own runs good 10, trapped 0, neither 0, invalid or missing 0; burst not trapped or invalid 0; "
     "reverse 0; CP lower 95% 0.741; the cap released in 10 of 10 (reported); beside SEEDS' C (C150, 10 of 10, p = 1/1024), neither "
     "replacing the other; score_rescue2_printed_20261209-0501.txt L2; plan 35061b29, P cdfb5edf; score_rescue2.json at ad3a3647"),
    ("Parking and headroom inside the trap", "RESCUE2",
     "C-PARK: the parking run GOOD and the same seed's burst run TRAPPED, both valid, in at least 9 of 10 seeds",
     "SGLang 0.5.22, 300k, 1.65, parking switched on at 1,800 s (the comparison's form, no release), seeds 900-901 and 903-910", O, Y,
     "met", "--",
     "10 of 10, one-sided p = 1/1024; own runs good 10, trapped 0, neither 0, invalid or missing 0; burst not trapped or invalid 0; "
     "reverse 0; CP lower 95% 0.741; score_rescue2_printed_20261209-0501.txt L3; plan 35061b29, P cdfb5edf; score_rescue2.json at ad3a3647"),
    ("Parking and headroom inside the trap", "RESCUE2",
     "C-HEADROOM: the headroom-admission run GOOD and the same seed's burst run TRAPPED, both valid, in at least 9 of 10 seeds",
     "SGLang 0.5.22, 300k, 1.65, headroom admission switched on at 1,800 s (the comparison's form, no release), seeds 900-901 and 903-910",
     O, Y, "not met", "--",
     "NOT MET (mostly NEITHER): 3 of 10, one-sided p = 968/1024; own runs good 3 (904, 905, 910), neither 7, trapped 0, invalid or "
     "missing 0; burst not trapped or invalid 0; reverse 0; CP lower 95% 0.087; hit fraction over the last 300 s above 0.8 in 10 of 10 "
     "headroom runs, 57.1 to 279.3 sessions outstanding in the seven NEITHER runs, most of them waiting at the gate (reported); "
     "score_rescue2_printed_20261209-0501.txt L4; plan 35061b29, P cdfb5edf; score_rescue2.json at ad3a3647"),
    # ---- added 2026-12-12 (paper pass, stage CB; stageCB/BRIEF_CB.md ruling CB-5): cell B (the 32B model on four GPUs on the second
    # cluster; branch icml/cellb of cellb-freeze, results commit 187c8021, record commit 980b05ac), scored once on 2026-12-12 (02:41
    # to 06:28 CST). C177, C178: the registered rule of the trap test, one row per registered rate (OUTCOME); C179 to C184: the six
    # rows of the scorecard that carry a rule (MODEL: the simulator's registered numbers; the scorecard's seventh row, the trap
    # test's per-rate pass probabilities, has no rule registered and is not a row here; the dose probe's bracket is C184). All fixed
    # before the runs (registration tag cellb-freeze-d, pushed 2026-11-25 12:41:53 CST). Sources: results/cellb/E2_VERDICT.json
    # (sha256 485de123), DOSE_VERDICT.json (sha256 5b267d87), SCORECARD_20261212T084121Z.json (sha256 ef83e3b7), all at 187c8021.
    ("32B cell", "CELLB",
     "trap rule: burst TRAPPED, no-burst good and capped RECOVERED in the same seed in at least 3 of 4 seeds; no kill condition "
     "(kills 1 to 3; a missing run counts against)",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, four A100 40GB (Delta), 275k, 1.25, seeds 0-3", O, Y, "not met", "--",
     "NOT MET at this rate (no pass): 2 of 4 (burst trapped 2, no burst good 4, capped recovered 4); no kill condition fired (kill 2 "
     "needs 3 of 4 not trapped at every rate: 2 of 4 here, 1 of 4 at 1.50); the test's label is PASS (3 of 4 at 1.50), secondary "
     "label over seeds 0 to 2 PASS; E2_VERDICT.json sha256 485de123 at 187c8021"),
    ("32B cell", "CELLB",
     "trap rule: burst TRAPPED, no-burst good and capped RECOVERED in the same seed in at least 3 of 4 seeds; no kill condition "
     "(kills 1 to 3; a missing run counts against)",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, four A100 40GB (Delta), 275k, 1.50, seeds 0-3", O, Y, "met", "--",
     "3 of 4 (burst trapped 3, no burst good 4, capped recovered 4); no kill condition fired; the test's label is PASS; E2_VERDICT.json "
     "sha256 485de123 at 187c8021"),
    ("32B cell", "CELLB", "reference rate within 10 percent of the registered value",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, four A100 40GB (Delta), 275k, lambda_miss_turns_based", M, Y, "met", "--",
     "SCORECARD row reference_rate: hit; SCORECARD_20261212T084121Z.json sha256 ef83e3b7 at 187c8021"),
    ("32B cell", "CELLB", "onset of the hit loss (simulator) within 15 percent of the registered value",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, four A100 40GB (Delta), 275k, crossing.n", M, Y, "met", "--",
     "SCORECARD row onset_simulator: hit; sha256 ef83e3b7"),
    ("32B cell", "CELLB", "onset of the hit loss (theory, n_b) within 15 percent of the registered value",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, four A100 40GB (Delta), 275k, crossing.n", M, Y, "met", "--",
     "SCORECARD row onset_theory: hit; sha256 ef83e3b7"),
    ("32B cell", "CELLB", "peak ratio mu_max / lambda_miss inside the registered limits (0.9 times the lower and 1.1 times the upper bound)",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, four A100 40GB (Delta), 275k, mu_max / lambda_miss", M, Y, "met", "--",
     "SCORECARD row peak_ratio: hit; sha256 ef83e3b7"),
    ("32B cell", "CELLB", "stability edge m*: registered probability of the measured value at least 0.05",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, four A100 40GB (Delta), 275k, E0b m*", M, Y, "met", "--",
     "SCORECARD row edge: hit (registered probability 0.14); sha256 ef83e3b7"),
    ("32B cell", "CELLB", "burst-size bracket: probability of the measured bracket in the table of the measured m1 at least 0.05",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, four A100 40GB (Delta), 275k, dose probe at m1 1.25", M, Y, "met", "--",
     "SCORECARD row dose: hit; DOSE_VERDICT.json sha256 5b267d87, judgement not a miss (bracket 60 and 100, probability 0.39); "
     "never enters the E2 verdict"),
    # ---- added 2026-12-12 (paper pass, stage LW; stageLW/BRIEF_LW.md rulings LW-2, LW-5): the per-request and per-run rules on cell B's
    # runs (the second registration, tag law-freeze-v1, commit 346f77b0, committed 2026-11-25), scored once on 2026-12-12 (commit
    # ed0aa042 of icml/explore, paper_icml/law_freeze_records/score_P_2026-12-12/). The scoring code refused stages e2 and dose for both
    # rules (pull_list_absent): the open cell and the per-run rule carry a refusal label, so a line that held on the E0b runs scored is
    # listed and never counted as met ("no verdict"); a line that failed on the runs scored is counted (C196). C185 to C188: closed
    # cell (Stage C, 26 runs), criteria (a) to (d), counted as met. C189 to C192: open cell (E0b, 6 runs), (a) to (d), no verdict.
    # C193 to C196: the per-run rule on E0b (H): (a) not read, (a-H) and (b) held, (c) failed. Sources: run_score_cell_b.json (sha256
    # 8c28cbd2), law_score_open.json (3d456df5), law_score_closed.json (e7862ee0), law_score_combined.json (54e75847). The closed cell's
    # (c) and (d) use the thresholds for closed populations.
    ("32B cell, per-request rule, closed cell", "LAW32", "(a) the best threshold c* lies within the registered interval around the pool",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, closed cell (Stage C, 26 runs)", T, Y, "met", "--",
     "c* 1.0164; the cell's label: checked on new runs with frozen code (push time and tag self-asserted); law_score_closed.json sha256 e7862ee0"),
    ("32B cell, per-request rule, closed cell", "LAW32", "(b) right for the registered share of transition turns and above the best baseline by the registered margin",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, closed cell (Stage C, 26 runs)", T, Y, "met", "--",
     "0.9537 against 0.8168 on 26,513 transition turns (margin 0.1369)"),
    ("32B cell, per-request rule, closed cell", "LAW32", "(c) misses below the pool and hits far above it within the registered shares (closed-population thresholds)",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, closed cell (Stage C, 26 runs)", T, Y, "met", "--",
     "reported beside (a) and (b); far hit share 0.0121 of the turns far above the pool, read with the thresholds for closed populations"),
    ("32B cell, per-request rule, closed cell", "LAW32", "(d) right for the registered share of all turns (closed-population threshold)",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, closed cell (Stage C, 26 runs)", T, Y, "met", "--",
     "reported beside (a) and (b); 0.9873 of all turns"),
    ("32B cell, per-request rule, open cell", "LAW32", "(a) the best threshold c* lies within the registered interval around the pool",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, open cell (E0b, 6 runs; E2 and dose refused)", T, Y, "no verdict", "--",
     "cell refused: stages e2 and dose (pull_list_absent); on the E0b runs scored the line held (c* 1.0249); listed, not counted"),
    ("32B cell, per-request rule, open cell", "LAW32", "(b) right for the registered share of transition turns and above the best baseline by the registered margin",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, open cell (E0b, 6 runs; E2 and dose refused)", T, Y, "no verdict", "--",
     "cell refused: stages e2 and dose (pull_list_absent); on the E0b runs scored the line held (0.9604 against 0.8270 on 1,087 transition turns); listed, not counted"),
    ("32B cell, per-request rule, open cell", "LAW32", "(c) misses below the pool and hits far above it within the registered shares",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, open cell (E0b, 6 runs; E2 and dose refused)", T, Y, "no verdict", "--",
     "cell refused: stages e2 and dose (pull_list_absent); on the E0b runs scored the line held; listed, not counted"),
    ("32B cell, per-request rule, open cell", "LAW32", "(d) right for the registered share of all turns",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, open cell (E0b, 6 runs; E2 and dose refused)", T, Y, "no verdict", "--",
     "cell refused: stages e2 and dose (pull_list_absent); on the E0b runs scored the line held; listed, not counted"),
    ("32B cell, per-run rule", "LAW32", "(a) at least 95 percent of the clear calls of all scored runs right (read with at least 10 clear calls)",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, E0b (H); E2 and dose refused", T, Y, "no verdict", "--",
     "not read: 6 clear calls, 10 needed (not counted)"),
    ("32B cell, per-run rule", "LAW32", "(a-H) at least 95 percent of the clear calls in H right",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, E0b (H); E2 and dose refused", T, Y, "no verdict", "--",
     "the rule's label is a refusal (one implementation); on the E0b runs scored the line held, 6 of 6 clear calls right; listed, not counted"),
    ("32B cell, per-run rule", "LAW32", "(b) area under the curve of Psi against STUCK in H at least 0.95",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, E0b (H); E2 and dose refused", T, Y, "no verdict", "--",
     "the rule's label is a refusal (one implementation); on the E0b runs scored the line held, area under the curve 1.0; listed, not counted"),
    ("32B cell, per-run rule", "LAW32", "(c) in H, strictly more runs right than the pool-fill comparator",
     "SGLang 0.5.22, Qwen2.5-32B-Instruct, TP 4, E0b (H); E2 and dose refused", T, Y, "not met", "--",
     "failed on the runs scored: 6 right against 6 for pool fill, not strictly more; the rule's label is a refusal; run_score_cell_b.json sha256 8c28cbd2"),
    # ---- added 2026-12-13 (paper pass, stage NS; stageNS/BRIEF_NS.md item NS-6): NS1 SPREAD-NOVA, the burst spread over 10 and 30
    # minutes on the paper's own 7B cell (Nova, A100), plan PLAN_SPREADNOVA.md (pushed 2026-12-12 19:12 and 19:13 CST, before any job;
    # criteria fixed), scored once 2026-12-13 14:05:25 CST; score_spreadnova.json sha256 f88d64be at ff904acc (branch icml/spread-nova).
    # C197 to C199: the plan's Sec. 7 readings, one row each: CELL COUNTS (its other branch, NOVA CELL LIMIT, is not a row of its
    # own), the B10 reading and the B30 reading. Each is a reading with two or three outcomes and no "not met" side (CELL COUNTS or
    # NOVA CELL LIMIT; TRAP WHEN SPREAD, NEEDS A CONCENTRATED EXCESS or no reading), so by the registry's convention for a reading
    # (C146, FINE's O; C151, LPM's LS) each has the verdict "no verdict", is fixed before the runs (yes), is listed and is not counted.
    ("Burst spread on the 7B cell", "NS1",
     "CELL COUNTS (a reading): B1 TRAPPED in at least 6 of 8 and no-burst GOOD in at least 6 of 8 (two counts); otherwise NOVA CELL LIMIT (counts only)",
     "SGLang 0.5.22, Qwen2.5-7B, 300k, 1.65, Nova A100, seeds 2601-2606, 2608, 2609", O, Y, "no verdict", "--",
     "CELL COUNTS: no-burst GOOD 8 of 8, B1 TRAPPED 8 of 8, all 32 runs valid, one-sided p = 1/256 each; a reading, listed, not counted; "
     "PLAN_SPREADNOVA.md Sec. 7; score_spreadnova.json sha256 f88d64be at ff904acc"),
    ("Burst spread on the 7B cell", "NS1",
     "B10 (a reading): TRAP WHEN SPREAD iff TRAPPED in at least 6 of 8 seeds; NEEDS A CONCENTRATED EXCESS iff k + (8 - valid) at most 2; else no reading",
     "SGLang 0.5.22, Qwen2.5-7B, 300k, 1.65, Nova A100, burst of 200 sessions spread over 10 minutes, seeds 2601-2606, 2608, 2609", O, Y,
     "no verdict", "--",
     "B10 TRAP WHEN SPREAD: TRAPPED 8 of 8, all runs valid, p = 1/256; a reading, listed, not counted; with B30 the plan's case 2; "
     "score_spreadnova.json sha256 f88d64be"),
    ("Burst spread on the 7B cell", "NS1",
     "B30 (a reading): TRAP WHEN SPREAD iff TRAPPED in at least 6 of 8 seeds; NEEDS A CONCENTRATED EXCESS iff k + (8 - valid) at most 2; else no reading",
     "SGLang 0.5.22, Qwen2.5-7B, 300k, 1.65, Nova A100, burst of 200 sessions spread over 30 minutes, seeds 2601-2606, 2608, 2609", O, Y,
     "no verdict", "--",
     "B30 TRAP WHEN SPREAD: TRAPPED 8 of 8, all runs valid, p = 1/256; a reading, listed, not counted; with B10 the plan's case 2; "
     "score_spreadnova.json sha256 f88d64be"),
    # ---- added 2026-12-14 (paper pass, stage FL; packageC2_2026-12-14/parts/FLEET): FLEET (four A100 engines on one Delta node behind a
    # client-side router; jobs F1-F6, 25147623..25147668; branch icml/fleet, plan ed4fb627 pushed 2026-12-03 23:53:54 CST, inputs
    # 9632059a, score commit 9bcebb24), scored once on 2026-12-14 (19:08 to 19:10 CST). C200 to C207: K1 to K8 in order (OUTCOME:
    # K1, K2, K3, K6; MODEL: K4, K5, K7, K8). All 18 runs valid; paired sticky arms S2 and S4 contained 3 of 3, so every paired
    # criterion is informative and counted. K1, K2, K4, K5, K6, K7, K8 met; K3 not met (0 of 3: e0 follow-up hit fraction 0.0 in all
    # 3 seeds, trap_v2 state indeterminate; K3 has no model forecast). Source: FLEET_CRITERIA.json sha256 36c4ca67 at 9bcebb24.
    ("Fleet of four engines", "FLEET",
     "K1: arm N (no burst): every engine keeps its hits (follow-up hit fraction over the last 300 s above 0.8, at least 20 follow-ups), 1 of 1",
     "SGLang 0.5.22, Qwen2.5-7B-Instruct, four A100 40 GB engines on one Delta node, sticky router, 300k and 0.82 each, 1.35 each, seed 820",
     O, Y, "met", "--",
     "1 of 1; forecast met (20 of 20, simulation); plan ed4fb627, inputs 9632059a; FLEET_CRITERIA.json sha256 36c4ca67 at 9bcebb24"),
    ("Fleet of four engines", "FLEET",
     "K2: arm S4 (sticky, burst of 400 at e0): contained (e0 at most 0.2, e1-e3 above 0.8 over the last 300 s), in at least 2 of 3 seeds",
     "same cell, burst 400 at e0 in [1,200, 1,260) s, seeds 820-822",
     O, Y, "met", "--",
     "3 of 3; forecast met (20 of 20, simulation); plan ed4fb627; FLEET_CRITERIA.json sha256 36c4ca67 at 9bcebb24"),
    ("Fleet of four engines", "FLEET",
     "K3: arm S4: e0's trap_v2 state trapped (rate within 15%, backlog rising; pooled calibration), in at least 2 of 3 seeds",
     "same cell as K2",
     O, Y, "not met", "--",
     "0 of 3 (e0 follow-up hit fraction 0.0 in all 3 seeds, trap_v2 state indeterminate); no forecast (model M has no trap_v2 rule); plan ed4fb627; FLEET_CRITERIA.json sha256 36c4ca67 at 9bcebb24"),
    ("Fleet of four engines", "FLEET",
     "K4: arm E2 (escape, burst of 200): no engine without hits, paired with S2 contained at the same seed, in at least 2 of 3 seeds (forecast: absorbed)",
     "same cell, escape rel 2.0 and 30 s, burst 200, seeds 820-822",
     M, Y, "met", "--",
     "3 of 3; informative 3 of 3; forecast 19 of 20 paired (simulation); S2 contained 3 of 3; plan ed4fb627; FLEET_CRITERIA.json sha256 36c4ca67 at 9bcebb24"),
    ("Fleet of four engines", "FLEET",
     "K5: arm E4 (escape, burst of 400): at least two engines without hits, in at least 2 of 3 seeds (forecast: spread)",
     "same cell, escape, burst 400, seeds 820-822",
     M, Y, "met", "--",
     "3 of 3; engines without hits 4 of 4; forecast 20 of 20 (simulation); plan ed4fb627; FLEET_CRITERIA.json sha256 36c4ca67 at 9bcebb24"),
    ("Fleet of four engines", "FLEET",
     "K6: arm EC4 (escape, cap n_cap = 32 per engine, burst of 400): every engine keeps its hits, paired with S4 contained at the same seed, in 3 of 3 seeds",
     "same cell, per-engine cap 32 (Stage C argmax), seeds 820-822",
     O, Y, "met", "--",
     "3 of 3; informative 3 of 3; forecast met at cap 32 (20 of 20, simulation); plan ed4fb627; FLEET_CRITERIA.json sha256 36c4ca67 at 9bcebb24"),
    ("Fleet of four engines", "FLEET",
     "K7: arm LO (least outstanding, burst of 400): no engine without hits, paired with S4 contained at seed 820, 1 of 1 (forecast)",
     "same cell, least_outstanding, seed 820",
     M, Y, "met", "--",
     "1 of 1; informative 1 of 1; forecast 20 of 20 paired (simulation); plan ed4fb627; FLEET_CRITERIA.json sha256 36c4ca67 at 9bcebb24"),
    ("Fleet of four engines", "FLEET",
     "K8: arm G (global FIFO cap 4 x n_cap = 128 before routing, burst of 400): contained, 1 of 1 (forecast: met if n_cap >= 20)",
     "same cell, global gate 128, seed 820",
     M, Y, "met", "--",
     "1 of 1; forecast 20 of 20 at cap 32 (simulation); plan ed4fb627; FLEET_CRITERIA.json sha256 36c4ca67 at 9bcebb24"),
    # ---- added 2026-12-15 (paper pass, stage T2; packageC_2026-12-10/parts/T2): CAPRULE2 (the rule's cap on a 48 GB A40, 300k,
    # 1.15 lref, 8 seeds; jobs 25165369, 25165439; branch icml/delta-cal, package 4b993c75 + b45f9959 pushed 2026-12-10, inputs
    # bba4dc00 pushed 2026-12-15 before release, score commit 66daa94d), scored once on 2026-12-15. One row per predicted arm
    # (NONE, CAPNS, CAPLO = C208 to C210; CAP20 is reported only and gets no row, as CAPRULE's CAP20 and CAP32); kind
    # TIMING_PREDICTION, as CAPRULE's C167-C173. All 32 runs valid, 0 LOST seeds; OUTCOME A. Source: score_caprule2.json sha256
    # 4a76ba0a at 66daa94d.
    ("The rule's cap on a second card", "CAPRULE2",
     "NONE: H = HITS LOST (hit_end at most 0.8 in at least 6 of 8)",
     "SGLang 0.5.22, Qwen2.5-7B-Instruct, A40 48 GB (Delta), 300k, 1.15 lref of the A40, burst, no cap, seeds 1721-1728",
     T, Y, "met", "--",
     "H HITS LOST 8 of 8 (hit_end 0.000 in all 8; P MIXED: 0 RECOVERED, 2 TRAPPED; K MIXED: kept up 5 of 8, reported); "
     "no hit certificate without a cap (model simulation and the cut test at 1.15, not a theorem); plan 4b993c75, inputs bba4dc00; "
     "score_caprule2.json sha256 4a76ba0a at 66daa94d"),
    ("The rule's cap on a second card", "CAPRULE2",
     "CAPNS (n* = 7): H = HITS KEPT (hit_end above 0.8 in at least 6 of 8) and K = KEEPS UP (slope over 1,800-8,700 s at most 0.05 lref in at least 6 of 8), as r_B(7) = 1.9334 >= 1.15",
     "SGLang 0.5.22, Qwen2.5-7B-Instruct, A40 48 GB (Delta), 300k, 1.15 lref of the A40, burst, cap 7, seeds 1721-1728",
     T, Y, "met", "--",
     "H HITS KEPT 8 of 8 and K KEEPS UP 8 of 8 (P MIXED: 0 RECOVERED, 0 TRAPPED, decides nothing); r_B(7) = 1.9334 lref, ceiling "
     "2.4196 lref; OUTCOME A; plan 4b993c75, inputs bba4dc00; score_caprule2.json sha256 4a76ba0a at 66daa94d"),
    ("The rule's cap on a second card", "CAPRULE2",
     "CAPLO (n* - 2 = 5): H = HITS KEPT and K = KEEPS UP (each in at least 6 of 8), as r_B(5) = 1.5283 >= 1.15",
     "SGLang 0.5.22, Qwen2.5-7B-Instruct, A40 48 GB (Delta), 300k, 1.15 lref of the A40, burst, cap 5, seeds 1721-1728",
     T, Y, "not met", "--",
     "H HITS KEPT 8 of 8 (met) but K GROWS (kept up 2 of 8, slope exceeded 0.0018559 in 6 of 8); P MIXED (0 RECOVERED, 0 TRAPPED); "
     "r_B(5) = 1.5283 lref, ceiling 1.7283 lref; plan 4b993c75, inputs bba4dc00; score_caprule2.json sha256 4a76ba0a at 66daa94d"),
    # ---- added 2026-12-15 (paper pass, stage T1; packageC_2026-12-10/parts/T1 and LEAD_RULINGS_NS): T1 SPREAD (the burst test and
    # spread burst on a 48 GB A40, 300k, 1.65 lref main + 1.35 lref hedge, 40 runs; jobs 25165445, 25165453, 25165476; branch
    # icml/delta-cal, package 928ed034 + 8c3d1302 pushed 2026-12-10, inputs c8f35116 pushed 2026-12-15 before release, score commit
    # 0b949d62), scored once on 2026-12-15. C211 to C214: CELL COUNTS, the B10 reading, the B30 reading and H1. By LEAD_RULINGS_NS
    # (matching NS1 C197-C199: the plan's CELL COUNTS branch against C1 LIMIT is a reading of the cell's limit rather than a failed
    # prediction, B10 and B30 are two-sided readings, and H1 is not applicable with k_NB = 8 >= 6), all four have verdict "no verdict",
    # fixed before the runs (yes), listed and not counted. Source: score_t1spread.json sha256 eac25704 at 0b949d62.
    ("Burst test on a second card", "T1SPREAD",
     "CELL COUNTS (a reading): B1 TRAPPED in at least 6 of 8 and no-burst GOOD in at least 6 of 8 (two counts, valid runs only); otherwise C1 LIMIT",
     "SGLang 0.5.22, Qwen2.5-7B-Instruct, one 48 GB A40 per engine (Delta), 300k, 1.65 lref of the A40 (DCAL C1), seeds 1510-1517",
     O, Y, "no verdict", "--",
     "CELL COUNTS: B1 TRAPPED 8 of 8, no-burst GOOD 8 of 8, all 40 runs valid, one-sided p = 1/256, CP lower 95% 0.687 each; a reading, "
     "listed, not counted (as NS1 C197, LEAD_RULINGS_NS); plan 928ed034, inputs c8f35116; score_t1spread.json sha256 eac25704 at 0b949d62"),
    ("Burst test on a second card", "T1SPREAD",
     "B10 (a reading): TRAP WHEN SPREAD iff TRAPPED in at least 6 of 8 seeds; NEEDS A CONCENTRATED EXCESS iff k + (8 - valid) at most 2; else no reading; read only when the cell counts",
     "as C211, burst of 200 sessions spread over 600 s, seeds 1510-1517",
     O, Y, "no verdict", "--",
     "B10 TRAP WHEN SPREAD: TRAPPED 8 of 8, all runs valid, p = 1/256, CP lower 95% 0.687; a reading, listed, not counted; with B30 "
     "the plan's spread case 2; score_t1spread.json sha256 eac25704 at 0b949d62"),
    ("Burst test on a second card", "T1SPREAD",
     "B30 (a reading): TRAP WHEN SPREAD iff TRAPPED in at least 6 of 8 seeds; NEEDS A CONCENTRATED EXCESS iff k + (8 - valid) at most 2; else no reading; read only when the cell counts",
     "as C211, burst of 200 sessions spread over 1,800 s, seeds 1510-1517",
     O, Y, "no verdict", "--",
     "B30 TRAP WHEN SPREAD: TRAPPED 8 of 8, all runs valid, p = 1/256, CP lower 95% 0.687; a reading, listed, not counted; with B10 "
     "the plan's spread case 2; score_t1spread.json sha256 eac25704 at 0b949d62"),
    ("Burst test on a second card", "T1SPREAD",
     "H1 (hedge, only if no-burst at 1.65 holds its hits in fewer than 6 of 8 with every run not valid counted for it): at 1.35 lref no-burst GOOD in at least 3 of 4 and B1 TRAPPED in at least 3 of 4",
     "as C211 at 1.35 lref of the A40, hedge seeds 1530-1533",
     O, Y, "no verdict", "--",
     "not applicable: k_NB = 8 >= 6 (hedge at 1.35 reported apart: met, no-burst GOOD 4 of 4 and B1 TRAPPED 4 of 4, p = 1/16, CP lower "
     "95% 0.472 each); listed, not counted; score_t1spread.json sha256 eac25704 at 0b949d62"),
    # ---- added 2026-12-16 (paper pass, stage T5; packageC_2026-12-10/parts/T5/GEN_ROWS.md): FINE-2 (the fine cut test on a 48 GB A40,
    # parts A300 at 300k and A200 at 200k, 20 runs of 11 h per part; jobs 25165484..513 and 25165562..594; branch icml/delta-cal, package
    # 47135fe4 + 8c3d1302 pushed 2026-12-10, inputs 8a6fd6f4 and 16f83460 pushed 2026-12-15 before release, score commit 83638212), each
    # part scored once on 2026-12-16. One row per criterion and part (L1, L2, L3, L4a, J2 = C215 to C224; GEN_ROWS.md (i), kind OUTCOME).
    # Both parts ran in lref mode (DCAL C1 and C3 read S UNDECIDED), so J2 is NOT COMPUTED -> verdict "no verdict", listed and not counted
    # (as FINE's C145). All 40 runs valid, 0 LOST rows. Sources: score_fine2_A300.json sha256 5f65e5bf (class RS) and
    # score_fine2_A200.json sha256 6864ce6a (class U) at 83638212.
    ("Fine cut test on a second card", "FINE2",
     "L1 (A300): at 0.95 at least 5 of 6 BELOW and at most 1 ABOVE, and at 0.90 all 3 BELOW",
     "SGLang 0.5.22, Qwen2.5-7B-Instruct, one 48 GB A40 per engine (Delta), 300k, burst 200 at 1.65 lref then cut at 2,400 s, lref mode (C1 S UNDECIDED), seeds 1781-1786",
     O, Y, "not met", "--",
     "NOT MET: at 0.95 3 of 6 BELOW and 3 ABOVE; at 0.90 2 of 3 BELOW and 1 UNDECIDED; 20 of 20 runs valid, 0 LOST; plan 47135fe4, "
     "inputs 8a6fd6f4; score_fine2_A300.json sha256 5f65e5bf at 83638212"),
    ("Fine cut test on a second card", "FINE2",
     "L2 (A300): at 1.05 at least 5 of 6 ABOVE and at most 1 BELOW, and at 1.10 all 3 ABOVE",
     "as C215",
     O, Y, "met", "--",
     "at 1.05 5 of 6 ABOVE and 1 BELOW; at 1.10 3 of 3 ABOVE; plan 47135fe4, inputs 8a6fd6f4; score_fine2_A300.json sha256 5f65e5bf at 83638212"),
    ("Fine cut test on a second card", "FINE2",
     "L3 (A300): of the 20 runs at least 12 decided with at least 3 BELOW and 3 ABOVE, and at most 2 on the wrong side of the best single cut",
     "as C215",
     O, Y, "met", "--",
     "19 decided runs (8 BELOW, 11 ABOVE), m* = 0 on the wrong side of cut 0.96755; plan 47135fe4, inputs 8a6fd6f4; "
     "score_fine2_A300.json sha256 5f65e5bf at 83638212"),
    ("Fine cut test on a second card", "FINE2",
     "L4a (A300): an interval of the boundary (separation, or bounded Firth with the profile interval inside [0.70, 1.30]) of width at most 0.10",
     "as C215",
     O, Y, "met", "--",
     "ESTIMATED by separation: centre 0.968, interval [0.956, 0.979] lref, width 0.0223 <= 0.10; outcome class RS; plan 47135fe4, "
     "inputs 8a6fd6f4; score_fine2_A300.json sha256 5f65e5bf at 83638212"),
    ("Fine cut test on a second card", "FINE2",
     "J2 (A300): L4's interval overlaps the calibration's [lo, hi] of x* and the centres differ by at most 0.04 x*",
     "as C215",
     O, Y, "no verdict", "--",
     "NOT COMPUTED in lref mode: cell C1 not SATURATED (S UNDECIDED; deepest-level rate 0.929 [0.856, 1.002]); listed, not counted "
     "(as FINE C145); score_fine2_A300.json sha256 5f65e5bf at 83638212"),
    ("Fine cut test on a second card", "FINE2",
     "L1 (A200): at 0.95 at least 5 of 6 BELOW and at most 1 ABOVE, and at 0.90 all 3 BELOW",
     "SGLang 0.5.22, Qwen2.5-7B-Instruct, one 48 GB A40 per engine (Delta), 200k, burst 133 at 1.65 lref then cut at 2,400 s, lref mode (C3 S UNDECIDED), seeds 1787-1792",
     O, Y, "not met", "--",
     "NOT MET: at 0.95 0 of 6 BELOW, 5 ABOVE and 1 UNDECIDED; at 0.90 2 of 3 BELOW and 1 ABOVE; 20 of 20 runs valid, 0 LOST; "
     "plan 47135fe4, inputs 16f83460; score_fine2_A200.json sha256 6864ce6a at 83638212"),
    ("Fine cut test on a second card", "FINE2",
     "L2 (A200): at 1.05 at least 5 of 6 ABOVE and at most 1 BELOW, and at 1.10 all 3 ABOVE",
     "as C220",
     O, Y, "met", "--",
     "at 1.05 6 of 6 ABOVE and 0 BELOW; at 1.10 3 of 3 ABOVE; plan 47135fe4, inputs 16f83460; score_fine2_A200.json sha256 6864ce6a at 83638212"),
    ("Fine cut test on a second card", "FINE2",
     "L3 (A200): of the 20 runs at least 12 decided with at least 3 BELOW and 3 ABOVE, and at most 2 on the wrong side of the best single cut",
     "as C220",
     O, Y, "not met", "--",
     "NOT MET: 19 decided runs (2 BELOW, 17 ABOVE; need at least 12 with at least 3 on each side), m* = None; plan 47135fe4, "
     "inputs 16f83460; score_fine2_A200.json sha256 6864ce6a at 83638212"),
    ("Fine cut test on a second card", "FINE2",
     "L4a (A200): an interval of the boundary (separation, or bounded Firth with the profile interval inside [0.70, 1.30]) of width at most 0.10",
     "as C220",
     O, Y, "not met", "--",
     "NOT MET: L4 NOT ESTIMABLE (2 BELOW, 17 ABOVE: cuts gave no bounded interval); outcome class U; plan 47135fe4, inputs 16f83460; "
     "score_fine2_A200.json sha256 6864ce6a at 83638212"),
    ("Fine cut test on a second card", "FINE2",
     "J2 (A200): L4's interval overlaps the calibration's [lo, hi] of x* and the centres differ by at most 0.04 x*",
     "as C220",
     O, Y, "no verdict", "--",
     "NOT COMPUTED in lref mode: cell C3 not SATURATED (S UNDECIDED; deepest-level rate 0.972 [0.924, 1.019]); listed, not counted "
     "(as FINE C145); score_fine2_A200.json sha256 6864ce6a at 83638212"),
    # 2026-12-16 (paper pass, stage B6): B6 RESCUE-RATES, the pausing cap of 20 switched on at 1,800 s inside the trap at 1.35 and
    # 2.0 x lref on a 48 GB A40 (cell C1, Qwen2.5-7B on SGLang, 300,000 tokens, 8 new seeds per rate, 32 runs of 8,700 s, jobs
    # 25180649, 25180691; package 63420642 pushed 2026-12-11, inputs c7f8e6d0 pushed 2026-12-15 before relay release, scored once
    # 2026-12-16 at c356ce84: score_rrates.json sha256 10ca70f8). Two OUTCOME criteria C(1.35) and C(2.0), both MET (Both MET).
    ("The cap in the trap at two more rates", "RRATES",
     "C(1.35): R0 met (>= 6 of 8 valid BU runs TRAPPED) and >= 6 of 8 seed pairs with valid BU TRAPPED and valid CP GOOD",
     "Qwen2.5-7B on SGLang, one 48 GB A40 per engine, 300,000 tokens, 1.35 x C1 lref, seeds 1601-1607, 1610, 16 runs of 8,700 s",
     O, Y, "met", "--",
     "MET: BU TRAPPED 8 of 8 (R0 met), counting pairs 7 of 7 valid runs of 8 (CP GOOD 7 of 7 valid runs of 8; seed 1607 CP invalid "
     "by V5 check-run, cap removed off the 10 s check grid, counted against; one-sided sign p = 9/256, CP lower bound 0.529); plan "
     "63420642, inputs c7f8e6d0; score_rrates.json sha256 10ca70f8 at c356ce84"),
    ("The cap in the trap at two more rates", "RRATES",
     "C(2.0): R0 met (>= 6 of 8 valid BU runs TRAPPED) and >= 6 of 8 seed pairs with valid BU TRAPPED and valid CP GOOD",
     "Qwen2.5-7B on SGLang, one 48 GB A40 per engine, 300,000 tokens, 2.0 x C1 lref, seeds 1621-1628, 16 runs of 8,700 s",
     O, Y, "met", "--",
     "MET: BU TRAPPED 8 of 8 (R0 met), counting pairs 8 of 8 (CP GOOD 8 of 8; one-sided sign p = 1/256, CP lower bound 0.687); plan "
     "63420642, inputs c7f8e6d0; score_rrates.json sha256 10ca70f8 at c356ce84"),
]
# sha256 of appG.tex at 0d42f6c4, the file the rows C001 to C112 were read from (frozen 2026-12-01: the file in the work
# tree has changed since, and the rows added later name their own sources)
APPG_SHA256_0D42 = "6bff0a9f01dca7b79cb26ed9b455a637e38222247cc9b93e539d8a8a1b68cac9"


def main():
    os.makedirs(OUT, exist_ok=True)
    cols = ["id", "test", "code", "criterion", "scope", "kind", "fixed_before_runs", "verdict", "appG_lines", "note", "counted"]
    out = []
    for i, r in enumerate(ROWS, 1):
        counted = (not r[5].startswith(N)) and r[6] != "no verdict"
        out.append(dict(zip(cols, (f"C{i:03d}",) + r + ("yes" if counted else "no",))))
    with open(os.path.join(OUT, "criteria_count.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    lines = ["Criteria and recorded predictions fixed before their runs, from appG.tex at 0d42f6c4 (sha256 %s); POST HOC tally"
             % APPG_SHA256_0D42, ""]
    cnt = Counter((r["kind"], r["verdict"]) for r in out if r["counted"] == "yes")
    tot = Counter()
    for k in (O, T, M):
        met, nm, pa = cnt[(k, "met")], cnt[(k, "not met")], cnt[(k, "partial")]
        tot.update(met=met, nm=nm, pa=pa)
        lines.append(f"{k}: {met + nm + pa} counted; met {met}; not met {nm}; partial {pa} (not met in full: {nm + pa})")
    lines.append(f"ALL: {tot['met'] + tot['nm'] + tot['pa']} counted; met {tot['met']}; not met {tot['nm']}; partial {tot['pa']}")
    lines.append(f"listed but not counted: {sum(1 for r in out if r['counted'] == 'no')} "
                 f"({', '.join(r['id'] for r in out if r['counted'] == 'no')})")
    oc = [r for r in out if r["counted"] == "yes" and r["kind"] == O]
    lines.append("OUTCOME not met: " + "; ".join(f"{r['id']} {r['test']} {r['scope']}" for r in oc if r["verdict"] != "met"))
    tp = [r for r in out if r["counted"] == "yes" and r["kind"] == T]
    lines.append("TIMING_PREDICTION not met: " + "; ".join(f"{r['id']} {r['test']} {r['criterion'][:40]} {r['scope']}"
                                                         for r in tp if r["verdict"] != "met"))
    # alternative reading: C079 ("predicted pass of each paired test") lumps 9 rates; split into 9 items
    mod = [r for r in out if r["counted"] == "yes" and r["kind"] == M]
    mn, mm = len(mod) + 8, sum(1 for r in mod if r["verdict"] == "met") + 8
    lines.append(f"MODEL, alternative reading with C079 split into its 9 rates: {mn} counted; held {mm}")
    txt = "\n".join(lines) + "\n"
    open(os.path.join(OUT, "criteria_totals.txt"), "w", encoding="utf-8", newline="\n").write(txt)
    print(txt)


if __name__ == "__main__":
    main()

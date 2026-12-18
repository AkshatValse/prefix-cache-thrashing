# OPERATOR: serving metrics of the scored burst and rescue runs, the closed-loop reading, the count of criteria, the seed-level statement

Written 2026-11-30, BEFORE any outcome below was computed. Everything this plan produces is POST HOC: the runs it reads were
scored long ago under other rules, and nothing here was fixed before them. Every printed value is labelled post hoc. No value
already printed in the paper changes. Work tree `Nova-Research-wt/icml-cut8` (branch `icml/cut8`, head `0d42f6c4`); this folder
is `paper_icml/v4/analysis_2026-11-30/operator/` (OP below). Nothing outside OP is written; the paper is not edited here.

Reviewers' requests this answers: TTFT p50/p99, goodput under an SLO and tokens/s lost in the trap beside the hit fraction (the
serving reviewer); a closed-loop / bounded-concurrency reading (the serving reviewer); the count of criteria fixed before their
runs, met and not met (the empirical reviewer); a seed-level statement in place of 2^-30 on pairs that share 3 seeds (the theory
reviewer).

## 1. Runs used (scored tests only; the test record `paper/sections/appG.tex` names the tests, the folder map is the one the
earlier session-cost analysis `analysis_2026-11-27/session_cost/session_cost.py` CELLS/RESCUE uses and checked)

Burst tests (appG Table part 1 row 1, code E2), 5 configurations x 2 rates x 3 seeds (0, 1, 2) x 3 variants (no burst, burst,
capped) = 90 runs, 8,700 s, burst of 200 sessions at [1,200, 1,260) s. A run is taken iff `meta.json` has the configuration's
engine label, `status` finished, `duration_s_configured` 8,700, under `<pull>/**/agentload_e2_burst/<run>/`:

| configuration | rates | pull folders under `results/nova/` | engine label | cap |
|---|---|---|---|---|
| standard (Qwen2.5-7B, SGLang, A100, 300k) | 1.35, 1.65 | `e2_170933xx_pulled_20261025-144558` | `sglang-fcfs-r1` | 20 |
| own pool (955,757 tokens) | 2.5, 4.0 | `e2_native_vllm_burst_pulled_20261026-101256` | `sglang-fcfs-r1-native` | 64 |
| vLLM 0.32.0 (300k) | 1.35, 1.65 | `e2_vllm_1716612x_pulled_20261031-020956` | `vllm-fcfs` | 20 |
| Llama-3.1-8B (300k) | 1.35, 1.65 | `llama31_e2_part*` (5 pulls) | `sglang-fcfs-r1-llama31` | 20 |
| H200 NVL, 600k | 1.5, 2.0 | `h200p600k_e2_part*` (5 pulls) | `sglang-fcfs-r1-h200-p600k` | 48 |

Rescue test (appG part 1 row 3, codes R1, R4): `rescue_1716896x_pulled_20261031-070502`, labels `sglang-fcfs-r1-rescue` (1.35,
1.65; cap 20 engaged at 1,800 s) and `sglang-fcfs-r1-rescue-native` (4.0; cap 64 at 2,100 s); 9 runs, seeds 0 to 2, paired with
the burst-test runs of the same configuration, rate and seed.

Closed-population calibration runs (the runs behind each burst test's registered `mu_curve.json`, which set the caps), labels as
above, `<pull>/**/agentload_c_closed/<run>/`, 2,700 s each, warm-up 900 s, seed 0, one run per n:
standard `stageC_1706210x_pulled_20261022-125454` (7 FCFS runs; the 2 `sglang-lpm-r1` runs there are another policy and are
left out); own pool `r7_native_grid_vllm_pulled_20261025-145126` (7 runs; ONLY its `agentload_c_closed` runs are read: the
`agentload_e2_burst` runs of that folder are exploratory vLLM runs and are not opened); vLLM `stageC_vllm_1716295x_pulled_20261030-153621`
(9); Llama-3.1-8B `llama31_wave1_pulled_20261031-033750` (9); H200 600k `h200p600k_stageC_e0b_171696xx_pulled_20261031-092822` (9).
All-miss calibration: the all-miss rate lambda_ref and token rate are taken from the registered `prereg/inputs/<cell>/calibration.json`
(2026-10-23, 2026-10-25-native, 2026-10-25-vllm, 2026-10-30-llama31, 2026-10-31-h200-p600k), which the all-miss runs produced; their
run files are not reopened (nothing here needs more than lambda_ref).

NOT opened: the trace-fitted cell, the shared-prefix runs, FINE, SAT, SEEDS, CAP-T, TRACE (length-and-timing replay), the 32B cell,
the H200 300k cell, the exploratory vLLM and LPM runs, and the cut, deep-cut, bracket and lifetime runs (scored, but nothing here
needs them). No ssh; nothing on a cluster.

## 2. What the logs contain (read from one run: `e2_170933xx.../agentload_e2_burst/20261024-153951`, standard 1.35 seed 0 burst)

- `requests.csv`: req_id, sid, origin, turn, n_turns, t_planned, t_send, t_headers, t_complete, latency_s, sched_delay_s, status,
  http_status, error, prompt_tokens_client, prompt_tokens, completion_tokens, cached_tokens, cached_source, output_ids_source,
  prompt_hash, raw_usage_json, error_kind; the rescue runs add t_ready, pause_s.
- `sessions.csv`: sid, origin, idx, arrival_s, n_turns, t_first_send, t_end, turns_completed, status, t_admit, gate_wait_s,
  gate_censored; the rescue runs add n_pauses, pause_s_total, pause_censored.
- `plan.csv`: sid, origin, idx, arrival_s, n_turns, tool_time_total_s. `metrics.csv`: t_s, name, labels, value (the engine's
  Prometheus scrapes, including `sglang:time_to_first_token_seconds` histogram buckets on SGLang; the vLLM name is checked in code).
- The client is NON-STREAMING (`src/agentload/client.py`: `"stream": False`); `t_headers` arrives within 3 ms of `t_complete`.
  Every request asks for 100 output tokens (`decode_tokens: 100`). So NO client-side time to first token exists: only request send
  and completion. "First response" therefore means the completion of the session's first turn (the whole 100-token reply),
  measured from the session's arrival, as BASE's M3 defines it. The engine's own TTFT histogram exists and is reported only, as
  bucket upper bounds (BASE M3's rule).

## 3. Metric definitions (BASE = `base-reg/paper_icml/base_2026-11-30/PLAN_BASE.md` Sec. 5 and `score/base_measure.py`,
uncommitted, sha256 f6090184... and 8e61adbb...; copied, not imported)

Windows by session ARRIVAL: W1 = [1,200, 6,000) s (after the burst; every session could finish by 8,700 s), W0 = [0, 6,000) s
(the run). The same protocol (burst of 200 at 1,200 s, 8,700 s runs) as BASE, so the windows carry over unchanged.
- M1 completed sessions: sessions of the window with status completed; count, share of arrivals, and per hour (count / window
  length x 3,600). Burst sessions are counted (BASE counts every session of the window).
- M2 goodput: sessions of the window that completed with service time t_end - arrival_s - tool_time_total_s <= B, per hour
  (BASE prints per second; x 3,600 here). B, per configuration and rate = 2 x the p95 (linear interpolation) of the service times
  of the NO-BURST variant's completed W1 sessions pooled over its 3 runs (BASE's rule; "no burst" plays BASE's NOBURST).
- M3 session first-response latency: earliest t_complete of the session's turn-1 request with status ok minus arrival_s; a session
  without one is censored (+inf, sorts last; a percentile reaching it is printed inf). p50, p95, p99 (linear interpolation).
  Per-turn latency: latency_s + sched_delay_s + pause_s of the ok requests of the window's sessions; p50, p95, p99.
- M4 waiting: share of sessions with gate_wait_s > 0; p50, p95 of gate_wait_s.
- Output tokens/s (NOT in BASE): the sum of completion_tokens of ok requests with t_complete in [1,200, 8,700) s, divided by
  7,500 s (after the burst), and in [0, 8,700) s divided by 8,700 s (the run); beside it uncached prompt tokens/s (prompt -
  cached) and turns/s in the same windows. Windows here are by completion time, not arrival, because a rate of service is a
  property of the interval.
- End state shown per run (a check, not a class): the follow-up hit fraction (turns >= 2 with cached/prompt > 0.5, the project's
  `hit_frac_followup`) over [5,700, 8,700) s. The runs are grouped by their variant; the test record gives burst at zero hits
  30/30, no burst good 30/30, capped recovered 30/30, rescued 9/9, and this check must agree with it or the disagreement is printed.
Departures from BASE, all stated in RESULTS.md: (D1) no refused sessions exist (no shedding here); (D2) the burst runs have no
pause column, so pause_s = 0 there; (D3) M5 (BASE's end class by trap_v2) is not recomputed: the variant and the registered
outcome stand in its place, with the hit check above; (D4) besides BASE's M1/M2 over all sessions, M1/M2 over the Poisson
(base) sessions only is printed, so that variants with and without the 200 burst sessions compare like with like; (D5) output
tokens/s is new; (D6) engine TTFT/ITL bucket bounds are read from the first scrape >= 1,200 s to the last <= 8,700 s, as BASE.

## 4. What the trap costs: pairs

Same plan pairs (configuration, rate, seed): burst against no burst; capped against no burst; rescue against no burst and against
burst. Per pair r = metric(variant) / metric(no burst) for M2 (W1, all and base-only), M1 (W1), output tokens/s (after the burst),
and first-response p95 and p50 (W1, as variant / no burst, so > 1 is worse). The pair is the unit: printed per pair; summarised
by the median, minimum and maximum over pairs and the number of pairs on each side of 1; the number of seed values (3) is stated
beside every summary, and a seed-level line (the median over the 10 pairs of each seed value) is given. No p-value on pairs is
printed for these metrics.

## 5. Closed-loop reading

Per configuration, from its closed-population runs, recomputed with the project's own `analysis.closed.closed_point` (warm-up 900 s,
`configs/agentload_analysis.yaml`): completion rate mu(n) (sessions/s) and follow-up hit fraction against n; checked against the
registered `mu_curve.json`. Read off: the largest n with follow-up hit fraction >= 0.9, the smallest n with it < 0.5, mu(n)/lambda_ref,
and the cap the paper uses. What it does not show is written in RESULTS.md (calibration runs with no criteria; 2,700 s runs, all n
sessions started at t = 0; seed 0 only; one run per n; no burst).

## 6. Count of criteria (`criteria_count.csv`)

From appG.tex only (the test record), parts 1 to 3: one line per criterion fixed before its runs (or a prediction recorded before its
runs) of a test with an outcome; columns id, test, code, criterion, scope, kind, fixed_before_runs, verdict, appG_line, note.
Kinds: OUTCOME (the paired or arm-state outcome tests: trap, prevention, rescue, drain, no-drain, loss); TIMING_PREDICTION (timing,
prediction, calibration and rule criteria of a test's own registration); MODEL (predictions of the simulator and of the
first-principles model, and recorded bands). Verdicts: met, not met, partial (held in part; counted with not met in the
conservative total), no verdict. Part 4 (no result) and the escape test (stopped) are listed as no verdict and not counted.
Totals by kind printed by `scripts/count_criteria.py`.

## 7. Seed-level statement

Burst tests: 3 seed values (0, 1, 2) carry all 30 pairs (10 configuration-rate pairs each). The exact one-sided sign test with the
seed value as the unit: for each seed value, does every one of its pairs show the predicted outcome (burst at zero hits and no burst
good; capped recovered and burst at zero hits); p = 2^-k for k agreeing seed values. One sentence that can replace the pair-level
p-value in Sec. 2, using only the existing keys PAIRE2SEED, PAIRE2CELL and PAIRE2.

## 8. Tables to be filled (RESULTS.md)

T1 per configuration, rate and variant (median over the 3 seeds, min to max): M1, M2 (W1 and W0), first-response p50/p95/p99,
per-turn p95, output tokens/s, share waited, end hit check. T2 pairs (burst/no burst, capped/no burst). T3 rescue. T4 closed loop.
T5 engine TTFT bucket bounds (reported only). T6 criteria totals. Plus: what the logs cannot give, sentences the paper may print
(each with sources and proposed keys), what must not be said.
